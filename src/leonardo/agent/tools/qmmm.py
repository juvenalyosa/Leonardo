"""QM/MM with MOPAC (PM7) in OpenMM point charges: single points, electrostatics, optimization,
thermochemistry, relaxed reaction scans and transition-state refinement."""

import os
import re

from .. import presentation
from ..registry import ToolError
from ._dialogjob import start_finalize_job
from ._widgets import jsonable, set_combo, set_value

_OPS = ["probe", "electrostatic", "optimization", "thermochemistry", "reaction_scan", "reaction_path",
        "transition_state",
        "mopac_ts_frequency", "mopac_irc", "mopac_qst2", "mopac_qst3", "mopac_reaction_path",
        "md_periodic", "md_coupled", "redock_rescore"]
_MOPAC_DIRECT = {"mopac_ts_frequency", "mopac_irc", "mopac_qst2", "mopac_qst3", "mopac_reaction_path"}


def _summary(op, probe):
    q = dict(probe.get("qmmm") or {})
    out = {"energy_qm_hartree": q.get("energy_qm_hartree"),
           "energy_qmmm_elec_kj_mol": q.get("energy_qmmm_elec_kj_mol"),
           "qm_atom_charges": q.get("q_qm"), "workdir": q.get("workdir"),
           "qm_region": (probe.get("region") or {}).get("selection_hint"),
           "diagnostics": jsonable(probe.get("diagnostics") or {})}
    scan = dict(probe.get("scan") or {})
    if scan:
        out["scan"] = {"rows": jsonable(scan.get("rows") or []),
                       "barrier_estimate_kj_mol": scan.get("barrier_estimate_kj_mol"),
                       "barrier_from_first_point_kj_mol": scan.get("barrier_from_first_point_kj_mol"),
                       "reaction_energy_kj_mol": scan.get("reaction_energy_kj_mol"),
                       "reactant_point": scan.get("reactant_point"),
                       "highest_point": jsonable(scan.get("highest_point")),
                       "interior_maximum": scan.get("interior_maximum"),
                       "profile_csv": scan.get("profile_csv"), "path_xyz": scan.get("path_xyz")}
    ts = dict(probe.get("ts") or (scan.get("ts") if scan else {}) or {})
    if ts:
        out["ts"] = jsonable({k: ts.get(k) for k in ("converged", "stopped_reason", "energy_kj_mol", "barrier_kj_mol",
                                                     "max_force_kj_mol_ang", "frequencies_cm1",
                                                     "frequency_validation", "ts_xyz")})
    out = jsonable(out)             # numpy arrays -> lists before testing for empty values
    return {k: v for k, v in out.items() if v is not None and v != "" and v != {} and v != []}


def _reaction_path_result(ctx, object, res):
    """Summary of a reaction_path run (reactant/product minima, path, TS, IRC)."""
    from pymol import cmd

    kcal = 4.184
    out = jsonable({
        "operation": "reaction_path", "object": object, "ok": bool(res.get("ok")),
        "reactant": res.get("reactant"), "product": res.get("product"),
        # everything the path reported except the per-frame bond table: which method ran, what it cost and
        # where its maximum fell are the numbers a reader needs, and they differ between NEB and QST2/QST3
        "path": {k: v for k, v in dict(res.get("path") or {}).items() if k != "bond_distances"},
        "transit_guess": {k: v for k, v in dict(res.get("transit_guess") or {}).items() if k != "bonds"},
        "ts": res.get("ts"),
        "irc": {k: (res.get("irc") or {}).get(k) for k in ("connects_reactant_and_product", "reactant_end",
                                                            "product_end", "n_points")},
        "barrier_kj_mol": res.get("barrier_kj_mol"), "reverse_barrier_kj_mol": res.get("reverse_barrier_kj_mol"),
        "reaction_energy_kj_mol": res.get("reaction_energy_kj_mol"), "imaginary_cm1": res.get("imaginary_cm1"),
        "qm_atom_count": res.get("qm_atom_count"), "mm_atom_count": res.get("mm_atom_count"),
        "path_xyz": res.get("path_xyz"), "irc_csv": res.get("irc_csv"), "irc_npz": res.get("irc_npz"),
        "qm_atoms_json": res.get("qm_atoms_json"), "workdir": res.get("workdir"),
        "n_energy_evaluations": res.get("n_energy_evaluations")})
    if not res.get("ok"):
        out["error"] = str(res.get("error") or "QM/MM reaction path failed")
        out["_card"] = f"QM/MM reaction path on {object} **did not complete**: {out['error']}."
        return {k: v for k, v in out.items() if v is not None}
    xyz = str(res.get("path_xyz") or "")
    if xyz and os.path.isfile(xyz):
        name = f"qmmm_reaction_path_{object}"[:60]
        cmd.load(xyz, name)
        presentation.style_ligand(name)
        out["qm_object"] = name
    out["scene"] = ctx.scene(f"QM/MM reaction path on {object}: reactant, transition state, product")
    out["_card"] = (f"QM/MM reaction path on {object}: barrier **{res['barrier_kj_mol'] / kcal:.2f} kcal/mol** "
                    f"({res['barrier_kj_mol']:.1f} kJ/mol), reaction energy {res['reaction_energy_kj_mol'] / kcal:+.2f} "
                    f"kcal/mol; TS with one imaginary mode ({res['imaginary_cm1']:.0f}i cm⁻¹); the IRC connects the "
                    "reactant and the product. Potential energies with the protein fixed, not free energies.")
    return {k: v for k, v in out.items() if v is not None}


def _path_runs_backwards(reactant, xyz_path):
    """True when the IRC file starts at the product side (its last frame is closer to the reactant)."""
    try:
        import numpy as np
        from pymol import cmd

        from . import qmviz

        _s, frames = qmviz.read_xyz_frames(str(xyz_path))
        ref = np.asarray(cmd.get_coords(reactant, 1), dtype=float)
        if frames.shape[1] != ref.shape[0]:
            return False

        def rmsd(P):
            R, t = qmviz.kabsch(P, ref)
            return float(np.sqrt((((P @ R.T + t) - ref) ** 2).sum(axis=1).mean()))
        return rmsd(frames[-1]) < rmsd(frames[0])
    except Exception:
        return False


def _qmmm_md_result(ctx, dlg, operation, object, res):
    """QM/MM dynamics (probe series along the MD) or QM/MM rescoring of docking poses."""
    from pymol import cmd

    out = {"operation": operation, "object": object, "job_dir": str(getattr(dlg, "_openmm_last_job_dir", "") or ""),
           "warnings": list(res.get("warnings") or [])[:6], "notes": list(res.get("notes") or [])[:6]}
    if operation == "redock_rescore":
        rows = jsonable(list(res.get("rows") or [])[:30])
        out.update({"poses": rows, "best_state": jsonable(res.get("best_state")), "csv": res.get("csv_path")})
        out["_card"] = f"QM/MM rescoring of {len(rows)} pose(s); best: {out['best_state']}."
        return out
    series = list(res.get("qmmm_probe_series") or [])
    import math

    elec = [float(r["energy_qmmm_elec_kj_mol"]) for r in series if isinstance(r, dict)
            and r.get("energy_qmmm_elec_kj_mol") is not None and math.isfinite(float(r["energy_qmmm_elec_kj_mol"]))]
    out.update({"probes": len(series), "series": jsonable(series[:60]), "trajectory": res.get("dcd_path"),
                "platform": res.get("platform_used")})
    if elec:
        out["qmmm_elec_kj_mol"] = {"mean": round(sum(elec) / len(elec), 1), "min": round(min(elec), 1),
                                   "max": round(max(elec), 1)}
    obj = str(getattr(dlg, "_openmm_last_output_object", "") or "")
    if obj and obj in cmd.get_names("objects"):
        out["md_object"] = obj
        presentation.focus(obj, buffer=2.0)
    out["scene"] = ctx.scene(f"QM/MM {operation} of {object}")
    e = out.get("qmmm_elec_kj_mol")
    out["_card"] = (f"QM/MM **{operation}** of {object}: {len(series)} QM/MM evaluations along the MD"
                    + (f"; QM-MM electrostatics {e['mean']} kJ/mol (range {e['min']} to {e['max']})" if e else "")
                    + ".")
    return out


def _mopac_reaction_result(ctx, operation, object, res):
    """Direct MOPAC TS/IRC/QST workflows: TS validation, IRC profile, loaded path objects."""
    from pymol import cmd

    if not res.get("ok", False):
        raise ToolError(str(res.get("error") or "; ".join(map(str, res.get("warnings") or [])) or
                            "the MOPAC reaction workflow did not produce a validated result"))
    ts = dict(res.get("ts_validation") or {})
    irc = dict(res.get("irc_profile") or {})
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", object)
    objs = [o for o in (f"{safe}_mopac_ts", f"{safe}_mopac_irc") if o in cmd.get_names("objects")]
    out = {"operation": operation, "object": object, "job_dir": res.get("job_dir") or res.get("workdir"),
           "ts_ok": bool(ts.get("ok")), "imaginary_modes": ts.get("imaginary_mode_count"),
           "primary_imaginary_cm1": ts.get("primary_imag_cm1"), "objects": objs,
           "ts_xyz": res.get("ts_xyz"), "irc_xyz": res.get("irc_xyz"), "irc_csv": res.get("irc_csv"),
           "warnings": list(res.get("warnings") or [])[:6]}
    rel = [v for v in (irc.get("relative_energy_kcal_mol") or []) if v is not None]
    reverse = _path_runs_backwards(object, res.get("irc_xyz"))
    if rel:
        ts_i = int(irc.get("ts_frame_index", 0))
        e = list(irc["relative_energy_kcal_mol"])
        x = list(irc.get("coordinate_amu05_bohr") or range(len(e)))
        if reverse:                                     # present it reactant -> product
            e, ts_i = e[::-1], len(e) - 1 - ts_i
            x = [-v for v in x[::-1]]
        out["irc_points"] = irc.get("n_points")
        out["barrier_forward_kcal_mol"] = round(e[ts_i] - e[0], 2) if e[0] is not None else None
        out["barrier_reverse_kcal_mol"] = round(e[ts_i] - e[-1], 2) if e[-1] is not None else None
        out["reaction_energy_kcal_mol"] = round(e[-1] - e[0], 2) if None not in (e[0], e[-1]) else None
        ctx.__dict__.setdefault("plots", {})["irc_profile"] = {
            "object": object, "program": "MOPAC", "x": x, "y_kcal": e, "ts_index": ts_i}
    if res.get("irc_xyz"):
        ctx.__dict__.setdefault("qm", {})["last_path"] = "mopac"        # animate_reaction's default
        ctx.__dict__.setdefault("qm", {})["path"] = {"source": "mopac", "xyz": res.get("irc_xyz"),
                                                    "reverse": reverse, "object": object}
    for o in objs:
        presentation.style_ligand(o)
    if objs:
        presentation.focus(objs[-1], buffer=4.0)
        if objs[-1].endswith("_irc"):
            cmd.mplay()
    out["scene"] = ctx.scene(f"MOPAC {operation} on {object}")
    out["_card"] = (f"MOPAC **{operation}** on {object}: TS {'validated' if out['ts_ok'] else 'needs checking'} "
                    f"({out['imaginary_modes']} imaginary mode(s), {float(out['primary_imaginary_cm1'] or 0):.0f}i "
                    "cm⁻¹)"
                    + (f"; barrier **{out['barrier_forward_kcal_mol']} kcal/mol** (reverse "
                       f"{out['barrier_reverse_kcal_mol']}), ΔE {out['reaction_energy_kcal_mol']} kcal/mol"
                       if rel else "")
                    + (f"; IRC animation in `{objs[-1]}`" if objs and objs[-1].endswith("_irc") else "") + ".")
    return out


def register(reg):
    @reg.tool("run_qmmm", "QM/MM calculation of a protein-ligand complex or enzyme: a QM region (semiempirical PM7 "
              "with MOPAC) embedded in the OpenMM force field. Operations: probe (single point), electrostatic "
              "(QM-MM electrostatics report), optimization, thermochemistry, reaction_scan (relaxed scan of the "
              "distance between two atoms, e.g. a bond forming/breaking) and transition_state (dimer TS refinement "
              "from the current geometry). Direct MOPAC reaction workflows on the QM atoms only (also for small "
              "molecules in the gas phase; region_mode=pymol_selection, qm_selection='all' by default): "
              "mopac_ts_frequency (TS refinement + frequency check), mopac_irc (TS + intrinsic reaction "
              "coordinate), mopac_qst2 (QST2: the TS between reactant=object and product_object), mopac_qst3 "
              "(QST3: plus ts_guess_object as the third structure of the path), mopac_reaction_path (reactant "
              "+ product -> TS -> IRC). QST2/QST3 build a synchronous-transit path in redundant internal "
              "coordinates, find the energy maximum along it and walk from there to the saddle point, with "
              "MOPAC supplying every energy and gradient; MOPAC's own TS then refines it and FORCE validates "
              "it. Products and guesses need "
              "the same atoms in the same order. QM/MM dynamics: md_periodic (classical MD with QM/MM probes every "
              "md_interval_steps), md_coupled (QM forces applied during MD; slow); redock_rescore (QM/MM "
              "re-scoring of the docking poses). Single points take seconds to minutes; scans, TS searches and "
              "QM/MM dynamics take tens of minutes to hours.",
              {"properties": {
                  "object": {"type": "string"},
                  "operation": {"type": "string", "enum": _OPS},
                  "region_mode": {"type": "string",
                                  "enum": ["auto_ligand_pocket", "auto_ligand", "pymol_selection", "qm_resnames"]},
                  "qm_selection": {"type": "string", "description": "PyMOL selection inside the object, for "
                                                                    "region_mode=pymol_selection"},
                  "qm_resnames": {"type": "string", "description": "e.g. 'LIG HIS' for region_mode=qm_resnames"},
                  "qm_cutoff_A": {"type": "number", "minimum": 2, "maximum": 12},
                  "max_qm_atoms": {"type": "integer", "minimum": 10, "maximum": 400},
                  "qm_charge": {"type": "integer"}, "qm_multiplicity": {"type": "integer", "minimum": 1},
                  "solvent": {"type": "string", "enum": ["gas", "implicit", "explicit"]},
                  "scan_atom_a": {"type": "string", "description": "selection of the first atom (reaction_scan)"},
                  "scan_atom_b": {"type": "string", "description": "selection of the second atom"},
                  "scan_atom_c": {"type": "string", "description": (
                      "optional third atom: scan the transfer coordinate xi = d(A-B) - d(B-C), atom B moving from "
                      "A to C (SN2 carbon between leaving group A and nucleophile C; proton transfers); start/end are "
                      "xi values, e.g. -1.0 -> 1.0 A; an interior maximum is refined to the transition state")},
                  "form_bonds": {"type": "array", "items": {"type": "array", "items": {"type": "string"},
                                                            "minItems": 2, "maxItems": 2},
                                 "description": "reaction_path: bonds the reaction forms, as pairs of single-atom "
                                                "selections, e.g. [['resi 124 and name OD2', 'resn DCE and name C1']]"},
                  "break_bonds": {"type": "array", "items": {"type": "array", "items": {"type": "string"},
                                                             "minItems": 2, "maxItems": 2},
                                  "description": "reaction_path: bonds the reaction breaks, e.g. "
                                                 "[['resn DCE and name C1', 'resn DCE and name CL1']]"},
                  "path_images": {"type": "integer", "minimum": 5, "maximum": 21,
                                  "description": "reaction_path: interior images of the path (default 9); "
                                                 "only the NEB method uses them"},
                  "path_method": {"type": "string", "enum": ["neb", "qst2", "qst3"],
                                  "description": "reaction_path: how the two minima are joined. 'neb' (default) "
                                                 "relaxes a climbing-image band onto the path; 'qst2'/'qst3' run "
                                                 "the synchronous transit in internal coordinates, 'qst3' with a "
                                                 "third structure built by holding the reacting bonds part-made "
                                                 "and part-broken. The transition state is then refined with the "
                                                 "dimer method and checked by frequencies either way."},
                  "path_force_numpy": {"type": "boolean",
                                       "description": "reaction_path with qst2/qst3: run the numpy reference "
                                                      "instead of the C++ core. The two are meant to agree; "
                                                      "this is how that is measured on a given reaction "
                                                      "rather than assumed."},
                  "scan_start_A": {"type": "number"}, "scan_end_A": {"type": "number"},
                  "scan_points": {"type": "integer", "minimum": 3, "maximum": 60},
                  "timeout_s": {"type": "integer", "minimum": 30, "description": "per MOPAC call"},
                  "product_object": {"type": "string", "description": "mopac_qst2/qst3/reaction_path"},
                  "ts_guess_object": {"type": "string",
                                      "description": "mopac_qst3 (required: the third structure, which is "
                                                     "what makes the transit path quadratic), ts_frequency, irc"},
                  "qst_method": {"type": "string", "enum": ["stqn", "saddle"],
                                 "description": "mopac_qst2/qst3: 'stqn' (default) is QST2/QST3 proper; "
                                                "'saddle' runs MOPAC's own SADDLE instead, which is a "
                                                "different two-endpoint method, about 5x faster on small "
                                                "reactions and not QST2"},
                  "irc_direction": {"type": "string", "enum": ["both", "forward", "reverse"]},
                  "irc_max_points": {"type": "integer", "minimum": 5, "maximum": 200},
                  "md_production_steps": {"type": "integer", "minimum": 100},
                  "md_interval_steps": {"type": "integer", "minimum": 1,
                                        "description": "md_periodic: QM probe every N steps; md_coupled: QM "
                                                       "force update interval"},
                  "rescore_max_poses": {"type": "integer", "minimum": 1, "maximum": 200},
              }, "required": ["object", "operation"]},
              permission="compute_heavy", title="QM/MM (MOPAC PM7)")
    def run_qmmm(ctx, object, operation, region_mode="auto_ligand_pocket", qm_selection="", qm_resnames="",
                 qm_cutoff_A=None, max_qm_atoms=None, qm_charge=0, qm_multiplicity=1, solvent="implicit",
                 scan_atom_a="", scan_atom_b="", scan_atom_c="", form_bonds=None, break_bonds=None, path_images=9,
                 path_method="neb", path_force_numpy=False,
                 scan_start_A=1.2, scan_end_A=2.8, scan_points=9, timeout_s=None,
                 product_object="", ts_guess_object="", irc_direction="both", irc_max_points=25,
                 qst_method="stqn",
                 md_production_steps=None, md_interval_steps=None, rescore_max_poses=None):
        from pymol import cmd

        dlg = ctx.dlg
        if object not in cmd.get_names("objects"):
            raise ToolError(f"no object named {object!r}")
        direct = operation in _MOPAC_DIRECT
        if direct:
            for need, val in (("product_object", product_object), ("ts_guess_object", ts_guess_object)):
                if val and val not in cmd.get_names("objects"):
                    raise ToolError(f"no object named {val!r} ({need})")
            if operation in ("mopac_qst2", "mopac_qst3", "mopac_reaction_path") and not product_object:
                raise ToolError(f"{operation} needs product_object (same atoms, same order as {object})")
            if operation == "mopac_qst3" and not ts_guess_object:
                raise ToolError("mopac_qst3 needs ts_guess_object: the third structure is what makes the "
                                "transit path quadratic (mopac_qst2 takes just the two endpoints)")
            if region_mode in ("auto_ligand_pocket", "auto_ligand"):
                region_mode, qm_selection = "pymol_selection", (qm_selection or "all")
            params = dict(dlg._qmmm_operation_defaults(operation))
            params.update({"product_object": product_object, "ts_guess_object": ts_guess_object})
            if "irc_direction" in params:
                params.update({"irc_direction": irc_direction, "irc_max_points": int(irc_max_points)})
            if operation in ("mopac_qst2", "mopac_qst3", "mopac_reaction_path"):
                params["qst_method"] = str(qst_method or "stqn")
            dlg._qmmm_set_operation_params(operation, params)
        set_combo(dlg, "cmb_qmmm_object", object)
        set_combo(dlg, "cmb_qmmm_operation", operation)
        set_combo(dlg, "cmb_qmmm_mode", solvent)
        set_combo(dlg, "cmb_qmmm_region_mode", region_mode)
        if region_mode == "pymol_selection":
            if not qm_selection:
                raise ToolError("region_mode=pymol_selection needs qm_selection")
            set_value(dlg, "edit_qmmm_qm_selection", qm_selection)
            set_value(dlg, "edit_qmmm_mm_selection", "")
        if region_mode == "qm_resnames":
            if not qm_resnames:
                raise ToolError("region_mode=qm_resnames needs qm_resnames")
            set_value(dlg, "edit_qmmm_qm_resnames", qm_resnames)
        if qm_cutoff_A is not None:
            set_value(dlg, "spin_qmmm_qm_cutoff", float(qm_cutoff_A))
        if max_qm_atoms is not None:
            set_value(dlg, "spin_qmmm_max_qm_atoms", int(max_qm_atoms))
        set_value(dlg, "spin_qmmm_charge", int(qm_charge))
        set_value(dlg, "spin_qmmm_mult", int(qm_multiplicity))
        if timeout_s:
            set_value(dlg, "spin_qmmm_timeout", int(timeout_s))
        if operation == "reaction_scan":
            for sel in (scan_atom_a, scan_atom_b) + ((scan_atom_c,) if scan_atom_c else ()):
                if not sel or cmd.count_atoms(f"({object}) and ({sel})") != 1:
                    raise ToolError(f"scan atoms must each select exactly one atom of {object}: {sel!r}")
            dlg._qmmm_set_operation_params("reaction_scan", {
                "sel_a": scan_atom_a, "sel_b": scan_atom_b, "sel_c": scan_atom_c, "start_ang": float(scan_start_A),
                "end_ang": float(scan_end_A), "n_points": int(scan_points)})
        if operation == "reaction_path":
            if not (form_bonds or break_bonds):
                raise ToolError("reaction_path needs form_bonds and/or break_bonds (pairs of single-atom selections)")
            for pair in list(form_bonds or []) + list(break_bonds or []):
                for sel in pair:
                    if cmd.count_atoms(f"({object}) and ({sel})") != 1:
                        raise ToolError(f"bond atoms must each select exactly one atom of {object}: {sel!r}")
            dlg._qmmm_set_operation_params("reaction_path", {
                "form_bonds": [list(p) for p in form_bonds or []], "break_bonds": [list(p) for p in break_bonds or []],
                "n_images": int(path_images), "path_method": str(path_method or "neb"),
                "path_force_numpy": bool(path_force_numpy)})
        if operation in ("md_periodic", "md_coupled", "redock_rescore"):
            params = dict(dlg._qmmm_operation_defaults(operation))
            if md_production_steps:
                params["prod_steps"] = int(md_production_steps)
            if md_interval_steps:
                params["interval_steps" if operation == "md_periodic" else "force_update_interval"] = int(md_interval_steps)
            if rescore_max_poses:
                params["max_states"] = int(rescore_max_poses)
            dlg._qmmm_set_operation_params(operation, params)
        try:
            dlg._on_qmmm_operation_changed()
        except Exception:
            pass

        def collect(call):
            result = call.arg(1, "result") if call else None
            result = dict(result) if isinstance(result, dict) else {}
            if not result:
                raise ToolError("QM/MM did not finish (see Leonardo's message)")
            if direct:
                return _mopac_reaction_result(ctx, operation, object, result)
            if operation in ("md_periodic", "md_coupled", "redock_rescore"):
                return _qmmm_md_result(ctx, dlg, operation, object, result)
            if not result.get("ok", True):
                raise ToolError(str(result.get("error") or "QM/MM failed"))
            probe = dict(result.get("qmmm_probe") or {})
            if operation == "reaction_path":
                return _reaction_path_result(ctx, object, probe or result)
            if probe and not probe.get("ok", True):
                raise ToolError(str(probe.get("error") or "QM/MM probe failed"))
            scan = dict(probe.get("scan") or {})
            if scan.get("rows"):
                ctx.__dict__.setdefault("plots", {})["qmmm_scan"] = {"object": object, "rows": jsonable(scan["rows"]),
                                                                    "barrier": scan.get("barrier_estimate_kj_mol")}
            out = dict(_summary(operation, probe or result), operation=operation, object=object,
                       warnings=list(result.get("warnings") or probe.get("warnings") or [])[:6],
                       job_dir=str(getattr(dlg, "_openmm_last_job_dir", "") or ""))
            xyz = ((out.get("ts") or {}).get("ts_xyz") or (out.get("scan") or {}).get("path_xyz") or "")
            if xyz and os.path.isfile(str(xyz)):
                name = f"qmmm_{operation}_{object}"[:60]
                cmd.load(str(xyz), name)
                presentation.style_ligand(name)
                out["qm_object"] = name
            presentation.focus(out.get("qm_object") or object, buffer=6.0)
            out["scene"] = ctx.scene(f"QM/MM {operation} on {object}")
            # the refined transition state, when it converged, is a better barrier than the highest scan point
            barrier = (out.get("ts") or {}).get("barrier_kj_mol") or (out.get("scan") or {}).get("barrier_estimate_kj_mol")
            e = out.get("energy_qm_hartree")
            out["_card"] = (f"QM/MM **{operation}** on {object}"
                            + (f"; QM region {out['qm_region']}" if out.get("qm_region") else "")
                            + (f"; E(QM) {float(e):.6f} Eh" if e is not None else "")
                            + (f"; QM-MM electrostatics **{float(out['energy_qmmm_elec_kj_mol']):.1f} kJ/mol**"
                               if out.get("energy_qmmm_elec_kj_mol") is not None else "")
                            + (f"; barrier ≈ **{float(barrier):.1f} kJ/mol**" if barrier is not None else "")
                            + (f"; TS converged: {out['ts'].get('converged')}" if out.get("ts") else "") + ".")
            return out

        return start_finalize_job(ctx, "qmmm", dlg._on_qmmm_run_probe, "_openmm_finalize_worker_result", collect,
                                  busy_button="btn_qmmm_run_probe", description=f"QM/MM {operation} on {object}")
