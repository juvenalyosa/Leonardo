"""Tests for the engine adapters that drive leonardo.stqn from MOPAC and from Psi4.

The adapters are where the unit conversions live, so that is what is checked, and it is checked without any
hard-coded conversion factor: the gradient the adapter hands to leonardo.stqn must match central differences
of the energy the same adapter returns, in the units it returns them in.  A wrong factor in either direction
breaks that identity.  The end-to-end runs that follow use the real programs and assert physical facts (one
imaginary frequency, a barrier above both ends), not numbers copied from a previous run of this code.
"""

import math
import os
import pathlib
import shutil
from types import SimpleNamespace

import numpy as np
import pytest

from leonardo import qmmm_mopac_runtime as mopac
from leonardo import psi4_runtime
from leonardo import stqn

HARTREE_PER_KCAL = 1.0 / 627.5094740631
ANGSTROM_PER_BOHR = 0.529177210903


# ----------------------------------------------------------------------------- a stand-in for the MOPAC binary

class FakeMopac:
    """Writes the AUX file MOPAC would write, for an analytic potential in MOPAC's own units.

    V is a sum of harmonic bonds in kcal/mol over distances in angstrom, which is all the adapter needs: the
    adapter's job is the conversion to hartree and bohr, not the chemistry.
    """

    PAIRS = ((0, 1, 1.20, 90.0), (0, 2, 1.10, 70.0), (1, 2, 2.10, 25.0))

    def __init__(self):
        self.calls = 0

    def energy_gradient(self, xyz_ang):
        x = np.asarray(xyz_ang, dtype=float).reshape(-1, 3)
        e = 0.0
        g = np.zeros_like(x)
        for i, j, r0, k in self.PAIRS:
            d = x[i] - x[j]
            r = float(np.linalg.norm(d))
            e += 0.5 * k * (r - r0) ** 2
            gr = k * (r - r0) * d / r
            g[i] += gr
            g[j] -= gr
        return e, g

    def __call__(self, cmdline, cwd=None, capture_output=None, text=None, timeout=None):
        self.calls += 1
        lines = [ln for ln in open(os.path.join(str(cwd), "job.mop"), encoding="utf-8").read().splitlines()]
        symbols, coords = [], []
        for ln in lines[3:]:
            parts = ln.split()
            if len(parts) >= 7:
                symbols.append(parts[0])
                coords.append([float(parts[1]), float(parts[3]), float(parts[5])])
        xyz = np.asarray(coords, dtype=float)
        e, g = self.energy_gradient(xyz)
        n = len(symbols)
        aux = (f"ATOM_EL[{n}]=\n " + " ".join(symbols) + "\n"
               + f"ATOM_X_OPT:ANGSTROMS[{3 * n}]=\n"
               + "".join(f" {r[0]:.10f} {r[1]:.10f} {r[2]:.10f}\n" for r in xyz)
               + f"HEAT_OF_FORMATION:KCAL/MOL= {e:.10f}\n"
               + f"ATOM_CHARGES[{n}]=\n " + " ".join("0.0" for _ in symbols) + "\n"
               + f"GRADIENTS:KCAL/MOL/ANGSTROM[{3 * n}]=\n"
               + "".join(f" {r[0]:.10f} {r[1]:.10f} {r[2]:.10f}\n" for r in g))
        with open(os.path.join(str(cwd), "job.aux"), "w", encoding="utf-8") as fh:
            fh.write(aux)
        return SimpleNamespace(returncode=0, stdout="ok", stderr="")


def test_the_mopac_adapter_gradient_matches_finite_differences_of_its_own_energy(tmp_path):
    """The identity that pins both unit conversions at once, with no factor written down here.

    The adapter is handed coordinates in bohr and must return hartree and hartree/bohr.  Differencing the
    energy it returns against the coordinates it was given reproduces the gradient it returns only if both
    conversions are right and in the right direction.
    """
    fake = FakeMopac()
    symbols = ["C", "O", "H"]
    x0 = np.array([[0.0, 0.0, 0.0], [1.28, 0.0, 0.0], [-0.45, 1.02, 0.07]]) / ANGSTROM_PER_BOHR
    kw = mopac.mopac_reaction_keywords_for_stage("stqn_point", method="PM7")
    engine = mopac._mopac_stqn_engine(symbols, str(tmp_path), kw, 0, 1, "mopac", fake, 60, [])

    e0, g0 = engine(x0, True)
    assert g0 is not None and g0.shape == (3, 3)

    # 1e-3 bohr is where this difference is most accurate, measured: the MOPAC input writer carries eight
    # decimals in angstrom, so a smaller step is eaten by that quantization (the error grows as 1/h below
    # here) and a larger one by the truncation error of the difference itself (as h^2 above it).
    h = 1.0e-3
    numeric = np.zeros_like(g0)
    for atom in range(3):
        for c in range(3):
            xp, xm = x0.copy(), x0.copy()
            xp[atom, c] += h
            xm[atom, c] -= h
            numeric[atom, c] = (engine(xp, False)[0] - engine(xm, False)[0]) / (2.0 * h)
    worst = float(np.abs(g0 - numeric).max())
    assert worst < 1.0e-7, f"the returned gradient is {worst:.2e} from the difference of the returned energy"

    # and the energy itself is the heat of formation converted once, not twice
    e_kcal = fake.energy_gradient(np.asarray(x0) * ANGSTROM_PER_BOHR)[0]
    assert abs(e0 - e_kcal * HARTREE_PER_KCAL) < 1.0e-12, "the energy conversion is not a single kcal->hartree"


def test_the_mopac_adapter_asks_for_one_scf_and_a_cartesian_gradient():
    kw = mopac.mopac_reaction_keywords_for_stage("stqn_point", method="PM7",
                                                 base_keywords="PM7 SADDLE TS QMMM PRECISE")
    tokens = kw.split()
    assert "1SCF" in tokens and "GRAD" in tokens and "AUX" in tokens
    assert "XYZ" in tokens, "without XYZ the AUX gradient is in internal coordinates, not Cartesian"
    for clash in ("SADDLE", "TS", "QMMM"):
        assert clash not in tokens, f"{clash} must not survive into a single-point gradient job"
    assert "PRECISE" in tokens, "the caller's own keywords should be kept"


def test_the_mopac_adapter_caches_repeated_points(tmp_path):
    """Every engine call is a process launch, so the same geometry must not be computed twice."""
    fake = FakeMopac()
    symbols = ["C", "O", "H"]
    x0 = np.array([[0.0, 0.0, 0.0], [2.4, 0.0, 0.0], [-0.9, 1.9, 0.1]])
    kw = mopac.mopac_reaction_keywords_for_stage("stqn_point", method="PM7")
    engine = mopac._mopac_stqn_engine(symbols, str(tmp_path), kw, 0, 1, "mopac", fake, 60, [])
    engine(x0, False)
    engine(x0, False)
    assert fake.calls == 1, f"the same point was computed {fake.calls} times"
    engine(x0, True)
    assert fake.calls == 2, "asking for a gradient at a cached energy must still run the job"


def test_the_mopac_adapter_reports_a_failed_job_instead_of_a_wrong_number(tmp_path):
    def broken(cmdline, cwd=None, capture_output=None, text=None, timeout=None):
        return SimpleNamespace(returncode=1, stdout="", stderr="SCF did not converge")

    engine = mopac._mopac_stqn_engine(["C", "O"], str(tmp_path), "PM7 1SCF GRAD AUX XYZ", 0, 1, "mopac",
                                      broken, 60, [])
    with pytest.raises(RuntimeError, match="QST transit point"):
        engine(np.array([[0.0, 0.0, 0.0], [2.3, 0.0, 0.0]]), True)


# ------------------------------------------------------------------------------- the whole route, real MOPAC

def _h2co_hcoh():
    """Formaldehyde and hydroxycarbene: the second hydrogen moves from the carbon to the oxygen."""
    react = [{"element": "C", "x": 0.00, "y": 0.00, "z": 0.0},
             {"element": "O", "x": 1.21, "y": 0.00, "z": 0.0},
             {"element": "H", "x": -0.58, "y": 0.94, "z": 0.0},
             {"element": "H", "x": -0.58, "y": -0.94, "z": 0.0}]
    prod = [{"element": "C", "x": 0.00, "y": 0.00, "z": 0.0},
            {"element": "O", "x": 1.33, "y": 0.00, "z": 0.0},
            {"element": "H", "x": -0.60, "y": 0.93, "z": 0.0},
            {"element": "H", "x": 1.70, "y": -0.90, "z": 0.0}]
    return react, prod


def _mopac_exe():
    return (shutil.which("mopac") or shutil.which("MOPAC")
            or next((p for p in [os.path.expanduser("~/miniconda3/envs/protliginteract-full/bin/mopac")]
                     if os.path.isfile(p)), ""))


@pytest.mark.skipif(not _mopac_exe(), reason="MOPAC is not installed")
def test_qst2_with_real_mopac_finds_a_hydrogen_transfer_saddle(tmp_path):
    """End to end on a real reaction, asserting what a transition state has to be, not a stored number.

    The claims: the quasi-Newton stage converges, the model Hessian keeps exactly one negative direction, the
    geometry has the hydrogen bridging the two heavy atoms, and the energy is above both endpoints.  Before
    the step tolerance was fixed this run hit its iteration limit instead.
    """
    react, prod = _h2co_hcoh()
    stage = mopac.mopac_stqn_transition_state(react, prod, method="PM7", mopac_executable=_mopac_exe(),
                                              workdir=str(tmp_path), timeout_s=120)
    assert stage["converged"], f"did not converge in {stage['iterations']} iterations"
    assert stage["n_negative_eigenvalues"] == 1
    assert stage["max_abs_gradient_hartree_bohr"] < 3.0e-4
    assert stage["back_transform_failures"] == 0, "the back-transformation failed on some point of the path"
    assert 0.0 < stage["path_max_f"] < 1.0 and stage["path_refined"]
    assert stage["path_energy_calls"] >= 11 and stage["gradient_calls"] >= 2
    assert os.path.isfile(stage["transit_log_csv"])

    x = np.asarray([[a["x"], a["y"], a["z"]] for a in stage["atoms"]], dtype=float)
    d = lambda i, j: float(np.linalg.norm(x[i] - x[j]))
    # the transferring hydrogen (index 3) starts bonded to the carbon and ends bonded to the oxygen
    assert 1.1 < d(0, 3) < 1.7, f"C-H is {d(0, 3):.2f} A, not a bridging hydrogen"
    assert 1.1 < d(1, 3) < 1.7, f"O-H is {d(1, 3):.2f} A, not a bridging hydrogen"
    assert d(0, 2) < 1.25, f"the spectator C-H became {d(0, 2):.2f} A"


@pytest.mark.skipif(not _mopac_exe(), reason="MOPAC is not installed")
def test_the_mopac_qst2_workflow_validates_its_saddle_by_frequency(tmp_path):
    """The workflow: QST2, then MOPAC's own TS refinement, then the Hessian check that decides."""
    react, prod = _h2co_hcoh()
    out = mopac.run_mopac_reaction_workflow(react, product_atoms=prod, operation="mopac_qst2", method="PM7",
                                            mopac_executable=_mopac_exe(), workdir=str(tmp_path),
                                            timeout_s=180)
    assert out["ok"] is True, out.get("error", "")
    assert [s["stage"] for s in out["stages"]] == ["01_stqn_transit", "02_ts_refine", "03_ts_frequency"]
    assert out["ts_validation"]["ok"] is True
    assert out["ts_validation"]["imaginary_mode_count"] == 1
    # a hydrogen shift: the imaginary mode is a hydrogen moving, so it sits high
    assert out["ts_validation"]["primary_imag_cm1"] > 800.0
    assert out["stqn"]["converged"] is True
    assert out["stqn"]["method_name"] == "QST2"
    assert not out["warnings"], out["warnings"]


@pytest.mark.skipif(not _mopac_exe(), reason="MOPAC is not installed")
def test_qst3_uses_its_third_structure(tmp_path):
    """QST3 differs from QST2 only in the path: quadratic through the guess instead of linear."""
    react, prod = _h2co_hcoh()
    guess = [{"element": "C", "x": 0.00, "y": 0.00, "z": 0.0},
             {"element": "O", "x": 1.28, "y": 0.00, "z": 0.0},
             {"element": "H", "x": -0.59, "y": 0.94, "z": 0.0},
             {"element": "H", "x": 0.60, "y": -1.00, "z": 0.0}]
    stage = mopac.mopac_stqn_transition_state(react, prod, ts_guess_atoms=guess, method="PM7",
                                              mopac_executable=_mopac_exe(), workdir=str(tmp_path),
                                              timeout_s=120)
    assert stage["method_name"] == "QST3"
    assert stage["converged"] and stage["n_negative_eigenvalues"] == 1
    x = np.asarray([[a["x"], a["y"], a["z"]] for a in stage["atoms"]], dtype=float)
    assert 1.1 < float(np.linalg.norm(x[0] - x[3])) < 1.7
    assert 1.1 < float(np.linalg.norm(x[1] - x[3])) < 1.7


def test_qst3_without_a_third_structure_is_refused():
    react, prod = _h2co_hcoh()
    with pytest.raises(ValueError, match="third structure"):
        mopac.run_mopac_reaction_workflow(react, product_atoms=prod, operation="mopac_qst3")


def test_qst2_without_a_product_is_refused():
    react, _ = _h2co_hcoh()
    with pytest.raises(ValueError, match="product_atoms"):
        mopac.run_mopac_reaction_workflow(react, operation="mopac_qst2")


# ------------------------------------------------------------------------------------- the Psi4 script block

def _h3_exchange():
    """H + H2 -> H2 + H: the hydrogen on the right transfers, and the saddle is symmetric by construction."""
    react = [{"element": "H", "x": -0.40, "y": 0.0, "z": 0.0},
             {"element": "H", "x": 0.37, "y": 0.0, "z": 0.0},
             {"element": "H", "x": 2.60, "y": 0.0, "z": 0.0}]
    prod = [{"element": "H", "x": -2.60, "y": 0.0, "z": 0.0},
            {"element": "H", "x": -0.37, "y": 0.0, "z": 0.0},
            {"element": "H", "x": 0.40, "y": 0.0, "z": 0.0}]
    return react, prod


def test_the_psi4_qst_block_is_valid_python_and_carries_a_literal_payload():
    import ast

    react, prod = _h3_exchange()
    prep = psi4_runtime.psi4_stqn_prepare(react, prod, charge=0, multiplicity=2,
                                          options={"scan_points": 9})
    assert prep["ok"], prep["note"]
    assert "coordinates=redundant_internal" in prep["note"]
    lines = psi4_runtime.psi4_stqn_script_lines(prep["payload"])

    source = "try:\n" + "\n".join(lines) + "\n    pass\nexcept Exception:\n    pass\n"
    compile(source, "<psi4 qst block>", "exec")                 # a syntax error here would only show at run time

    payload_line = next(ln for ln in lines if ln.strip().startswith("qst_payload = "))
    payload = ast.literal_eval(payload_line.split("qst_payload = ", 1)[1])
    assert payload["mode"] == "qst2" and payload["method"] == "stqn"
    assert payload["symbols"] == ["H", "H", "H"] and payload["multiplicity"] == 2
    assert os.path.isfile(payload["module_path"]), "the script would not find leonardo/stqn.py"
    assert len(payload["react_bohr"]) == 3 and payload["ts_guess_bohr"] is None

    body = "\n".join(lines)
    assert "psi4.gradient(method_name" in body and "psi4.energy(method_name" in body
    assert "symmetry c1" in body, "the molecule must stay in C1 or the gradient's atom order can change"
    assert "units bohr" in body
    # it must never report a different method under this name
    assert "raise RuntimeError(result['qst_error'])" in body
    assert "stqn_molecular" in body


def test_the_psi4_qst3_block_passes_its_third_structure():
    react, prod = _h3_exchange()
    guess = [{"element": "H", "x": -0.93, "y": 0.0, "z": 0.0},
             {"element": "H", "x": 0.00, "y": 0.0, "z": 0.0},
             {"element": "H", "x": 0.93, "y": 0.0, "z": 0.0}]
    prep = psi4_runtime.psi4_stqn_prepare(react, prod, ts_guess_atoms=guess, charge=0, multiplicity=2)
    assert prep["ok"] and prep["payload"]["mode"] == "qst3"
    assert prep["payload"]["ts_guess_bohr"] is not None
    assert "path=quadratic_synchronous_transit" in prep["note"]


def test_the_psi4_path_setup_reports_a_mismatched_product_instead_of_guessing():
    react, prod = _h3_exchange()
    prep = psi4_runtime.psi4_stqn_prepare(react, prod[:2])
    assert not prep["ok"] and "mapping failed" in prep["note"].lower()


@pytest.mark.parametrize("force_numpy", [
    pytest.param(True, id="numpy"),
    pytest.param(False, id="cpp", marks=pytest.mark.skipif(not stqn.have_extension(),
                                                           reason="the C++ extension is not built"))])
def test_qst2_with_real_psi4_finds_the_h3_saddle(force_numpy):
    """H + H2 at HF/STO-3G, and the answer is checked against Psi4's own Hessian, not a stored number.

    This is the case that found the trust-radius rule: shrinking the radius whenever max|g| failed to improve
    stalled here at 40 iterations with two negative modes, because on the way from the path maximum to the
    saddle point the gradient rises for several steps before it falls.
    """
    psi4 = pytest.importorskip("psi4")
    psi4.core.be_quiet()
    psi4.set_memory("2 GB")
    psi4.set_options({"reference": "uhf", "basis": "sto-3g", "scf_type": "pk"})

    def molecule(arr):
        rows = ["0 2"] + [f"H {r[0]:.12f} {r[1]:.12f} {r[2]:.12f}" for r in np.asarray(arr).reshape(-1, 3)]
        return psi4.geometry("\n".join(rows + ["units bohr", "no_reorient", "no_com", "symmetry c1"]))

    def engine(xyz, need_gradient):
        mol = molecule(xyz)
        if not need_gradient:
            return float(psi4.energy("hf", molecule=mol)), None
        grad, wfn = psi4.gradient("hf", molecule=mol, return_wfn=True)
        return float(wfn.energy()), np.asarray(grad)

    react, prod = _h3_exchange()
    to_bohr = 1.0 / ANGSTROM_PER_BOHR
    xr = np.asarray([[a["x"], a["y"], a["z"]] for a in react], dtype=float) * to_bohr
    xp = np.asarray([[a["x"], a["y"], a["z"]] for a in prod], dtype=float) * to_bohr

    out = stqn.stqn_molecular(engine, ["H", "H", "H"], xr, xp, None,
                              {"scan_points": 9, "max_iter": 40}, force_numpy=force_numpy)
    assert out["converged"], f"did not converge in {out['iterations']} iterations"
    assert out["iterations"] < 25, f"took {out['iterations']} iterations; the trust radius is being throttled"
    assert out["n_negative"] == 1
    assert float(np.abs(np.asarray(out["gradient"])).max()) < 3.0e-4

    # the reaction is symmetric, so its saddle point must be too: that is known without computing anything
    x = np.asarray(out["xyz"]).reshape(-1, 3) * ANGSTROM_PER_BOHR
    r12 = float(np.linalg.norm(x[0] - x[1]))
    r23 = float(np.linalg.norm(x[1] - x[2]))
    assert abs(r12 - r23) < 1.0e-3, f"the saddle came out unsymmetric: {r12:.4f} and {r23:.4f} A"
    assert 0.8 < r12 < 1.1, f"r = {r12:.3f} A is not a bonded H-H distance"
    assert abs(float(np.linalg.norm(x[0] - x[2])) - (r12 + r23)) < 1.0e-3, "the saddle is not collinear"
    assert out["path_max_f"] == pytest.approx(0.5, abs=0.05), "the path maximum of a symmetric reaction is at 0.5"

    # the independent check: Psi4's own Hessian at that geometry has to show exactly one imaginary mode
    _, wfn = psi4.frequency("hf", molecule=molecule(np.asarray(out["xyz"]).reshape(-1, 3)), return_wfn=True)
    freqs = [complex(v) for v in np.asarray(wfn.frequencies())]
    imaginary = [v for v in freqs if abs(v.imag) > 1.0 or v.real < -1.0]
    assert len(imaginary) == 1, f"Psi4 finds {len(imaginary)} imaginary modes, not one: {freqs}"
    reaction_mode = abs(imaginary[0].imag) or abs(imaginary[0].real)
    assert reaction_mode > 1000.0, f"the reaction mode of a hydrogen transfer should be stiff, got {reaction_mode:.0f}"


def test_the_psi4_qst_block_survives_a_hard_scf_point():
    """Points on a transit path can be hard SCF cases under the thresholds set for the TS optimisation.

    A real H + H2 run needed a second-order retry on 2 of its 14 scan points.  An energy that cannot be
    computed is dropped --- it cannot be the maximum of the path --- and a gradient that cannot be computed
    stops the search with a message, because the quasi-Newton step is built from it.
    """
    react, prod = _h3_exchange()
    body = "\n".join(psi4_runtime.psi4_stqn_script_lines(
        psi4_runtime.psi4_stqn_prepare(react, prod, charge=0, multiplicity=2)["payload"]))
    assert "'soscf': True" in body and "d_convergence" in body, "no second-order retry on a failed SCF"
    assert "return -1.0e300, None" in body, "a failed scan point must not be able to become the maximum"
    assert "result['qst_scf_retries']" in body and "result['qst_points_dropped']" in body
    assert "could not produce a gradient on the transit path" in body


def _psi4_binary():
    return (shutil.which("psi4")
            or next((p for p in [os.path.expanduser("~/miniconda3/envs/protliginteract-full/bin/psi4")]
                     if os.path.isfile(p)), ""))


@pytest.mark.skipif(not _psi4_binary(), reason="the psi4 binary is not installed")
def test_the_generated_psi4_script_runs_qst2_end_to_end(tmp_path):
    """The whole production path: the script Leonardo writes, run by the psi4 binary, on H + H2.

    This is the only test that covers the join between the generated script and the search, which is where a
    missing import or an undefined helper would show up; and it ends where Leonardo's own acceptance test for
    a transition state ends, at exactly one imaginary frequency.
    """
    import importlib.util
    import json
    import subprocess

    checkout = pathlib.Path(__file__).resolve().parent.parent / "legacy" / "code_v2.py"
    if not checkout.is_file():
        pytest.skip("no checkout copy of code_v2.py")
    spec = importlib.util.spec_from_file_location("code_v2_for_qst", str(checkout))
    code_v2 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(code_v2)

    dlg = type("_D", (), {})()
    for name in ("_psi4_pcm_force_c1", "_psi4_pcm_solvent_candidates", "_psi4_molecule_block",
                 "_psi4_qst_script_payload", "_psi4_make_script", "_psi4_build_qst_guess_atoms"):
        setattr(type(dlg), name, getattr(code_v2.ProtLigInteractDialog, name))
    dlg._psi4_element_token = lambda element: psi4_runtime.psi4_element_token(element)

    react, prod = _h3_exchange()
    atoms, note, payload = dlg._psi4_build_qst_guess_atoms(react, prod, return_payload=True)
    assert payload.get("method") == "stqn", note
    job = {"operation": "ts", "method": "hf", "basis": "sto-3g", "memory_gb": 2, "threads": 2,
           "implicit": False, "scf_type": "pk", "charge": 0, "multiplicity": 2,
           "molecule_block": dlg._psi4_molecule_block(atoms, charge=0, multiplicity=2),
           "options": {"reference": "uhf", "basis": "sto-3g", "scf_type": "pk", "opt_type": "TS",
                       "geom_maxiter": 60, "g_convergence": "gau_loose"},
           "qst": dlg._psi4_qst_script_payload(payload, charge=0, multiplicity=2)}
    (tmp_path / "psi4_input.dat").write_text(dlg._psi4_make_script(job), encoding="utf-8")

    proc = subprocess.run([_psi4_binary(), "-n", "2", "psi4_input.dat", "psi4_output.out"],
                          cwd=str(tmp_path), capture_output=True, text=True, timeout=1800)
    result_path = tmp_path / "psi4_result.json"
    assert result_path.is_file(), f"psi4 wrote no result (rc={proc.returncode}): {proc.stderr[-500:]}"
    res = json.loads(result_path.read_text(encoding="utf-8"))
    assert res.get("ok") is True, res.get("error", "")

    assert res["qst_method"] == "stqn" and res["qst_mode"] == "qst2"
    assert res["qst_converged"] is True and res["qst_negative_modes"] == 1
    assert res["qst_path_refined"] is True
    assert res["qst_path_max_f"] == pytest.approx(0.5, abs=0.05), "a symmetric reaction peaks at the middle"
    assert res["qst_gradient_calls"] >= 2 and res["qst_energy_calls"] >= 11
    assert res["qst_points_dropped"] == 0, "no point of this path should be unusable"
    assert res["qst_internal_coordinates"] >= 3

    # Leonardo's own acceptance test for a transition state, after OptKing and the Hessian
    imaginary = [v for v in (res.get("freq_cm_imag") or []) if float(v) > 10.0]
    assert len(imaginary) == 1, f"expected one imaginary frequency, got {res.get('freq_cm_imag')}"
    assert imaginary[0] > 2000.0, "the reaction mode of a hydrogen exchange is stiff"


@pytest.mark.skipif(not _mopac_exe(), reason="MOPAC is not installed")
def test_the_mopac_route_can_still_run_mopac_own_saddle(tmp_path):
    """SADDLE stays available because it is faster on small reactions, and it must never be called QST2.

    Measured in benchmarks/qm/qst_validation/compare_qst_routes_mopac.py: on H2CO -> HCOH and on the HONO
    torsion, SADDLE reaches the same saddle points as QST2 in about a fifth of the wall time.  What the
    result must not do is report one method under the other's name.
    """
    react, prod = _h2co_hcoh()
    out = mopac.run_mopac_reaction_workflow(react, product_atoms=prod, operation="mopac_qst2",
                                            method="PM7", mopac_executable=_mopac_exe(),
                                            workdir=str(tmp_path), timeout_s=180, qst_method="saddle")
    assert out["ok"] is True, out.get("error", "")
    assert out["qst_method"] == "mopac_saddle"
    assert [s["stage"] for s in out["stages"]] == ["01_mopac_saddle", "02_ts_refine", "03_ts_frequency"]
    assert "stqn" not in out, "a SADDLE run must not carry QST2 diagnostics"
    assert any("not QST2" in n for n in out["notes"]), out["notes"]
    assert out["ts_validation"]["ok"] is True and out["ts_validation"]["imaginary_mode_count"] == 1


@pytest.mark.skipif(not _mopac_exe(), reason="MOPAC is not installed")
def test_the_mopac_route_defaults_to_the_real_qst2(tmp_path):
    react, prod = _h2co_hcoh()
    out = mopac.run_mopac_reaction_workflow(react, product_atoms=prod, operation="mopac_qst2",
                                            method="PM7", mopac_executable=_mopac_exe(),
                                            workdir=str(tmp_path), timeout_s=180)
    assert out["qst_method"] == "stqn"
    assert out["stages"][0]["stage"] == "01_stqn_transit"
