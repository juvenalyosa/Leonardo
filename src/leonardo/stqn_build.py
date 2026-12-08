"""Build the C++ core of the STQN transition-state search (leonardo/_stqn*.so) on this computer.

    python -m leonardo.stqn_build [--check]

It needs a C++17 compiler (Xcode Command Line Tools on macOS, g++ on Linux) and pybind11 (in Leonardo's
environment).  Without the extension Leonardo uses the numpy version of the same algorithm, so a failed build
is not an error: an STQN run spends almost all of its time inside the quantum-chemistry engine, not in this
code, so the two are close in wall time on a real reaction.
"""

import os
import shutil
import subprocess
import sys
import sysconfig

HERE = os.path.dirname(os.path.abspath(__file__))
# repository / installed app: <root>/src/leonardo and <root>/cpp; plugin zip: Leonardo/leonardo and Leonardo/cpp
SOURCE = next((p for p in (os.path.join(HERE, "..", "..", "cpp", "stqn", "stqn.cpp"),
                           os.path.join(HERE, "..", "cpp", "stqn", "stqn.cpp")) if os.path.isfile(p)),
              os.path.join(HERE, "..", "..", "cpp", "stqn", "stqn.cpp"))
SOURCE = os.path.abspath(SOURCE)


def target_path():
    return os.path.join(HERE, "_stqn" + sysconfig.get_config_var("EXT_SUFFIX"))


def compiler():
    for name in (os.environ.get("CXX", ""), "c++", "clang++", "g++"):
        if name and shutil.which(name):
            return shutil.which(name)
    return None


def build(verbose=True):
    """Compile the extension next to this module; returns (ok, message)."""
    if not os.path.isfile(SOURCE):
        return False, f"source not found: {SOURCE}"
    if sys.platform == "darwin" and subprocess.run(["xcode-select", "-p"], capture_output=True).returncode != 0:
        # /usr/bin/c++ is only a stub that opens Apple's install dialog without the Command Line Tools
        return False, ("no C++ compiler: install Apple's Command Line Tools (xcode-select --install), then run "
                       "python -m leonardo.stqn_build")
    cxx = compiler()
    if not cxx:
        return False, "no C++ compiler (macOS: xcode-select --install; Linux: install g++)"
    try:
        import pybind11
    except ImportError:
        return False, "pybind11 is not installed in this environment"
    out = target_path()
    tmp = out + ".tmp"
    cmd = [cxx, "-O3", "-std=c++17", "-shared", "-fPIC", "-I" + pybind11.get_include(),
           "-I" + sysconfig.get_paths()["include"], SOURCE, "-o", tmp]
    if sys.platform == "darwin":
        cmd.insert(1, "-undefined")
        cmd.insert(2, "dynamic_lookup")
    if verbose:
        print(" ".join(cmd))
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        return False, (proc.stderr or proc.stdout)[-4000:]
    os.replace(tmp, out)
    ok, msg = check()
    return ok, (f"built {out}" if ok else msg)


def check():
    """Compare the extension with the numpy reference, primitive by primitive and then end to end.

    The primitives are checked exactly because they are branch-free linear algebra on the same inputs.  The
    whole method is checked to a physical tolerance rather than iteration by iteration: both routes must reach
    the same saddle point, which is the claim that matters, and demanding bit-identical iteration histories
    from two different eigensolvers would be a test of the eigensolvers.
    """
    import importlib

    import numpy as np

    try:
        ext = importlib.import_module("leonardo._stqn")
        importlib.reload(ext)
    except ImportError as exc:
        return False, f"cannot import the extension: {exc}"
    from . import stqn

    rng = np.random.default_rng(4)

    # --- the molecule the primitives are checked on: hydrogen peroxide, which has a real torsion
    symbols = ["O", "O", "H", "H"]
    xyz = np.array([[0.000, 0.000, 0.000], [1.460, 0.000, 0.000],
                    [-0.300, 0.930, 0.300], [1.760, -0.300, 0.900]]) * stqn.BOHR_PER_ANGSTROM
    coords = stqn.internal_coordinates(symbols, [xyz])
    carr = stqn.coords_to_array(coords)

    q_np = stqn.q_values(coords, xyz)
    q_cc = np.asarray(ext.q_values(carr, xyz))
    if np.abs(q_np - q_cc).max() > 1.0e-12:
        return False, f"q_values disagree by {np.abs(q_np - q_cc).max():.2e}"

    b_np = stqn.b_matrix(coords, xyz)
    b_cc = np.asarray(ext.b_matrix(carr, xyz))
    if np.abs(b_np - b_cc).max() > 1.0e-12:
        return False, f"b_matrix disagrees by {np.abs(b_np - b_cc).max():.2e}"

    ref = np.array(q_np)
    shifted = ref + rng.normal(scale=2.0, size=len(ref))
    w_np = stqn.wrap_torsions(coords, shifted, ref)
    w_cc = np.asarray(ext.wrap_torsions(carr, shifted, ref))
    if np.abs(w_np - w_cc).max() > 1.0e-12:
        return False, f"wrap_torsions disagree by {np.abs(w_np - w_cc).max():.2e}"

    target = np.array(q_np)
    target[0] += 0.2
    x_np, ok_np = stqn.to_cartesian(coords, target, xyz)
    x_cc, ok_cc = ext.to_cartesian(carr, target, xyz)
    if not (ok_np and ok_cc):
        return False, f"back-transformation did not converge (numpy {ok_np}, c++ {ok_cc})"
    if np.abs(x_np - np.asarray(x_cc)).max() > 1.0e-9:
        return False, f"to_cartesian disagrees by {np.abs(x_np - np.asarray(x_cc)).max():.2e}"

    # --- the quasi-Newton primitives, on random symmetric matrices
    for _ in range(20):
        n = int(rng.integers(2, 9))
        h = rng.normal(size=(n, n))
        h = np.ascontiguousarray(0.5 * (h + h.T))
        dq, dg, g = rng.normal(size=n), rng.normal(size=n), rng.normal(size=n)
        if np.abs(np.asarray(ext.bofill_update(h, dq, dg)) - stqn.bofill_update(h, dq, dg)).max() > 1.0e-10:
            return False, "bofill_update disagrees"
        w_cc = np.sort(np.asarray(ext.eigh_values(h)))
        if np.abs(w_cc - np.linalg.eigvalsh(h)).max() > 1.0e-9:
            return False, f"the Jacobi eigensolver disagrees with numpy by {np.abs(w_cc - np.linalg.eigvalsh(h)).max():.2e}"
        for mode in range(n):
            s_np = stqn.prfo_step(h, g, mode, 0.2)
            s_cc = np.asarray(ext.prfo_step(h, g, mode, 0.2))
            if np.abs(s_np - s_cc).max() > 1.0e-8:
                return False, f"prfo_step disagrees by {np.abs(s_np - s_cc).max():.2e} (n={n}, mode={mode})"

    diag = stqn.model_diagonal(coords)
    tangent = rng.normal(size=len(coords))
    m_np = stqn.model_hessian(coords, tangent, 0.3)
    m_cc = np.asarray(ext.model_hessian(diag, tangent, 0.3))
    if np.abs(m_np - m_cc).max() > 1.0e-12:
        return False, f"model_hessian disagrees by {np.abs(m_np - m_cc).max():.2e}"

    # --- the pieces that carry the path into Cartesian space for stage 3
    r_np = stqn.unrealizable_residual(coords, target, x_np)
    r_cc = float(ext.unrealizable_residual(carr, target, x_np))
    if abs(r_np - r_cc) > 1.0e-10:
        return False, f"unrealizable_residual disagrees: {r_np:.3e} against {r_cc:.3e}"

    t_np = stqn.cartesian_tangent(coords, xyz, tangent)
    t_cc = np.asarray(ext.cartesian_tangent(carr, xyz, tangent))
    if np.abs(t_np - t_cc).max() > 1.0e-10:
        return False, f"cartesian_tangent disagrees by {np.abs(t_np - t_cc).max():.2e}"

    c_np = stqn.cartesian_model_hessian(coords, xyz, t_np, 0.3, 0.5)
    c_cc = np.asarray(ext.cartesian_model_hessian(carr, xyz, diag, t_np, 0.3, 0.5))
    if np.abs(c_np - c_cc).max() > 1.0e-10:
        return False, f"cartesian_model_hessian disagrees by {np.abs(c_np - c_cc).max():.2e}"
    w_cart = np.linalg.eigvalsh(c_np)
    if int(np.sum(w_cart < -1.0e-8)) != 1:
        return False, (f"the Cartesian model Hessian has {int(np.sum(w_cart < -1.0e-8))} negative "
                       "eigenvalues; a transition-state search needs exactly one")

    scan_np = stqn.path_maximum(lambda f: -((f - 0.37) ** 2), n_scan=9, tol=1.0e-4)
    scan_cc = ext.path_maximum(lambda f: -((f - 0.37) ** 2), 9, 1.0e-4, 40)
    if abs(scan_np["f"] - scan_cc["f"]) > 1.0e-6:
        return False, f"path_maximum disagrees: {scan_np['f']} against {scan_cc['f']}"

    # --- the whole method, on a potential whose stationary points are known in closed form:
    #       V = barrier ((s^2 - s0^2)/s0^2)^2 + k/2 |d - a(s)|^2,   a(s) = (beta s + gamma s^2) u
    # with s the reactive coordinate's offset and d the rest.  Stationary points: s in {0, -/+ s0}, d = a(s).
    # The quadratic term in a(s) puts the saddle off the straight path between the two minima, so the
    # quasi-Newton stage has to iterate; with gamma = 0 it would converge in one step and check nothing.
    q_ref = np.array(q_np)
    reactive = next(i for i, c in enumerate(coords) if c[:3] == ("stre", 0, 1))
    c0, s0, barrier, k, beta, gamma = float(q_ref[reactive]), 0.45, 0.05, 0.5, 0.25, 0.8
    u = np.array([0.0 if i == reactive else (1.0 if i % 2 == 0 else -0.6) + 0.3 * i
                  for i in range(len(q_ref))], dtype=float)
    u /= np.linalg.norm(u)

    def internal_e_g(q):
        s = float(q[reactive]) - c0
        d = np.array(q, dtype=float) - q_ref
        d[reactive] = 0.0
        r = d - (beta * s + gamma * s * s) * u
        e = barrier * ((s * s - s0 ** 2) / s0 ** 2) ** 2 + 0.5 * k * float(r @ r)
        g = k * r
        g[reactive] = (barrier * 2.0 * ((s * s - s0 ** 2) / s0 ** 2) * (2.0 * s / s0 ** 2)
                       - k * float(r @ ((beta + 2.0 * gamma * s) * u)))
        return float(e), g

    def q_at(s):
        q = np.array(q_ref) + (beta * s + gamma * s * s) * u
        q[reactive] = c0 + s
        return q

    def efg(x, need_gradient):
        x = np.asarray(x, dtype=float).reshape(-1, 3)
        q = stqn.wrap_torsions(coords, stqn.q_values(coords, x), q_ref)
        e, g_q = internal_e_g(q)
        if not need_gradient:
            return e, None
        return e, stqn.b_matrix(coords, x).T @ g_q

    saddle = q_at(0.0)
    if float(np.abs(internal_e_g(saddle)[1]).max()) > 1.0e-12:
        return False, "the check's own reference saddle is not a stationary point"
    ends = []
    for s in (-s0, s0):
        x, ok = stqn.to_cartesian(coords, q_at(s), xyz)
        if not ok:
            return False, "could not build the endpoint geometries for the end-to-end check"
        ends.append(x)

    opts = {"scan_points": 9, "g_tol": 1.0e-7, "step_tol": 1.0e-7, "trust": 0.1, "max_iter": 200}
    run_np = stqn.stqn_molecular(efg, symbols, ends[0], ends[1], None, opts, force_numpy=True)
    run_cc = stqn.stqn_molecular(efg, symbols, ends[0], ends[1], None, opts)
    if run_cc.get("engine") != "cpp":
        return False, "the dispatcher did not reach the extension"
    for name, run in (("numpy", run_np), ("c++", run_cc)):
        if not run["converged"]:
            return False, f"the {name} route did not converge"
        if int(run["n_negative"]) != 1:
            return False, f"the {name} route ended with {run['n_negative']} negative eigenvalues"
        if int(run["iterations"]) < 4:
            return False, (f"the {name} route converged in {run['iterations']} iterations, so this check is "
                           "not exercising the quasi-Newton loop")
        off = float(np.abs(np.asarray(run["q"]) - saddle).max())
        if off > 1.0e-4:
            return False, f"the {name} route is {off:.2e} off the known saddle point"
    off = float(np.abs(np.asarray(run_np["q"]) - np.asarray(run_cc["q"])).max())
    if off > 1.0e-5:
        return False, f"the two routes reached saddle points {off:.2e} apart"
    return True, (f"extension works and matches numpy ({run_cc['iterations']} quasi-Newton iterations, both "
                  f"within {max(float(np.abs(np.asarray(r['q']) - saddle).max()) for r in (run_np, run_cc)):.1e}"
                  f" of the known saddle, {off:.1e} of each other)")


def main():
    if "--check" in sys.argv:
        ok, msg = check()
    else:
        ok, msg = build()
    print(("OK: " if ok else "NOT BUILT: ") + msg)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
