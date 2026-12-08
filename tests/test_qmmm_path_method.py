"""``path_method``: the three routes reaction_path can take between the two minima, on a known saddle.

The reaction is a proton transfer on a Morse double well, so its barrier can be written down in closed form,
and every route is checked against that number rather than against the other routes.  What the routes are
allowed to differ in is what they cost --- the band evaluates the model once per image per step, the
synchronous transit evaluates it along one curve --- and that difference is the only reason to offer more
than one way of joining the same two minima.
"""
import numpy as np
import pytest

pytest.importorskip("ase")

from leonardo import qmmm_path_runtime as P  # noqa: E402
from leonardo.qmmm_reaction_runtime import EmbeddedQMMMModel  # noqa: E402

D_A, D_C, A_M, R0 = 400.0, 420.0, 2.2, 0.97      # Morse wells (kJ/mol, 1/A, A): the product well is deeper
BONDS = {"form_bonds": [(1, 2)], "break_bonds": [(0, 1)]}
METHODS = ("neb", "qst2", "qst3")


class ProtonTransfer(EmbeddedQMMMModel):
    """O(A)...H(B)...O(C), oxygens fixed 3.0 A apart, and a restraint when one is asked for.

    QST3 builds its third structure with a relaxed scan along the transfer coordinate, so unlike the band
    this model is driven with restraints and has to honour them the way the real one does: the restraint
    energy is added to the total and reported apart, so that what the path records stays the bare energy.
    """

    def __init__(self, workdir):
        self.xyz_ref = np.array([[0.0, 0.0, 0.0], [R0, 0.05, 0.0], [3.0, 0.0, 0.0]])
        self.z, self.qm, self.mm, self.fixed = [8, 1, 8], [0, 1, 2], [], [0, 2]
        self.workdir, self.n_calls = str(workdir), 0

    def evaluate(self, qm_xyz, restraint=None, tag="calc"):
        self.n_calls += 1
        x = np.asarray(qm_xyz, dtype=float).reshape((-1, 3))
        e, f = 0.0, np.zeros_like(x)
        for other, depth in ((0, D_A), (2, D_C)):
            v = x[1] - x[other]
            r = float(np.linalg.norm(v))
            ex = np.exp(-A_M * (r - R0))
            e += depth * (1.0 - ex) ** 2 - depth
            f[1] -= 2.0 * depth * (1.0 - ex) * A_M * ex * v / r * 10.0      # force, kJ/mol/nm
        e_restr = 0.0
        if restraint is not None:
            if len(restraint) == 4:                              # (i, j, d0, k): distance d(i, j)
                i, j, d0, k = restraint
                terms = [(int(i), int(j), +1.0)]
            else:                                                # (a, b, c, xi0, k): xi = d(a, b) - d(b, c)
                a_, b_, c_, d0, k = restraint
                terms = [(int(a_), int(b_), +1.0), (int(b_), int(c_), -1.0)]
            value, grads = 0.0, []
            for i, j, sign in terms:
                v = x[self.qm.index(j)] - x[self.qm.index(i)]
                d = float(np.linalg.norm(v))
                value += sign * d
                grads.append((i, j, sign * v / max(d, 1.0e-12)))
            e_restr = 0.5 * float(k) * (value - float(d0)) ** 2
            dE_dq = float(k) * (value - float(d0))
            for i, j, unit in grads:
                f[self.qm.index(i)] += dE_dq * unit * 10.0
                f[self.qm.index(j)] -= dE_dq * unit * 10.0
        f[self.fixed] = 0.0
        return e + e_restr, f, {"energy_kj_mol": e, "restraint_kj_mol": e_restr}


def analytic_barrier():
    """The barrier of the Morse double well, from the curve itself."""
    r = np.linspace(0.8, 2.2, 14001)
    e = sum(d * (1 - np.exp(-A_M * (x - R0))) ** 2 - d
            for x, d in ((r, D_A), (3.0 - r, D_C)))
    return float(e[(r > 1.2) & (r < 1.8)].max() - e[r < 1.5].min())


@pytest.fixture(scope="module")
def routes(tmp_path_factory):
    """Each declared route run once on the same reaction, with what it cost to run."""
    out = {}
    for method in METHODS:
        model = ProtonTransfer(tmp_path_factory.mktemp(method))
        out[method] = (P.reaction_path(model, n_images=7, path_method=method, **BONDS), model.n_calls)
    return out


@pytest.fixture(scope="module")
def numpy_routes(tmp_path_factory):
    """The transit routes again with the C++ extension refused, so the two engines can be compared."""
    out = {}
    for method in ("qst2", "qst3"):
        model = ProtonTransfer(tmp_path_factory.mktemp(f"{method}_numpy"))
        out[method] = P.reaction_path(model, n_images=7, path_method=method, force_numpy=True, **BONDS)
    return out


@pytest.mark.parametrize("method", METHODS)
def test_every_declared_route_ends_on_the_analytic_saddle(routes, method):
    out, _calls = routes[method]
    assert out["ok"], out.get("error")
    assert abs(out["barrier_kj_mol"] - analytic_barrier()) < 0.01
    assert out["ts"]["frequency_validation"]["imaginary_mode_count"] == 1
    assert out["irc"]["connects_reactant_and_product"]
    assert out["path"]["method"] == method


def test_the_transit_reaches_that_saddle_for_fewer_evaluations_than_the_band(routes):
    """The claim the second route exists for: same answer, less model.

    Only QST2 is compared --- QST3 pays for its third structure with a relaxed scan, and on a reaction this
    small that costs more than the band it replaces.
    """
    neb, neb_calls = routes["neb"]
    qst2, qst2_calls = routes["qst2"]
    assert abs(qst2["barrier_kj_mol"] - neb["barrier_kj_mol"]) < 0.01
    assert qst2_calls < neb_calls


def test_the_transit_record_carries_the_cost_it_is_quoted_for(routes):
    """Whatever a paper or a figure says this route cost has to be readable off the record it wrote."""
    out, calls = routes["qst2"]
    path = out["path"]
    assert path["engine"] in ("cpp", "numpy")
    assert path["internal_coordinates"] == 3              # three atoms: the two bonds and the angle
    assert 0.0 < path["path_max_f"] < 1.0
    assert path["energy_calls"] > 0 and path["gradient_calls"] > 0
    assert path["energy_calls"] + path["gradient_calls"] <= calls
    assert len(path["path_f"]) == len(path["energies_rel_kj_mol"]) > 2
    assert isinstance(path["converged"], bool)


def test_qst3_builds_its_third_structure_and_says_how(routes):
    out, _calls = routes["qst3"]
    guess = out["transit_guess"]
    assert guess["how"] == "relaxed transfer scan"
    assert guess["transfer_atoms"] == [0, 1, 2]           # the proton and the two oxygens it moves between
    assert guess["interior_maximum"]
    # a usable third structure sits high on the barrier without being the saddle itself
    assert 0.5 * analytic_barrier() < guess["energy_rel_kj_mol"] <= analytic_barrier() + 0.01


@pytest.mark.parametrize("method", ("qst2", "qst3"))
def test_the_two_transit_engines_find_the_same_path(routes, numpy_routes, method):
    cpp, _calls = routes[method]
    if cpp["path"]["engine"] != "cpp":
        pytest.skip("the C++ extension is not built in this environment")
    numpy_out = numpy_routes[method]
    assert numpy_out["path"]["engine"] == "numpy"
    assert abs(numpy_out["path"]["path_max_f"] - cpp["path"]["path_max_f"]) < 1.0e-4
    assert abs(numpy_out["barrier_kj_mol"] - cpp["barrier_kj_mol"]) < 1.0e-6


def test_sampling_the_transit_more_finely_does_not_move_the_saddle(routes, tmp_path):
    """The scan decides where the walk to the saddle starts, not where it ends."""
    coarse, _calls = routes["qst2"]
    model = ProtonTransfer(tmp_path)
    fine = P.reaction_path(model, n_images=7, path_method="qst2", scan_points=21, **BONDS)
    assert len(fine["path"]["path_f"]) > len(coarse["path"]["path_f"])
    assert abs(fine["barrier_kj_mol"] - coarse["barrier_kj_mol"]) < 0.01


def test_an_unknown_method_is_refused_before_anything_is_computed(tmp_path):
    """A misspelt name used to be caught after the reactant and the product had been optimized."""
    model = ProtonTransfer(tmp_path)
    out = P.reaction_path(model, path_method="dimer", **BONDS)
    assert not out["ok"] and "unknown path method" in out["error"] and "dimer" in out["error"]
    assert not any(k in out for k in ("path", "ts", "irc", "reactant", "product"))
    assert model.n_calls == 0


def test_the_declared_methods_are_the_ones_the_runtime_accepts(routes):
    """The assistant offers a list of methods; it must be the list the runtime will take."""
    class Capture:
        def __init__(self):
            self.specs = {}

        def tool(self, name, description, parameters=None, **kw):
            self.specs[name] = parameters or {}
            return lambda fn: fn

    from leonardo.agent.tools import qmmm
    reg = Capture()
    qmmm.register(reg)
    declared = reg.specs["run_qmmm"]["properties"]["path_method"]["enum"]
    assert set(declared) == set(METHODS)
    assert all(routes[method][0]["ok"] for method in declared)
