"""Tests for the STQN (QST2/QST3) transition-state search in leonardo.stqn.

Every reference value here is produced by a route independent of the code under test: the B matrix against
central finite differences, the saddle points of the analytic surface by Newton iteration on the gradient, the
Hessian update against the secant condition it is supposed to satisfy exactly.  Nothing is compared against a
number this module hard-codes from the implementation it is testing.
"""

import math

import numpy as np
import pytest

from leonardo import stqn


# --------------------------------------------------------------------------------- the analytic test surface

MB_A = np.array([-200.0, -100.0, -170.0, 15.0])
MB_a = np.array([-1.0, -1.0, -6.5, 0.7])
MB_b = np.array([0.0, 0.0, 11.0, 0.6])
MB_c = np.array([-10.0, -10.0, -6.5, 0.7])
MB_x0 = np.array([1.0, 0.0, -0.5, -1.0])
MB_y0 = np.array([0.0, 0.5, 1.5, 1.0])


def mb_energy(q):
    """The Muller-Brown potential, the standard two-dimensional test surface for saddle-point searches."""
    x, y = float(q[0]), float(q[1])
    dx, dy = x - MB_x0, y - MB_y0
    return float(np.sum(MB_A * np.exp(MB_a * dx * dx + MB_b * dx * dy + MB_c * dy * dy)))


def mb_gradient(q):
    x, y = float(q[0]), float(q[1])
    dx, dy = x - MB_x0, y - MB_y0
    e = MB_A * np.exp(MB_a * dx * dx + MB_b * dx * dy + MB_c * dy * dy)
    return np.array([float(np.sum(e * (2.0 * MB_a * dx + MB_b * dy))),
                     float(np.sum(e * (MB_b * dx + 2.0 * MB_c * dy)))])


def mb_hessian_fd(q, h=1.0e-5):
    """Hessian by central differences of the analytic gradient."""
    out = np.zeros((2, 2))
    for i in range(2):
        p, m = np.array(q, dtype=float), np.array(q, dtype=float)
        p[i] += h
        m[i] -= h
        out[:, i] = (mb_gradient(p) - mb_gradient(m)) / (2.0 * h)
    return 0.5 * (out + out.T)


def newton_critical_point(q0, tol=1.0e-12, max_iter=200):
    """Find a critical point of the surface by Newton's method on the gradient.

    This is the independent route: no transit path, no RFO, no Hessian update.  Returns (q, eigenvalues).
    """
    q = np.array(q0, dtype=float)
    for _ in range(max_iter):
        g = mb_gradient(q)
        if float(np.abs(g).max()) < tol:
            break
        step = np.linalg.solve(mb_hessian_fd(q), -g)
        norm = float(np.linalg.norm(step))
        if norm > 0.1:
            step *= 0.1 / norm
        q = q + step
    return q, np.linalg.eigvalsh(mb_hessian_fd(q))


@pytest.fixture(scope="module")
def mb_points():
    """The Muller-Brown minima and saddle points, located by Newton on the gradient."""
    starts_min = [(-0.55, 1.44), (-0.05, 0.47), (0.62, 0.03)]
    starts_sad = [(-0.82, 0.62), (0.21, 0.29)]
    minima, saddles = [], []
    for s in starts_min:
        q, w = newton_critical_point(s)
        assert np.all(w > 0.0), f"expected a minimum near {s}, got eigenvalues {w}"
        minima.append(q)
    for s in starts_sad:
        q, w = newton_critical_point(s)
        assert w[0] < 0.0 < w[1], f"expected a saddle near {s}, got eigenvalues {w}"
        saddles.append(q)
    return {"minima": minima, "saddles": saddles}


# ------------------------------------------------------------------------------------ internal coordinates

def h2o2_geometry():
    """Hydrogen peroxide, in bohr: a four-atom molecule with one real torsion."""
    xyz_ang = np.array([[0.000, 0.000, 0.000],       # O
                        [1.460, 0.000, 0.000],       # O
                        [-0.300, 0.930, 0.300],      # H on the first O
                        [1.760, -0.300, 0.900]])     # H on the second O
    return ["O", "O", "H", "H"], xyz_ang * stqn.BOHR_PER_ANGSTROM


def test_internal_coordinate_set_has_the_expected_kinds():
    symbols, xyz = h2o2_geometry()
    coords = stqn.internal_coordinates(symbols, [xyz])
    kinds = [c[0] for c in coords]
    assert kinds.count("stre") == 3, coords                 # O-O and two O-H
    assert kinds.count("bend") == 2, coords                 # one at each oxygen
    assert kinds.count("tors") == 1, coords                 # H-O-O-H
    assert all(len(c) == {"stre": 3, "bend": 4, "tors": 5}[c[0]] for c in coords)


def test_b_matrix_matches_finite_differences():
    """The analytic B matrix against central differences of the coordinate values themselves."""
    symbols, xyz = h2o2_geometry()
    coords = stqn.internal_coordinates(symbols, [xyz])
    b = stqn.b_matrix(coords, xyz)
    h = 1.0e-6
    fd = np.zeros_like(b)
    for a in range(len(xyz)):
        for k in range(3):
            p, m = np.array(xyz), np.array(xyz)
            p[a, k] += h
            m[a, k] -= h
            qp = stqn.wrap_torsions(coords, stqn.q_values(coords, p), stqn.q_values(coords, xyz))
            qm = stqn.wrap_torsions(coords, stqn.q_values(coords, m), stqn.q_values(coords, xyz))
            fd[:, 3 * a + k] = (qp - qm) / (2.0 * h)
    worst = float(np.abs(b - fd).max())
    assert worst < 1.0e-6, f"B matrix disagrees with finite differences by {worst:.2e}"


def test_b_matrix_is_translationally_invariant():
    """Internal coordinates do not change when the molecule is moved, so every row sums to zero per axis."""
    symbols, xyz = h2o2_geometry()
    coords = stqn.internal_coordinates(symbols, [xyz])
    b = stqn.b_matrix(coords, xyz).reshape(len(coords), len(xyz), 3)
    assert float(np.abs(b.sum(axis=1)).max()) < 1.0e-10


def test_back_transformation_round_trip():
    """Internals -> Cartesians -> internals returns the internals asked for."""
    symbols, xyz = h2o2_geometry()
    coords = stqn.internal_coordinates(symbols, [xyz])
    q0 = stqn.q_values(coords, xyz)
    target = np.array(q0)
    target[0] += 0.20                                       # stretch a bond
    for n, c in enumerate(coords):
        if c[0] == "tors":
            target[n] += 0.35                               # and twist the torsion
    x, ok = stqn.to_cartesian(coords, target, xyz)
    assert ok, "the back-transformation did not converge"
    got = stqn.wrap_torsions(coords, stqn.q_values(coords, x), target)
    worst = float(np.abs(got - target).max())
    assert worst < 1.0e-6, f"round trip is off by {worst:.2e}"


def test_bond_union_spans_both_endpoints():
    """The coordinate set must contain bonds that exist only at one end, or the path cannot describe both.

    Both endpoints here are singly connected on their own, so nothing is contributed by the fragment-linking
    step: the extra coordinate can only come from taking the union over the two geometries.
    """
    symbols = ["H", "H", "H"]
    react = np.array([[0.0, 0.0, 0.0], [0.74, 0.0, 0.0], [1.48, 0.0, 0.0]]) * stqn.BOHR_PER_ANGSTROM
    prod = np.array([[0.0, 0.0, 0.0], [0.74, 0.0, 0.0], [-0.74, 0.0, 0.0]]) * stqn.BOHR_PER_ANGSTROM
    only_r = {c[1:] for c in stqn.internal_coordinates(symbols, [react]) if c[0] == "stre"}
    only_p = {c[1:] for c in stqn.internal_coordinates(symbols, [prod]) if c[0] == "stre"}
    both = {c[1:] for c in stqn.internal_coordinates(symbols, [react, prod]) if c[0] == "stre"}
    assert only_r == {(0, 1), (1, 2)}, only_r
    assert only_p == {(0, 1), (0, 2)}, only_p
    assert both == {(0, 1), (0, 2), (1, 2)}, both
    assert both > only_r and both > only_p


def test_fragments_are_connected():
    """Two molecules far apart still get a coordinate that spans them."""
    symbols = ["H", "H", "H", "H"]
    xyz = np.array([[0.0, 0.0, 0.0], [0.74, 0.0, 0.0],
                    [9.0, 0.0, 0.0], [9.74, 0.0, 0.0]]) * stqn.BOHR_PER_ANGSTROM
    bonds = stqn.connect_fragments(stqn.bond_list(symbols, xyz), xyz, 4)
    assert len(stqn._fragments(4, bonds)) == 1, bonds


# --------------------------------------------------------------------------------------- the transit path

def test_transit_path_passes_through_its_structures():
    r, p, t = np.array([0.0, 0.0]), np.array([2.0, 4.0]), np.array([1.3, 0.5])
    linear = stqn.TransitPath(r, p)
    assert np.allclose(linear(0.0), r) and np.allclose(linear(1.0), p)
    assert np.allclose(linear(0.5), 0.5 * (r + p))

    quad = stqn.TransitPath(r, p, t)
    assert np.allclose(quad(0.0), r), quad(0.0)
    assert np.allclose(quad(1.0), p), quad(1.0)
    assert np.allclose(quad(quad.f_t), t), (quad.f_t, quad(quad.f_t), t)


def test_transit_path_tangent_matches_finite_differences():
    r, p, t = np.array([0.0, 0.0, 1.0]), np.array([2.0, 4.0, -1.0]), np.array([1.3, 0.5, 2.0])
    for path in (stqn.TransitPath(r, p), stqn.TransitPath(r, p, t)):
        for f in (0.2, 0.5, 0.77):
            h = 1.0e-6
            fd = (path(f + h) - path(f - h)) / (2.0 * h)
            assert np.allclose(path.tangent(f), fd, atol=1.0e-6), (f, path.tangent(f), fd)


def test_transit_path_is_synchronous():
    """Every coordinate reaches its endpoint value at the same path parameter, which is what the name means."""
    r = np.array([1.0, -3.0, 0.5, 7.0])
    p = np.array([2.0, 1.0, -0.5, 7.0])
    path = stqn.TransitPath(r, p)
    for f in (0.0, 0.25, 0.5, 0.9, 1.0):
        frac = (path(f) - r) / np.where(np.abs(p - r) > 1e-12, p - r, 1.0)
        moving = np.abs(p - r) > 1e-12
        assert np.allclose(frac[moving], f), (f, frac)


def test_path_maximum_finds_a_known_maximum():
    """A one-dimensional function whose maximum is known in closed form."""
    calls = []

    def e(f):
        calls.append(f)
        return -((f - 0.37) ** 2) + 0.5                     # maximum at f = 0.37

    out = stqn.path_maximum(e, n_scan=9, tol=1.0e-4)
    assert abs(out["f"] - 0.37) < 2.0e-3, (out["f"], len(out["samples"]))
    assert abs(out["energy"] - 0.5) < 1.0e-5
    assert not out["budget_exhausted"] and out["refined"]
    assert len(out["samples"]) == len(set(round(c, 10) for c in calls)), "energies were recomputed"


def test_path_maximum_stops_at_its_budget_without_losing_the_work():
    """Exhausting the energy budget is reported, not raised: the best point found is still the best guess."""
    out = stqn.path_maximum(lambda f: -((f - 0.41) ** 2), n_scan=9, tol=1.0e-12, max_calls=12)
    assert out["budget_exhausted"] and not out["refined"]
    assert len(out["samples"]) == 12
    assert abs(out["f"] - 0.41) < 0.1, out["f"]             # coarse, but the best of what it could afford


def test_path_maximum_rejects_a_budget_below_its_own_scan():
    with pytest.raises(stqn.StqnError, match="budget"):
        stqn.path_maximum(lambda f: -f, n_scan=11, tol=1.0e-3, max_calls=5)


# ----------------------------------------------------------------------------- the quasi-Newton machinery

def test_bofill_update_satisfies_the_secant_condition():
    """Both halves of Bofill's update satisfy H_new dq = dg exactly, so their combination must too."""
    rng = np.random.default_rng(0)
    for _ in range(25):
        n = int(rng.integers(2, 8))
        h = rng.normal(size=(n, n))
        h = 0.5 * (h + h.T)
        dq = rng.normal(size=n)
        dg = rng.normal(size=n)
        h_new = stqn.bofill_update(h, dq, dg)
        assert np.allclose(h_new, h_new.T, atol=1.0e-12), "the update must stay symmetric"
        assert np.allclose(h_new @ dq, dg, atol=1.0e-9), (h_new @ dq, dg)


def test_bofill_update_can_keep_a_negative_eigenvalue():
    """The reason a transition-state search cannot use BFGS: the update must not force positive definiteness."""
    rng = np.random.default_rng(3)
    kept = 0
    for _ in range(50):
        n = 4
        w = np.concatenate([[-0.3], rng.uniform(0.1, 1.0, n - 1)])
        v = np.linalg.qr(rng.normal(size=(n, n)))[0]
        h = (v * w) @ v.T
        dq = 0.01 * rng.normal(size=n)
        dg = h @ dq + 0.001 * rng.normal(size=n)
        if np.linalg.eigvalsh(stqn.bofill_update(h, dq, dg))[0] < 0.0:
            kept += 1
    assert kept >= 45, f"the update kept a negative eigenvalue in only {kept}/50 cases"


def test_model_hessian_has_one_negative_mode_along_the_tangent():
    coords = [("stre", 0, 1), ("bend", 0, 1, 2), ("tors", 0, 1, 2, 3)]
    tangent = np.array([1.0, 0.5, -0.25])
    h = stqn.model_hessian(coords, tangent, curvature=0.3)
    w, v = np.linalg.eigh(h)
    assert int(np.sum(w < 0.0)) == 1, w
    t = tangent / np.linalg.norm(tangent)
    assert abs(abs(float(v[:, int(np.argmin(w))] @ t)) - 1.0) < 1.0e-10, "the negative mode is not the tangent"
    assert abs(float(t @ h @ t) + 0.3) < 1.0e-12


def test_prfo_step_solves_an_exact_quadratic():
    """On a quadratic with one negative eigenvalue, iterated P-RFO steps must reach the saddle point."""
    rng = np.random.default_rng(7)
    for trial in range(10):
        n = 5
        w = np.concatenate([[-0.4], rng.uniform(0.2, 1.5, n - 1)])
        v = np.linalg.qr(rng.normal(size=(n, n)))[0]
        h = (v * w) @ v.T
        mode = int(np.argmin(np.linalg.eigvalsh(h)))
        q = 0.3 * rng.normal(size=n)
        for _ in range(200):
            g = h @ q
            if float(np.abs(g).max()) < 1.0e-10:
                break
            q = q + stqn.prfo_step(h, g, mode, trust=0.2)
        assert float(np.abs(q).max()) < 1.0e-8, (trial, q)


# -------------------------------------------------------------------------------- the method, end to end

def _mb_space():
    """An efg callback over the Muller-Brown surface, counting what it is asked for."""
    counts = {"energy": 0, "gradient": 0}

    def efg(q, need_gradient):
        counts["energy"] += 1
        if not need_gradient:
            return mb_energy(q), None
        counts["gradient"] += 1
        return mb_energy(q), mb_gradient(q)

    return efg, counts


def test_qst2_finds_the_saddle_between_two_minima(mb_points):
    """QST2 from the two minima the saddle at (0.21, 0.29) separates, with no transition-state guess."""
    minima, saddles = mb_points["minima"], mb_points["saddles"]
    react, prod = minima[1], minima[2]
    target = saddles[1]
    efg, counts = _mb_space()
    out = stqn.stqn_internal(efg, react, prod, None, None,
                             {"scan_points": 11, "trust": 0.05, "trust_max": 0.1,
                              "tangent_curvature": 0.5, "g_tol": 1.0e-6, "step_tol": 1.0e-6,
                              "max_iter": 200})
    assert out["mode"] == "qst2"
    assert out["converged"], out["history"][-1]
    assert out["n_negative"] == 1, out["n_negative"]
    assert np.allclose(out["q"], target, atol=1.0e-4), (out["q"], target)
    assert counts["gradient"] < counts["energy"], "stage 2 should cost energies, not gradients"


def test_qst3_finds_the_saddle_a_straight_line_misses(mb_points):
    """The saddle at (-0.82, 0.62) is off the straight line between its minima: this is what QST3 is for."""
    minima, saddles = mb_points["minima"], mb_points["saddles"]
    react, prod = minima[0], minima[1]
    target = saddles[0]
    guess = target + np.array([0.12, -0.10])                # a deliberately rough guess, not the answer
    efg, counts = _mb_space()
    out = stqn.stqn_internal(efg, react, prod, guess, None,
                             {"scan_points": 11, "trust": 0.05, "trust_max": 0.1,
                              "tangent_curvature": 0.5, "g_tol": 1.0e-6, "step_tol": 1.0e-6,
                              "max_iter": 200})
    assert out["mode"] == "qst3"
    assert out["converged"], out["history"][-1]
    assert out["n_negative"] == 1, out["n_negative"]
    assert np.allclose(out["q"], target, atol=1.0e-4), (out["q"], target)
    assert np.linalg.norm(out["q"] - target) < np.linalg.norm(guess - target), "it must improve on its guess"


def test_kabsch_align_undoes_a_rotation():
    rng = np.random.default_rng(11)
    ref = rng.normal(size=(6, 3))
    r = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    if np.linalg.det(r) < 0:
        r[:, 0] *= -1.0
    moved = ref @ r.T + np.array([3.0, -1.0, 2.0])
    assert np.allclose(stqn.kabsch_align(moved, ref), ref, atol=1.0e-10)


# ------------------------------------------------------- the whole method on a molecule, through internals

class DoubleWellPotential:
    """An analytic potential on a molecule whose stationary points are known in closed form.

    One internal coordinate (the reactive one, offset s) gets a symmetric double well with minima at s = -/+ s0
    and a maximum at s = 0.  The other coordinates are harmonic, but about a reference that *moves* with s:

        V = barrier ((s^2 - s0^2) / s0^2)^2 + k/2 |d - a(s)|^2,    a(s) = (beta s + gamma s^2) u

    for a fixed unit vector u over the non-reactive coordinates.  Because a is stationary-point-preserving
    (the harmonic term and its s-derivative both vanish at d = a(s)), the exact stationary points are still
    s in {0, -/+ s0} with d = a(s): two minima and one first-order saddle, all known without running anything.

    The quadratic term in a(s) is what makes this a real test.  With gamma = 0 the saddle would sit exactly on
    the straight path between the two minima and the search would converge in a single step, which exercises
    neither the optimiser's loop nor the Hessian update.  With gamma non-zero the path misses the saddle by
    gamma s0^2 in the non-reactive coordinates and the quasi-Newton stage has to do real work.
    """

    def __init__(self, coords, q_ref, reactive, c, s0, barrier=0.05, k=0.5, beta=0.25, gamma=0.8):
        self.coords, self.q_ref, self.reactive = coords, np.array(q_ref, dtype=float), int(reactive)
        self.c, self.s0, self.barrier, self.k = float(c), float(s0), float(barrier), float(k)
        self.beta, self.gamma = float(beta), float(gamma)
        u = np.array([0.0 if i == self.reactive else (1.0 if i % 2 == 0 else -0.6) + 0.3 * i
                      for i in range(len(q_ref))], dtype=float)
        self.u = u / np.linalg.norm(u)
        self.calls = {"energy": 0, "gradient": 0}

    def _a(self, s):
        return (self.beta * s + self.gamma * s * s) * self.u

    def _da(self, s):
        return (self.beta + 2.0 * self.gamma * s) * self.u

    def _q_at(self, s):
        q = np.array(self.q_ref) + self._a(s)
        q[self.reactive] = self.c + s
        return q

    def saddle_q(self):
        return self._q_at(0.0)

    def minima_q(self):
        return [self._q_at(-self.s0), self._q_at(self.s0)]

    def _e_g_internal(self, q):
        q = np.asarray(q, dtype=float)
        s = q[self.reactive] - self.c
        d = q - self.q_ref
        d[self.reactive] = 0.0
        r = d - self._a(s)
        e = self.barrier * ((s * s - self.s0 ** 2) / self.s0 ** 2) ** 2 + 0.5 * self.k * float(r @ r)
        g = self.k * r
        g[self.reactive] = (self.barrier * 2.0 * ((s * s - self.s0 ** 2) / self.s0 ** 2)
                            * (2.0 * s / self.s0 ** 2) - self.k * float(r @ self._da(s)))
        return float(e), g

    def __call__(self, xyz, need_gradient):
        """The engine interface: energy and Cartesian gradient at a Cartesian geometry."""
        self.calls["energy"] += 1
        q = stqn.wrap_torsions(self.coords, stqn.q_values(self.coords, xyz), self.q_ref)
        e, g_q = self._e_g_internal(q)
        if not need_gradient:
            return e, None
        self.calls["gradient"] += 1
        return e, stqn.b_matrix(self.coords, xyz).T @ g_q      # chain rule: g_x = B' g_q


@pytest.fixture(scope="module")
def double_well():
    """H2O2 with a double well along the O-O stretch, plus the two minima as Cartesian geometries."""
    symbols, xyz = h2o2_geometry()
    coords = stqn.internal_coordinates(symbols, [xyz])
    q_ref = stqn.q_values(coords, xyz)
    reactive = next(i for i, c in enumerate(coords) if c[:3] == ("stre", 0, 1))
    pot = DoubleWellPotential(coords, q_ref, reactive, c=q_ref[reactive], s0=0.45)
    ends = []
    for q in pot.minima_q():
        x, ok = stqn.to_cartesian(coords, q, xyz)
        assert ok, "could not build the endpoint geometry"
        ends.append(x)
    return {"symbols": symbols, "coords": coords, "pot": pot, "react": ends[0], "prod": ends[1],
            "reactive": reactive, "q_ref": q_ref}


def test_double_well_endpoints_really_are_minima(double_well):
    """Check the test potential before trusting it: the endpoints have zero gradient and no negative mode."""
    pot, coords = double_well["pot"], double_well["coords"]
    for q in pot.minima_q():
        e, g = pot._e_g_internal(q)
        assert float(np.abs(g).max()) < 1.0e-12, g
        h = np.zeros((len(q), len(q)))
        for i in range(len(q)):
            p, m = np.array(q), np.array(q)
            p[i] += 1.0e-5
            m[i] -= 1.0e-5
            h[:, i] = (pot._e_g_internal(p)[1] - pot._e_g_internal(m)[1]) / 2.0e-5
        assert np.linalg.eigvalsh(0.5 * (h + h.T))[0] > 0.0


def test_double_well_saddle_really_is_a_saddle(double_well):
    pot = double_well["pot"]
    q = pot.saddle_q()
    e, g = pot._e_g_internal(q)
    assert float(np.abs(g).max()) < 1.0e-12, g
    h = np.zeros((len(q), len(q)))
    for i in range(len(q)):
        p, m = np.array(q), np.array(q)
        p[i] += 1.0e-5
        m[i] -= 1.0e-5
        h[:, i] = (pot._e_g_internal(p)[1] - pot._e_g_internal(m)[1]) / 2.0e-5
    w = np.linalg.eigvalsh(0.5 * (h + h.T))
    assert w[0] < 0.0 < w[1], w


ENGINES = [pytest.param(True, id="numpy"),
           pytest.param(False, id="cpp",
                        marks=pytest.mark.skipif(not stqn.have_extension(),
                                                 reason="the C++ extension is not built"))]


@pytest.mark.parametrize("force_numpy", ENGINES)
def test_qst2_on_a_molecule_finds_the_known_saddle(double_well, force_numpy):
    """The whole stack: internals, transit path, energy scan, back-transformation, quasi-Newton."""
    d = double_well
    out = stqn.stqn_molecular(d["pot"], d["symbols"], d["react"], d["prod"], None,
                              {"scan_points": 9, "g_tol": 1.0e-7, "step_tol": 1.0e-7,
                               "trust": 0.1, "max_iter": 200}, force_numpy=force_numpy)
    assert out["mode"] == "qst2"
    assert out["engine"] == ("numpy" if force_numpy else "cpp")
    assert out["converged"], out["history"][-1]
    assert out["n_negative"] == 1, out["n_negative"]
    assert out["back_transform_failures"] == 0, out["back_transform_failures"]
    worst = float(np.abs(np.asarray(out["q"]) - d["pot"].saddle_q()).max())
    assert worst < 1.0e-4, f"off the known saddle by {worst:.2e} in internal coordinates"
    # guard against the test going trivial again: the saddle must not sit on the path, so the quasi-Newton
    # stage has to iterate.  A one-step pass would exercise neither the loop nor the Hessian update.
    assert out["iterations"] >= 4, f"converged in {out['iterations']} iterations; the test has gone trivial"


@pytest.mark.parametrize("force_numpy", ENGINES)
def test_qst3_on_a_molecule_finds_the_known_saddle(double_well, force_numpy):
    """Same, with a deliberately rough third structure, which must not be mistaken for the answer."""
    d = double_well
    q_guess = d["pot"].saddle_q()
    q_guess[d["reactive"]] += 0.13
    q_guess[(d["reactive"] + 1) % len(q_guess)] += 0.08
    ts_xyz, ok = stqn.to_cartesian(d["coords"], q_guess, d["react"])
    assert ok
    out = stqn.stqn_molecular(d["pot"], d["symbols"], d["react"], d["prod"], ts_xyz,
                              {"scan_points": 9, "g_tol": 1.0e-7, "step_tol": 1.0e-7,
                               "trust": 0.1, "max_iter": 200}, force_numpy=force_numpy)
    assert out["mode"] == "qst3"
    assert out["converged"], out["history"][-1]
    assert out["n_negative"] == 1, out["n_negative"]
    worst = float(np.abs(np.asarray(out["q"]) - d["pot"].saddle_q()).max())
    assert worst < 1.0e-4, f"off the known saddle by {worst:.2e} in internal coordinates"
    assert worst < float(np.abs(q_guess - d["pot"].saddle_q()).max()), "it must improve on its guess"


@pytest.mark.skipif(not stqn.have_extension(), reason="the C++ extension is not built")
def test_the_two_routes_reach_the_same_saddle(double_well):
    """The contract between the C++ core and the numpy reference: the same saddle point, not the same steps."""
    d = double_well
    opts = {"scan_points": 9, "g_tol": 1.0e-7, "step_tol": 1.0e-7, "trust": 0.1, "max_iter": 200}
    a = stqn.stqn_molecular(d["pot"], d["symbols"], d["react"], d["prod"], None, opts, force_numpy=True)
    b = stqn.stqn_molecular(d["pot"], d["symbols"], d["react"], d["prod"], None, opts, force_numpy=False)
    assert a["converged"] and b["converged"]
    assert abs(a["path_max_f"] - b["path_max_f"]) < 1.0e-9
    assert a["path_energy_calls"] == b["path_energy_calls"]
    off = float(np.abs(np.asarray(a["q"]) - np.asarray(b["q"])).max())
    assert off < 1.0e-6, f"the two routes reached saddle points {off:.2e} apart"


def test_the_molecular_scan_costs_energies_not_gradients(double_well):
    """Stage 2 is affordable because it needs no gradients; that is the point of scanning the path."""
    d = double_well
    pot = DoubleWellPotential(d["coords"], d["q_ref"], d["reactive"], d["pot"].c, d["pot"].s0)
    out = stqn.stqn_molecular(pot, d["symbols"], d["react"], d["prod"], None,
                              {"scan_points": 9, "g_tol": 1.0e-6, "step_tol": 1.0e-6, "max_iter": 200})
    assert out["path_energy_calls"] >= 9
    assert pot.calls["gradient"] == pot.calls["energy"] - out["path_energy_calls"]


def test_the_path_maximum_is_a_better_guess_than_the_midpoint(mb_points):
    """Stage 2 earns its energy evaluations: the maximum along the path beats the geometric midpoint."""
    minima, saddles = mb_points["minima"], mb_points["saddles"]
    react, prod, target = minima[1], minima[2], saddles[1]
    efg, _ = _mb_space()
    out = stqn.stqn_internal(efg, react, prod, None, None,
                             {"scan_points": 11, "g_tol": 1.0e-6, "step_tol": 1.0e-6, "max_iter": 200})
    midpoint = 0.5 * (np.asarray(react) + np.asarray(prod))
    assert np.linalg.norm(out["q_guess"] - target) < np.linalg.norm(midpoint - target), \
        (out["path_max_f"], out["q_guess"], midpoint, target)


# ------------------------------------------ redundancy: what a redundant coordinate set can and cannot reach
#
# These three tests exist because a real molecule found what the analytic surfaces above could not: in a
# redundant coordinate set a general target q is realized by no geometry at all, and testing the
# back-transformation on |q_target - q| instead of on its own step declared every single call a failure.

def h2co_geometries():
    """Formaldehyde and hydroxycarbene, in bohr: the H on the carbon moves to the oxygen."""
    react = np.array([[0.00, 0.00, 0.0], [1.21, 0.00, 0.0], [-0.58, 0.94, 0.0], [-0.58, -0.94, 0.0]])
    prod = np.array([[0.00, 0.00, 0.0], [1.33, 0.00, 0.0], [-0.60, 0.93, 0.0], [1.70, -0.90, 0.0]])
    return ["C", "O", "H", "H"], react * stqn.BOHR_PER_ANGSTROM, prod * stqn.BOHR_PER_ANGSTROM


def test_the_coordinate_set_is_redundant_and_the_b_matrix_says_by_how_much():
    """The premise of the two tests below, measured rather than assumed."""
    symbols, react, prod = h2co_geometries()
    coords = stqn.internal_coordinates(symbols, [react, prod])
    rank = int(np.linalg.matrix_rank(stqn.b_matrix(coords, react), tol=1.0e-8))
    assert len(coords) > rank, "this molecule needs a redundant coordinate set for the tests below to mean anything"
    assert rank == 3 * len(symbols) - 6, f"B has rank {rank}, not the 3N-6 = {3 * len(symbols) - 6} expected"


def test_the_back_transformation_converges_on_a_target_no_geometry_can_reach():
    """A point of the transit path is a general vector in a redundant space, so most of it is unreachable.

    The iteration must still converge --- on its own Cartesian step --- and the whole leftover residual must
    be the part that lies outside the row space of B, which no geometry whatsoever could have realized.
    """
    symbols, react, prod = h2co_geometries()
    coords = stqn.internal_coordinates(symbols, [react, prod])
    q_r = stqn.q_values(coords, react)
    q_p = stqn.wrap_torsions(coords, stqn.q_values(coords, prod), q_r)
    target = 0.5 * (q_r + q_p)                              # the midpoint of the transit path

    x, ok = stqn.to_cartesian(coords, target, 0.5 * (react + prod))
    assert ok, "the back-transformation did not converge on a transit-path point"

    got = stqn.wrap_torsions(coords, stqn.q_values(coords, x), target)
    leftover = float(np.abs(target - got).max())
    unreachable = stqn.unrealizable_residual(coords, target, x)
    assert leftover > 1.0e-2, ("this target turned out to be reachable, so the test no longer checks what it "
                               f"was written for (leftover {leftover:.2e})")
    assert abs(leftover - unreachable) / leftover < 1.0e-6, \
        f"of a residual of {leftover:.3e}, only {unreachable:.3e} is unreachable; the rest is a real failure"

    # the realizable part is what the iteration had to remove, and it did
    b = stqn.b_matrix(coords, x)
    dq = target - got
    realizable = float(np.abs(b @ (stqn._pseudo_inverse(b) @ dq)).max())
    assert realizable < 1.0e-9, f"{realizable:.2e} of the residual was reachable and was left behind"


def test_a_reachable_target_is_still_reached_exactly():
    """The fix must not weaken the case that does have an exact answer: the internals of a real geometry."""
    symbols, react, prod = h2co_geometries()
    coords = stqn.internal_coordinates(symbols, [react, prod])
    q_r = stqn.q_values(coords, react)
    target = stqn.wrap_torsions(coords, stqn.q_values(coords, prod), q_r)
    x, ok = stqn.to_cartesian(coords, target, react)
    assert ok
    got = stqn.wrap_torsions(coords, stqn.q_values(coords, x), target)
    assert float(np.abs(target - got).max()) < 1.0e-8
    assert stqn.unrealizable_residual(coords, target, x) < 1.0e-8


# ------------------------------------------------- carrying the path into the Cartesian coordinates of stage 3

def test_cartesian_tangent_moves_the_internals_along_the_path():
    """Independent route: step the geometry along the Cartesian tangent and difference q numerically.

    The result cannot equal the internal tangent --- a redundant set has directions no geometry can move in
    --- so what is checked is that the change in q is the realizable part of it, and nothing else.
    """
    symbols, react, prod = h2co_geometries()
    coords = stqn.internal_coordinates(symbols, [react, prod])
    q_r = stqn.q_values(coords, react)
    q_p = stqn.wrap_torsions(coords, stqn.q_values(coords, prod), q_r)
    tangent_q = q_p - q_r

    t_x = stqn.cartesian_tangent(coords, react, tangent_q)
    assert abs(float(np.linalg.norm(t_x)) - 1.0) < 1.0e-12, "the Cartesian tangent is not normalized"

    h = 1.0e-5
    xp = react + h * t_x.reshape(-1, 3)
    xm = react - h * t_x.reshape(-1, 3)
    numeric = (stqn.wrap_torsions(coords, stqn.q_values(coords, xp), q_r)
               - stqn.wrap_torsions(coords, stqn.q_values(coords, xm), q_r)) / (2.0 * h)

    b = stqn.b_matrix(coords, react)
    expected = b @ t_x                                      # dq = B dx, the definition of the B matrix
    assert float(np.abs(numeric - expected).max()) < 1.0e-6, "B dx does not match the finite difference"

    # and that direction is the realizable part of the internal tangent, up to its length
    realizable = b @ (stqn._pseudo_inverse(b) @ tangent_q)
    cosine = float(expected @ realizable) / (np.linalg.norm(expected) * np.linalg.norm(realizable))
    assert cosine > 1.0 - 1.0e-10, f"the Cartesian tangent points {math.degrees(math.acos(cosine)):.2f} deg off"


def test_cartesian_model_hessian_has_one_negative_mode_and_stiff_rigid_body_modes():
    """Exactly one negative eigenvalue, along the tangent; and translations are no longer free."""
    symbols, react, prod = h2co_geometries()
    coords = stqn.internal_coordinates(symbols, [react, prod])
    q_r = stqn.q_values(coords, react)
    q_p = stqn.wrap_torsions(coords, stqn.q_values(coords, prod), q_r)
    t_x = stqn.cartesian_tangent(coords, react, q_p - q_r)
    stiff = 0.5
    h = stqn.cartesian_model_hessian(coords, react, t_x, curvature=0.3, rigid_stiffness=stiff)

    w, v = np.linalg.eigh(h)
    assert int(np.sum(w < -1.0e-8)) == 1, w
    assert abs(abs(float(v[:, int(np.argmin(w))] @ t_x)) - 1.0) < 1.0e-8, "the negative mode is not the tangent"
    assert abs(float(t_x @ h @ t_x) + 0.3) < 1.0e-10

    # a uniform translation: flat in B' H_q B, because no internal coordinate changes under it
    trans = np.tile([1.0, 0.0, 0.0], len(symbols)) / math.sqrt(len(symbols))
    trans = trans - float(trans @ t_x) * t_x                # the tangent is where the negative curvature went
    trans /= np.linalg.norm(trans)
    b = stqn.b_matrix(coords, react)
    bare = float(trans @ (b.T @ np.diag(stqn.model_diagonal(coords)) @ b) @ trans)
    assert abs(bare) < 1.0e-12, f"a translation changes the internal model by {bare:.2e}; it should be flat"
    assert abs(float(trans @ h @ trans) - stiff) < 1.0e-6, "the translation was not stiffened to rigid_stiffness"


def test_the_trust_floor_is_lowered_below_the_step_tolerance():
    """A floor at or above step_tol pins every truncated step at the floor, so the step test can never pass.

    Callers are allowed to pass that pair, so the optimiser lowers the floor itself.  This is how a real run
    froze: 80 iterations with the gradient already converged and the step stuck at the floor.  The engine here
    reports a gradient that keeps getting worse, which is what drives the trust radius down; the claim under
    test is where the floor ends up, not any chemistry.
    """
    calls = {"n": 0}

    def efg(q):
        calls["n"] += 1
        return 0.0, np.full(2, float(calls["n"]))           # |g| rises every call, so the radius keeps halving

    out = stqn.quasi_newton_ts(efg, np.zeros(2), np.array([1.0, 0.0]), None, None,
                               {"max_iter": 40, "g_tol": 1.0e-6, "step_tol": 1.0e-3, "trust_min": 0.05})
    floor = min(h["trust"] for h in out["history"][1:])
    assert floor < 1.0e-3, f"the trust radius stopped at {floor:.1e}, at or above the step tolerance 1e-3"


def test_torsions_about_a_near_linear_angle_are_left_out():
    """A torsion needs both of its angles away from 0 and pi, or it is not defined at all.

    Its two planes degenerate, its derivatives are singular --- the singularity Blondel and Karplus's
    formulation addresses --- and its value jumps by pi for an arbitrarily small motion.  Keeping one puts a
    target on the branch cut that no geometry realizes, and on a real 21-atom cluster the back-transformation
    of the transit path then converged at no point of it.
    """
    # four atoms in a row: the angle 0-1-2 is exactly linear, so the torsion 0-1-2-3 is undefined
    symbols = ["C", "C", "C", "C"]
    straight = np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [3.0, 0.0, 0.0], [4.0, 1.0, 0.0]])
    coords = stqn.internal_coordinates(symbols, [straight * stqn.BOHR_PER_ANGSTROM])
    assert not [c for c in coords if c[0] == "tors"], \
        f"a torsion about a linear angle survived: {[c for c in coords if c[0] == 'tors']}"

    # bend the chain and the same torsion becomes well defined
    bent = np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [2.2, 1.3, 0.0], [3.2, 1.6, 0.9]])
    coords = stqn.internal_coordinates(symbols, [bent * stqn.BOHR_PER_ANGSTROM])
    assert [c for c in coords if c[0] == "tors"], "the torsion of a bent chain should be kept"

    # and the exclusion holds if any one of the geometries is the near-linear one
    both = stqn.internal_coordinates(symbols, [bent * stqn.BOHR_PER_ANGSTROM,
                                               straight * stqn.BOHR_PER_ANGSTROM])
    assert not [c for c in both if c[0] == "tors"], \
        "a coordinate undefined at one end of the path must not be in the set"


def test_the_b_matrix_of_a_kept_torsion_is_not_singular():
    """The point of the exclusion: what is left has usable derivatives."""
    symbols, react, prod = h2co_geometries()
    coords = stqn.internal_coordinates(symbols, [react, prod])
    for n, c in enumerate(coords):
        if c[0] != "tors":
            continue
        row = stqn.b_matrix(coords, react)[n]
        assert float(np.abs(row).max()) > 1.0e-6, f"{c} has a vanishing B-matrix row"
