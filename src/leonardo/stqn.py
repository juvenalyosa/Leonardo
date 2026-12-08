"""Synchronous-transit-guided quasi-Newton transition-state search: QST2 and QST3.

The method is Peng and Schlegel's (Isr. J. Chem. 1993, 33, 449), built on the synchronous transit of Halgren
and Lipscomb (Chem. Phys. Lett. 1977, 49, 225).  Schlegel's own summary of it is the specification followed
here: "a maximum is found along a path in redundant internal coordinates and then the TS is fully optimized
using Newton or quasi-Newton methods", with QST3's third structure supplying "a guess for the TS and the
curvature of the path" (Pure Appl. Chem. 2025, doi:10.1515/pac-2025-0486).

Three stages, and the first two are what separate QST2/QST3 from handing an interpolated guess to a generic
saddle-point optimiser:

  1. build the transit path in redundant internal coordinates --- linear in the path parameter for QST2,
     quadratic through the three structures for QST3;
  2. find the maximum of the energy along that path, which costs energy evaluations and no gradients;
  3. optimise to the saddle point with a quasi-Newton method, maximising along the direction the path tangent
     picks out and minimising in the rest, with a Bofill Hessian update (J. Comput. Chem. 1994, 15, 1) and a
     partitioned-RFO step (Banerjee, Adams, Simons and Shepard, J. Phys. Chem. 1985, 89, 52).

Stage 3 works in Cartesian coordinates, and the reason is worth stating: a redundant internal coordinate set
has more coordinates than the molecule has degrees of freedom, so the displacement the optimiser asks for is
in general realized by no geometry at all, and the Hessian update would then be fed a displacement its
gradients do not belong to.  The path is what needs the internal coordinates; the saddle-point search does
not.  Both the model Hessian and the path tangent are carried over into Cartesians, so stage 3 still starts
from the curvature and the direction the path chose.

How the tangent guides the search is this implementation's choice and is not part of the description above:
at every iteration the Hessian eigenvector with the largest overlap with the path tangent is the one climbed.

This module is the numpy reference.  The C++ extension in cpp/stqn/stqn.cpp implements the same algorithm
with the same outputs; leonardo.stqn_build compiles it and checks the two against each other.

Units throughout are atomic: bohr for lengths, radians for angles, hartree for energies.
"""

import math

import numpy as np

# ------------------------------------------------------------------------------------------------ constants

BOHR_PER_ANGSTROM = 1.0 / 0.52917720859

# Covalent radii in angstrom (Cordero et al., Dalton Trans. 2008, 2832), used only to decide which atom pairs
# are bonded when building the coordinate set.
COVALENT_RADII_ANG = {
    "H": 0.31, "He": 0.28, "Li": 1.28, "Be": 0.96, "B": 0.84, "C": 0.76, "N": 0.71, "O": 0.66, "F": 0.57,
    "Ne": 0.58, "Na": 1.66, "Mg": 1.41, "Al": 1.21, "Si": 1.11, "P": 1.07, "S": 1.05, "Cl": 1.02, "Ar": 1.06,
    "K": 2.03, "Ca": 1.76, "Sc": 1.70, "Ti": 1.60, "V": 1.53, "Cr": 1.39, "Mn": 1.39, "Fe": 1.32, "Co": 1.26,
    "Ni": 1.24, "Cu": 1.32, "Zn": 1.22, "Ga": 1.22, "Ge": 1.20, "As": 1.19, "Se": 1.20, "Br": 1.20,
    "Kr": 1.16, "Rb": 2.20, "Sr": 1.95, "Mo": 1.54, "Ru": 1.46, "Pd": 1.39, "Ag": 1.45, "Cd": 1.44,
    "I": 1.39, "Xe": 1.40, "Cs": 2.44, "Ba": 2.15, "Pt": 1.36, "Au": 1.36, "Hg": 1.32, "Pb": 1.46,
}

# Diagonal model Hessian in atomic units, by coordinate kind.  Only a starting point: Bofill updates it from
# the gradients actually computed, and the path tangent supplies the negative direction (see model_hessian).
MODEL_HESSIAN_AU = {"stre": 0.5, "bend": 0.2, "tors": 0.1}

# A torsion needs both of its angles away from 0 and pi to be defined at all; this is how far away.
LINEAR_BEND_CUTOFF_DEG = 15.0

DEFAULTS = {
    "scan_points": 11,          # energies spread over the transit path to bracket its maximum
    "scan_tol": 0.02,           # refine the maximum's path parameter to this
    "scan_max_energy": 40,      # cap on energy evaluations spent on stage 2
    "max_iter": 60,             # quasi-Newton iterations in stage 3
    "g_tol": 3.0e-4,            # converged when max|gradient| is below this (hartree/bohr or /radian)
    "step_tol": 1.0e-3,         # ... and the step is below this (bohr; Gaussian's displacement test is 1.8e-3)
    "trust": 0.15,              # initial trust radius
    "trust_min": 1.0e-4,        # must stay below step_tol, or a step pinned at the floor can never converge
    "trust_max": 0.5,
    "tangent_curvature": 0.2,   # magnitude of the negative curvature seeded along the path tangent
    "path_step": 0.1,           # largest step taken when walking the transit path (see stqn_molecular_numpy)
    "rigid_stiffness": 0.5,     # curvature given to the six rigid-body directions in stage 3 (see below)
    "bond_scale": 1.3,          # pair is bonded when r < scale * (r_cov_i + r_cov_j)
}


class StqnError(RuntimeError):
    """The search could not be carried out (bad input, or a stage that cannot proceed)."""


# ------------------------------------------------------------------------- redundant internal coordinates

def bond_list(symbols, xyz_bohr, scale=None):
    """Bonded pairs by covalent radii, as a sorted list of (i, j) with i < j."""
    scale = DEFAULTS["bond_scale"] if scale is None else float(scale)
    n = len(symbols)
    r = np.array([COVALENT_RADII_ANG.get(str(s).capitalize(), 1.5) for s in symbols]) * BOHR_PER_ANGSTROM
    d = np.linalg.norm(xyz_bohr[:, None, :] - xyz_bohr[None, :, :], axis=-1)
    cut = scale * (r[:, None] + r[None, :])
    return sorted((i, j) for i in range(n) for j in range(i + 1, n) if d[i, j] < cut[i, j])


def _fragments(n, bonds):
    """Connected components over the bond list, as a list of sorted atom-index lists."""
    seen, out = set(), []
    adj = {i: set() for i in range(n)}
    for i, j in bonds:
        adj[i].add(j)
        adj[j].add(i)
    for start in range(n):
        if start in seen:
            continue
        stack, comp = [start], []
        seen.add(start)
        while stack:
            a = stack.pop()
            comp.append(a)
            for b in adj[a] - seen:
                seen.add(b)
                stack.append(b)
        out.append(sorted(comp))
    return out


def connect_fragments(bonds, xyz_bohr, n):
    """Add the shortest link between each pair of disconnected fragments.

    A reaction between two molecules starts with them apart, and an internal-coordinate set that does not span
    the whole system cannot describe them approaching each other.
    """
    bonds = list(bonds)
    while True:
        frags = _fragments(n, bonds)
        if len(frags) < 2:
            return sorted(set(bonds))
        a, b = frags[0], [k for f in frags[1:] for k in f]
        d = np.linalg.norm(xyz_bohr[a][:, None, :] - xyz_bohr[b][None, :, :], axis=-1)
        i, j = np.unravel_index(int(np.argmin(d)), d.shape)
        bonds.append(tuple(sorted((a[i], b[j]))))


def internal_coordinates(symbols, geometries, scale=None, linear_cutoff_deg=None):
    """The redundant internal coordinate set for a reaction: stretches, bends and torsions.

    The bond list is the *union* over the geometries given, because a reaction makes and breaks bonds and a
    coordinate set taken from one endpoint alone cannot describe the other.  Returns a list of tuples
    ("stre", i, j), ("bend", i, j, k) with j central, or ("tors", i, j, k, l).
    """
    n = len(symbols)
    if n < 2:
        raise StqnError("a transit path needs at least two atoms")
    bonds = set()
    for xyz in geometries:
        bonds |= set(connect_fragments(bond_list(symbols, xyz, scale), xyz, n))
    bonds = sorted(bonds)

    adj = {i: set() for i in range(n)}
    for i, j in bonds:
        adj[i].add(j)
        adj[j].add(i)

    coords = [("stre", i, j) for i, j in bonds]
    bends = []
    for j in range(n):                                     # j is the central atom
        nb = sorted(adj[j])
        for a in range(len(nb)):
            for b in range(a + 1, len(nb)):
                bends.append(("bend", nb[a], j, nb[b]))
    coords += bends

    # A torsion i-j-k-l for every bond j-k with neighbours on both ends, except where one of its defining
    # angles is near linear in any of the geometries.  There the torsion is not defined --- the two planes
    # whose angle it measures degenerate --- its derivatives are singular, which is the singularity Blondel
    # and Karplus's formulation is about, and its value jumps by pi for an arbitrarily small motion.  Keeping
    # such a coordinate puts a target on the branch cut that no geometry realizes: on the 21-atom cluster, 18
    # of 100 torsions were defined about an angle within 15 degrees of linear and the back-transformation of
    # the transit path did not converge at any point of it.
    cutoff = math.radians(float(LINEAR_BEND_CUTOFF_DEG if linear_cutoff_deg is None else linear_cutoff_deg))
    tors = []
    for j, k in bonds:
        for i in sorted(adj[j] - {k}):
            for l in sorted(adj[k] - {j}):
                if i == l:
                    continue
                if all(_bend_is_usable(xyz, i, j, k, cutoff) and _bend_is_usable(xyz, j, k, l, cutoff)
                       for xyz in geometries):
                    tors.append(("tors", i, j, k, l))
    coords += tors
    return coords


def _bend_is_usable(xyz, i, j, k, cutoff):
    """Whether the angle i-j-k is far enough from 0 and pi for a torsion about j-k to be defined."""
    a = _bend(np.asarray(xyz, dtype=float).reshape(-1, 3), i, j, k)
    return cutoff < a < math.pi - cutoff


def _stre(x, i, j):
    d = x[i] - x[j]
    return float(np.linalg.norm(d))


def _bend(x, i, j, k):
    u, v = x[i] - x[j], x[k] - x[j]
    cu, cv = u / np.linalg.norm(u), v / np.linalg.norm(v)
    return float(math.acos(max(-1.0, min(1.0, float(np.dot(cu, cv))))))


def _tors(x, i, j, k, l):
    f, g, h = x[i] - x[j], x[j] - x[k], x[l] - x[k]
    a, b = np.cross(f, g), np.cross(h, g)
    na, nb, ng = np.linalg.norm(a), np.linalg.norm(b), np.linalg.norm(g)
    if na < 1.0e-10 or nb < 1.0e-10:
        return 0.0                                          # collinear: the torsion is undefined, treat as 0
    cos = float(np.dot(a, b)) / (na * nb)
    sin = float(np.dot(np.cross(b, a), g)) / (na * nb * ng)
    return float(math.atan2(sin, max(-1.0, min(1.0, cos))))


def q_values(coords, xyz_bohr):
    """The internal coordinate vector at a geometry."""
    x = np.asarray(xyz_bohr, dtype=float)
    out = np.empty(len(coords))
    for n, c in enumerate(coords):
        out[n] = _stre(x, *c[1:]) if c[0] == "stre" else _bend(x, *c[1:]) if c[0] == "bend" else _tors(x, *c[1:])
    return out


def b_matrix(coords, xyz_bohr):
    """The Wilson B matrix, dq/dx, with shape (len(coords), 3 * natom)."""
    x = np.asarray(xyz_bohr, dtype=float)
    n = len(x)
    b = np.zeros((len(coords), 3 * n))
    for row, c in enumerate(coords):
        kind = c[0]
        if kind == "stre":
            i, j = c[1], c[2]
            u = x[i] - x[j]
            u = u / np.linalg.norm(u)
            b[row, 3 * i:3 * i + 3] = u
            b[row, 3 * j:3 * j + 3] = -u
        elif kind == "bend":
            i, j, k = c[1], c[2], c[3]
            u, v = x[i] - x[j], x[k] - x[j]
            ru, rv = np.linalg.norm(u), np.linalg.norm(v)
            cu, cv = u / ru, v / rv
            cos = max(-1.0, min(1.0, float(np.dot(cu, cv))))
            sin = math.sqrt(max(1.0e-20, 1.0 - cos * cos))
            di = (cos * cu - cv) / (ru * sin)
            dk = (cos * cv - cu) / (rv * sin)
            b[row, 3 * i:3 * i + 3] = di
            b[row, 3 * k:3 * k + 3] = dk
            b[row, 3 * j:3 * j + 3] = -(di + dk)
        else:
            i, j, k, l = c[1], c[2], c[3], c[4]
            f, g, h = x[i] - x[j], x[j] - x[k], x[l] - x[k]
            a, bb = np.cross(f, g), np.cross(h, g)
            na2, nb2 = float(np.dot(a, a)), float(np.dot(bb, bb))
            ng = np.linalg.norm(g)
            if na2 < 1.0e-14 or nb2 < 1.0e-14 or ng < 1.0e-10:
                continue                                    # undefined here; leave the row at zero
            # Blondel and Karplus, J. Comput. Chem. 1996, 17, 1132
            dF = -(ng / na2) * a
            dH = (ng / nb2) * bb
            dG = (float(np.dot(f, g)) / (ng * na2)) * a - (float(np.dot(h, g)) / (ng * nb2)) * bb
            b[row, 3 * i:3 * i + 3] = dF
            b[row, 3 * j:3 * j + 3] = -dF + dG
            b[row, 3 * k:3 * k + 3] = -dG - dH
            b[row, 3 * l:3 * l + 3] = dH
    return b


def _pseudo_inverse(b, rcond=1.0e-8):
    """The Moore-Penrose pseudo-inverse of the B matrix, formed as B+ = (B' B)+ B'.

    Every use of this in the method is the combination B' G- with G = B B', and B' (B B')+ is exactly B+, so
    the two forms give the same numbers.  Going through B' B is the cheaper route: B has one row per internal
    coordinate and one column per Cartesian coordinate, and a redundant set has far more rows than columns
    --- 185 against 63 on a 21-atom cluster --- so the eigendecomposition is of the small matrix.  The
    nonzero eigenvalues of B' B are those of B B', so the cutoff below keeps exactly the same subspace.
    """
    b = np.asarray(b, dtype=float)
    g = b.T @ b
    w, v = np.linalg.eigh(g)
    keep = w > rcond * max(1.0, float(w.max()))
    inv = np.zeros_like(w)
    inv[keep] = 1.0 / w[keep]
    return ((v * inv) @ v.T) @ b.T


def wrap_torsions(coords, q, reference):
    """Shift torsions by multiples of 2*pi so each is as close as possible to the reference value.

    Without this the transit path can take a torsion the long way round, through geometries that have nothing
    to do with the reaction.
    """
    q = np.array(q, dtype=float)
    for n, c in enumerate(coords):
        if c[0] == "tors":
            q[n] -= 2.0 * math.pi * round((q[n] - reference[n]) / (2.0 * math.pi))
    return q


def to_cartesian(coords, q_target, xyz_start, max_iter=50, tol=1.0e-10):
    """Back-transform internal coordinates to Cartesians, iterating from xyz_start.

    The map from internals to Cartesians is not linear, so this is the standard iteration: take the linear
    step B' G- dq, recompute q, repeat.  The convergence test is on the Cartesian displacement and not on
    |q_target - q|, because a redundant coordinate set has more coordinates than the molecule has degrees of
    freedom and a general q_target is realized by no geometry at all: that part of dq lies outside the row
    space of B, the step B' G- dq is blind to it by construction, and the residual never reaches zero.  What
    the iteration does reach is the geometry whose internal coordinates are the closest realizable ones.
    `unrealizable_residual` measures what was left over.  Returns (xyz, ok).
    """
    x = np.array(xyz_start, dtype=float).reshape(-1, 3)
    for _ in range(int(max_iter)):
        dq = q_target - wrap_torsions(coords, q_values(coords, x), q_target)
        # B is rebuilt every step: holding it fixed at the starting geometry, which some descriptions of this
        # iteration allow for small displacements, does not converge for the displacements a transit path
        # takes (measured: it stops 2.5e-2 bohr short on a 21-atom cluster and reports failure).
        dx = _pseudo_inverse(b_matrix(coords, x)) @ dq
        step = float(np.abs(dx).max())
        if step > 0.5:                                      # keep the linear step inside its validity
            dx *= 0.5 / step
            step = 0.5
        x = x + dx.reshape(-1, 3)
        if not np.all(np.isfinite(x)):
            return np.array(xyz_start, dtype=float).reshape(-1, 3), False
        if step < tol:
            return x, True
    return x, False


def unrealizable_residual(coords, q_target, xyz):
    """How much of q_target no geometry can reach, measured at `xyz`: max|(I - P) (q_target - q(xyz))|.

    P = B B' G- projects onto the realizable displacements.  A value far above zero is not an error, it is
    the redundancy of the coordinate set; the back-transformation is converged when its own step is.
    """
    x = np.asarray(xyz, dtype=float).reshape(-1, 3)
    b = b_matrix(coords, x)
    dq = np.asarray(q_target, dtype=float) - wrap_torsions(coords, q_values(coords, x), q_target)
    return float(np.abs(dq - b @ (_pseudo_inverse(b) @ dq)).max())


# ------------------------------------------------------------------------------------- the transit path

class TransitPath:
    """The synchronous transit path, as a function of a path parameter f in [0, 1].

    Linear in f between the two endpoints (QST2); with a third structure, the quadratic through all three
    (QST3), which is where the path gets its curvature.  Both are "synchronous" in that every coordinate moves
    together as one parameter advances, which is what the name means and what interpolating Cartesians is not.
    """

    def __init__(self, q_react, q_prod, q_ts=None, f_ts=None):
        self.q_r = np.array(q_react, dtype=float)
        self.q_p = np.array(q_prod, dtype=float)
        self.q_t = None if q_ts is None else np.array(q_ts, dtype=float)
        self.quadratic = self.q_t is not None
        if not self.quadratic:
            self.f_t = None
            return
        if f_ts is None:
            # place the third structure along the path by how far it actually sits between the endpoints
            a = float(np.linalg.norm(self.q_t - self.q_r))
            b = float(np.linalg.norm(self.q_p - self.q_t))
            f_ts = 0.5 if (a + b) < 1.0e-12 else a / (a + b)
        self.f_t = float(min(0.9, max(0.1, float(f_ts))))

    def __call__(self, f):
        """The internal coordinates at path parameter f."""
        f = float(f)
        if not self.quadratic:
            return (1.0 - f) * self.q_r + f * self.q_p
        # the quadratic through q_r at 0, q_t at f_t and q_p at 1, in Lagrange form
        t = self.f_t
        lr = (f - t) * (f - 1.0) / (t * 1.0)
        lt = f * (f - 1.0) / (t * (t - 1.0))
        lp = f * (f - t) / (1.0 * (1.0 - t))
        return lr * self.q_r + lt * self.q_t + lp * self.q_p

    def tangent(self, f):
        """dq/df, the direction the path is travelling at f."""
        f = float(f)
        if not self.quadratic:
            return self.q_p - self.q_r
        t = self.f_t
        dlr = (2.0 * f - t - 1.0) / t
        dlt = (2.0 * f - 1.0) / (t * (t - 1.0))
        dlp = (2.0 * f - t) / (1.0 - t)
        return dlr * self.q_r + dlt * self.q_t + dlp * self.q_p


def path_maximum(energy_of_f, n_scan=None, tol=None, max_calls=None):
    """Stage 2: locate the maximum of the energy along the transit path.

    A coarse scan brackets the maximum, then successive parabolic interpolation refines it.  Running out of
    the energy budget is not an error --- the best point found so far is still the best guess available, and
    throwing it away would waste the engine calls already spent --- so it is reported in the result instead.

    Returns {"f", "energy", "samples", "budget_exhausted", "refined"}, where samples is the list of
    (f, energy) in the order they were computed.
    """
    n_scan = DEFAULTS["scan_points"] if n_scan is None else int(n_scan)
    tol = DEFAULTS["scan_tol"] if tol is None else float(tol)
    max_calls = DEFAULTS["scan_max_energy"] if max_calls is None else int(max_calls)
    if n_scan < 3:
        raise StqnError("the scan along the path needs at least three points")
    if max_calls < n_scan:
        raise StqnError(f"the energy budget ({max_calls}) is below the {n_scan} points of the initial scan")

    samples, cache, spent = [], {}, {"exhausted": False}

    class _Budget(Exception):
        pass

    def e(f):
        f = round(float(f), 10)
        if f not in cache:
            if len(samples) >= max_calls:
                spent["exhausted"] = True
                raise _Budget()
            cache[f] = float(energy_of_f(f))
            samples.append((f, cache[f]))
        return cache[f]

    # the endpoints are minima of the reaction, so scan strictly between them
    grid = [(i + 1.0) / (n_scan + 1.0) for i in range(n_scan)]
    values = [e(f) for f in grid]
    k = int(np.argmax(values))
    lo = grid[k - 1] if k > 0 else 0.0
    hi = grid[k + 1] if k < len(grid) - 1 else 1.0
    mid = grid[k]

    refined = True
    try:
        while (hi - lo) > tol:
            # parabola through (lo, mid, hi); fall back to bisecting the wider half when it is not usable
            fl, fm, fh = lo, mid, hi
            el, em, eh = (e(fl) if fl > 0.0 else -np.inf), e(fm), (e(fh) if fh < 1.0 else -np.inf)
            denom = (fl - fm) * (fl - fh) * (fm - fh)
            trial = None
            if np.isfinite(el) and np.isfinite(eh) and abs(denom) > 1.0e-14:
                a = (fh * (em - el) + fm * (el - eh) + fl * (eh - em)) / denom
                b = (fh * fh * (el - em) + fm * fm * (eh - el) + fl * fl * (em - eh)) / denom
                if a < 0.0:                                 # a downward parabola has a maximum
                    trial = -b / (2.0 * a)
            if trial is None or not (lo + 0.05 * (hi - lo) < trial < hi - 0.05 * (hi - lo)):
                trial = 0.5 * (lo + mid) if (mid - lo) > (hi - mid) else 0.5 * (mid + hi)
            et = e(trial)
            if et > em:
                lo, mid, hi = (lo, trial, mid) if trial < mid else (mid, trial, hi)
            else:
                lo, hi = (trial, hi) if trial < mid else (lo, trial)
            if hi - lo < 1.0e-6:
                break
    except _Budget:
        refined = False

    best = max(cache.items(), key=lambda kv: kv[1])
    return {"f": float(best[0]), "energy": float(best[1]), "samples": samples,
            "budget_exhausted": bool(spent["exhausted"]), "refined": bool(refined)}


# ------------------------------------------------------------------- stage 3: transit-guided quasi-Newton

def tangent_curvature_hessian(h, tangent, curvature=None):
    """Put a single negative curvature along `tangent` in an otherwise positive model Hessian `h`.

    This is where QST3's "curvature of the path" enters.  The result has exactly one negative eigenvalue and
    its eigenvector is the tangent, so the first quasi-Newton step already climbs the right direction without
    anyone computing a Hessian.
    """
    curvature = DEFAULTS["tangent_curvature"] if curvature is None else float(curvature)
    h = np.array(h, dtype=float)
    t = np.array(tangent, dtype=float)
    nt = float(np.linalg.norm(t))
    if nt < 1.0e-12:
        return h
    t = t / nt
    # Project the model out of the tangent direction and put -curvature there instead, so that t is exactly
    # the eigenvector of the one negative eigenvalue.  Subtracting (t'Ht + curvature) t t' from the model
    # would give the right curvature along t but would not make t an eigenvector unless the model happened to
    # be uniform, and the whole point is to hand the first step the direction the path chose.
    p = np.eye(len(t)) - np.outer(t, t)
    return p @ h @ p - abs(curvature) * np.outer(t, t)


def model_hessian(coords, tangent, curvature=None):
    """The diagonal model Hessian in internal coordinates, with the tangent carrying the negative curvature."""
    d = np.array([MODEL_HESSIAN_AU[c[0]] for c in coords], dtype=float) if coords is not None else None
    if d is None:
        d = np.full(len(tangent), 0.5)
    return tangent_curvature_hessian(np.diag(d), tangent, curvature)


def cartesian_tangent(coords, xyz, tangent_q):
    """The Cartesian displacement that realizes the internal-coordinate direction `tangent_q` at `xyz`.

    B' G- is the same generalized step the back-transformation takes, so the part of the path tangent that no
    geometry can follow drops out here exactly as it does there.
    """
    b = b_matrix(coords, np.asarray(xyz, dtype=float).reshape(-1, 3))
    t = _pseudo_inverse(b) @ np.asarray(tangent_q, dtype=float)
    n = float(np.linalg.norm(t))
    return t / n if n > 1.0e-12 else t


def cartesian_model_hessian(coords, xyz, tangent_x, curvature=None, rigid_stiffness=None):
    """The model Hessian for the Cartesian stage-3 optimisation, carried over from the internal model.

    H_x = B' H_q B is the usual transformation with the second-derivative term dropped.  It leaves the six
    rigid-body directions at exactly zero, where the energy is flat and the gradient is zero; they are
    stiffened so that the optimiser cannot spend its trust radius translating or rotating the molecule.  No
    physical direction is touched: the stiffening is added only on the orthogonal complement of B's row
    space, which is where the rigid-body motions live.
    """
    stiff = DEFAULTS["rigid_stiffness"] if rigid_stiffness is None else float(rigid_stiffness)
    x = np.asarray(xyz, dtype=float).reshape(-1, 3)
    b = b_matrix(coords, x)
    h_q = np.diag(np.array([MODEL_HESSIAN_AU[c[0]] for c in coords], dtype=float))
    p = _pseudo_inverse(b) @ b                              # projector onto the realizable displacements
    h_x = b.T @ h_q @ b + abs(stiff) * (np.eye(x.size) - p)
    return tangent_curvature_hessian(h_x, tangent_x, curvature)


def bofill_update(h, dq, dg):
    """Bofill's Hessian update, (1 - phi) * Murtagh-Sargent + phi * Powell.

    J. M. Bofill, J. Comput. Chem. 1994, 15, 1.  The update that keeps a negative eigenvalue, which is why a
    transition-state search cannot use BFGS.
    """
    dq = np.asarray(dq, dtype=float)
    dg = np.asarray(dg, dtype=float)
    z = dg - h @ dq
    qz = float(dq @ z)
    zz = float(z @ z)
    qq = float(dq @ dq)
    if qq < 1.0e-14 or zz < 1.0e-18 or abs(qz) < 1.0e-14:
        return np.array(h, dtype=float)
    phi = 1.0 - qz * qz / (qq * zz)
    phi = 0.0 if phi < 0.0 else 1.0 if phi > 1.0 else phi
    ms = np.outer(z, z) / qz
    powell = -(qz / (qq * qq)) * np.outer(dq, dq) + (np.outer(z, dq) + np.outer(dq, z)) / qq
    return h + (1.0 - phi) * ms + phi * powell


def prfo_step(h, g, mode, trust):
    """A partitioned-RFO step: uphill along one Hessian mode, downhill in the rest.

    Banerjee, Adams, Simons and Shepard, J. Phys. Chem. 1985, 89, 52.  `mode` is the index of the eigenvector
    to maximise along, which the caller picks by overlap with the path tangent.  Returns the step.
    """
    w, v = np.linalg.eigh(h)
    gt = v.T @ np.asarray(g, dtype=float)
    n = len(w)
    mode = int(max(0, min(n - 1, mode)))
    delta = np.zeros(n)

    # the maximised mode: the larger root of [[w_t, g_t], [g_t, 0]]
    a, b = w[mode], gt[mode]
    nu = 0.5 * (a + math.sqrt(a * a + 4.0 * b * b))
    if abs(a - nu) > 1.0e-12:
        delta[mode] = -b / (a - nu)
    elif a <= 0.0:
        delta[mode] = 0.0                                   # already at the top along this mode
    else:
        delta[mode] = 0.1                                   # a minimum along the mode we must climb: nudge

    # the minimised block: the lowest eigenvalue of the augmented matrix over the other modes
    rest = [i for i in range(n) if i != mode]
    if rest:
        m = np.zeros((len(rest) + 1, len(rest) + 1))
        m[:-1, :-1] = np.diag(w[rest])
        m[:-1, -1] = m[-1, :-1] = gt[rest]
        nu_min = float(np.linalg.eigvalsh(m)[0])
        for p, i in enumerate(rest):
            den = w[i] - nu_min
            delta[i] = -gt[i] / den if abs(den) > 1.0e-12 else 0.0

    step = v @ delta
    norm = float(np.linalg.norm(step))
    if norm > trust > 0.0:
        step *= trust / norm
    return step


def quasi_newton_ts(efg, q0, tangent, coords=None, hessian0=None, options=None):
    """Stage 3: optimise to the saddle point from the path maximum.

    `efg(q) -> (energy, gradient)` works in the same coordinates as q0.  `tangent` is the path tangent at the
    maximum: it seeds the negative curvature and, at every iteration, picks which Hessian mode to climb, so
    the search stays on the reaction the path described instead of wandering to another saddle point.
    """
    o = dict(DEFAULTS, **(options or {}))
    q = np.array(q0, dtype=float)
    t = np.array(tangent, dtype=float)
    nt = float(np.linalg.norm(t))
    t = t / nt if nt > 1.0e-12 else np.zeros_like(t)
    h = model_hessian(coords, t, o["tangent_curvature"]) if hessian0 is None else np.array(hessian0, dtype=float)
    trust = float(o["trust"])
    # The trust radius truncates the step, so a floor at or above step_tol makes the convergence test
    # unreachable: once the radius bottoms out, every step is exactly the floor.  Keep the floor below it.
    trust_min = min(float(o["trust_min"]), 0.5 * float(o["step_tol"]))

    e, g = efg(q)
    e, g = float(e), np.array(g, dtype=float)
    history = [{"iter": 0, "energy": e, "max_grad": float(np.abs(g).max()), "step": 0.0, "trust": trust}]

    for it in range(1, int(o["max_iter"]) + 1):
        w, v = np.linalg.eigh(h)
        # climb the mode that most resembles the direction the path was travelling
        overlaps = np.abs(v.T @ t) if nt > 1.0e-12 else None
        mode = int(np.argmax(overlaps)) if overlaps is not None else int(np.argmin(w))
        step = prfo_step(h, g, mode, trust)

        q_new = q + step
        e_new, g_new = efg(q_new)
        e_new, g_new = float(e_new), np.array(g_new, dtype=float)

        # The trust radius follows how well the quadratic model predicted the energy change, which is the
        # only merit function available to a saddle-point search: the energy is not minimised, and neither is
        # the gradient --- on the way from the path maximum to the saddle point max|g| can rise for many
        # steps while the step is perfectly good, and shrinking the radius whenever it does throttles the
        # search to a crawl without ever stopping it.
        predicted = float(g @ step + 0.5 * step @ h @ step)
        ratio = (e_new - e) / predicted if abs(predicted) > 1.0e-14 else 1.0
        if 0.75 <= ratio <= 1.33:
            trust = min(o["trust_max"], trust * 1.3)
        elif ratio < 0.25 or ratio > 4.0:
            trust = max(trust_min, trust * 0.5)

        h = bofill_update(h, step, g_new - g)
        q, e, g = q_new, e_new, g_new
        gmax, smax = float(np.abs(g).max()), float(np.linalg.norm(step))
        history.append({"iter": it, "energy": e, "max_grad": gmax, "step": smax, "trust": trust})

        if gmax < o["g_tol"] and smax < o["step_tol"]:
            w = np.linalg.eigvalsh(h)
            return {"converged": True, "q": q, "energy": e, "gradient": g, "hessian": h,
                    "n_negative": int(np.sum(w < -1.0e-6)), "iterations": it, "history": history}

    w = np.linalg.eigvalsh(h)
    return {"converged": False, "q": q, "energy": e, "gradient": g, "hessian": h,
            "n_negative": int(np.sum(w < -1.0e-6)), "iterations": int(o["max_iter"]), "history": history}


# ----------------------------------------------------------------------------------------- the whole method

def kabsch_align(mobile, reference):
    """Rotate and translate `mobile` onto `reference` by least squares; atom order must already match."""
    a = np.array(mobile, dtype=float)
    b = np.array(reference, dtype=float)
    ca, cb = a.mean(axis=0), b.mean(axis=0)
    u, _, vt = np.linalg.svd((a - ca).T @ (b - cb))
    d = np.sign(np.linalg.det(u @ vt))
    s = np.diag([1.0, 1.0, d])
    return (a - ca) @ (u @ s @ vt) + cb


COORD_KINDS = {"stre": 0, "bend": 1, "tors": 2}


def coords_to_array(coords):
    """The coordinate set as an (n, 5) int array of [kind, a, b, c, d], which is what the extension takes."""
    out = np.full((len(coords), 5), -1, dtype=np.int32)
    for n, c in enumerate(coords):
        out[n, 0] = COORD_KINDS[c[0]]
        out[n, 1:1 + len(c) - 1] = c[1:]
    return out


def model_diagonal(coords):
    """The diagonal of the model Hessian, one entry per coordinate."""
    return np.array([MODEL_HESSIAN_AU[c[0]] for c in coords], dtype=float)


def _extension():
    """The C++ core: leonardo/_stqn, where python -m leonardo.stqn_build puts it."""
    try:
        from . import _stqn

        return _stqn
    except ImportError:
        return None


def have_extension():
    return _extension() is not None


def stqn_molecular(efg_xyz, symbols, react_xyz, prod_xyz, ts_xyz=None, options=None, force_numpy=False):
    """QST2/QST3 on a molecule (C++ core when built, numpy otherwise).

    `efg_xyz(xyz_bohr, need_gradient) -> (energy, cartesian_gradient_or_None)` is the engine.  The atom order
    must be the same in every geometry given.
    """
    if not force_numpy:
        ext = _extension()
        if ext is not None:
            return _stqn_molecular_extension(ext, efg_xyz, symbols, react_xyz, prod_xyz, ts_xyz, options)
    return stqn_molecular_numpy(efg_xyz, symbols, react_xyz, prod_xyz, ts_xyz, options)


def _stqn_molecular_extension(ext, efg_xyz, symbols, react_xyz, prod_xyz, ts_xyz, options):
    """Run the C++ core.  The coordinate set is still built here, so both routes use the same one."""
    o = dict(DEFAULTS, **(options or {}))
    symbols = [str(s) for s in symbols]
    react = np.ascontiguousarray(np.asarray(react_xyz, dtype=float).reshape(-1, 3))
    prod = np.ascontiguousarray(kabsch_align(np.asarray(prod_xyz, dtype=float).reshape(-1, 3), react))
    geoms = [react, prod]
    ts = None
    if ts_xyz is not None:
        ts = np.ascontiguousarray(kabsch_align(np.asarray(ts_xyz, dtype=float).reshape(-1, 3), react))
        geoms.append(ts)
    if any(len(g) != len(react) for g in geoms) or len(symbols) != len(react):
        raise StqnError("the geometries and the symbol list must all have the same number of atoms")

    coords = internal_coordinates(symbols, geoms, o["bond_scale"])
    out = ext.stqn_molecular(efg_xyz, coords_to_array(coords), react, prod, ts, model_diagonal(coords),
                             {k: v for k, v in o.items() if k != "bond_scale"})
    out = dict(out)
    out["coords"] = coords
    out["xyz_react"] = react
    out["xyz_prod"] = prod
    out["engine"] = "cpp"
    return out


def stqn_molecular_numpy(efg_xyz, symbols, react_xyz, prod_xyz, ts_xyz=None, options=None):
    """Numpy reference of the C++ stqn_molecular (same algorithm, same outputs).

    `efg_xyz(xyz_bohr, need_gradient) -> (energy, cartesian_gradient_or_None)` is the engine.  The atom order
    must be the same in every geometry given.

    Stages 1 and 2 --- the transit path and the maximum of the energy along it --- are in redundant internal
    coordinates, which is what the method is.  Stage 3 optimises in Cartesian coordinates instead: the path
    is what needs the internal coordinates, the saddle-point search does not, and in a redundant set the step
    the optimiser asks for is in general realized by no geometry at all (see to_cartesian), which would hand
    the Bofill update a displacement the gradients do not belong to.  Cartesian coordinates have no
    redundancy.  The model Hessian and the path tangent are both carried over into them, so stage 3 still
    starts from the curvature and the direction the path chose.
    """
    o = dict(DEFAULTS, **(options or {}))
    symbols = [str(s) for s in symbols]
    react = np.array(react_xyz, dtype=float).reshape(-1, 3)
    prod = kabsch_align(np.array(prod_xyz, dtype=float).reshape(-1, 3), react)
    geoms = [react, prod]
    ts = None
    if ts_xyz is not None:
        ts = kabsch_align(np.array(ts_xyz, dtype=float).reshape(-1, 3), react)
        geoms.append(ts)
    if any(len(g) != len(react) for g in geoms) or len(symbols) != len(react):
        raise StqnError("the geometries and the symbol list must all have the same number of atoms")

    coords = internal_coordinates(symbols, geoms, o["bond_scale"])
    q_r = q_values(coords, react)
    q_p = wrap_torsions(coords, q_values(coords, prod), q_r)
    q_t = None if ts is None else wrap_torsions(coords, q_values(coords, ts), q_r)

    # --- stages 1 and 2: the transit path in internals, and the maximum of the energy along it
    path = TransitPath(q_r, q_p, q_t)
    state = {"failures": 0, "residual": 0.0}

    # Realizing a point of the path is not a one-to-one map.  In a redundant coordinate set most of a path
    # point is unrealizable, the back-transformation converges to whichever geometry its start was nearest,
    # and on a 21-atom cluster the same path point came out 74 kcal/mol apart depending on where the
    # iteration started.  Picking the start by closeness in q, as this used to, therefore made the energy
    # along the path depend on the order the points happened to be asked for, and the maximum the scan
    # reported was an artefact of that order.
    #
    # So the path is walked forward from the reactant, in steps of at most `path_step`, and every point
    # realized on the way is kept.  A request for f continues from the nearest point at or below it, which is
    # always reached by the same forward walk, so the geometry of a given f does not depend on the order the
    # energies were asked for.  The cost does not grow: in the scan's own increasing order each point is one
    # step past the last, and the refinement's points fall inside a bracket already walked.
    realized = [(0.0, react)]

    def _realize(f):
        """The geometry of path point f, continued forward from the nearest point already realized."""
        f = float(min(max(float(f), 0.0), 1.0))
        base = 0
        for k in range(len(realized)):
            if realized[k][0] <= f + 1.0e-12:
                base = k
        f0, x = realized[base]
        if abs(f - f0) < 1.0e-12:
            return x
        n_steps = max(1, int(math.ceil(abs(f - f0) / max(1.0e-6, o["path_step"]))))
        for s in range(1, n_steps + 1):
            fs = f0 + (f - f0) * s / n_steps
            x, ok = to_cartesian(coords, path(fs), x)
            if not ok:
                state["failures"] += 1
            pos = len(realized)
            for k in range(len(realized)):
                if realized[k][0] > fs:
                    pos = k
                    break
            realized.insert(pos, (fs, x))
        return x

    scan = path_maximum(lambda f: float(efg_xyz(_realize(f), False)[0]),
                        o["scan_points"], o["scan_tol"], o["scan_max_energy"])

    # --- stage 3: the saddle point, in Cartesian coordinates, from the direction and curvature of the path
    x_guess = _realize(scan["f"])
    # measured once, at the point handed to stage 3: forming it costs a pseudo-inverse
    state["residual"] = unrealizable_residual(coords, path(scan["f"]), x_guess)
    tangent_q = path.tangent(scan["f"])
    tangent_x = cartesian_tangent(coords, x_guess, tangent_q)
    h_x = cartesian_model_hessian(coords, x_guess, tangent_x, o["tangent_curvature"], o["rigid_stiffness"])

    def efg_x(x_flat):
        e, g = efg_xyz(np.asarray(x_flat, dtype=float).reshape(-1, 3), True)
        return float(e), np.asarray(g, dtype=float).reshape(-1)

    opt = quasi_newton_ts(efg_x, np.asarray(x_guess, dtype=float).reshape(-1), tangent_x, None, h_x, o)
    xyz = np.asarray(opt.pop("q"), dtype=float).reshape(-1, 3)
    opt.update({"mode": "qst3" if path.quadratic else "qst2",
                "path_f_ts": path.f_t,
                "path_max_f": scan["f"],
                "path_max_energy": scan["energy"],
                "path_samples": scan["samples"],
                "path_energy_calls": len(scan["samples"]),
                "path_budget_exhausted": scan["budget_exhausted"],
                "path_refined": scan["refined"],
                "coords": coords, "xyz": xyz, "xyz_ok": True,
                "q": q_values(coords, xyz), "q_guess": q_values(coords, x_guess),
                "xyz_guess": x_guess, "tangent": tangent_x, "tangent_internal": tangent_q,
                "back_transform_failures": int(state["failures"]),
                "unrealizable_residual": float(state["residual"]),
                "path_points_realized": int(len(realized)),
                "q_react": q_r, "q_prod": q_p, "q_ts_guess": q_t,
                "xyz_react": react, "xyz_prod": prod, "engine": "numpy"})
    return opt


def stqn_internal(efg_q, q_react, q_prod, q_ts=None, coords=None, options=None):
    """QST2/QST3 in whatever coordinates the caller works in: path, maximum along it, then the saddle point.

    `efg_q(q, need_gradient) -> (energy, gradient_or_None)`.  Stage 2 asks for energies only, which is what
    makes it affordable.  Returns a dict with the transit scan and the optimisation.
    """
    o = dict(DEFAULTS, **(options or {}))
    path = TransitPath(q_react, q_prod, q_ts)

    def energy_of_f(f):
        return efg_q(path(f), False)[0]

    scan = path_maximum(energy_of_f, o["scan_points"], o["scan_tol"], o["scan_max_energy"])

    q_guess = path(scan["f"])
    tangent = path.tangent(scan["f"])
    opt = quasi_newton_ts(lambda q: efg_q(q, True), q_guess, tangent, coords, None, o)
    opt.update({"mode": "qst3" if path.quadratic else "qst2",
                "path_f_ts": path.f_t,
                "path_max_f": scan["f"],
                "path_max_energy": scan["energy"],
                "path_samples": scan["samples"],
                "path_energy_calls": len(scan["samples"]),
                "path_budget_exhausted": scan["budget_exhausted"],
                "path_refined": scan["refined"],
                "q_guess": q_guess,
                "tangent": tangent})
    return opt
