// Leonardo STQN: the synchronous-transit-guided quasi-Newton transition-state search, QST2 and QST3.
//
// Peng and Schlegel, Isr. J. Chem. 1993, 33, 449, on the synchronous transit of Halgren and Lipscomb,
// Chem. Phys. Lett. 1977, 49, 225.  Three stages:
//   1. the transit path in redundant internal coordinates, linear in the path parameter (QST2) or the
//      quadratic through the three structures (QST3);
//   2. the maximum of the energy along that path, which costs energy evaluations and is the stage that
//      distinguishes the method from handing an interpolated guess to a generic saddle-point optimiser;
//   3. a quasi-Newton walk to the saddle point, climbing the Hessian mode that most resembles the path
//      tangent and descending the rest, with Bofill's Hessian update (J. Comput. Chem. 1994, 15, 1) and a
//      partitioned-RFO step (Banerjee, Adams, Simons and Shepard, J. Phys. Chem. 1985, 89, 52).
//
// Same algorithm as the numpy reference in leonardo/stqn.py (leonardo.stqn_build compares them).  The
// coordinate set itself is built in Python and passed in, so both routes work on the same coordinates by
// construction.  Units are atomic: bohr, radians, hartree.

#include <pybind11/functional.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace py = pybind11;
using namespace pybind11::literals;

namespace {

constexpr int STRE = 0, BEND = 1, TORS = 2;
constexpr double TWO_PI = 6.283185307179586476925286766559;

// ------------------------------------------------------------------------------------------ small matrices

struct Mat {
    int n = 0, m = 0;
    std::vector<double> a;
    Mat() = default;
    Mat(int rows, int cols) : n(rows), m(cols), a(static_cast<std::size_t>(rows) * cols, 0.0) {}
    double& operator()(int i, int j) { return a[static_cast<std::size_t>(i) * m + j]; }
    double operator()(int i, int j) const { return a[static_cast<std::size_t>(i) * m + j]; }
};

std::vector<double> matvec(const Mat& A, const std::vector<double>& x) {
    std::vector<double> y(A.n, 0.0);
    for (int i = 0; i < A.n; ++i) {
        double s = 0.0;
        for (int j = 0; j < A.m; ++j) s += A(i, j) * x[j];
        y[i] = s;
    }
    return y;
}

std::vector<double> matvec_t(const Mat& A, const std::vector<double>& x) {
    std::vector<double> y(A.m, 0.0);
    for (int i = 0; i < A.n; ++i)
        for (int j = 0; j < A.m; ++j) y[j] += A(i, j) * x[i];
    return y;
}

double dot(const std::vector<double>& a, const std::vector<double>& b) {
    double s = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) s += a[i] * b[i];
    return s;
}

double norm(const std::vector<double>& a) { return std::sqrt(dot(a, a)); }

double abs_max(const std::vector<double>& a) {
    double s = 0.0;
    for (double v : a) s = std::max(s, std::fabs(v));
    return s;
}

// Symmetric eigendecomposition by cyclic Jacobi rotations.  Eigenvalues ascending, eigenvectors in the
// columns of V, matching numpy.linalg.eigh so the two implementations can be compared directly.
void jacobi_eigh(Mat A, std::vector<double>& w, Mat& V) {
    const int n = A.n;
    V = Mat(n, n);
    for (int i = 0; i < n; ++i) V(i, i) = 1.0;
    for (int sweep = 0; sweep < 100; ++sweep) {
        double off = 0.0;
        for (int i = 0; i < n; ++i)
            for (int j = i + 1; j < n; ++j) off += A(i, j) * A(i, j);
        if (off <= 1.0e-30) break;
        for (int p = 0; p < n - 1; ++p) {
            for (int q = p + 1; q < n; ++q) {
                const double apq = A(p, q);
                if (std::fabs(apq) < 1.0e-300) continue;
                const double theta = 0.5 * (A(q, q) - A(p, p)) / apq;
                const double t = (theta >= 0.0 ? 1.0 : -1.0) /
                                 (std::fabs(theta) + std::sqrt(theta * theta + 1.0));
                const double c = 1.0 / std::sqrt(t * t + 1.0), s = t * c;
                for (int k = 0; k < n; ++k) {
                    const double akp = A(k, p), akq = A(k, q);
                    A(k, p) = c * akp - s * akq;
                    A(k, q) = s * akp + c * akq;
                }
                for (int k = 0; k < n; ++k) {
                    const double apk = A(p, k), aqk = A(q, k);
                    A(p, k) = c * apk - s * aqk;
                    A(q, k) = s * apk + c * aqk;
                }
                for (int k = 0; k < n; ++k) {
                    const double vkp = V(k, p), vkq = V(k, q);
                    V(k, p) = c * vkp - s * vkq;
                    V(k, q) = s * vkp + c * vkq;
                }
            }
        }
    }
    w.assign(n, 0.0);
    for (int i = 0; i < n; ++i) w[i] = A(i, i);
    std::vector<int> order(n);
    for (int i = 0; i < n; ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](int x, int y) { return w[x] < w[y]; });
    std::vector<double> ws(n);
    Mat Vs(n, n);
    for (int k = 0; k < n; ++k) {
        ws[k] = w[order[k]];
        for (int i = 0; i < n; ++i) Vs(i, k) = V(i, order[k]);
    }
    w = ws;
    V = Vs;
}

// ------------------------------------------------------------------------- redundant internal coordinates

struct Coord {
    int kind = STRE;
    int a = -1, b = -1, c = -1, d = -1;
};

inline void sub3(const double* x, int i, int j, double* out) {
    out[0] = x[3 * i + 0] - x[3 * j + 0];
    out[1] = x[3 * i + 1] - x[3 * j + 1];
    out[2] = x[3 * i + 2] - x[3 * j + 2];
}

inline double dot3(const double* a, const double* b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
inline double norm3(const double* a) { return std::sqrt(dot3(a, a)); }

inline void cross3(const double* a, const double* b, double* o) {
    o[0] = a[1] * b[2] - a[2] * b[1];
    o[1] = a[2] * b[0] - a[0] * b[2];
    o[2] = a[0] * b[1] - a[1] * b[0];
}

double coord_value(const Coord& c, const double* x) {
    if (c.kind == STRE) {
        double u[3];
        sub3(x, c.a, c.b, u);
        return norm3(u);
    }
    if (c.kind == BEND) {
        double u[3], v[3];
        sub3(x, c.a, c.b, u);
        sub3(x, c.c, c.b, v);
        const double ru = norm3(u), rv = norm3(v);
        double cosv = dot3(u, v) / (ru * rv);
        cosv = std::max(-1.0, std::min(1.0, cosv));
        return std::acos(cosv);
    }
    double f[3], g[3], h[3], A[3], B[3], BA[3];
    sub3(x, c.a, c.b, f);
    sub3(x, c.b, c.c, g);
    sub3(x, c.d, c.c, h);
    cross3(f, g, A);
    cross3(h, g, B);
    const double na = norm3(A), nb = norm3(B), ng = norm3(g);
    if (na < 1.0e-10 || nb < 1.0e-10) return 0.0;
    double cosv = dot3(A, B) / (na * nb);
    cross3(B, A, BA);
    const double sinv = dot3(BA, g) / (na * nb * ng);
    cosv = std::max(-1.0, std::min(1.0, cosv));
    return std::atan2(sinv, cosv);
}

std::vector<double> q_values(const std::vector<Coord>& coords, const std::vector<double>& x) {
    std::vector<double> q(coords.size());
    for (std::size_t i = 0; i < coords.size(); ++i) q[i] = coord_value(coords[i], x.data());
    return q;
}

std::vector<double> wrap_torsions(const std::vector<Coord>& coords, std::vector<double> q,
                                  const std::vector<double>& reference) {
    for (std::size_t i = 0; i < coords.size(); ++i)
        if (coords[i].kind == TORS) q[i] -= TWO_PI * std::round((q[i] - reference[i]) / TWO_PI);
    return q;
}

Mat b_matrix(const std::vector<Coord>& coords, const std::vector<double>& xv, int natom) {
    const double* x = xv.data();
    Mat B(static_cast<int>(coords.size()), 3 * natom);
    for (std::size_t row = 0; row < coords.size(); ++row) {
        const Coord& c = coords[row];
        const int r = static_cast<int>(row);
        if (c.kind == STRE) {
            double u[3];
            sub3(x, c.a, c.b, u);
            const double ru = norm3(u);
            for (int k = 0; k < 3; ++k) {
                B(r, 3 * c.a + k) = u[k] / ru;
                B(r, 3 * c.b + k) = -u[k] / ru;
            }
        } else if (c.kind == BEND) {
            double u[3], v[3];
            sub3(x, c.a, c.b, u);
            sub3(x, c.c, c.b, v);
            const double ru = norm3(u), rv = norm3(v);
            double cu[3], cv[3];
            for (int k = 0; k < 3; ++k) {
                cu[k] = u[k] / ru;
                cv[k] = v[k] / rv;
            }
            double cosv = std::max(-1.0, std::min(1.0, dot3(cu, cv)));
            const double sinv = std::sqrt(std::max(1.0e-20, 1.0 - cosv * cosv));
            for (int k = 0; k < 3; ++k) {
                const double di = (cosv * cu[k] - cv[k]) / (ru * sinv);
                const double dk = (cosv * cv[k] - cu[k]) / (rv * sinv);
                B(r, 3 * c.a + k) = di;
                B(r, 3 * c.c + k) = dk;
                B(r, 3 * c.b + k) = -(di + dk);
            }
        } else {
            double f[3], g[3], h[3], A[3], Bv[3];
            sub3(x, c.a, c.b, f);
            sub3(x, c.b, c.c, g);
            sub3(x, c.d, c.c, h);
            cross3(f, g, A);
            cross3(h, g, Bv);
            const double na2 = dot3(A, A), nb2 = dot3(Bv, Bv), ng = norm3(g);
            if (na2 < 1.0e-14 || nb2 < 1.0e-14 || ng < 1.0e-10) continue;  // undefined: leave the row at zero
            const double fg = dot3(f, g), hg = dot3(h, g);
            for (int k = 0; k < 3; ++k) {  // Blondel and Karplus, J. Comput. Chem. 1996, 17, 1132
                const double dF = -(ng / na2) * A[k];
                const double dH = (ng / nb2) * Bv[k];
                const double dG = (fg / (ng * na2)) * A[k] - (hg / (ng * nb2)) * Bv[k];
                B(r, 3 * c.a + k) = dF;
                B(r, 3 * c.b + k) = -dF + dG;
                B(r, 3 * c.c + k) = -dG - dH;
                B(r, 3 * c.d + k) = dH;
            }
        }
    }
    return B;
}

// The Moore-Penrose pseudo-inverse of B, formed as B+ = (B' B)+ B'.
//
// Every use of this in the method is the combination B' G- with G = B B', and B' (B B')+ is exactly B+, so
// the two forms give the same numbers.  Going through B' B is the cheaper route: B has one row per internal
// coordinate and one column per Cartesian coordinate, and a redundant set has far more rows than columns
// (185 against 63 on a 21-atom cluster), so the eigendecomposition is of the small matrix.  The nonzero
// eigenvalues of B' B are those of B B', so the cutoff keeps exactly the same subspace.  This matters here
// because the eigensolver below is a cyclic Jacobi rather than LAPACK: on the large matrix it cost 1.3 s a
// call against LAPACK's 3.3 ms, which made the whole extension slower than its own numpy reference.
Mat pseudo_inverse(const Mat& B, double rcond = 1.0e-8) {
    const int m = B.m;                                      // Cartesian coordinates: the small dimension
    Mat G(m, m);
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < m; ++j) {
            double s = 0.0;
            for (int k = 0; k < B.n; ++k) s += B(k, i) * B(k, j);
            G(i, j) = s;
        }
    std::vector<double> w;
    Mat V;
    jacobi_eigh(G, w, V);
    double wmax = 0.0;
    for (double v : w) wmax = std::max(wmax, v);
    const double cut = rcond * std::max(1.0, wmax);
    Mat Ginv(m, m);
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < m; ++j) {
            double s = 0.0;
            for (int k = 0; k < m; ++k)
                if (w[k] > cut) s += V(i, k) * V(j, k) / w[k];
            Ginv(i, j) = s;
        }
    Mat out(m, B.n);                                        // (B' B)+ B'
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < B.n; ++j) {
            double s = 0.0;
            for (int k = 0; k < m; ++k) s += Ginv(i, k) * B(j, k);
            out(i, j) = s;
        }
    return out;
}

// Back-transform internal coordinates to Cartesians, iterating from a start geometry.  The convergence test
// is on the Cartesian displacement, not on |q_target - q|: a redundant coordinate set has more coordinates
// than the molecule has degrees of freedom, so a general q_target is realized by no geometry at all --- that
// part of dq lies outside the row space of B, the step B' G- dq is blind to it by construction, and the
// residual never reaches zero.  What the iteration does reach is the closest realizable geometry.
bool to_cartesian(const std::vector<Coord>& coords, const std::vector<double>& q_target,
                  const std::vector<double>& start, int natom, std::vector<double>& out,
                  int max_iter = 50, double tol = 1.0e-10) {
    out = start;
    for (int it = 0; it < max_iter; ++it) {
        std::vector<double> q_now = wrap_torsions(coords, q_values(coords, out), q_target);
        std::vector<double> dq(q_target.size());
        for (std::size_t i = 0; i < dq.size(); ++i) dq[i] = q_target[i] - q_now[i];
        // B is rebuilt every step: holding it fixed at the starting geometry does not converge for the
        // displacements a transit path takes (measured: 2.5e-2 bohr short on a 21-atom cluster)
        std::vector<double> dx = matvec(pseudo_inverse(b_matrix(coords, out, natom)), dq);
        double step = abs_max(dx);
        if (step > 0.5) {
            for (double& v : dx) v *= 0.5 / step;
            step = 0.5;
        }
        bool finite = true;
        for (std::size_t i = 0; i < out.size(); ++i) {
            out[i] += dx[i];
            if (!std::isfinite(out[i])) finite = false;
        }
        if (!finite) {
            out = start;
            return false;
        }
        if (step < tol) return true;
    }
    return false;
}

// How much of q_target no geometry can reach, measured at xyz: max|(I - B B' G-) (q_target - q(xyz))|.
double unrealizable_residual(const std::vector<Coord>& coords, const std::vector<double>& q_target,
                             const std::vector<double>& xyz, int natom) {
    std::vector<double> q_now = wrap_torsions(coords, q_values(coords, xyz), q_target);
    std::vector<double> dq(q_target.size());
    for (std::size_t i = 0; i < dq.size(); ++i) dq[i] = q_target[i] - q_now[i];
    Mat B = b_matrix(coords, xyz, natom);
    std::vector<double> proj = matvec(B, matvec(pseudo_inverse(B), dq));
    double worst = 0.0;
    for (std::size_t i = 0; i < dq.size(); ++i) worst = std::max(worst, std::fabs(dq[i] - proj[i]));
    return worst;
}

// ------------------------------------------------------------------------------------- the transit path

struct TransitPath {
    std::vector<double> qr, qp, qt;
    bool quadratic = false;
    double f_t = 0.5;

    TransitPath(std::vector<double> r, std::vector<double> p) : qr(std::move(r)), qp(std::move(p)) {}

    TransitPath(std::vector<double> r, std::vector<double> p, std::vector<double> t)
        : qr(std::move(r)), qp(std::move(p)), qt(std::move(t)), quadratic(true) {
        std::vector<double> d1(qr.size()), d2(qr.size());
        for (std::size_t i = 0; i < qr.size(); ++i) {
            d1[i] = qt[i] - qr[i];
            d2[i] = qp[i] - qt[i];
        }
        const double a = norm(d1), b = norm(d2);
        double f = (a + b) < 1.0e-12 ? 0.5 : a / (a + b);
        f_t = std::min(0.9, std::max(0.1, f));
    }

    std::vector<double> at(double f) const {
        std::vector<double> q(qr.size());
        if (!quadratic) {
            for (std::size_t i = 0; i < q.size(); ++i) q[i] = (1.0 - f) * qr[i] + f * qp[i];
            return q;
        }
        const double t = f_t;
        const double lr = (f - t) * (f - 1.0) / t;
        const double lt = f * (f - 1.0) / (t * (t - 1.0));
        const double lp = f * (f - t) / (1.0 - t);
        for (std::size_t i = 0; i < q.size(); ++i) q[i] = lr * qr[i] + lt * qt[i] + lp * qp[i];
        return q;
    }

    std::vector<double> tangent(double f) const {
        std::vector<double> q(qr.size());
        if (!quadratic) {
            for (std::size_t i = 0; i < q.size(); ++i) q[i] = qp[i] - qr[i];
            return q;
        }
        const double t = f_t;
        const double dlr = (2.0 * f - t - 1.0) / t;
        const double dlt = (2.0 * f - 1.0) / (t * (t - 1.0));
        const double dlp = (2.0 * f - t) / (1.0 - t);
        for (std::size_t i = 0; i < q.size(); ++i) q[i] = dlr * qr[i] + dlt * qt[i] + dlp * qp[i];
        return q;
    }
};

struct ScanResult {
    double f = 0.5, energy = 0.0;
    std::vector<std::pair<double, double>> samples;
    bool budget_exhausted = false, refined = true;
};

struct BudgetSpent {};

// Stage 2: the maximum of the energy along the transit path.  Running out of the budget is reported, not
// thrown away: the best point found is still the best guess the engine calls have bought.
ScanResult path_maximum(const std::function<double(double)>& energy_of_f, int n_scan, double tol,
                        int max_calls) {
    if (n_scan < 3) throw std::invalid_argument("the scan along the path needs at least three points");
    if (max_calls < n_scan)
        throw std::invalid_argument("the energy budget is below the points of the initial scan");

    ScanResult out;
    std::map<double, double> cache;
    auto e = [&](double f) -> double {
        const double key = std::round(f * 1.0e10) / 1.0e10;
        auto it = cache.find(key);
        if (it != cache.end()) return it->second;
        if (static_cast<int>(out.samples.size()) >= max_calls) {
            out.budget_exhausted = true;
            throw BudgetSpent{};
        }
        const double v = energy_of_f(key);
        cache[key] = v;
        out.samples.emplace_back(key, v);
        return v;
    };

    std::vector<double> grid(n_scan);
    std::vector<double> values(n_scan);
    for (int i = 0; i < n_scan; ++i) grid[i] = (i + 1.0) / (n_scan + 1.0);
    for (int i = 0; i < n_scan; ++i) values[i] = e(grid[i]);
    int k = static_cast<int>(std::max_element(values.begin(), values.end()) - values.begin());
    double lo = (k > 0) ? grid[k - 1] : 0.0;
    double hi = (k < n_scan - 1) ? grid[k + 1] : 1.0;
    double mid = grid[k];

    const double ninf = -std::numeric_limits<double>::infinity();
    try {
        while ((hi - lo) > tol) {
            const double fl = lo, fm = mid, fh = hi;
            const double el = (fl > 0.0) ? e(fl) : ninf;
            const double em = e(fm);
            const double eh = (fh < 1.0) ? e(fh) : ninf;
            const double denom = (fl - fm) * (fl - fh) * (fm - fh);
            bool have = false;
            double trial = 0.0;
            if (std::isfinite(el) && std::isfinite(eh) && std::fabs(denom) > 1.0e-14) {
                const double a = (fh * (em - el) + fm * (el - eh) + fl * (eh - em)) / denom;
                const double b = (fh * fh * (el - em) + fm * fm * (eh - el) + fl * fl * (em - eh)) / denom;
                if (a < 0.0) {
                    trial = -b / (2.0 * a);
                    have = true;
                }
            }
            if (!have || !(lo + 0.05 * (hi - lo) < trial && trial < hi - 0.05 * (hi - lo)))
                trial = ((mid - lo) > (hi - mid)) ? 0.5 * (lo + mid) : 0.5 * (mid + hi);
            const double et = e(trial);
            if (et > em) {
                if (trial < mid) {
                    hi = mid;
                    mid = trial;
                } else {
                    lo = mid;
                    mid = trial;
                }
            } else {
                if (trial < mid) lo = trial;
                else hi = trial;
            }
            if (hi - lo < 1.0e-6) break;
        }
    } catch (const BudgetSpent&) {
        out.refined = false;
    }

    auto best = std::max_element(cache.begin(), cache.end(),
                                 [](const std::pair<const double, double>& a,
                                    const std::pair<const double, double>& b) { return a.second < b.second; });
    out.f = best->first;
    out.energy = best->second;
    return out;
}

// ------------------------------------------------------------- stage 3: transit-guided quasi-Newton walk

// Put a single negative curvature along the tangent in an otherwise positive model Hessian, projecting the
// model out of that direction first so the tangent is exactly the eigenvector of the one negative eigenvalue.
Mat tangent_curvature_hessian(const Mat& H0, const std::vector<double>& tangent, double curvature) {
    const int n = H0.n;
    Mat H = H0;
    std::vector<double> t = tangent;
    const double nt = norm(t);
    if (nt < 1.0e-12) return H;
    for (double& v : t) v /= nt;
    Mat P(n, n);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) P(i, j) = (i == j ? 1.0 : 0.0) - t[i] * t[j];
    Mat PH(n, n), out(n, n);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
            double s = 0.0;
            for (int k = 0; k < n; ++k) s += P(i, k) * H(k, j);
            PH(i, j) = s;
        }
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
            double s = 0.0;
            for (int k = 0; k < n; ++k) s += PH(i, k) * P(k, j);
            out(i, j) = s - std::fabs(curvature) * t[i] * t[j];
        }
    return out;
}

// The diagonal model Hessian in internal coordinates, with the tangent carrying the negative curvature.
Mat model_hessian(const std::vector<double>& diag, const std::vector<double>& tangent, double curvature) {
    const int n = static_cast<int>(diag.size());
    Mat H(n, n);
    for (int i = 0; i < n; ++i) H(i, i) = diag[i];
    return tangent_curvature_hessian(H, tangent, curvature);
}

// The Cartesian displacement that realizes the internal-coordinate direction tangent_q at xyz.  B' G- is the
// same generalized step the back-transformation takes, so the unrealizable part of the tangent drops out here
// exactly as it does there.
std::vector<double> cartesian_tangent(const std::vector<Coord>& coords, const std::vector<double>& xyz,
                                      const std::vector<double>& tangent_q, int natom) {
    Mat B = b_matrix(coords, xyz, natom);
    std::vector<double> t = matvec(pseudo_inverse(B), tangent_q);
    const double n = norm(t);
    if (n > 1.0e-12)
        for (double& v : t) v /= n;
    return t;
}

// The model Hessian for the Cartesian stage-3 optimisation, carried over from the internal model as
// H_x = B' H_q B (the usual transformation with the second-derivative term dropped).  That leaves the six
// rigid-body directions at exactly zero, where the energy is flat and the gradient vanishes; they are
// stiffened on the orthogonal complement of B's row space, which touches no physical direction, so that the
// optimiser cannot spend its trust radius translating or rotating the molecule.
Mat cartesian_model_hessian(const std::vector<Coord>& coords, const std::vector<double>& xyz,
                            const std::vector<double>& diag, const std::vector<double>& tangent_x, int natom,
                            double curvature, double rigid_stiffness) {
    Mat B = b_matrix(coords, xyz, natom);
    const int nc = B.n, nx = B.m;
    Mat Bp = pseudo_inverse(B);                             // B+, shape nx x nc
    Mat P(nx, nx);                                          // B+ B, the projector onto the row space
    for (int i = 0; i < nx; ++i)
        for (int j = 0; j < nx; ++j) {
            double s = 0.0;
            for (int k = 0; k < nc; ++k) s += Bp(i, k) * B(k, j);
            P(i, j) = s;
        }
    Mat H(nx, nx);                                          // B' diag(H_q) B + |stiff| (I - B+ B)
    for (int i = 0; i < nx; ++i)
        for (int j = 0; j < nx; ++j) {
            double s = 0.0;
            for (int k = 0; k < nc; ++k) s += B(k, i) * diag[k] * B(k, j);
            H(i, j) = s + std::fabs(rigid_stiffness) * ((i == j ? 1.0 : 0.0) - P(i, j));
        }
    return tangent_curvature_hessian(H, tangent_x, curvature);
}

// Bofill's update: (1 - phi) * Murtagh-Sargent + phi * Powell.  The update that can keep a negative
// eigenvalue, which is why a transition-state search cannot use BFGS.
Mat bofill_update(const Mat& H, const std::vector<double>& dq, const std::vector<double>& dg) {
    const int n = H.n;
    std::vector<double> z = dg, Hdq = matvec(H, dq);
    for (int i = 0; i < n; ++i) z[i] -= Hdq[i];
    const double qz = dot(dq, z), zz = dot(z, z), qq = dot(dq, dq);
    Mat out = H;
    if (qq < 1.0e-14 || zz < 1.0e-18 || std::fabs(qz) < 1.0e-14) return out;
    double phi = 1.0 - qz * qz / (qq * zz);
    phi = phi < 0.0 ? 0.0 : (phi > 1.0 ? 1.0 : phi);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
            const double ms = z[i] * z[j] / qz;
            const double powell = -(qz / (qq * qq)) * dq[i] * dq[j] + (z[i] * dq[j] + dq[i] * z[j]) / qq;
            out(i, j) += (1.0 - phi) * ms + phi * powell;
        }
    return out;
}

// A partitioned-RFO step: uphill along Hessian mode `mode`, downhill in the rest.
std::vector<double> prfo_step(const Mat& H, const std::vector<double>& g, int mode, double trust) {
    std::vector<double> w;
    Mat V;
    jacobi_eigh(H, w, V);
    const int n = H.n;
    std::vector<double> gt = matvec_t(V, g);
    mode = std::max(0, std::min(n - 1, mode));
    std::vector<double> delta(n, 0.0);

    const double a = w[mode], b = gt[mode];
    const double nu = 0.5 * (a + std::sqrt(a * a + 4.0 * b * b));
    if (std::fabs(a - nu) > 1.0e-12) delta[mode] = -b / (a - nu);
    else if (a > 0.0) delta[mode] = 0.1;  // a minimum along the mode we must climb: nudge it

    if (n > 1) {
        std::vector<int> rest;
        for (int i = 0; i < n; ++i)
            if (i != mode) rest.push_back(i);
        const int r = static_cast<int>(rest.size());
        Mat M(r + 1, r + 1);  // the augmented matrix over the other modes, one row/column larger
        for (int i = 0; i < r; ++i) {
            M(i, i) = w[rest[i]];
            M(i, r) = M(r, i) = gt[rest[i]];
        }
        std::vector<double> mw;
        Mat mv;
        jacobi_eigh(M, mw, mv);
        const double nu_min = mw[0];
        for (int i = 0; i < r; ++i) {
            const double den = w[rest[i]] - nu_min;
            delta[rest[i]] = (std::fabs(den) > 1.0e-12) ? -gt[rest[i]] / den : 0.0;
        }
    }

    std::vector<double> step = matvec(V, delta);
    const double sn = norm(step);
    if (trust > 0.0 && sn > trust)
        for (double& v : step) v *= trust / sn;
    return step;
}

struct Options {
    int scan_points = 11, scan_max_energy = 40, max_iter = 60;
    double scan_tol = 0.02, g_tol = 3.0e-4, step_tol = 1.0e-3;
    double trust = 0.15, trust_min = 1.0e-4, trust_max = 0.5, tangent_curvature = 0.2;
    double rigid_stiffness = 0.5;
};

struct OptResult {
    bool converged = false;
    std::vector<double> q, gradient;
    Mat hessian;
    double energy = 0.0;
    int n_negative = 0, iterations = 0;
    std::vector<std::vector<double>> history;  // iter, energy, max_grad, step, trust
};

OptResult quasi_newton_ts(const std::function<std::pair<double, std::vector<double>>(const std::vector<double>&)>& efg,
                          const std::vector<double>& q0, const std::vector<double>& tangent,
                          const std::vector<double>& diag, const Options& o, const Mat* hessian0 = nullptr) {
    std::vector<double> q = q0, t = tangent;
    const double nt = norm(t);
    if (nt > 1.0e-12)
        for (double& v : t) v /= nt;
    else
        std::fill(t.begin(), t.end(), 0.0);

    Mat H = hessian0 ? *hessian0 : model_hessian(diag, t, o.tangent_curvature);
    double trust = o.trust;
    // The trust radius truncates the step, so a floor at or above step_tol makes the convergence test
    // unreachable: once the radius bottoms out, every step is exactly the floor.  Keep the floor below it.
    const double trust_min = std::min(o.trust_min, 0.5 * o.step_tol);

    auto first = efg(q);
    double e = first.first;
    std::vector<double> g = first.second;
    OptResult res;
    res.history.push_back({0.0, e, abs_max(g), 0.0, trust});

    for (int it = 1; it <= o.max_iter; ++it) {
        std::vector<double> w;
        Mat V;
        jacobi_eigh(H, w, V);
        int mode = 0;
        if (nt > 1.0e-12) {
            std::vector<double> ov = matvec_t(V, t);
            double best = -1.0;
            for (int i = 0; i < H.n; ++i)
                if (std::fabs(ov[i]) > best) {
                    best = std::fabs(ov[i]);
                    mode = i;
                }
        } else {
            mode = 0;  // w is ascending, so index 0 is the lowest mode
        }

        std::vector<double> step = prfo_step(H, g, mode, trust);
        std::vector<double> q_new = q;
        for (std::size_t i = 0; i < q.size(); ++i) q_new[i] += step[i];

        auto got = efg(q_new);
        const double e_new = got.first;
        const std::vector<double> g_new = got.second;

        // The trust radius follows how well the quadratic model predicted the energy change, which is the
        // only merit function available to a saddle-point search: the energy is not minimised, and neither
        // is the gradient --- on the way from the path maximum to the saddle point max|g| can rise for many
        // steps while the step is perfectly good, and shrinking the radius whenever it does throttles the
        // search to a crawl without ever stopping it.
        double predicted = 0.0;
        for (std::size_t i = 0; i < step.size(); ++i) {
            double hs = 0.0;
            for (std::size_t j = 0; j < step.size(); ++j)
                hs += H(static_cast<int>(i), static_cast<int>(j)) * step[j];
            predicted += g[i] * step[i] + 0.5 * step[i] * hs;
        }
        const double ratio = (std::fabs(predicted) > 1.0e-14) ? (e_new - e) / predicted : 1.0;
        if (ratio >= 0.75 && ratio <= 1.33) trust = std::min(o.trust_max, trust * 1.3);
        else if (ratio < 0.25 || ratio > 4.0) trust = std::max(trust_min, trust * 0.5);

        std::vector<double> dg(g.size());
        for (std::size_t i = 0; i < g.size(); ++i) dg[i] = g_new[i] - g[i];
        H = bofill_update(H, step, dg);

        q = q_new;
        e = e_new;
        g = g_new;
        const double gmax = abs_max(g), smax = norm(step);
        res.history.push_back({static_cast<double>(it), e, gmax, smax, trust});

        if (gmax < o.g_tol && smax < o.step_tol) {
            res.converged = true;
            res.iterations = it;
            break;
        }
        res.iterations = it;
    }

    std::vector<double> w;
    Mat V;
    jacobi_eigh(H, w, V);
    res.n_negative = 0;
    for (double v : w)
        if (v < -1.0e-6) ++res.n_negative;
    res.q = q;
    res.gradient = g;
    res.hessian = H;
    res.energy = e;
    return res;
}

// --------------------------------------------------------------------------------- the python-facing layer

std::vector<Coord> coords_from_array(const py::array_t<int>& arr) {
    auto buf = arr.request();
    if (buf.ndim != 2 || buf.shape[1] != 5)
        throw std::invalid_argument("coords must be an (n, 5) int array of [kind, a, b, c, d]");
    const int* p = static_cast<const int*>(buf.ptr);
    std::vector<Coord> out(static_cast<std::size_t>(buf.shape[0]));
    for (std::size_t i = 0; i < out.size(); ++i) {
        out[i].kind = p[5 * i + 0];
        out[i].a = p[5 * i + 1];
        out[i].b = p[5 * i + 2];
        out[i].c = p[5 * i + 3];
        out[i].d = p[5 * i + 4];
    }
    return out;
}

std::vector<double> flat(const py::array_t<double>& arr) {
    auto buf = arr.request();
    const double* p = static_cast<const double*>(buf.ptr);
    return std::vector<double>(p, p + buf.size);
}

py::array_t<double> to_array(const std::vector<double>& v) {
    py::array_t<double> out(static_cast<py::ssize_t>(v.size()));
    std::memcpy(out.mutable_data(), v.data(), v.size() * sizeof(double));
    return out;
}

py::array_t<double> mat_to_array(const Mat& m) {
    py::array_t<double> out(std::vector<py::ssize_t>{m.n, m.m});
    std::memcpy(out.mutable_data(), m.a.data(), m.a.size() * sizeof(double));
    return out;
}

py::array_t<double> xyz_to_array(const std::vector<double>& v) {
    py::array_t<double> out(std::vector<py::ssize_t>{static_cast<py::ssize_t>(v.size() / 3), 3});
    std::memcpy(out.mutable_data(), v.data(), v.size() * sizeof(double));
    return out;
}

Options options_from_dict(const py::dict& d) {
    Options o;
    auto geti = [&](const char* k, int& dst) {
        if (d.contains(k)) dst = d[k].cast<int>();
    };
    auto getd = [&](const char* k, double& dst) {
        if (d.contains(k)) dst = d[k].cast<double>();
    };
    geti("scan_points", o.scan_points);
    geti("scan_max_energy", o.scan_max_energy);
    geti("max_iter", o.max_iter);
    getd("scan_tol", o.scan_tol);
    getd("g_tol", o.g_tol);
    getd("step_tol", o.step_tol);
    getd("trust", o.trust);
    getd("trust_min", o.trust_min);
    getd("trust_max", o.trust_max);
    getd("tangent_curvature", o.tangent_curvature);
    getd("rigid_stiffness", o.rigid_stiffness);
    return o;
}

// QST2/QST3 on a molecule.  `efg(xyz, need_gradient) -> (energy, cartesian_gradient_or_None)`.
py::dict stqn_molecular(py::function efg, py::array_t<int> coords_arr, py::array_t<double> react,
                        py::array_t<double> prod, py::object ts, py::array_t<double> diag_arr,
                        py::dict opts) {
    const std::vector<Coord> coords = coords_from_array(coords_arr);
    const std::vector<double> xr = flat(react), xp = flat(prod);
    const int natom = static_cast<int>(xr.size() / 3);
    const std::vector<double> diag = flat(diag_arr);
    const Options o = options_from_dict(opts);
    if (xp.size() != xr.size()) throw std::invalid_argument("the geometries must have the same atom count");
    if (diag.size() != coords.size())
        throw std::invalid_argument("the model-Hessian diagonal must have one entry per coordinate");

    const std::vector<double> qr = q_values(coords, xr);
    const std::vector<double> qp = wrap_torsions(coords, q_values(coords, xp), qr);

    std::unique_ptr<TransitPath> path;
    std::vector<double> qt;
    if (!ts.is_none()) {
        const std::vector<double> xt = flat(ts.cast<py::array_t<double>>());
        if (xt.size() != xr.size()) throw std::invalid_argument("the guess must have the same atom count");
        qt = wrap_torsions(coords, q_values(coords, xt), qr);
        path.reset(new TransitPath(qr, qp, qt));
    } else {
        path.reset(new TransitPath(qr, qp));
    }

    // the iterative back-transformation is started from whichever of the last geometry or a straight
    // Cartesian line between the endpoints is already closer; that is an initial guess, not the path
    std::vector<double> current = xr;
    int failures = 0;
    double residual = 0.0;

    auto start_for = [&](const std::vector<double>& q) -> std::vector<double> {
        std::vector<double> d1(q.size()), d2(q.size());
        for (std::size_t i = 0; i < q.size(); ++i) {
            d1[i] = q[i] - qr[i];
            d2[i] = q[i] - qp[i];
        }
        const double a = norm(d1), b = norm(d2);
        const double w = a / std::max(1.0e-12, a + b);
        std::vector<double> linear(xr.size());
        for (std::size_t i = 0; i < xr.size(); ++i) linear[i] = (1.0 - w) * xr[i] + w * xp[i];
        double e1 = 0.0, e2 = 0.0;
        std::vector<double> q1 = wrap_torsions(coords, q_values(coords, current), q);
        std::vector<double> q2 = wrap_torsions(coords, q_values(coords, linear), q);
        for (std::size_t i = 0; i < q.size(); ++i) {
            e1 = std::max(e1, std::fabs(q1[i] - q[i]));
            e2 = std::max(e2, std::fabs(q2[i] - q[i]));
        }
        return (e1 <= e2) ? current : linear;
    };

    // The geometry whose internal coordinates are the closest realizable ones to q.
    auto realize = [&](const std::vector<double>& q) -> std::vector<double> {
        std::vector<double> x;
        if (!to_cartesian(coords, q, start_for(q), natom, x)) ++failures;
        current = x;
        return x;
    };

    auto energy_at = [&](const std::vector<double>& x) -> double {
        py::tuple r = efg(xyz_to_array(x), false).cast<py::tuple>();
        return r[0].cast<double>();
    };

    // --- stages 1 and 2: the transit path in internals, and the maximum of the energy along it
    ScanResult scan = path_maximum([&](double f) { return energy_at(realize(path->at(f))); }, o.scan_points,
                                   o.scan_tol, o.scan_max_energy);

    // --- stage 3: the saddle point, in Cartesian coordinates, from the direction and curvature of the path
    const std::vector<double> q_guess = path->at(scan.f);
    const std::vector<double> x_guess = realize(q_guess);
    // measured once, at the point handed to stage 3: forming it costs a generalized inverse
    residual = unrealizable_residual(coords, q_guess, x_guess, natom);
    const std::vector<double> tangent_q = path->tangent(scan.f);
    const std::vector<double> tangent = cartesian_tangent(coords, x_guess, tangent_q, natom);
    const Mat h_x = cartesian_model_hessian(coords, x_guess, diag, tangent, natom, o.tangent_curvature,
                                            o.rigid_stiffness);

    OptResult opt = quasi_newton_ts(
        [&](const std::vector<double>& x) -> std::pair<double, std::vector<double>> {
            py::tuple r = efg(xyz_to_array(x), true).cast<py::tuple>();
            const double e = r[0].cast<double>();
            if (r[1].is_none()) return {e, std::vector<double>(x.size(), 0.0)};
            return {e, flat(r[1].cast<py::array_t<double>>())};
        },
        x_guess, tangent, diag, o, &h_x);

    const std::vector<double> xyz = opt.q;
    const bool xyz_ok = true;

    py::list samples;
    for (const auto& s : scan.samples) samples.append(py::make_tuple(s.first, s.second));
    py::list history;
    for (const auto& h : opt.history)
        history.append(py::dict("iter"_a = static_cast<int>(h[0]), "energy"_a = h[1], "max_grad"_a = h[2],
                                "step"_a = h[3], "trust"_a = h[4]));

    py::dict out;
    out["mode"] = path->quadratic ? "qst3" : "qst2";
    out["path_f_ts"] = path->quadratic ? py::cast(path->f_t) : py::none();
    out["path_max_f"] = scan.f;
    out["path_max_energy"] = scan.energy;
    out["path_samples"] = samples;
    out["path_energy_calls"] = static_cast<int>(scan.samples.size());
    out["path_budget_exhausted"] = scan.budget_exhausted;
    out["path_refined"] = scan.refined;
    out["q_guess"] = to_array(q_values(coords, x_guess));
    out["xyz_guess"] = xyz_to_array(x_guess);
    out["tangent"] = to_array(tangent);
    out["tangent_internal"] = to_array(tangent_q);
    out["converged"] = opt.converged;
    out["q"] = to_array(q_values(coords, xyz));
    out["energy"] = opt.energy;
    out["gradient"] = to_array(opt.gradient);
    out["hessian"] = mat_to_array(opt.hessian);
    out["n_negative"] = opt.n_negative;
    out["iterations"] = opt.iterations;
    out["history"] = history;
    out["xyz"] = xyz_to_array(xyz);
    out["xyz_ok"] = xyz_ok;
    out["back_transform_failures"] = failures;
    out["unrealizable_residual"] = residual;
    out["q_react"] = to_array(qr);
    out["q_prod"] = to_array(qp);
    out["q_ts_guess"] = qt.empty() ? py::object(py::none()) : py::object(to_array(qt));
    return out;
}

// --------------------------------------------------------------- primitives, exposed so tests can compare

py::array_t<double> py_q_values(py::array_t<int> coords_arr, py::array_t<double> xyz) {
    return to_array(q_values(coords_from_array(coords_arr), flat(xyz)));
}

py::array_t<double> py_b_matrix(py::array_t<int> coords_arr, py::array_t<double> xyz) {
    const std::vector<double> x = flat(xyz);
    return mat_to_array(b_matrix(coords_from_array(coords_arr), x, static_cast<int>(x.size() / 3)));
}

py::array_t<double> py_wrap_torsions(py::array_t<int> coords_arr, py::array_t<double> q,
                                     py::array_t<double> reference) {
    return to_array(wrap_torsions(coords_from_array(coords_arr), flat(q), flat(reference)));
}

py::tuple py_to_cartesian(py::array_t<int> coords_arr, py::array_t<double> q_target,
                          py::array_t<double> start) {
    const std::vector<double> s = flat(start);
    std::vector<double> out;
    const bool ok = to_cartesian(coords_from_array(coords_arr), flat(q_target), s,
                                 static_cast<int>(s.size() / 3), out);
    return py::make_tuple(xyz_to_array(out), ok);
}

double py_unrealizable_residual(py::array_t<int> coords_arr, py::array_t<double> q_target,
                                py::array_t<double> xyz) {
    const std::vector<double> x = flat(xyz);
    return unrealizable_residual(coords_from_array(coords_arr), flat(q_target), x,
                                 static_cast<int>(x.size() / 3));
}

py::array_t<double> py_cartesian_tangent(py::array_t<int> coords_arr, py::array_t<double> xyz,
                                         py::array_t<double> tangent_q) {
    const std::vector<double> x = flat(xyz);
    return to_array(cartesian_tangent(coords_from_array(coords_arr), x, flat(tangent_q),
                                      static_cast<int>(x.size() / 3)));
}

py::array_t<double> py_cartesian_model_hessian(py::array_t<int> coords_arr, py::array_t<double> xyz,
                                               py::array_t<double> diag, py::array_t<double> tangent_x,
                                               double curvature, double rigid_stiffness) {
    const std::vector<double> x = flat(xyz);
    return mat_to_array(cartesian_model_hessian(coords_from_array(coords_arr), x, flat(diag),
                                                flat(tangent_x), static_cast<int>(x.size() / 3), curvature,
                                                rigid_stiffness));
}

py::array_t<double> py_bofill_update(py::array_t<double> h, py::array_t<double> dq, py::array_t<double> dg) {
    auto buf = h.request();
    const int n = static_cast<int>(buf.shape[0]);
    Mat H(n, n);
    std::memcpy(H.a.data(), buf.ptr, H.a.size() * sizeof(double));
    return mat_to_array(bofill_update(H, flat(dq), flat(dg)));
}

py::array_t<double> py_prfo_step(py::array_t<double> h, py::array_t<double> g, int mode, double trust) {
    auto buf = h.request();
    const int n = static_cast<int>(buf.shape[0]);
    Mat H(n, n);
    std::memcpy(H.a.data(), buf.ptr, H.a.size() * sizeof(double));
    return to_array(prfo_step(H, flat(g), mode, trust));
}

py::array_t<double> py_model_hessian(py::array_t<double> diag, py::array_t<double> tangent,
                                     double curvature) {
    return mat_to_array(model_hessian(flat(diag), flat(tangent), curvature));
}

py::dict py_path_maximum(py::function energy_of_f, int n_scan, double tol, int max_calls) {
    ScanResult r = path_maximum([&](double f) { return energy_of_f(f).cast<double>(); }, n_scan, tol,
                                max_calls);
    py::list samples;
    for (const auto& s : r.samples) samples.append(py::make_tuple(s.first, s.second));
    py::dict out;
    out["f"] = r.f;
    out["energy"] = r.energy;
    out["samples"] = samples;
    out["budget_exhausted"] = r.budget_exhausted;
    out["refined"] = r.refined;
    return out;
}

py::array_t<double> py_eigh_values(py::array_t<double> a) {
    auto buf = a.request();
    const int n = static_cast<int>(buf.shape[0]);
    Mat A(n, n);
    std::memcpy(A.a.data(), buf.ptr, A.a.size() * sizeof(double));
    std::vector<double> w;
    Mat V;
    jacobi_eigh(A, w, V);
    return to_array(w);
}

}  // namespace

PYBIND11_MODULE(_stqn, m) {
    using namespace pybind11::literals;
    m.doc() = "Leonardo STQN: synchronous-transit-guided quasi-Newton transition-state search (QST2/QST3)";
    m.def("stqn_molecular", &stqn_molecular, py::arg("efg"), py::arg("coords"), py::arg("react"),
          py::arg("prod"), py::arg("ts") = py::none(), py::arg("diag"), py::arg("options") = py::dict());
    m.def("q_values", &py_q_values, py::arg("coords"), py::arg("xyz"));
    m.def("b_matrix", &py_b_matrix, py::arg("coords"), py::arg("xyz"));
    m.def("wrap_torsions", &py_wrap_torsions, py::arg("coords"), py::arg("q"), py::arg("reference"));
    m.def("to_cartesian", &py_to_cartesian, py::arg("coords"), py::arg("q_target"), py::arg("start"));
    m.def("unrealizable_residual", &py_unrealizable_residual, py::arg("coords"), py::arg("q_target"),
          py::arg("xyz"));
    m.def("cartesian_tangent", &py_cartesian_tangent, py::arg("coords"), py::arg("xyz"),
          py::arg("tangent_q"));
    m.def("cartesian_model_hessian", &py_cartesian_model_hessian, py::arg("coords"), py::arg("xyz"),
          py::arg("diag"), py::arg("tangent_x"), py::arg("curvature"), py::arg("rigid_stiffness"));
    m.def("bofill_update", &py_bofill_update, py::arg("h"), py::arg("dq"), py::arg("dg"));
    m.def("prfo_step", &py_prfo_step, py::arg("h"), py::arg("g"), py::arg("mode"), py::arg("trust"));
    m.def("model_hessian", &py_model_hessian, py::arg("diag"), py::arg("tangent"), py::arg("curvature"));
    m.def("path_maximum", &py_path_maximum, py::arg("energy_of_f"), py::arg("n_scan") = 11,
          py::arg("tol") = 0.02, py::arg("max_calls") = 40);
    m.def("eigh_values", &py_eigh_values, py::arg("a"));
}
