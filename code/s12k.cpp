// S12 kernel, Round 12 (own implementation).
// Field n: 7 components (e1..e7 of Im O) on an N^3 lattice, layout n[c*M + (x*N + y)*N + z], M = N^3, double.
// Energy (Round 11 S6 energy, variants "0" and "A"):
//   E = NORM h^3 sum_sites [ e2 + e4 + gamma eX + 2 mu^2 (1 - n_3) ]
//   e2 = sum over forward links inside the box |n(s+a) - n(s)|^2 / h^2
//   D_a n = central difference (f(s+a) - f(s-a)) / 2h, zero on the first and last layer of axis a
//   e4 = sum_{i<j} |D_i n|^2 |D_j n|^2 - (D_i n . D_j n)^2
//   eX = sum_{i<j} det Gram(n, D_i n, D_j n) - Phi^2,  Phi = <n, D_i n x D_j n> (octonionic 7D cross product)
// Gradient: Euclidean dE/dn. Hessian-vector product: forward-mode dual numbers through the gradient.
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <cstddef>

namespace {

struct Dual {
    double v, d;
    Dual() : v(0), d(0) {}
    Dual(double a) : v(a), d(0) {}
    Dual(double a, double b) : v(a), d(b) {}
};
inline Dual operator+(Dual a, Dual b) { return Dual(a.v + b.v, a.d + b.d); }
inline Dual operator-(Dual a, Dual b) { return Dual(a.v - b.v, a.d - b.d); }
inline Dual operator-(Dual a) { return Dual(-a.v, -a.d); }
inline Dual operator*(Dual a, Dual b) { return Dual(a.v * b.v, a.v * b.d + a.d * b.v); }
inline Dual operator*(double a, Dual b) { return Dual(a * b.v, a * b.d); }
inline Dual operator*(Dual b, double a) { return Dual(a * b.v, a * b.d); }
inline Dual operator/(Dual b, double a) { return Dual(b.v / a, b.d / a); }
inline Dual &operator+=(Dual &a, Dual b) { a.v += b.v; a.d += b.d; return a; }
inline Dual &operator-=(Dual &a, Dual b) { a.v -= b.v; a.d -= b.d; return a; }
inline double val(double a) { return a; }
inline double val(Dual a) { return a.v; }

// sparse cross-product table: (u x v)_k += s * u_i v_j
int XI[64], XJ[64], XK[64]; double XS[64]; int NX = 0;

template <class T> inline void cross(const T *u, const T *v, T *o) {
    for (int k = 0; k < 7; k++) o[k] = T(0.0);
    for (int q = 0; q < NX; q++) o[XK[q]] += XS[q] * (u[XI[q]] * v[XJ[q]]);
}
template <class T> inline T dot(const T *u, const T *v) {
    T s = u[0] * v[0];
    for (int k = 1; k < 7; k++) s += u[k] * v[k];
    return s;
}

inline bool is_fixed(int x, int y, int z, int N) {
    return x < 2 || y < 2 || z < 2 || x > N - 3 || y > N - 3 || z > N - 3;
}

// D_a f for a = 0, 1, 2 into Df + 7*M*a
template <class T> void deriv(const T *f, T *Df, int N, double h) {
    const size_t M = (size_t)N * N * N; const double inv = 1.0 / (2.0 * h);
    #pragma omp parallel for schedule(static)
    for (int x = 0; x < N; x++)
        for (int y = 0; y < N; y++)
            for (int z = 0; z < N; z++) {
                const size_t s = ((size_t)x * N + y) * N + z;
                const int k[3] = {x, y, z};
                const size_t st[3] = {(size_t)N * N, (size_t)N, 1};
                for (int a = 0; a < 3; a++) {
                    T *g = Df + 7 * M * a;
                    if (k[a] >= 1 && k[a] <= N - 2)
                        for (int c = 0; c < 7; c++) g[c * M + s] = (f[c * M + s + st[a]] - f[c * M + s - st[a]]) * inv;
                    else
                        for (int c = 0; c < 7; c++) g[c * M + s] = T(0.0);
                }
            }
}

// out += sum_a D_a^T G_a   (gather form: (D^T g)(s) = [g(s-1) - g(s+1)] / 2h over interior neighbours)
template <class T> void deriv_adj_add(const T *G, T *out, int N, double h) {
    const size_t M = (size_t)N * N * N; const double inv = 1.0 / (2.0 * h);
    #pragma omp parallel for schedule(static)
    for (int x = 0; x < N; x++)
        for (int y = 0; y < N; y++)
            for (int z = 0; z < N; z++) {
                const size_t s = ((size_t)x * N + y) * N + z;
                const int k[3] = {x, y, z};
                const size_t st[3] = {(size_t)N * N, (size_t)N, 1};
                for (int a = 0; a < 3; a++) {
                    const T *g = G + 7 * M * a;
                    const bool lo = (k[a] - 1 >= 1 && k[a] - 1 <= N - 2);
                    const bool hi = (k[a] + 1 >= 1 && k[a] + 1 <= N - 2);
                    for (int c = 0; c < 7; c++) {
                        T acc(0.0);
                        if (lo) acc += g[c * M + s - st[a]];
                        if (hi) acc -= g[c * M + s + st[a]];
                        out[c * M + s] += acc * inv;
                    }
                }
            }
}

// energy (returned as double) and optional gradient. Df, G: work arrays of 21*M each.
template <class T>
double energy_grad(const T *n, T *grad, int N, double h, double mu, double gamma, int variant, T *Df, T *G) {
    const size_t M = (size_t)N * N * N;
    const double NORM = 1.0 / (32.0 * std::sqrt(2.0) * M_PI * M_PI);
    const double w = NORM * h * h * h, m2 = 2.0 * mu * mu, ih2 = 1.0 / (h * h);
    const bool useX = (variant == 1 && gamma != 0.0);
    deriv(n, Df, N, h);
    double Etot = 0.0;
    #pragma omp parallel for schedule(static) reduction(+ : Etot)
    for (int x = 0; x < N; x++)
        for (int y = 0; y < N; y++)
            for (int z = 0; z < N; z++) {
                const size_t s = ((size_t)x * N + y) * N + z;
                const int k[3] = {x, y, z};
                const size_t st[3] = {(size_t)N * N, (size_t)N, 1};
                T X[7], Dv[3][7], gX[7], gD[3][7];
                for (int c = 0; c < 7; c++) {
                    X[c] = n[c * M + s]; gX[c] = T(0.0);
                    for (int a = 0; a < 3; a++) { Dv[a][c] = Df[7 * M * a + c * M + s]; gD[a][c] = T(0.0); }
                }
                T e = m2 * (T(1.0) - X[2]);
                gX[2] -= T(m2);
                for (int a = 0; a < 3; a++) {
                    if (k[a] < N - 1)
                        for (int c = 0; c < 7; c++) {
                            T dd = n[c * M + s + st[a]] - X[c];
                            e += dd * dd * ih2;
                            gX[c] -= 2.0 * ih2 * dd;
                        }
                    if (k[a] > 0)
                        for (int c = 0; c < 7; c++) gX[c] += 2.0 * ih2 * (X[c] - n[c * M + s - st[a]]);
                }
                static const int PI_[3] = {0, 0, 1}, PJ_[3] = {1, 2, 2};
                for (int p = 0; p < 3; p++) {
                    const int i = PI_[p], j = PJ_[p];
                    const T *A = Dv[i], *B = Dv[j];
                    T aa = dot(A, A), bb = dot(B, B), ab = dot(A, B);
                    e += aa * bb - ab * ab;
                    for (int c = 0; c < 7; c++) {
                        gD[i][c] += 2.0 * (A[c] * bb - ab * B[c]);
                        gD[j][c] += 2.0 * (B[c] * aa - ab * A[c]);
                    }
                    if (useX) {
                        const T *V[3] = {X, A, B};
                        T g[3][3];
                        for (int q = 0; q < 3; q++)
                            for (int r = q; r < 3; r++) { g[q][r] = dot(V[q], V[r]); g[r][q] = g[q][r]; }
                        T cf[3][3];   // cofactor matrix (symmetric)
                        cf[0][0] = g[1][1] * g[2][2] - g[1][2] * g[1][2];
                        cf[1][1] = g[0][0] * g[2][2] - g[0][2] * g[0][2];
                        cf[2][2] = g[0][0] * g[1][1] - g[0][1] * g[0][1];
                        cf[0][1] = g[1][2] * g[0][2] - g[0][1] * g[2][2]; cf[1][0] = cf[0][1];
                        cf[0][2] = g[0][1] * g[1][2] - g[1][1] * g[0][2]; cf[2][0] = cf[0][2];
                        cf[1][2] = g[0][1] * g[0][2] - g[0][0] * g[1][2]; cf[2][1] = cf[1][2];
                        T det = g[0][0] * cf[0][0] + g[0][1] * cf[0][1] + g[0][2] * cf[0][2];
                        T c0[7], c1[7], c2[7];      // dPhi/dX = A x B, dPhi/dA = B x X, dPhi/dB = X x A
                        cross(A, B, c0); cross(B, X, c1); cross(X, A, c2);
                        T Phi = dot(X, c0);
                        e += gamma * (det - Phi * Phi);
                        T *dst[3] = {gX, gD[i], gD[j]};
                        const T *dP[3] = {c0, c1, c2};
                        for (int q = 0; q < 3; q++)
                            for (int c = 0; c < 7; c++)
                                dst[q][c] += gamma * (2.0 * (cf[q][0] * X[c] + cf[q][1] * A[c] + cf[q][2] * B[c]) - 2.0 * (Phi * dP[q][c]));
                    }
                }
                Etot += val(e);
                if (grad) {
                    for (int c = 0; c < 7; c++) {
                        grad[c * M + s] = w * gX[c];
                        for (int a = 0; a < 3; a++) G[7 * M * a + c * M + s] = w * gD[a][c];
                    }
                }
            }
    if (grad) deriv_adj_add(G, grad, N, h);
    return w * Etot;
}

} // namespace

extern "C" {

void s12_set_cross(const double *C) {   // C[i][j][k] = <e_k, e_i x e_j>, 7x7x7
    NX = 0;
    for (int i = 0; i < 7; i++)
        for (int j = 0; j < 7; j++)
            for (int k = 0; k < 7; k++) {
                double v = C[(i * 7 + j) * 7 + k];
                if (v != 0.0 && NX < 64) { XI[NX] = i; XJ[NX] = j; XK[NX] = k; XS[NX] = v; NX++; }
            }
}

int s12_ncross() { return NX; }

// work: 42*M doubles
double s12_eg(const double *n, double *grad, int N, double h, double mu, double gamma, int variant, double *work) {
    const size_t M = (size_t)N * N * N;
    return energy_grad<double>(n, grad, N, h, mu, gamma, variant, work, work + 21 * M);
}

// D_a n of the last call is in work[7*M*a ...]: exposed so the companion projection can reuse it.

// Hessian-vector product: out = (d/de) grad(n + e w) at e = 0. work: 84*M doubles; tmp: 28*M doubles
void s12_hv(const double *n, const double *w, double *out, int N, double h, double mu, double gamma, int variant,
            double *work, double *tmp) {
    const size_t M = (size_t)N * N * N;
    Dual *nd = reinterpret_cast<Dual *>(tmp);              // 7M duals = 14M doubles
    Dual *gd = reinterpret_cast<Dual *>(tmp + 14 * M);     // 7M duals
    Dual *Df = reinterpret_cast<Dual *>(work);             // 21M duals
    Dual *G = reinterpret_cast<Dual *>(work + 42 * M);     // 21M duals
    #pragma omp parallel for schedule(static)
    for (long long q = 0; q < (long long)(7 * M); q++) nd[q] = Dual(n[q], w[q]);
    energy_grad<Dual>(nd, gd, N, h, mu, gamma, variant, Df, G);
    #pragma omp parallel for schedule(static)
    for (long long q = 0; q < (long long)(7 * M); q++) out[q] = gd[q].d;
}

// acceleration a = -(g - (g.n) n) / (2 wt), zero on fixed sites
void s12_accel(const double *n, const double *g, double *a, int N, double wt) {
    const size_t M = (size_t)N * N * N; const double f = -1.0 / (2.0 * wt);
    #pragma omp parallel for schedule(static)
    for (int x = 0; x < N; x++)
        for (int y = 0; y < N; y++)
            for (int z = 0; z < N; z++) {
                const size_t s = ((size_t)x * N + y) * N + z;
                if (is_fixed(x, y, z, N)) { for (int c = 0; c < 7; c++) a[c * M + s] = 0.0; continue; }
                double gn = 0.0;
                for (int c = 0; c < 7; c++) gn += g[c * M + s] * n[c * M + s];
                for (int c = 0; c < 7; c++) a[c * M + s] = f * (g[c * M + s] - gn * n[c * M + s]);
            }
}

// v += dt a; geodesic drift of (n, v) over dt; n renormalised; v projected tangent; v = 0 on fixed sites
void s12_update(double *n, double *v, const double *a, int N, double dt) {
    const size_t M = (size_t)N * N * N;
    #pragma omp parallel for schedule(static)
    for (int x = 0; x < N; x++)
        for (int y = 0; y < N; y++)
            for (int z = 0; z < N; z++) {
                const size_t s = ((size_t)x * N + y) * N + z;
                double nn[7], vv[7];
                for (int c = 0; c < 7; c++) { nn[c] = n[c * M + s]; vv[c] = v[c * M + s] + dt * a[c * M + s]; }
                double sp = 0.0;
                for (int c = 0; c < 7; c++) sp += vv[c] * vv[c];
                sp = std::sqrt(sp);
                double n2[7], v2[7];
                if (sp > 0.0) {
                    const double th = dt * sp, cs = std::cos(th), sn = std::sin(th);
                    for (int c = 0; c < 7; c++) {
                        const double u = vv[c] / sp;
                        n2[c] = nn[c] * cs + u * sn;
                        v2[c] = (-nn[c] * sn + u * cs) * sp;
                    }
                } else {
                    for (int c = 0; c < 7; c++) { n2[c] = nn[c]; v2[c] = 0.0; }
                }
                double r = 0.0;
                for (int c = 0; c < 7; c++) r += n2[c] * n2[c];
                r = 1.0 / std::sqrt(r);
                for (int c = 0; c < 7; c++) n2[c] *= r;
                double vn = 0.0;
                for (int c = 0; c < 7; c++) vn += v2[c] * n2[c];
                const bool fx = is_fixed(x, y, z, N);
                for (int c = 0; c < 7; c++) {
                    n[c * M + s] = n2[c];
                    v[c * M + s] = fx ? 0.0 : v2[c] - vn * n2[c];
                }
            }
}

// Companion projection, pass 1: for each half-space (side 0: x > 0, side 1: x < 0) the 7 fields
// f_0..3 = Gen_q n, f_4..6 = D_ax n (Df from the last s12_eg call at this n), masked to the side and zero on fixed sites.
// Writes gram[side][7][7] and b[side][7] = <f_k, a>.
void s12_comp_gram(const double *n, const double *Df, const double *a, const double *gens, int N,
                   double *gram, double *b) {
    const size_t M = (size_t)N * N * N;
    double Gs[2][7][7] = {{{0}}}, bs[2][7] = {{0}};
    #pragma omp parallel
    {
        double Gl[2][7][7] = {{{0}}}, bl[2][7] = {{0}};
        #pragma omp for schedule(static)
        for (int x = 0; x < N; x++) {
            const int side = (2 * x > N - 1) ? 0 : 1;
            for (int y = 0; y < N; y++)
                for (int z = 0; z < N; z++) {
                    if (is_fixed(x, y, z, N)) continue;
                    const size_t s = ((size_t)x * N + y) * N + z;
                    double f[7][7], nn[7], aa[7];
                    for (int c = 0; c < 7; c++) { nn[c] = n[c * M + s]; aa[c] = a[c * M + s]; }
                    for (int q = 0; q < 4; q++)
                        for (int r = 0; r < 7; r++) {
                            double t = 0.0;
                            for (int c = 0; c < 7; c++) t += gens[(q * 7 + r) * 7 + c] * nn[c];
                            f[q][r] = t;
                        }
                    for (int ax = 0; ax < 3; ax++)
                        for (int c = 0; c < 7; c++) f[4 + ax][c] = Df[7 * M * ax + c * M + s];
                    for (int p = 0; p < 7; p++) {
                        double t = 0.0;
                        for (int c = 0; c < 7; c++) t += f[p][c] * aa[c];
                        bl[side][p] += t;
                        for (int q = p; q < 7; q++) {
                            double u = 0.0;
                            for (int c = 0; c < 7; c++) u += f[p][c] * f[q][c];
                            Gl[side][p][q] += u;
                        }
                    }
                }
        }
        #pragma omp critical
        {
            for (int sd = 0; sd < 2; sd++)
                for (int p = 0; p < 7; p++) {
                    bs[sd][p] += bl[sd][p];
                    for (int q = p; q < 7; q++) Gs[sd][p][q] += Gl[sd][p][q];
                }
        }
    }
    for (int sd = 0; sd < 2; sd++)
        for (int p = 0; p < 7; p++) {
            b[sd * 7 + p] = bs[sd][p];
            for (int q = 0; q < 7; q++) gram[(sd * 7 + p) * 7 + q] = (q >= p) ? Gs[sd][p][q] : Gs[sd][q][p];
        }
}

// pass 2: a -= sum_k coef[side][k] f_k on that side (non-fixed sites)
void s12_comp_sub(const double *n, const double *Df, double *a, const double *gens, int N, const double *coef) {
    const size_t M = (size_t)N * N * N;
    #pragma omp parallel for schedule(static)
    for (int x = 0; x < N; x++) {
        const int side = (2 * x > N - 1) ? 0 : 1;
        const double *cf = coef + 7 * side;
        for (int y = 0; y < N; y++)
            for (int z = 0; z < N; z++) {
                if (is_fixed(x, y, z, N)) continue;
                const size_t s = ((size_t)x * N + y) * N + z;
                double nn[7], corr[7] = {0};
                for (int c = 0; c < 7; c++) nn[c] = n[c * M + s];
                for (int q = 0; q < 4; q++)
                    for (int r = 0; r < 7; r++) {
                        double t = 0.0;
                        for (int c = 0; c < 7; c++) t += gens[(q * 7 + r) * 7 + c] * nn[c];
                        corr[r] += cf[q] * t;
                    }
                for (int ax = 0; ax < 3; ax++)
                    for (int c = 0; c < 7; c++) corr[c] += cf[4 + ax] * Df[7 * M * ax + c * M + s];
                for (int c = 0; c < 7; c++) a[c * M + s] -= corr[c];
            }
    }
}

} // extern "C"
