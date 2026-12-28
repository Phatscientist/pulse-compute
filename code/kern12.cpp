// V12 (Round 12) kernel: Round 11 S6 energy (variant "A": octonionic Phi; gamma = 0 gives S6-0), its Euclidean
// gradient, the exact Jacobian-vector product of the gradient (dual numbers), and the arrested Newton flow.
// Written independently of the kit. Fields are site-major: f[(site)*7 + c], site = (x*N + y)*N + z.
// Lattice: e2 on forward links (|n(s+e_a) - n(s)|^2 / h^2); D_a central (n(k+1) - n(k-1))/(2h) for 1 <= k <= N-2,
// zero on k = 0, N-1; mass 2 mu^2 (1 - n_3) on every site; prefactor NORM h^3, NORM = 1/(32 sqrt2 pi^2).
// Build: g++ -O2 -fopenmp -fPIC -shared kern12.cpp -o libkern12.so   (double precision, never -ffast-math)
#include <cmath>
#include <cstring>
#include <cstdint>
#include <vector>

static int XI[7][7];      // e_a x e_b = XS[a][b] e_{XI[a][b]}
static double XS[7][7];

extern "C" void v12_set_cross(const int32_t *idx, const double *sgn) {
    for (int a = 0; a < 7; a++) for (int b = 0; b < 7; b++) { XI[a][b] = idx[a * 7 + b]; XS[a][b] = sgn[a * 7 + b]; }
}

struct Dual { double v, d; };
static inline Dual operator+(Dual a, Dual b) { return {a.v + b.v, a.d + b.d}; }
static inline Dual operator-(Dual a, Dual b) { return {a.v - b.v, a.d - b.d}; }
static inline Dual operator-(Dual a) { return {-a.v, -a.d}; }
static inline Dual operator*(Dual a, Dual b) { return {a.v * b.v, a.v * b.d + a.d * b.v}; }
static inline Dual operator*(double s, Dual a) { return {s * a.v, s * a.d}; }
static inline Dual operator*(Dual a, double s) { return {s * a.v, s * a.d}; }
static inline Dual &operator+=(Dual &a, Dual b) { a.v += b.v; a.d += b.d; return a; }
static inline Dual &operator-=(Dual &a, Dual b) { a.v -= b.v; a.d -= b.d; return a; }
static inline double val(double x) { return x; }
static inline double val(Dual x) { return x.v; }
template <class T> static inline T zero() { return T{}; }

template <class T> static inline T dot(const T *u, const T *v) {
    T s = u[0] * v[0];
    for (int c = 1; c < 7; c++) s += u[c] * v[c];
    return s;
}
template <class T> static inline void crossp(const T *u, const T *v, T *o) {
    for (int c = 0; c < 7; c++) o[c] = zero<T>();
    for (int a = 0; a < 7; a++) for (int b = 0; b < 7; b++) if (a != b) o[XI[a][b]] += XS[a][b] * (u[a] * v[b]);
}

// Pass 1: energy, local gradient terms into grad, P[s][a][c] = s * de/d(D_a n)_c at site s. Pass 2: grad += D^T P.
template <class T>
static double eg_impl(const T *n, T *grad, T *P, int N, double h, double mu, double gamma, int variant) {
    const double NORM = 1.0 / (32.0 * std::sqrt(2.0) * M_PI * M_PI), s = NORM * h * h * h, mu2 = 2.0 * mu * mu;
    const double ih2 = 1.0 / (h * h), i2h = 1.0 / (2.0 * h);
    const long NN = (long)N * N;
    const long stride[3] = {NN, (long)N, 1};
    const int pi_[3] = {0, 0, 1}, pj_[3] = {1, 2, 2};
    double Etot = 0.0;
    #pragma omp parallel for reduction(+ : Etot) schedule(static)
    for (int x = 0; x < N; x++) {
        for (int y = 0; y < N; y++) for (int z = 0; z < N; z++) {
            const long si = (long)x * NN + (long)y * N + z;
            const int kk[3] = {x, y, z};
            const T *X = n + si * 7;
            T Dl[3][7], Pl[3][7], g[7];
            double e = 0.0;
            for (int c = 0; c < 7; c++) g[c] = zero<T>();
            for (int a = 0; a < 3; a++) {
                const long st = stride[a];
                const bool in = kk[a] >= 1 && kk[a] <= N - 2;
                for (int c = 0; c < 7; c++) {
                    Dl[a][c] = in ? (n[(si + st) * 7 + c] - n[(si - st) * 7 + c]) * i2h : zero<T>();
                    Pl[a][c] = zero<T>();
                }
                if (kk[a] < N - 1) {
                    for (int c = 0; c < 7; c++) {
                        T df = n[(si + st) * 7 + c] - X[c];
                        e += val(df) * val(df) * ih2;
                        g[c] -= (2.0 * ih2) * df;
                    }
                }
                if (kk[a] > 0) {
                    for (int c = 0; c < 7; c++) g[c] += (2.0 * ih2) * (X[c] - n[(si - st) * 7 + c]);
                }
            }
            e += mu2 * (1.0 - val(X[2]));
            for (int p = 0; p < 3; p++) {
                const int i = pi_[p], j = pj_[p];
                const T *A = Dl[i], *B = Dl[j];
                T aa = dot(A, A), bb = dot(B, B), ab = dot(A, B);
                e += val(aa) * val(bb) - val(ab) * val(ab);
                for (int c = 0; c < 7; c++) {
                    Pl[i][c] += 2.0 * (A[c] * bb - ab * B[c]);
                    Pl[j][c] += 2.0 * (B[c] * aa - ab * A[c]);
                }
                if (variant == 1 && gamma != 0.0) {
                    const T *V[3] = {X, A, B};
                    T G[3][3];
                    for (int q = 0; q < 3; q++) for (int r = q; r < 3; r++) { G[q][r] = dot(V[q], V[r]); G[r][q] = G[q][r]; }
                    T C[3][3];   // cofactor matrix (symmetric)
                    C[0][0] = G[1][1] * G[2][2] - G[1][2] * G[1][2];
                    C[1][1] = G[0][0] * G[2][2] - G[0][2] * G[0][2];
                    C[2][2] = G[0][0] * G[1][1] - G[0][1] * G[0][1];
                    C[0][1] = G[1][2] * G[0][2] - G[0][1] * G[2][2];
                    C[0][2] = G[0][1] * G[1][2] - G[1][1] * G[0][2];
                    C[1][2] = G[0][1] * G[0][2] - G[0][0] * G[1][2];
                    C[1][0] = C[0][1]; C[2][0] = C[0][2]; C[2][1] = C[1][2];
                    T det = G[0][0] * C[0][0] + G[0][1] * C[0][1] + G[0][2] * C[0][2];
                    T cAB[7], cBX[7], cXA[7];
                    crossp(A, B, cAB); crossp(B, X, cBX); crossp(X, A, cXA);
                    T Phi = dot(X, cAB);
                    e += gamma * (val(det) - val(Phi) * val(Phi));
                    const T *dPhi[3] = {cAB, cBX, cXA};
                    T *dst[3] = {g, Pl[i], Pl[j]};
                    for (int q = 0; q < 3; q++)
                        for (int c = 0; c < 7; c++)
                            dst[q][c] += gamma * (2.0 * (C[q][0] * X[c] + C[q][1] * A[c] + C[q][2] * B[c]) - 2.0 * (Phi * dPhi[q][c]));
                }
            }
            g[2] -= T{mu2};
            Etot += e;
            for (int c = 0; c < 7; c++) grad[si * 7 + c] = s * g[c];
            for (int a = 0; a < 3; a++) for (int c = 0; c < 7; c++) P[(si * 3 + a) * 7 + c] = s * Pl[a][c];
        }
    }
    #pragma omp parallel for schedule(static)
    for (int x = 0; x < N; x++) {
        for (int y = 0; y < N; y++) for (int z = 0; z < N; z++) {
            const long si = (long)x * NN + (long)y * N + z;
            const int kk[3] = {x, y, z};
            for (int a = 0; a < 3; a++) {
                const long st = stride[a];
                const bool lo = (kk[a] - 1 >= 1) && (kk[a] - 1 <= N - 2);   // site k-1 has a valid D
                const bool hi = (kk[a] + 1 >= 1) && (kk[a] + 1 <= N - 2);
                for (int c = 0; c < 7; c++) {
                    T acc = zero<T>();
                    if (lo) acc += P[((si - st) * 3 + a) * 7 + c];
                    if (hi) acc -= P[((si + st) * 3 + a) * 7 + c];
                    grad[si * 7 + c] += i2h * acc;
                }
            }
        }
    }
    return s * Etot;
}

extern "C" double v12_eg(const double *n, double *grad, double *P, int N, double h, double mu, double gamma, int variant) {
    return eg_impl<double>(n, grad, P, N, h, mu, gamma, variant);
}

// Jacobian-vector product: out = d/de grad(n + e w) at e = 0. work: 7*M doubles x2 (n, w packed) handled here.
extern "C" void v12_jvp(const double *n, const double *w, double *out, double *gval, int N, double h, double mu,
                        double gamma, int variant) {
    const long M = (long)N * N * N;
    std::vector<Dual> nd(7 * M), gd(7 * M), Pd(21 * M);
    #pragma omp parallel for schedule(static)
    for (long k = 0; k < 7 * M; k++) nd[k] = Dual{n[k], w[k]};
    eg_impl<Dual>(nd.data(), gd.data(), Pd.data(), N, h, mu, gamma, variant);
    #pragma omp parallel for schedule(static)
    for (long k = 0; k < 7 * M; k++) { out[k] = gd[k].d; if (gval) gval[k] = gd[k].v; }
}

// One drift: a = -(g - (g.n) n)/(2 wgt) (0 on fixed), v += dt a, geodesic drift, renormalise, project v, v = 0 on fixed.
static void drift(double *n, double *v, const double *g, const uint8_t *fixed, long M, double dt, double wgt) {
    #pragma omp parallel for schedule(static)
    for (long si = 0; si < M; si++) {
        double *ns = n + si * 7, *vs = v + si * 7;
        const double *gs = g + si * 7;
        if (fixed[si]) { for (int c = 0; c < 7; c++) vs[c] = 0.0; continue; }
        double gn = 0.0;
        for (int c = 0; c < 7; c++) gn += gs[c] * ns[c];
        for (int c = 0; c < 7; c++) vs[c] += dt * (-(gs[c] - gn * ns[c]) / (2.0 * wgt));
        double sp = 0.0;
        for (int c = 0; c < 7; c++) sp += vs[c] * vs[c];
        sp = std::sqrt(sp);
        double n2[7], v2[7];
        if (sp > 0.0) {
            const double th = dt * sp, cs = std::cos(th), sn = std::sin(th);
            for (int c = 0; c < 7; c++) {
                const double u = vs[c] / sp;
                n2[c] = ns[c] * cs + u * sn;
                v2[c] = (-ns[c] * sn + u * cs) * sp;
            }
        } else {
            for (int c = 0; c < 7; c++) { n2[c] = ns[c]; v2[c] = 0.0; }
        }
        double nn = 0.0;
        for (int c = 0; c < 7; c++) nn += n2[c] * n2[c];
        nn = std::sqrt(nn);
        for (int c = 0; c < 7; c++) n2[c] /= nn;
        double vn = 0.0;
        for (int c = 0; c < 7; c++) vn += v2[c] * n2[c];
        for (int c = 0; c < 7; c++) { ns[c] = n2[c]; vs[c] = v2[c] - vn * n2[c]; }
    }
}

// nsteps of the arrested Newton flow. On entry g = grad at n and *E_old = previous energy (arrest reference).
// hist receives the energy after each step. Returns the energy at the end (g updated to match).
extern "C" double v12_flow(double *n, double *v, double *g, double *P, const uint8_t *fixed, int N, double h,
                           double mu, double gamma, int variant, double dt, int nsteps, double *E_old, double *hist) {
    const long M = (long)N * N * N;
    const double NORM = 1.0 / (32.0 * std::sqrt(2.0) * M_PI * M_PI), wgt = NORM * h * h * h;
    double E = *E_old;
    for (int it = 0; it < nsteps; it++) {
        drift(n, v, g, fixed, M, dt, wgt);
        E = eg_impl<double>(n, g, P, N, h, mu, gamma, variant);
        if (E > *E_old) std::memset(v, 0, sizeof(double) * 7 * M);
        *E_old = E;
        hist[it] = E;
    }
    return E;
}
