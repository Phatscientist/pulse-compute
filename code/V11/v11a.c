/* V11 Round 11 Block A kernels (independent implementation from round11_directive.md §2).
   Double precision, no fast-math. Build: gcc -O2 -fopenmp -fPIC -shared v11a.c -o libv11a.so -lm
   Full-grid arrays are C-ordered (comp, i, j, k), N^3 per component.
   Packed meat arrays (for the eigen-solver) hold only free sites (coords 2..N-3), ni = N-4 per axis. */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>

#define IDX(i, j, k) (((size_t)(i) * N + (j)) * N + (k))

double v11_norm(void) { return 1.0 / (32.0 * sqrt(2.0) * M_PI * M_PI); }

/* central difference along axis a of component array f (N^3), 0 on outermost layer */
static inline double dif(const double *f, int N, double h, int i, int j, int k, int a) {
    int c[3] = {i, j, k};
    if (c[a] < 1 || c[a] > N - 2) return 0.0;
    size_t s = (a == 0) ? (size_t)N * N : (a == 1 ? (size_t)N : 1);
    size_t o = IDX(i, j, k);
    return (f[o + s] - f[o - s]) / (2.0 * h);
}

static inline double det3(const double *x, const double *y, const double *z) {
    return x[0] * (y[1] * z[2] - y[2] * z[1]) - x[1] * (y[0] * z[2] - y[2] * z[0]) + x[2] * (y[0] * z[1] - y[1] * z[0]);
}

/* adjugate of symmetric 3x3 */
static inline void adj3(const double G[3][3], double A[3][3]) {
    A[0][0] = G[1][1] * G[2][2] - G[1][2] * G[2][1];
    A[0][1] = -(G[0][1] * G[2][2] - G[0][2] * G[2][1]);
    A[0][2] = G[0][1] * G[1][2] - G[0][2] * G[1][1];
    A[1][0] = -(G[1][0] * G[2][2] - G[1][2] * G[2][0]);
    A[1][1] = G[0][0] * G[2][2] - G[0][2] * G[2][0];
    A[1][2] = -(G[0][0] * G[1][2] - G[0][2] * G[1][0]);
    A[2][0] = G[1][0] * G[2][1] - G[1][1] * G[2][0];
    A[2][1] = -(G[0][0] * G[2][1] - G[0][1] * G[2][0]);
    A[2][2] = G[0][0] * G[1][1] - G[0][1] * G[1][0];
}

static inline double dotn(const double *a, const double *b, int n) {
    double s = 0; for (int q = 0; q < n; q++) s += a[q] * b[q]; return s;
}

/* cross product on Im O via sparse triple list (a, b, c, v): out_c += v x_a y_b ; ncomp 7.
   variant F: 3D cross of core parts only. */
static inline void crossv(int variant, int nt, const int *ta, const int *tb, const int *tc, const double *tv,
                          const double *x, const double *y, double *out) {
    for (int q = 0; q < 7; q++) out[q] = 0.0;
    if (variant == 2) {
        for (int t = 0; t < nt; t++) out[tc[t]] += tv[t] * x[ta[t]] * y[tb[t]];
    } else {
        out[0] = x[1] * y[2] - x[2] * y[1]; out[1] = x[2] * y[0] - x[0] * y[2]; out[2] = x[0] * y[1] - x[1] * y[0];
    }
}

/* ---------------- energy7 (ncomp 3 or 7); variant 0: S6-0, 1: S6-F, 2: S6-A ---------------- */
double v11_energy(int N, double h, int nc, int variant, double gamma, double mu2, const double *n,
                  int nt, const int *ta, const int *tb, const int *tc, const double *tv) {
    size_t N3 = (size_t)N * N * N;
    long double tot = 0.0L;
    #pragma omp parallel for reduction(+:tot) schedule(static)
    for (int i = 0; i < N; i++) {
        long double row = 0.0L;
        for (int j = 0; j < N; j++) for (int k = 0; k < N; k++) {
            size_t o = IDX(i, j, k);
            double e = 0.0, D[3][7], x[7];
            for (int c = 0; c < nc; c++) x[c] = n[c * N3 + o];
            /* forward links */
            if (i < N - 1) { double s = 0; for (int c = 0; c < nc; c++) { double d = n[c * N3 + o + (size_t)N * N] - x[c]; s += d * d; } e += s / (h * h); }
            if (j < N - 1) { double s = 0; for (int c = 0; c < nc; c++) { double d = n[c * N3 + o + N] - x[c]; s += d * d; } e += s / (h * h); }
            if (k < N - 1) { double s = 0; for (int c = 0; c < nc; c++) { double d = n[c * N3 + o + 1] - x[c]; s += d * d; } e += s / (h * h); }
            for (int a = 0; a < 3; a++) for (int c = 0; c < nc; c++) D[a][c] = dif(n + c * N3, N, h, i, j, k, a);
            static const int P[3][2] = {{0, 1}, {0, 2}, {1, 2}};
            for (int p = 0; p < 3; p++) {
                const double *A = D[P[p][0]], *B = D[P[p][1]];
                double aa = dotn(A, A, nc), bb = dotn(B, B, nc), ab = dotn(A, B, nc);
                e += aa * bb - ab * ab;
                if (variant != 0 && gamma != 0.0) {
                    double xx = dotn(x, x, nc), xa = dotn(x, A, nc), xb = dotn(x, B, nc);
                    double G[3][3] = {{xx, xa, xb}, {xa, aa, ab}, {xb, ab, bb}};
                    double g = G[0][0] * (G[1][1] * G[2][2] - G[1][2] * G[2][1]) - G[0][1] * (G[1][0] * G[2][2] - G[1][2] * G[2][0])
                             + G[0][2] * (G[1][0] * G[2][1] - G[1][1] * G[2][0]);
                    double Phi;
                    if (variant == 2) { double yz[7]; crossv(2, nt, ta, tb, tc, tv, A, B, yz); Phi = dotn(x, yz, 7); }
                    else Phi = det3(x, A, B);
                    e += gamma * (g - Phi * Phi);
                }
            }
            e += mu2 * (1.0 - x[2]);
            row += e;
        }
        tot += row;
    }
    return (double)((long double)(v11_norm() * h * h * h) * tot);
}

/* ---------------- Euclidean gradient (ncomp 3 or 7) ----------------
   G: scratch of size 3*nc*N3 (caller supplies, zeroed here); out: nc*N3 */
void v11_grad(int N, double h, int nc, int variant, double gamma, double mu2, const double *n,
              int nt, const int *ta, const int *tb, const int *tc, const double *tv, double *G, double *out) {
    size_t N3 = (size_t)N * N * N;
    memset(G, 0, sizeof(double) * 3 * nc * N3);
    memset(out, 0, sizeof(double) * nc * N3);
    double s = v11_norm() * h * h * h;
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < N; i++) for (int j = 0; j < N; j++) for (int k = 0; k < N; k++) {
        size_t o = IDX(i, j, k);
        double D[3][7], x[7], gx[7], gd[3][7];
        for (int c = 0; c < nc; c++) { x[c] = n[c * N3 + o]; gx[c] = 0; gd[0][c] = gd[1][c] = gd[2][c] = 0; }
        /* e2 links touching this site (gather form; thread-safe) */
        int cc[3] = {i, j, k}; size_t st[3] = {(size_t)N * N, (size_t)N, 1};
        for (int a = 0; a < 3; a++) {
            if (cc[a] < N - 1) for (int c = 0; c < nc; c++) gx[c] -= 2.0 * (n[c * N3 + o + st[a]] - x[c]) / (h * h);
            if (cc[a] > 0) for (int c = 0; c < nc; c++) gx[c] += 2.0 * (x[c] - n[c * N3 + o - st[a]]) / (h * h);
        }
        for (int a = 0; a < 3; a++) for (int c = 0; c < nc; c++) D[a][c] = dif(n + c * N3, N, h, i, j, k, a);
        static const int P[3][2] = {{0, 1}, {0, 2}, {1, 2}};
        for (int p = 0; p < 3; p++) {
            int ia = P[p][0], ib = P[p][1];
            const double *A = D[ia], *B = D[ib];
            double aa = dotn(A, A, nc), bb = dotn(B, B, nc), ab = dotn(A, B, nc);
            for (int c = 0; c < nc; c++) { gd[ia][c] += 2 * (A[c] * bb - ab * B[c]); gd[ib][c] += 2 * (B[c] * aa - ab * A[c]); }
            if (variant != 0 && gamma != 0.0) {
                const double *V[3] = {x, A, B};
                double Gm[3][3], Ad[3][3];
                for (int p1 = 0; p1 < 3; p1++) for (int q1 = 0; q1 < 3; q1++) Gm[p1][q1] = dotn(V[p1], V[q1], nc);
                adj3(Gm, Ad);
                double yz[7], zx[7], xy[7], Phi;
                if (variant == 2) { crossv(2, nt, ta, tb, tc, tv, A, B, yz); crossv(2, nt, ta, tb, tc, tv, B, x, zx); crossv(2, nt, ta, tb, tc, tv, x, A, xy); }
                else { crossv(1, nt, ta, tb, tc, tv, A, B, yz); crossv(1, nt, ta, tb, tc, tv, B, x, zx); crossv(1, nt, ta, tb, tc, tv, x, A, xy); }
                Phi = (variant == 2) ? dotn(x, yz, 7) : det3(x, A, B);
                double *dP[3] = {yz, zx, xy};
                double *tgt[3] = {gx, gd[ia], gd[ib]};
                for (int p1 = 0; p1 < 3; p1++) for (int c = 0; c < nc; c++) {
                    double v = 0; for (int q1 = 0; q1 < 3; q1++) v += Ad[p1][q1] * V[q1][c];
                    tgt[p1][c] += gamma * (2 * v - 2 * Phi * dP[p1][c]);
                }
            }
        }
        if (nc > 2) gx[2] -= mu2;
        for (int c = 0; c < nc; c++) {
            out[c * N3 + o] = s * gx[c];
            for (int a = 0; a < 3; a++) G[(a * nc + c) * N3 + o] = s * gd[a][c];
        }
    }
    /* out += sum_a D_a^T G_a ; (D^T g)[j] = (g[j-1] - g[j+1])/(2h), g = 0 outside [1, N-2] */
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < N; i++) for (int j = 0; j < N; j++) for (int k = 0; k < N; k++) {
        size_t o = IDX(i, j, k); int cc[3] = {i, j, k}; size_t st[3] = {(size_t)N * N, (size_t)N, 1};
        for (int a = 0; a < 3; a++) {
            int lo = cc[a] - 1, hi = cc[a] + 1;
            for (int c = 0; c < nc; c++) {
                const double *g = G + (size_t)(a * nc + c) * N3;
                double v = 0;
                if (lo >= 1 && lo <= N - 2) v += g[o - st[a]];
                if (hi >= 1 && hi <= N - 2) v -= g[o + st[a]];
                out[c * N3 + o] += v / (2 * h);
            }
        }
    }
}

/* ---------------- meat Hessian apply ----------------
   n0c: core field (3, N^3) full grid; lam: (N^3) full grid (0 on fixed sites);
   K: meat x meat -> core tensor, K[(a*4+b)*3+c] (only for m = 4, variant A);
   win/wout: (ncol, m, ni^3) packed free sites; scale multiplies the result.
   result = scale * ( NORM h^3 grad_w Q(w) - lam w ). */
static inline double wget(const double *w, int ni, int i, int j, int k) {
    /* (i,j,k) full-grid coords; free sites 2..N-3 -> packed 0..ni-1 */
    i -= 2; j -= 2; k -= 2;
    if (i < 0 || j < 0 || k < 0 || i >= ni || j >= ni || k >= ni) return 0.0;
    return w[((size_t)i * ni + j) * ni + k];
}

void v11_meat_apply(int N, double h, int m, int variant, double gamma, const double *n0c, const double *lam,
                    const double *K, int ncol, const double *win, double *wout, double scale) {
    int ni = N - 4; size_t nf = (size_t)ni * ni * ni; size_t NN = (size_t)N * N; size_t N3 = NN * N;
    int Mx = 4;                                 /* max m */
    /* rolling buffers: ga[slot][col][a][q][j*N+k] */
    size_t slab = NN;
    size_t per = (size_t)ncol * 3 * m * slab;
    double *ga = (double *)calloc(3 * per, sizeof(double));
    double nh3 = v11_norm() * h * h * h;
    (void)Mx;
    memset(wout, 0, sizeof(double) * (size_t)ncol * m * nf);
    for (int it = 1; it <= N - 2; it++) {
        /* compute ga for slab it (all j,k in [1, N-2]) */
        double *gs = ga + (size_t)(it % 3) * per;
        memset(gs, 0, sizeof(double) * per);
        #pragma omp parallel for schedule(static)
        for (int j = 1; j <= N - 2; j++) for (int k = 1; k <= N - 2; k++) {
            size_t o = IDX(it, j, k);
            double x0[3], y[3][3];
            for (int c = 0; c < 3; c++) { x0[c] = n0c[c * N3 + o]; for (int a = 0; a < 3; a++) y[a][c] = dif(n0c + c * N3, N, h, it, j, k, a); }
            double Aa[3] = {dotn(y[0], y[0], 3), dotn(y[1], y[1], 3), dotn(y[2], y[2], 3)};
            static const int P[3][2] = {{0, 1}, {0, 2}, {1, 2}};
            double Ad[3][3][3], phi[3], Km[4][4][4]; /* Km[0]=K(x0), Km[1..3]=K(y_a) */
            int useX = (variant != 0 && gamma != 0.0);
            if (useX) {
                for (int p = 0; p < 3; p++) {
                    const double *V[3] = {x0, y[P[p][0]], y[P[p][1]]}; double Gm[3][3];
                    for (int p1 = 0; p1 < 3; p1++) for (int q1 = 0; q1 < 3; q1++) Gm[p1][q1] = dotn(V[p1], V[q1], 3);
                    adj3(Gm, Ad[p]); phi[p] = det3(V[0], V[1], V[2]);
                }
                if (variant == 2) {
                    const double *cv[4] = {x0, y[0], y[1], y[2]};
                    for (int t = 0; t < 4; t++) for (int a = 0; a < 4; a++) for (int b = 0; b < 4; b++) {
                        double v = 0; for (int c = 0; c < 3; c++) v += K[(a * 4 + b) * 3 + c] * cv[t][c]; Km[t][a][b] = v;
                    }
                }
            }
            for (int col = 0; col < ncol; col++) {
                const double *w = win + (size_t)col * m * nf;
                double wv[4], Dw[3][4], g[3][4];
                for (int q = 0; q < m; q++) {
                    const double *wq = w + q * nf;
                    wv[q] = wget(wq, ni, it, j, k);
                    Dw[0][q] = (wget(wq, ni, it + 1, j, k) - wget(wq, ni, it - 1, j, k)) / (2 * h);
                    Dw[1][q] = (wget(wq, ni, it, j + 1, k) - wget(wq, ni, it, j - 1, k)) / (2 * h);
                    Dw[2][q] = (wget(wq, ni, it, j, k + 1) - wget(wq, ni, it, j, k - 1)) / (2 * h);
                    g[0][q] = g[1][q] = g[2][q] = 0.0;
                }
                for (int p = 0; p < 3; p++) {
                    int a = P[p][0], b = P[p][1];
                    double T = dotn(y[a], y[b], 3);
                    for (int q = 0; q < m; q++) {
                        g[a][q] += 2 * Aa[b] * Dw[a][q] - 2 * T * Dw[b][q];
                        g[b][q] += 2 * Aa[a] * Dw[b][q] - 2 * T * Dw[a][q];
                    }
                    if (useX) {
                        const double *d[3] = {wv, Dw[a], Dw[b]};
                        double dd[3][4];
                        for (int p1 = 0; p1 < 3; p1++) for (int q = 0; q < m; q++) {
                            double v = 0; for (int r = 0; r < 3; r++) v += Ad[p][p1][r] * d[r][q]; dd[p1][q] = 2 * v;
                        }
                        if (variant == 2) {
                            /* S = w.K(z0) a + b.K(y0) w + a.K(x0) b ; x0 = n0, y0 = D_a n0, z0 = D_b n0 */
                            double (*Kx)[4] = Km[0], (*Ky)[4] = Km[1 + a], (*Kz)[4] = Km[1 + b];
                            double f2 = 2 * phi[p];
                            const double *A_ = Dw[a], *B_ = Dw[b];
                            for (int q = 0; q < 4; q++) {
                                double sw = 0, sa = 0, sb = 0;
                                for (int r = 0; r < 4; r++) {
                                    sw += Kz[q][r] * A_[r] - Ky[q][r] * B_[r];
                                    sa += -Kz[q][r] * wv[r] + Kx[q][r] * B_[r];
                                    sb += Ky[q][r] * wv[r] - Kx[q][r] * A_[r];
                                }
                                dd[0][q] -= f2 * sw; dd[1][q] -= f2 * sa; dd[2][q] -= f2 * sb;
                            }
                        }
                        /* site term dd[0] belongs to w(s): store in g-slot via separate accumulation below */
                        for (int q = 0; q < m; q++) { g[a][q] += gamma * dd[1][q]; g[b][q] += gamma * dd[2][q]; }
                        /* local (non-derivative) term: put directly into output later; keep in wout via buffer */
                        /* we store it in a 4th pseudo-buffer: reuse by adding to wout after; see below */
                        if (it >= 2 && it <= N - 3 && j >= 2 && j <= N - 3 && k >= 2 && k <= N - 3) {
                            double *wo = wout + (size_t)col * m * nf;
                            size_t po = ((size_t)(it - 2) * ni + (j - 2)) * ni + (k - 2);
                            for (int q = 0; q < m; q++) wo[q * nf + po] += scale * nh3 * gamma * dd[0][q];
                        }
                    }
                }
                double *gsc = gs + (size_t)col * 3 * m * slab;
                for (int a2 = 0; a2 < 3; a2++) for (int q = 0; q < m; q++) gsc[(a2 * m + q) * slab + (size_t)j * N + k] = g[a2][q];
            }
        }
        /* finalize slab it-1 (needs ga at it-2, it-1, it) */
        int io = it - 1;
        if (io >= 2 && io <= N - 3) {
            double *gm = ga + (size_t)((io - 1) % 3) * per, *g0 = ga + (size_t)(io % 3) * per, *gp = ga + (size_t)((io + 1) % 3) * per;
            #pragma omp parallel for schedule(static)
            for (int j = 2; j <= N - 3; j++) for (int k = 2; k <= N - 3; k++) {
                size_t o = IDX(io, j, k);
                size_t po = ((size_t)(io - 2) * ni + (j - 2)) * ni + (k - 2);
                size_t sl = (size_t)j * N + k;
                for (int col = 0; col < ncol; col++) {
                    const double *w = win + (size_t)col * m * nf; double *wo = wout + (size_t)col * m * nf;
                    size_t cb = (size_t)col * 3 * m * slab;
                    for (int q = 0; q < m; q++) {
                        const double *wq = w + q * nf;
                        double wc = wq[po];
                        double q2 = 0;
                        q2 += wc - wget(wq, ni, io + 1, j, k); q2 += wc - wget(wq, ni, io - 1, j, k);
                        q2 += wc - wget(wq, ni, io, j + 1, k); q2 += wc - wget(wq, ni, io, j - 1, k);
                        q2 += wc - wget(wq, ni, io, j, k + 1); q2 += wc - wget(wq, ni, io, j, k - 1);
                        q2 *= 2.0 / (h * h);
                        double dt = 0;
                        dt += (gm[cb + (0 * m + q) * slab + sl] - gp[cb + (0 * m + q) * slab + sl]);
                        dt += (g0[cb + (1 * m + q) * slab + sl - N] - g0[cb + (1 * m + q) * slab + sl + N]);
                        dt += (g0[cb + (2 * m + q) * slab + sl - 1] - g0[cb + (2 * m + q) * slab + sl + 1]);
                        dt /= (2 * h);
                        wo[q * nf + po] += scale * (nh3 * (q2 + dt) - lam[o] * wc);
                    }
                }
            }
        }
    }
    free(ga);
}
