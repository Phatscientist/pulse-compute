/* Round 12 reference kernel (Claude): energy7 and grad7 of lane_a_ref.py for variant "A" (octonionic phi) or "0",
   field n of shape (7, N, N, N), C order, double precision. Same lattice conventions (D central, zero on the
   outermost layer of its axis; DT exact adjoint; e2 on forward links; mass mu2 (1 - n3) on every site).
   Build: cc -O2 -fopenmp -fPIC -shared k12.c -o libk12.so   (no -ffast-math) */
#include <math.h>
#include <stdlib.h>
#include <string.h>
static int CT[42][3]; static double CV[42]; static int NC = 0;   /* (a,b,c,val): (u x v)_c += val u_a v_b */
void k12_set_cross(const double *C) {          /* C[a][b][c] flattened 7x7x7 */
    NC = 0;
    for (int a = 0; a < 7; a++) for (int b = 0; b < 7; b++) for (int c = 0; c < 7; c++) {
        double v = C[(a * 7 + b) * 7 + c];
        if (v != 0.0 && NC < 42) { CT[NC][0] = a; CT[NC][1] = b; CT[NC][2] = c; CV[NC] = v; NC++; }
    }
}
static inline void cross7(const double *u, const double *v, double *o) {
    for (int c = 0; c < 7; c++) o[c] = 0.0;
    for (int k = 0; k < NC; k++) o[CT[k][2]] += CV[k] * u[CT[k][0]] * v[CT[k][1]];
}
static inline double dot7(const double *u, const double *v) { double s = 0; for (int c = 0; c < 7; c++) s += u[c] * v[c]; return s; }
#define IDX(x, y, z) (((size_t)(x) * N + (y)) * N + (z))
static void Dop(const double *f, double *g, int N, double h, int a) {
    size_t M = (size_t)N * N * N;
    #pragma omp parallel for collapse(2)
    for (int x = 0; x < N; x++) for (int y = 0; y < N; y++) for (int z = 0; z < N; z++) {
        int k = a == 0 ? x : (a == 1 ? y : z);
        size_t s = IDX(x, y, z), st = a == 0 ? (size_t)N * N : (a == 1 ? (size_t)N : 1);
        for (int c = 0; c < 7; c++)
            g[c * M + s] = (k >= 1 && k <= N - 2) ? (f[c * M + s + st] - f[c * M + s - st]) / (2 * h) : 0.0;
    }
}
static void DTadd(const double *g, double *out, int N, double h, int a) {   /* out += DT g */
    size_t M = (size_t)N * N * N;
    #pragma omp parallel for collapse(2)
    for (int x = 0; x < N; x++) for (int y = 0; y < N; y++) for (int z = 0; z < N; z++) {
        int k = a == 0 ? x : (a == 1 ? y : z);
        size_t s = IDX(x, y, z), st = a == 0 ? (size_t)N * N : (a == 1 ? (size_t)N : 1);
        for (int c = 0; c < 7; c++) {
            double gm = (k - 1 >= 1 && k - 1 <= N - 2) ? g[c * M + s - st] : 0.0;
            double gp = (k + 1 >= 1 && k + 1 <= N - 2) ? g[c * M + s + st] : 0.0;
            out[c * M + s] += (gm - gp) / (2 * h);
        }
    }
}
/* returns energy; if grad != NULL writes dE/dn (Euclidean). variant: 0 = S6-0, 1 = S6-A. work: 6*7*M doubles. */
double k12_eg(const double *n, double *grad, int N, double h, double mu, double gamma, int variant, double *work) {
    const double NORM = 1.0 / (32.0 * sqrt(2.0) * M_PI * M_PI), s = NORM * h * h * h, mu2 = 2 * mu * mu;
    size_t M = (size_t)N * N * N;
    double *Dn = work, *gd = work + 21 * M;      /* Dn[a] at Dn + 7*M*a ; gd likewise */
    for (int a = 0; a < 3; a++) Dop(n, Dn + 7 * M * a, N, h, a);
    if (grad) { memset(grad, 0, 7 * M * sizeof(double)); memset(gd, 0, 21 * M * sizeof(double)); }
    double E = 0.0;
    /* e2 on forward links + mass */
    #pragma omp parallel for collapse(2) reduction(+:E)
    for (int x = 0; x < N; x++) for (int y = 0; y < N; y++) for (int z = 0; z < N; z++) {
        size_t si = IDX(x, y, z); int kk[3] = {x, y, z}; size_t st[3] = {(size_t)N * N, (size_t)N, 1};
        double e = mu2 * (1.0 - n[2 * M + si]);
        for (int a = 0; a < 3; a++) {
            if (kk[a] < N - 1) for (int c = 0; c < 7; c++) { double d = n[c * M + si + st[a]] - n[c * M + si]; e += d * d / (h * h); }
            if (grad) {   /* gradient at si from both links touching it along a */
                for (int c = 0; c < 7; c++) {
                    double gsum = 0.0;
                    if (kk[a] < N - 1) gsum -= 2 * (n[c * M + si + st[a]] - n[c * M + si]) / (h * h);
                    if (kk[a] > 0) gsum += 2 * (n[c * M + si] - n[c * M + si - st[a]]) / (h * h);
                    grad[c * M + si] += s * gsum;
                }
            }
        }
        if (grad) grad[2 * M + si] -= s * mu2;
        /* quartic and e_X */
        double V[3][7], gx[7] = {0}, gl[3][7] = {{0}};
        for (int c = 0; c < 7; c++) { V[0][c] = n[c * M + si]; }
        double Dl[3][7];
        for (int a = 0; a < 3; a++) for (int c = 0; c < 7; c++) Dl[a][c] = Dn[7 * M * a + c * M + si];
        for (int p = 0; p < 3; p++) {
            int i, j;
            if (p == 0) { i = 0; j = 1; } else if (p == 1) { i = 0; j = 2; } else { i = 1; j = 2; }
            const double *A = Dl[i], *B = Dl[j];
            double aa = dot7(A, A), bb = dot7(B, B), ab = dot7(A, B);
            e += aa * bb - ab * ab;
            if (grad) for (int c = 0; c < 7; c++) { gl[i][c] += 2 * (A[c] * bb - ab * B[c]); gl[j][c] += 2 * (B[c] * aa - ab * A[c]); }
            if (variant == 1 && gamma != 0.0) {
                const double *X = V[0]; const double *W[3] = {X, A, B};
                double G[3][3];
                for (int q = 0; q < 3; q++) for (int r = 0; r < 3; r++) G[q][r] = dot7(W[q], W[r]);
                double adj[3][3];
                adj[0][0] = G[1][1] * G[2][2] - G[1][2] * G[2][1]; adj[0][1] = -(G[1][0] * G[2][2] - G[1][2] * G[2][0]);
                adj[0][2] = G[1][0] * G[2][1] - G[1][1] * G[2][0]; adj[1][1] = G[0][0] * G[2][2] - G[0][2] * G[2][0];
                adj[1][2] = -(G[0][0] * G[2][1] - G[0][1] * G[2][0]); adj[2][2] = G[0][0] * G[1][1] - G[0][1] * G[1][0];
                adj[1][0] = adj[0][1]; adj[2][0] = adj[0][2]; adj[2][1] = adj[1][2];
                double det = G[0][0] * adj[0][0] + G[0][1] * adj[0][1] + G[0][2] * adj[0][2];
                double yz[7], zx[7], xy[7]; cross7(A, B, yz); cross7(B, X, zx); cross7(X, A, xy);
                double Phi = dot7(X, yz);
                e += gamma * (det - Phi * Phi);
                if (grad) {
                    const double *dP[3] = {yz, zx, xy};
                    for (int q = 0; q < 3; q++) {
                        double tmp[7];
                        for (int c = 0; c < 7; c++) tmp[c] = gamma * (2 * (adj[q][0] * X[c] + adj[q][1] * A[c] + adj[q][2] * B[c]) - 2 * Phi * dP[q][c]);
                        double *dst = q == 0 ? gx : (q == 1 ? gl[i] : gl[j]);
                        for (int c = 0; c < 7; c++) dst[c] += tmp[c];
                    }
                }
            }
        }
        E += e;
        if (grad) {
            for (int c = 0; c < 7; c++) grad[c * M + si] += s * gx[c];
            for (int a = 0; a < 3; a++) for (int c = 0; c < 7; c++) gd[7 * M * a + c * M + si] = s * gl[a][c];
        }
    }
    if (grad) for (int a = 0; a < 3; a++) DTadd(gd + 7 * M * a, grad, N, h, a);
    return s * E;
}
