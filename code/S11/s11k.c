/* S11 Round 11 kernels (own code). Double precision, no fast-math.
 * Layout: fields are C-contiguous (comp, N, N, N); site index s = (x*N + y)*N + z.
 * Im O components 0..6 = e1..e7; core 0..2, meat 3..6.
 * CR_IDX[a][b], CR_SGN[a][b]: e_a x e_b = CR_SGN * e_{CR_IDX} (7D cross product), set from Python.
 */
#include <math.h>
#include <string.h>
#include <stdlib.h>
#ifdef _OPENMP
#include <omp.h>
#endif

static int CR_IDX[7][7];
static double CR_SGN[7][7];

void set_cross(const int *idx, const double *sgn) {
    for (int a = 0; a < 7; a++) for (int b = 0; b < 7; b++) { CR_IDX[a][b] = idx[a*7+b]; CR_SGN[a][b] = sgn[a*7+b]; }
}

static inline void cross7(const double *u, const double *v, double *out) {
    for (int c = 0; c < 7; c++) out[c] = 0.0;
    for (int a = 0; a < 7; a++) {
        if (u[a] == 0.0) continue;
        for (int b = 0; b < 7; b++) {
            if (a == b) continue;
            out[CR_IDX[a][b]] += CR_SGN[a][b] * u[a] * v[b];
        }
    }
}

static inline void cross3core(const double *u, const double *v, double *out) {  /* core cross, 7-vectors, meat 0 */
    out[0] = u[1]*v[2] - u[2]*v[1]; out[1] = u[2]*v[0] - u[0]*v[2]; out[2] = u[0]*v[1] - u[1]*v[0];
    for (int c = 3; c < 7; c++) out[c] = 0.0;
}

static inline double dotk(const double *a, const double *b, int k) { double s = 0; for (int c = 0; c < k; c++) s += a[c]*b[c]; return s; }

static inline void adj3(const double G[3][3], double A[3][3]) {
    A[0][0] = G[1][1]*G[2][2] - G[1][2]*G[2][1];
    A[0][1] = -(G[0][1]*G[2][2] - G[0][2]*G[2][1]);
    A[0][2] = G[0][1]*G[1][2] - G[0][2]*G[1][1];
    A[1][0] = -(G[1][0]*G[2][2] - G[1][2]*G[2][0]);
    A[1][1] = G[0][0]*G[2][2] - G[0][2]*G[2][0];
    A[1][2] = -(G[0][0]*G[1][2] - G[0][2]*G[1][0]);
    A[2][0] = G[1][0]*G[2][1] - G[1][1]*G[2][0];
    A[2][1] = -(G[0][0]*G[2][1] - G[0][1]*G[2][0]);
    A[2][2] = G[0][0]*G[1][1] - G[0][1]*G[1][0];
}

static const int PI_[3] = {0, 0, 1}, PJ_[3] = {1, 2, 2};

/* central difference along axis a of a K-component field at site (x,y,z); zero on the outermost layer of axis a */
static inline void Dsite(const double *f, int K, long N, long x, long y, long z, int a, double h, double *out) {
    long N3 = N*N*N; long p[3] = {x, y, z};
    if (p[a] == 0 || p[a] == N-1) { for (int c = 0; c < K; c++) out[c] = 0.0; return; }
    long st = (a == 0) ? N*N : (a == 1 ? N : 1);
    long s = (x*N + y)*N + z;
    for (int c = 0; c < K; c++) out[c] = (f[c*N3 + s + st] - f[c*N3 + s - st]) / (2*h);
}

/* ======================= energy density and gradient of the 7-component energy ======================= */
/* variant: 0 = S6-0, 1 = S6-F, 2 = S6-A. dens (N^3) gets per-site energy (times NORM h^3) with e2 split half to each
   link end. Returns total energy. */
double energy7(const double *n, long N, double h, double mu2, int variant, double gamma, double NORM, double *dens) {
    long N3 = N*N*N; double s = NORM*h*h*h; double tot = 0.0;
    #pragma omp parallel for reduction(+:tot) schedule(static)
    for (long x = 0; x < N; x++) {
        for (long y = 0; y < N; y++) for (long z = 0; z < N; z++) {
            long si = (x*N + y)*N + z; double nn[7], Dn[3][7]; double e = 0.0;
            for (int c = 0; c < 7; c++) nn[c] = n[c*N3 + si];
            long p[3] = {x, y, z};
            for (int a = 0; a < 3; a++) {
                long st = (a == 0) ? N*N : (a == 1 ? N : 1);
                if (p[a] + 1 < N) { double d2 = 0; for (int c = 0; c < 7; c++) { double d = n[c*N3+si+st] - nn[c]; d2 += d*d; } e += 0.5*d2/(h*h); }
                if (p[a] - 1 >= 0) { double d2 = 0; for (int c = 0; c < 7; c++) { double d = n[c*N3+si-st] - nn[c]; d2 += d*d; } e += 0.5*d2/(h*h); }
                Dsite(n, 7, N, x, y, z, a, h, Dn[a]);
            }
            for (int q = 0; q < 3; q++) {
                int i = PI_[q], j = PJ_[q];
                double aa = dotk(Dn[i], Dn[i], 7), bb = dotk(Dn[j], Dn[j], 7), ab = dotk(Dn[i], Dn[j], 7);
                e += aa*bb - ab*ab;
                if (variant > 0 && gamma != 0.0) {
                    const double *V[3] = {nn, Dn[i], Dn[j]}; double G[3][3];
                    for (int u = 0; u < 3; u++) for (int w = 0; w < 3; w++) G[u][w] = dotk(V[u], V[w], 7);
                    double gram = G[0][0]*(G[1][1]*G[2][2] - G[1][2]*G[2][1]) - G[0][1]*(G[1][0]*G[2][2] - G[1][2]*G[2][0])
                                + G[0][2]*(G[1][0]*G[2][1] - G[1][1]*G[2][0]);
                    double yz[7];
                    if (variant == 2) cross7(Dn[i], Dn[j], yz); else cross3core(Dn[i], Dn[j], yz);
                    double Phi = dotk(nn, yz, 7);
                    e += gamma*(gram - Phi*Phi);
                }
            }
            e += mu2*(1.0 - nn[2]);
            if (dens) dens[si] = s*e;
            tot += s*e;
        }
    }
    return tot;
}

/* Euclidean gradient dE/dn. Gt: scratch (3, 7, N^3). g: output (7, N^3). */
void grad7(const double *n, long N, double h, double mu2, int variant, double gamma, double NORM, double *g, double *Gt) {
    long N3 = N*N*N; double s = NORM*h*h*h;
    /* pass 1: G_a (DT argument) and local eX term into g */
    #pragma omp parallel for schedule(static)
    for (long x = 0; x < N; x++) {
        for (long y = 0; y < N; y++) for (long z = 0; z < N; z++) {
            long si = (x*N + y)*N + z; double nn[7], Dn[3][7], Ga[3][7], gl[7];
            for (int c = 0; c < 7; c++) { nn[c] = n[c*N3 + si]; gl[c] = 0.0; }
            for (int a = 0; a < 3; a++) { Dsite(n, 7, N, x, y, z, a, h, Dn[a]); for (int c = 0; c < 7; c++) Ga[a][c] = 0.0; }
            double sq[3]; for (int a = 0; a < 3; a++) sq[a] = dotk(Dn[a], Dn[a], 7);
            for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) {
                if (i == j) continue;
                double dij = dotk(Dn[i], Dn[j], 7);
                for (int c = 0; c < 7; c++) Ga[i][c] += 2.0*(Dn[i][c]*sq[j] - dij*Dn[j][c]);
            }
            if (variant > 0 && gamma != 0.0) {
                for (int q = 0; q < 3; q++) {
                    int i = PI_[q], j = PJ_[q];
                    const double *V[3] = {nn, Dn[i], Dn[j]}; double G[3][3], A[3][3];
                    for (int u = 0; u < 3; u++) for (int w = 0; w < 3; w++) G[u][w] = dotk(V[u], V[w], 7);
                    adj3(G, A);
                    double yz[7], zx[7], xy[7];
                    if (variant == 2) { cross7(V[1], V[2], yz); cross7(V[2], V[0], zx); cross7(V[0], V[1], xy); }
                    else { cross3core(V[1], V[2], yz); cross3core(V[2], V[0], zx); cross3core(V[0], V[1], xy); }
                    double Phi = dotk(V[0], yz, 7);
                    const double *dP[3] = {yz, zx, xy};
                    for (int p = 0; p < 3; p++) {
                        double dG[7];
                        for (int c = 0; c < 7; c++) dG[c] = 2.0*(A[p][0]*V[0][c] + A[p][1]*V[1][c] + A[p][2]*V[2][c]) - 2.0*Phi*dP[p][c];
                        double *dst = (p == 0) ? gl : (p == 1 ? Ga[i] : Ga[j]);
                        for (int c = 0; c < 7; c++) dst[c] += gamma*dG[c];
                    }
                }
            }
            long p3[3] = {x, y, z};
            for (int a = 0; a < 3; a++) {
                int outer = (p3[a] == 0 || p3[a] == N-1);
                for (int c = 0; c < 7; c++) Gt[(a*7 + c)*N3 + si] = outer ? 0.0 : Ga[a][c];
            }
            for (int c = 0; c < 7; c++) g[c*N3 + si] = gl[c];
        }
    }
    /* pass 2 */
    #pragma omp parallel for schedule(static)
    for (long x = 0; x < N; x++) {
        for (long y = 0; y < N; y++) for (long z = 0; z < N; z++) {
            long si = (x*N + y)*N + z; long p[3] = {x, y, z};
            for (int c = 0; c < 7; c++) {
                double acc = g[c*N3 + si], nc = n[c*N3 + si];
                for (int a = 0; a < 3; a++) {
                    long st = (a == 0) ? N*N : (a == 1 ? N : 1);
                    const double *Gac = Gt + (a*7 + c)*N3;
                    if (p[a] + 1 < N) { acc += 2.0*(nc - n[c*N3+si+st])/(h*h); acc -= Gac[si+st]/(2*h); }
                    if (p[a] - 1 >= 0) { acc += 2.0*(nc - n[c*N3+si-st])/(h*h); acc += Gac[si-st]/(2*h); }
                }
                if (c == 2) acc -= mu2;
                g[c*N3 + si] = s*acc;
            }
        }
    }
}

/* ======================= dynamics: one Verlet step (Round 10 recipe) ======================= */
/* fixed: uint8 mask N^3. damp: N^3. a: current acceleration (in/out). Returns absorbed energy dA. */
static double kin(const double *v, long N3, double wgt) {
    double k = 0;
    #pragma omp parallel for reduction(+:k) schedule(static)
    for (long i = 0; i < 7*N3; i++) k += v[i]*v[i];
    return wgt*k;
}

void accel7(const double *n, long N, double h, double mu2, int variant, double gamma, double NORM,
            const unsigned char *fixed, double *a, double *Gt) {
    long N3 = N*N*N; double wgt = NORM*h*h*h;
    grad7(n, N, h, mu2, variant, gamma, NORM, a, Gt);
    #pragma omp parallel for schedule(static)
    for (long si = 0; si < N3; si++) {
        if (fixed[si]) { for (int c = 0; c < 7; c++) a[c*N3+si] = 0.0; continue; }
        double gn = 0; for (int c = 0; c < 7; c++) gn += a[c*N3+si]*n[c*N3+si];
        for (int c = 0; c < 7; c++) a[c*N3+si] = -(a[c*N3+si] - gn*n[c*N3+si])/(2*wgt);
    }
}

double step7(double *n, double *v, double *a, long N, double h, double mu2, int variant, double gamma, double NORM,
             const unsigned char *fixed, const double *damp, double dt, double *Gt) {
    long N3 = N*N*N; double wgt = NORM*h*h*h;
    double k0 = kin(v, N3, wgt);
    #pragma omp parallel for schedule(static)
    for (long si = 0; si < N3; si++) for (int c = 0; c < 7; c++) v[c*N3+si] *= damp[si];
    double dA = k0 - kin(v, N3, wgt);
    #pragma omp parallel for schedule(static)
    for (long si = 0; si < N3; si++) {
        double vv[7], nn[7], sp = 0;
        for (int c = 0; c < 7; c++) { vv[c] = v[c*N3+si] + 0.5*dt*a[c*N3+si]; nn[c] = n[c*N3+si]; sp += vv[c]*vv[c]; }
        sp = sqrt(sp);
        if (sp > 0) {
            double th = dt*sp, cs = cos(th), sn = sin(th), nr = 0, n2[7];
            for (int c = 0; c < 7; c++) { double u = vv[c]/sp; n2[c] = nn[c]*cs + u*sn; vv[c] = (-nn[c]*sn + u*cs)*sp; nr += n2[c]*n2[c]; }
            nr = sqrt(nr);
            for (int c = 0; c < 7; c++) nn[c] = n2[c]/nr;
        }
        for (int c = 0; c < 7; c++) { n[c*N3+si] = nn[c]; v[c*N3+si] = vv[c]; }
    }
    accel7(n, N, h, mu2, variant, gamma, NORM, fixed, a, Gt);
    #pragma omp parallel for schedule(static)
    for (long si = 0; si < N3; si++) {
        if (fixed[si]) { for (int c = 0; c < 7; c++) v[c*N3+si] = 0.0; continue; }
        double vv[7], vn = 0;
        for (int c = 0; c < 7; c++) { vv[c] = v[c*N3+si] + 0.5*dt*a[c*N3+si]; vn += vv[c]*n[c*N3+si]; }
        for (int c = 0; c < 7; c++) v[c*N3+si] = vv[c] - vn*n[c*N3+si];
    }
    k0 = kin(v, N3, wgt);
    #pragma omp parallel for schedule(static)
    for (long si = 0; si < N3; si++) for (int c = 0; c < 7; c++) v[c*N3+si] *= damp[si];
    dA += k0 - kin(v, N3, wgt);
    return dA;
}

/* ======================= meat Hessian (Block A) ======================= */
/* CMC[a][b][d] (4,3,4): meat_a x core_b -> meat_d coefficient; set from Python. */
static double CMC[4][3][4];
void set_cmc(const double *t) { for (int a = 0; a < 4; a++) for (int b = 0; b < 3; b++) for (int d = 0; d < 4; d++) CMC[a][b][d] = t[(a*3+b)*4+d]; }

/* R(c) u = u x c (meat x core -> meat): out_d = sum_{a,b} CMC[a][b][d] u_a c_b */
static inline void uxc(const double *u, const double *c, double *out) {
    for (int d = 0; d < 4; d++) { double s = 0; for (int a = 0; a < 4; a++) for (int b = 0; b < 3; b++) s += CMC[a][b][d]*u[a]*c[b]; out[d] = s; }
}

/* x: interior vector (m, ni, ni, ni), ni = N - 4; y: same layout. n0c (3, N^3) core of n0; Dc (3 axes, 3 comps, N^3);
   lam (N^3). scale multiplies the output (1/(2 NORM h^3) for omega^2). wf: scratch (m, N^3); ga: scratch (3, m, N^3);
   gl: scratch (m, N^3). variant 0/1/2, gamma. */
void meat_apply(const double *x, double *y, int m, long N, double h, double NORM, int variant, double gamma,
                const double *n0c, const double *Dc, const double *lam, double scale,
                double *wf, double *ga, double *gl) {
    long N3 = N*N*N, ni = N - 4, ni3 = ni*ni*ni; double W = NORM*h*h*h;
    memset(wf, 0, sizeof(double)*m*N3);
    #pragma omp parallel for schedule(static)
    for (long i = 0; i < ni; i++) for (long j = 0; j < ni; j++) for (long k = 0; k < ni; k++)
        for (int c = 0; c < m; c++) wf[c*N3 + ((i+2)*N + j+2)*N + k+2] = x[c*ni3 + (i*ni + j)*ni + k];
    /* pass 1 on [1, N-2]^3 */
    #pragma omp parallel for schedule(static)
    for (long px = 1; px < N-1; px++) for (long py = 1; py < N-1; py++) for (long pz = 1; pz < N-1; pz++) {
        long si = (px*N + py)*N + pz;
        double nc[3], D[3][3], w[4], Dw[3][4], g_a[3][4], g_l[4];
        for (int c = 0; c < 3; c++) nc[c] = n0c[c*N3 + si];
        for (int a = 0; a < 3; a++) for (int c = 0; c < 3; c++) D[a][c] = Dc[(a*3 + c)*N3 + si];
        for (int c = 0; c < m; c++) { w[c] = wf[c*N3 + si]; g_l[c] = 0; }
        for (int a = 0; a < 3; a++) { Dsite(wf, m, N, px, py, pz, a, h, Dw[a]); for (int c = 0; c < m; c++) g_a[a][c] = 0; }
        double A[3]; for (int a = 0; a < 3; a++) A[a] = dotk(D[a], D[a], 3);
        for (int q = 0; q < 3; q++) {
            int i = PI_[q], j = PJ_[q]; double T = dotk(D[i], D[j], 3);
            for (int c = 0; c < m; c++) {
                g_a[i][c] += 2*A[j]*Dw[i][c] - 2*T*Dw[j][c];
                g_a[j][c] += 2*A[i]*Dw[j][c] - 2*T*Dw[i][c];
            }
            if (variant > 0 && gamma != 0.0) {
                const double *V[3] = {nc, D[i], D[j]}; double G[3][3], Ad[3][3];
                for (int u = 0; u < 3; u++) for (int v = 0; v < 3; v++) G[u][v] = dotk(V[u], V[v], 3);
                adj3(G, Ad);
                const double *d[3] = {w, Dw[i], Dw[j]}; double dd[3][4];
                for (int p = 0; p < 3; p++) for (int c = 0; c < m; c++) dd[p][c] = 2*(Ad[p][0]*d[0][c] + Ad[p][1]*d[1][c] + Ad[p][2]*d[2][c]);
                if (variant == 2) {
                    double f = nc[0]*(D[i][1]*D[j][2] - D[i][2]*D[j][1]) - nc[1]*(D[i][0]*D[j][2] - D[i][2]*D[j][0])
                             + nc[2]*(D[i][0]*D[j][1] - D[i][1]*D[j][0]);
                    double t1[4], t2[4];
                    /* dd0 -= 2f( ai x z0 - bj x y0 ) ; dd1 -= 2f( -w x z0 + bj x x0 ) ; dd2 -= 2f( w x y0 - ai x x0 ) */
                    uxc(Dw[i], D[j], t1); uxc(Dw[j], D[i], t2);
                    for (int c = 0; c < 4; c++) dd[0][c] -= 2*f*(t1[c] - t2[c]);
                    uxc(w, D[j], t1); uxc(Dw[j], nc, t2);
                    for (int c = 0; c < 4; c++) dd[1][c] -= 2*f*(-t1[c] + t2[c]);
                    uxc(w, D[i], t1); uxc(Dw[i], nc, t2);
                    for (int c = 0; c < 4; c++) dd[2][c] -= 2*f*(t1[c] - t2[c]);
                }
                for (int c = 0; c < m; c++) { g_l[c] += gamma*dd[0][c]; g_a[i][c] += gamma*dd[1][c]; g_a[j][c] += gamma*dd[2][c]; }
            }
        }
        for (int c = 0; c < m; c++) {
            gl[c*N3 + si] = g_l[c];
            for (int a = 0; a < 3; a++) ga[(a*m + c)*N3 + si] = g_a[a][c];
        }
    }
    /* pass 2 on free sites */
    #pragma omp parallel for schedule(static)
    for (long i = 0; i < ni; i++) for (long j = 0; j < ni; j++) for (long k = 0; k < ni; k++) {
        long si = ((i+2)*N + j+2)*N + k+2;
        for (int c = 0; c < m; c++) {
            const double *wc = wf + c*N3; double wv = wc[si];
            double acc = 2.0*(6*wv - wc[si+N*N] - wc[si-N*N] - wc[si+N] - wc[si-N] - wc[si+1] - wc[si-1])/(h*h);
            acc += gl[c*N3 + si];
            const double *g0 = ga + (0*m + c)*N3, *g1 = ga + (1*m + c)*N3, *g2 = ga + (2*m + c)*N3;
            acc += (g0[si-N*N] - g0[si+N*N] + g1[si-N] - g1[si+N] + g2[si-1] - g2[si+1])/(2*h);
            y[c*ni3 + (i*ni + j)*ni + k] = scale*(W*acc - lam[si]*wv);
        }
    }
}

/* ======================= lean versions (memory overrides, 2026-12-08) ======================= */
/* grad_core3: Euclidean gradient of the S6-0 energy for a 3-component (core) field; identical arithmetic to grad7
   with variant 0 on the embedded field (the meat terms are exact zeros). Gt: scratch (3, 3, N^3); g: (3, N^3). */
void grad_core3(const double *n, long N, double h, double mu2, double NORM, double *g, double *Gt) {
    long N3 = N*N*N; double s = NORM*h*h*h;
    for (long x = 0; x < N; x++) {
        for (long y = 0; y < N; y++) for (long z = 0; z < N; z++) {
            long si = (x*N + y)*N + z; double Dn[3][3], Ga[3][3];
            for (int a = 0; a < 3; a++) { Dsite(n, 3, N, x, y, z, a, h, Dn[a]); for (int c = 0; c < 3; c++) Ga[a][c] = 0.0; }
            double sq[3]; for (int a = 0; a < 3; a++) sq[a] = dotk(Dn[a], Dn[a], 3);
            for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) {
                if (i == j) continue;
                double dij = dotk(Dn[i], Dn[j], 3);
                for (int c = 0; c < 3; c++) Ga[i][c] += 2.0*(Dn[i][c]*sq[j] - dij*Dn[j][c]);
            }
            long p3[3] = {x, y, z};
            for (int a = 0; a < 3; a++) {
                int outer = (p3[a] == 0 || p3[a] == N-1);
                for (int c = 0; c < 3; c++) Gt[(a*3 + c)*N3 + si] = outer ? 0.0 : Ga[a][c];
            }
            for (int c = 0; c < 3; c++) g[c*N3 + si] = 0.0;
        }
    }
    for (long x = 0; x < N; x++) {
        for (long y = 0; y < N; y++) for (long z = 0; z < N; z++) {
            long si = (x*N + y)*N + z; long p[3] = {x, y, z};
            for (int c = 0; c < 3; c++) {
                double acc = g[c*N3 + si], nc = n[c*N3 + si];
                for (int a = 0; a < 3; a++) {
                    long st = (a == 0) ? N*N : (a == 1 ? N : 1);
                    const double *Gac = Gt + (a*3 + c)*N3;
                    if (p[a] + 1 < N) { acc += 2.0*(nc - n[c*N3+si+st])/(h*h); acc -= Gac[si+st]/(2*h); }
                    if (p[a] - 1 >= 0) { acc += 2.0*(nc - n[c*N3+si-st])/(h*h); acc += Gac[si-st]/(2*h); }
                }
                if (c == 2) acc -= mu2;
                g[c*N3 + si] = s*acc;
            }
        }
    }
}

/* interior lookup of the meat field: zero outside [2, N-3]^3 (fixed sites) */
static inline double wget(const double *x, int c, long ni, long ni3, long px, long py, long pz) {
    long i = px - 2, j = py - 2, k = pz - 2;
    if (i < 0 || j < 0 || k < 0 || i >= ni || j >= ni || k >= ni) return 0.0;
    return x[c*ni3 + (i*ni + j)*ni + k];
}

/* meat_apply_lean: same operator and same per-site arithmetic as meat_apply, without full-grid scratch:
   D n0 is recomputed per site (central difference, as Dcentral), the meat field is read from the interior vector,
   and the pass-1 fluxes are kept in a ring of 3 x-planes. ring_ga: (3 slots, 3 axes, m, N^2); ring_gl: (3, m, N^2). */
void meat_apply_lean(const double *x, double *y, int m, long N, double h, double NORM, int variant, double gamma,
                     const double *n0c, const double *lam, double scale, double *ring_ga, double *ring_gl) {
    long N2 = N*N, N3 = N*N*N, ni = N - 4, ni3 = ni*ni*ni; double W = NORM*h*h*h;
    for (long px = 1; px < N-1; px++) {
        int sl = (int)(px % 3);
        double *GA = ring_ga + (long)sl*3*m*N2, *GL = ring_gl + (long)sl*m*N2;
        for (long py = 1; py < N-1; py++) for (long pz = 1; pz < N-1; pz++) {
            long si = (px*N + py)*N + pz, pl = py*N + pz;
            double nc[3], D[3][3], w[4], Dw[3][4], g_a[3][4], g_l[4];
            long pp[3] = {px, py, pz};
            for (int c = 0; c < 3; c++) nc[c] = n0c[c*N3 + si];
            for (int a = 0; a < 3; a++) {
                long st = (a == 0) ? N*N : (a == 1 ? N : 1);
                for (int c = 0; c < 3; c++) D[a][c] = (n0c[c*N3 + si + st] - n0c[c*N3 + si - st]) / (2*h);
            }
            for (int c = 0; c < m; c++) { w[c] = wget(x, c, ni, ni3, px, py, pz); g_l[c] = 0; }
            for (int a = 0; a < 3; a++) {
                long q1[3] = {pp[0], pp[1], pp[2]}, q2[3] = {pp[0], pp[1], pp[2]}; q1[a] += 1; q2[a] -= 1;
                for (int c = 0; c < m; c++) {
                    Dw[a][c] = (wget(x, c, ni, ni3, q1[0], q1[1], q1[2]) - wget(x, c, ni, ni3, q2[0], q2[1], q2[2])) / (2*h);
                    g_a[a][c] = 0;
                }
            }
            double A[3]; for (int a = 0; a < 3; a++) A[a] = dotk(D[a], D[a], 3);
            for (int q = 0; q < 3; q++) {
                int i = PI_[q], j = PJ_[q]; double T = dotk(D[i], D[j], 3);
                for (int c = 0; c < m; c++) {
                    g_a[i][c] += 2*A[j]*Dw[i][c] - 2*T*Dw[j][c];
                    g_a[j][c] += 2*A[i]*Dw[j][c] - 2*T*Dw[i][c];
                }
                if (variant > 0 && gamma != 0.0) {
                    const double *V[3] = {nc, D[i], D[j]}; double G[3][3], Ad[3][3];
                    for (int u = 0; u < 3; u++) for (int v = 0; v < 3; v++) G[u][v] = dotk(V[u], V[v], 3);
                    adj3(G, Ad);
                    const double *d[3] = {w, Dw[i], Dw[j]}; double dd[3][4];
                    for (int p = 0; p < 3; p++) for (int c = 0; c < m; c++) dd[p][c] = 2*(Ad[p][0]*d[0][c] + Ad[p][1]*d[1][c] + Ad[p][2]*d[2][c]);
                    if (variant == 2) {
                        double f = nc[0]*(D[i][1]*D[j][2] - D[i][2]*D[j][1]) - nc[1]*(D[i][0]*D[j][2] - D[i][2]*D[j][0])
                                 + nc[2]*(D[i][0]*D[j][1] - D[i][1]*D[j][0]);
                        double t1[4], t2[4];
                        uxc(Dw[i], D[j], t1); uxc(Dw[j], D[i], t2);
                        for (int c = 0; c < 4; c++) dd[0][c] -= 2*f*(t1[c] - t2[c]);
                        uxc(w, D[j], t1); uxc(Dw[j], nc, t2);
                        for (int c = 0; c < 4; c++) dd[1][c] -= 2*f*(-t1[c] + t2[c]);
                        uxc(w, D[i], t1); uxc(Dw[i], nc, t2);
                        for (int c = 0; c < 4; c++) dd[2][c] -= 2*f*(t1[c] - t2[c]);
                    }
                    for (int c = 0; c < m; c++) { g_l[c] += gamma*dd[0][c]; g_a[i][c] += gamma*dd[1][c]; g_a[j][c] += gamma*dd[2][c]; }
                }
            }
            for (int c = 0; c < m; c++) {
                GL[c*N2 + pl] = g_l[c];
                for (int a = 0; a < 3; a++) GA[(a*m + c)*N2 + pl] = g_a[a][c];
            }
        }
        /* pass 2 for plane i = px - 1 (needs planes px-2, px-1, px) */
        long ix = px - 1;
        if (ix < 2 || ix > N - 3) continue;
        const double *GAm = ring_ga + (long)((ix-1) % 3)*3*m*N2, *GA0 = ring_ga + (long)(ix % 3)*3*m*N2,
                     *GAp = ring_ga + (long)((ix+1) % 3)*3*m*N2, *GL0 = ring_gl + (long)(ix % 3)*m*N2;
        for (long j = 0; j < ni; j++) for (long k = 0; k < ni; k++) {
            long py = j + 2, pz = k + 2, si = (ix*N + py)*N + pz, pl = py*N + pz;
            for (int c = 0; c < m; c++) {
                double wv = wget(x, c, ni, ni3, ix, py, pz);
                double acc = 2.0*(6*wv - wget(x, c, ni, ni3, ix+1, py, pz) - wget(x, c, ni, ni3, ix-1, py, pz)
                                  - wget(x, c, ni, ni3, ix, py+1, pz) - wget(x, c, ni, ni3, ix, py-1, pz)
                                  - wget(x, c, ni, ni3, ix, py, pz+1) - wget(x, c, ni, ni3, ix, py, pz-1))/(h*h);
                acc += GL0[c*N2 + pl];
                const double *g0m = GAm + (0*m + c)*N2, *g0p = GAp + (0*m + c)*N2, *g1 = GA0 + (1*m + c)*N2, *g2 = GA0 + (2*m + c)*N2;
                acc += (g0m[pl] - g0p[pl] + g1[pl-N] - g1[pl+N] + g2[pl-1] - g2[pl+1])/(2*h);
                y[c*ni3 + ((ix-2)*ni + j)*ni + k] = scale*(W*acc - lam[si]*wv);
            }
        }
    }
}

/* ======================= ring (lean) gradient / dynamics: Gt replaced by a 3-plane ring (3, 3, 7, N^2) ======================= */
void grad7_ring(const double *n, long N, double h, double mu2, int variant, double gamma, double NORM, double *g, double *ring) {
    long N2 = N*N;
    long N3 = N*N*N; double s = NORM*h*h*h;
    /* plane-sequential: pass 1 on plane X (ring slot X % 3), then pass 2 on plane X - 1 */
    for (long X = 0; X <= N; X++) {
      if (X < N) {
        long x = X; double *Gt = ring + (x % 3)*3*7*N2;
        for (long y = 0; y < N; y++) for (long z = 0; z < N; z++) {
            long si = (x*N + y)*N + z; double nn[7], Dn[3][7], Ga[3][7], gl[7];
            for (int c = 0; c < 7; c++) { nn[c] = n[c*N3 + si]; gl[c] = 0.0; }
            for (int a = 0; a < 3; a++) { Dsite(n, 7, N, x, y, z, a, h, Dn[a]); for (int c = 0; c < 7; c++) Ga[a][c] = 0.0; }
            double sq[3]; for (int a = 0; a < 3; a++) sq[a] = dotk(Dn[a], Dn[a], 7);
            for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) {
                if (i == j) continue;
                double dij = dotk(Dn[i], Dn[j], 7);
                for (int c = 0; c < 7; c++) Ga[i][c] += 2.0*(Dn[i][c]*sq[j] - dij*Dn[j][c]);
            }
            if (variant > 0 && gamma != 0.0) {
                for (int q = 0; q < 3; q++) {
                    int i = PI_[q], j = PJ_[q];
                    const double *V[3] = {nn, Dn[i], Dn[j]}; double G[3][3], A[3][3];
                    for (int u = 0; u < 3; u++) for (int w = 0; w < 3; w++) G[u][w] = dotk(V[u], V[w], 7);
                    adj3(G, A);
                    double yz[7], zx[7], xy[7];
                    if (variant == 2) { cross7(V[1], V[2], yz); cross7(V[2], V[0], zx); cross7(V[0], V[1], xy); }
                    else { cross3core(V[1], V[2], yz); cross3core(V[2], V[0], zx); cross3core(V[0], V[1], xy); }
                    double Phi = dotk(V[0], yz, 7);
                    const double *dP[3] = {yz, zx, xy};
                    for (int p = 0; p < 3; p++) {
                        double dG[7];
                        for (int c = 0; c < 7; c++) dG[c] = 2.0*(A[p][0]*V[0][c] + A[p][1]*V[1][c] + A[p][2]*V[2][c]) - 2.0*Phi*dP[p][c];
                        double *dst = (p == 0) ? gl : (p == 1 ? Ga[i] : Ga[j]);
                        for (int c = 0; c < 7; c++) dst[c] += gamma*dG[c];
                    }
                }
            }
            long p3[3] = {x, y, z};
            for (int a = 0; a < 3; a++) {
                int outer = (p3[a] == 0 || p3[a] == N-1);
                for (int c = 0; c < 7; c++) Gt[(a*7 + c)*N2 + y*N + z] = outer ? 0.0 : Ga[a][c];
            }
            for (int c = 0; c < 7; c++) g[c*N3 + si] = gl[c];
        }
      }
      if (X >= 1) {
        long x = X - 1;
        for (long y = 0; y < N; y++) for (long z = 0; z < N; z++) {
            long si = (x*N + y)*N + z; long p[3] = {x, y, z}; long pl = y*N + z;
            for (int c = 0; c < 7; c++) {
                double acc = g[c*N3 + si], nc = n[c*N3 + si];
                for (int a = 0; a < 3; a++) {
                    long st = (a == 0) ? N*N : (a == 1 ? N : 1);
                    long stp = (a == 0) ? 0 : st;     /* in-plane offset; axis 0 uses the neighbouring ring slots */
                    const double *Gp = ring + (((a == 0) ? (x + 1) : x) % 3)*3*7*N2 + (a*7 + c)*N2;
                    const double *Gm = ring + (((a == 0) ? (x + 2) : x) % 3)*3*7*N2 + (a*7 + c)*N2;   /* (x-1) mod 3 */
                    if (p[a] + 1 < N) { acc += 2.0*(nc - n[c*N3+si+st])/(h*h); acc -= Gp[pl+stp]/(2*h); }
                    if (p[a] - 1 >= 0) { acc += 2.0*(nc - n[c*N3+si-st])/(h*h); acc += Gm[pl-stp]/(2*h); }
                }
                if (c == 2) acc -= mu2;
                g[c*N3 + si] = s*acc;
            }
        }
      }
    }
}


void accel7r(const double *n, long N, double h, double mu2, int variant, double gamma, double NORM,
            const unsigned char *fixed, double *a, double *Gt) {
    long N3 = N*N*N; double wgt = NORM*h*h*h;
    grad7_ring(n, N, h, mu2, variant, gamma, NORM, a, Gt);
    #pragma omp parallel for schedule(static)
    for (long si = 0; si < N3; si++) {
        if (fixed[si]) { for (int c = 0; c < 7; c++) a[c*N3+si] = 0.0; continue; }
        double gn = 0; for (int c = 0; c < 7; c++) gn += a[c*N3+si]*n[c*N3+si];
        for (int c = 0; c < 7; c++) a[c*N3+si] = -(a[c*N3+si] - gn*n[c*N3+si])/(2*wgt);
    }
}

double step7r(double *n, double *v, double *a, long N, double h, double mu2, int variant, double gamma, double NORM,
             const unsigned char *fixed, const double *damp, double dt, double *Gt) {
    long N3 = N*N*N; double wgt = NORM*h*h*h;
    double k0 = kin(v, N3, wgt);
    #pragma omp parallel for schedule(static)
    for (long si = 0; si < N3; si++) for (int c = 0; c < 7; c++) v[c*N3+si] *= damp[si];
    double dA = k0 - kin(v, N3, wgt);
    #pragma omp parallel for schedule(static)
    for (long si = 0; si < N3; si++) {
        double vv[7], nn[7], sp = 0;
        for (int c = 0; c < 7; c++) { vv[c] = v[c*N3+si] + 0.5*dt*a[c*N3+si]; nn[c] = n[c*N3+si]; sp += vv[c]*vv[c]; }
        sp = sqrt(sp);
        if (sp > 0) {
            double th = dt*sp, cs = cos(th), sn = sin(th), nr = 0, n2[7];
            for (int c = 0; c < 7; c++) { double u = vv[c]/sp; n2[c] = nn[c]*cs + u*sn; vv[c] = (-nn[c]*sn + u*cs)*sp; nr += n2[c]*n2[c]; }
            nr = sqrt(nr);
            for (int c = 0; c < 7; c++) nn[c] = n2[c]/nr;
        }
        for (int c = 0; c < 7; c++) { n[c*N3+si] = nn[c]; v[c*N3+si] = vv[c]; }
    }
    accel7r(n, N, h, mu2, variant, gamma, NORM, fixed, a, Gt);
    #pragma omp parallel for schedule(static)
    for (long si = 0; si < N3; si++) {
        if (fixed[si]) { for (int c = 0; c < 7; c++) v[c*N3+si] = 0.0; continue; }
        double vv[7], vn = 0;
        for (int c = 0; c < 7; c++) { vv[c] = v[c*N3+si] + 0.5*dt*a[c*N3+si]; vn += vv[c]*n[c*N3+si]; }
        for (int c = 0; c < 7; c++) v[c*N3+si] = vv[c] - vn*n[c*N3+si];
    }
    k0 = kin(v, N3, wgt);
    #pragma omp parallel for schedule(static)
    for (long si = 0; si < N3; si++) for (int c = 0; c < 7; c++) v[c*N3+si] *= damp[si];
    dA += k0 - kin(v, N3, wgt);
    return dA;
}

