/* V11 Block D: RK4 for i da_k/dt = g sum_q conj(a_q) C_{k+q}, C_s = sum_{p+r=s} a_p a_r (ordered pairs).
   a stored as interleaved complex (re, im). cls[k*n+q] = class index of k+q. Double precision. */
#include <complex.h>
#include <stdlib.h>
#include <string.h>

static void rhs(int n, const int *cls, int ncls, double g, const double complex *a, double complex *Cs, double complex *out) {
    memset(Cs, 0, sizeof(double complex) * ncls);
    for (int p = 0; p < n; p++) { double complex ap = a[p]; const int *cp = cls + (size_t)p * n;
        for (int r = 0; r < n; r++) Cs[cp[r]] += ap * a[r]; }
    for (int k = 0; k < n; k++) { double complex s = 0; const int *ck = cls + (size_t)k * n;
        for (int q = 0; q < n; q++) s += conj(a[q]) * Cs[ck[q]];
        out[k] = -I * g * s; }
}

void v11d_rhs(int n, const int *cls, int ncls, double g, const double *a, double *out) {
    double complex *Cs = malloc(sizeof(double complex) * ncls);
    rhs(n, cls, ncls, g, (const double complex *)a, Cs, (double complex *)out); free(Cs);
}

/* invariants: N = sum|a|^2, H = g/2 sum_s |C_s|^2 */
void v11d_inv(int n, const int *cls, int ncls, double g, const double *a_, double *NH) {
    const double complex *a = (const double complex *)a_;
    double complex *Cs = calloc(ncls, sizeof(double complex));
    for (int p = 0; p < n; p++) for (int r = 0; r < n; r++) Cs[cls[(size_t)p * n + r]] += a[p] * a[r];
    double N = 0, H = 0; for (int k = 0; k < n; k++) N += creal(a[k] * conj(a[k]));
    for (int s = 0; s < ncls; s++) H += creal(Cs[s] * conj(Cs[s]));
    NH[0] = N; NH[1] = 0.5 * g * H; free(Cs);
}

void v11d_rk4(int n, const int *cls, int ncls, double g, double *a_, double dt, int nsteps) {
    double complex *a = (double complex *)a_;
    double complex *Cs = malloc(sizeof(double complex) * ncls), *k1 = malloc(sizeof(double complex) * n * 5);
    double complex *k2 = k1 + n, *k3 = k2 + n, *k4 = k3 + n, *t = k4 + n;
    for (int st = 0; st < nsteps; st++) {
        rhs(n, cls, ncls, g, a, Cs, k1);
        for (int i = 0; i < n; i++) t[i] = a[i] + 0.5 * dt * k1[i];
        rhs(n, cls, ncls, g, t, Cs, k2);
        for (int i = 0; i < n; i++) t[i] = a[i] + 0.5 * dt * k2[i];
        rhs(n, cls, ncls, g, t, Cs, k3);
        for (int i = 0; i < n; i++) t[i] = a[i] + dt * k3[i];
        rhs(n, cls, ncls, g, t, Cs, k4);
        for (int i = 0; i < n; i++) a[i] += dt / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
    }
    free(Cs); free(k1);
}
