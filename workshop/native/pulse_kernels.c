/* Native kernels for 5-ms timing, harmonic quadrature, and nested power constraints.
   No state or allocations. Compile with strict IEEE arithmetic and FP contraction off.
   All lengths, strides, and dtypes are checked in pulse_kernels.py before these calls. */
#include <stdint.h>
#include <stddef.h>
#include <math.h>

#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API __attribute__((visibility("default")))
#endif

API void pulse_optimize(const int64_t *t, const uint8_t *cut, const uint8_t *allowed,
                        int continuous, int n, uint8_t *back, int64_t *y)
{
    double costs[2][5] = {{0.}};
    for (int i = 0; i < n; ++i) {
        const double *prev = costs[(i & 1) ^ 1];
        double *cur = costs[i & 1];
        uint8_t *row = back + (size_t)i*6;
        int best = 0;
        for (int r = 0; r < 5; ++r) {
            row[r] = 0;
            cur[r] = 1.e14;
            if (allowed[(size_t)i*5+r]) {
                int64_t here = t[i]+r-2;
                double local = (double)((r-2)*(r-2));
                if (!i || cut[i]) {
                    cur[r] = local;
                } else {
                    for (int s = 0; s < 5; ++s) {
                        int64_t gap = here-(t[i-1]+s-2);
                        if (gap < 0 || gap > 5) continue;
                        double velocity = (double)((gap-2)*(gap-2));
                        double extra = continuous ? velocity : .005*velocity;
                        if (gap == 0) extra += 1.e5;
                        double u = local + prev[s] + extra;
                        if (u < cur[r]) {
                            cur[r] = u;
                            row[r] = (uint8_t)s;
                        }
                    }
                }
            }
            /* First argmin, including ties and infeasible rows. */
            if (cur[r] < cur[best]) best = r;
        }
        row[5] = (uint8_t)best;
    }
    int k = 0;
    for (int i = n; i-- > 0; ) {
        const uint8_t *row = back + (size_t)i*6;
        if (i == n-1 || cut[i+1]) k = row[5];
        y[i] = t[i]+k-2;
        k = row[k];
    }
}

API int pulse_pitched(const double *src, const double *firm, const double *hz,
                      const double *resp, double step, double limit,
                      int n, int m, int rows, int bands, double *y)
{
    for (int i = 0; i < n; ++i) {
        double h = hz[i];
        if (h < 40. || h > 756.) continue;
        int count = (int)(limit/h);
        const double *p0 = src + (size_t)i*m;
        const double *q0 = firm + (size_t)i*m;
        double *dest = y + (size_t)i*bands;
        for (int k = 1; k <= count; ++k) {
            double pos = k*h;
            double p = pos/60.;
            double r = pos/step;
            if (!(p < m-1 && r < rows-1)) return -1;
            int j = (int)p;
            int l = (int)r;
            p -= j;
            r -= l;
            double d = p0[j] + p*(p0[j+1]-p0[j]);
            double power = h*(q0[j]+p*(q0[j+1]-q0[j]))*exp(d);
            const double *lo = resp + (size_t)l*bands;
            const double *hi = lo + bands;
            for (int b = 0; b < bands; ++b)
                dest[b] += power*(lo[b]+r*(hi[b]-lo[b]));
        }
    }
    return 0;
}

API int pulse_reconstruct(const double *log_c, const double *d, int frames, int m,
                          double *work, double *out)
{
    double *u = work;
    double *diag = work+m;
    double *above = work+2*m;
    double *rhs = work+3*m;
    int maximum = 0;
    const int width = 2*m-1;
    for (int frame = 0; frame < frames; ++frame) {
        const double *goal = log_c + (size_t)frame*m;
        const double *offset = d + (size_t)frame*(m-1);
        double *g = out + (size_t)frame*width;
        for (int j = 0; j < m; ++j) u[j] = goal[j];
        int it;
        for (it = 0; it < 80; ++it) {
            for (int j = 0; j < m; ++j) {
                g[2*j] = exp(u[j]);
                if (j+1 < m) g[2*j+1] = exp(offset[j]+.5*(u[j]+u[j+1]));
            }
            double peak = 0.;
            for (int j = 0; j < m; ++j) {
                double l = j > 0 ? .5*g[2*j-1] : 0.;
                double r = j+1 < m ? .5*g[2*j+1] : 0.;
                double a = g[2*j];
                double total = l+r+a;
                if (!(total > 0.) || !isfinite(total)) return -1;
                double error = goal[j]-log(total);
                if (fabs(error) > peak) peak = fabs(error);
                diag[j] = 1.+a/total;
                above[j] = r/total;
                rhs[j] = 2.*error;
                if (j) {
                    double factor = l/total/diag[j-1];
                    diag[j] -= factor*above[j-1];
                    rhs[j] -= factor*rhs[j-1];
                }
            }
            if (peak < 2.e-10) break;
            double limit = 1.;
            for (int j = m; j-- > 0; ) {
                if (j+1 < m) rhs[j] -= above[j]*rhs[j+1];
                rhs[j] /= diag[j];
                double step = fabs(rhs[j])/12.;
                if (step > limit) limit = step;
            }
            for (int j = 0; j < m; ++j) u[j] += rhs[j]/limit;
        }
        if (it == 80) return -1;
        if (it > maximum) maximum = it;
        for (int j = 0; j < width; ++j) {
            if (!(g[j] > 0.) || !isfinite(g[j])) return -1;
            g[j] = log(g[j]);
        }
    }
    return maximum;
}
