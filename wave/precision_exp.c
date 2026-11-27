/* precision_exp: float-evaluation error with the reference evaluated at the
 * SAME quantized input, so input quantization cancels and only the float
 * arithmetic (phase reduction, sin/cos, accumulation, normalization) is
 * measured. The end-to-end column adds the position-quantization effect.
 */
#include <stdio.h>
#include <math.h>

#define NW 8
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

typedef struct { double dx, dz, A, lam, spd, phi; } DWave;

static void eval_d(const DWave* w, int n, double x, double z, double t,
                   double nx[3]) {
    double gx = 0, gz = 0;
    for (int i = 0; i < n; i++) {
        double k = 2 * M_PI / w[i].lam;
        double om = k * sqrt(9.81 / k) * w[i].spd;
        double ph = k * (w[i].dx * x + w[i].dz * z) - om * t + w[i].phi;
        double q = w[i].A * k;
        gx += q * cos(ph) * w[i].dx;
        gz += q * cos(ph) * w[i].dz;
    }
    double len = sqrt(gx * gx + 1 + gz * gz);
    nx[0] = -gx / len; nx[1] = 1 / len; nx[2] = -gz / len;
}

static void eval_f(const DWave* w, int n, float x, float z, float t,
                   float nx[3]) {
    float gx = 0, gz = 0;
    for (int i = 0; i < n; i++) {
        float k = 2 * (float)M_PI / (float)w[i].lam;
        float om = k * sqrtf(9.81f / k) * (float)w[i].spd;
        float ph = k * ((float)w[i].dx * x + (float)w[i].dz * z)
                   - om * t + (float)w[i].phi;
        float q = (float)w[i].A * k;
        gx += q * cosf(ph) * (float)w[i].dx;
        gz += q * cosf(ph) * (float)w[i].dz;
    }
    float len = sqrtf(gx * gx + 1 + gz * gz);
    nx[0] = -gx / len; nx[1] = 1 / len; nx[2] = -gz / len;
}

static double angle_deg(const double a[3], const float b[3]) {
    double dot = a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
    if (dot > 1) dot = 1;
    if (dot < -1) dot = -1;
    return acos(dot) * 180 / M_PI;
}

int main(void) {
    DWave w[NW];
    for (int i = 0; i < NW; i++) {
        double ang = 2 * M_PI * i / NW;
        w[i].dx = cos(ang); w[i].dz = sin(ang);
        w[i].lam = 3.0 + 1.7 * i;
        w[i].A   = 0.05;
        w[i].spd = 1.0;
        w[i].phi = 0.3 * i;
    }
    printf("  |x|     ulp(x)     ang: float arith    ang: incl. pos. quant\n");
    double mags[] = { 1, 10, 100, 1e3, 1e4, 1e5, 1e6 };
    for (size_t m = 0; m < sizeof(mags) / sizeof(mags[0]); m++) {
        double X = mags[m];
        double max_arith = 0, max_e2e = 0;
        for (int j = 0; j < 256; j++) {
            double x = X * (0.25 + 0.75 * (double)j / 256.0);
            double z = 0.37 * x;
            float xf = (float)x, zf = (float)z, tf = 1.25f;
            double n_q[3], n_true[3];
            float nf[3];
            eval_d(w, NW, (double)xf, (double)zf, (double)tf, n_q);
            eval_d(w, NW, x, z, 1.25, n_true);
            eval_f(w, NW, xf, zf, tf, nf);
            double a_arith = angle_deg(n_q, nf);
            double a_e2e   = angle_deg(n_true, nf);
            if (a_arith > max_arith) max_arith = a_arith;
            if (a_e2e > max_e2e) max_e2e = a_e2e;
        }
        double ulp = X * 1.19e-7;
        printf("%8.0g  %9.2e  %16.5f  %20.5f\n",
               X, ulp, max_arith, max_e2e);
    }
    return 0;
}
