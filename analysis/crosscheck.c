/* Cross-check in the exact float arithmetic of wave/src/wave.c.
 * Replicates gerstner_sum()'s per-wave math, then evaluates the two
 * preimages (back-solved by analysis/steepness_fold.py) and prints
 * the resulting world positions. */
#include <stdio.h>
#include <math.h>

#ifndef M_PI
#define M_PI 3.14159265358979f
#endif

typedef struct { float dx, dz, A, L, s; } W;

static void gerstner_like(const W* w, int n, float x, float z,
                          float* ox, float* oy, float* oz) {
    float px = x, py = 0.0f, pz = z;
    for (int i = 0; i < n; i++) {
        float k = 2.0f * M_PI / w[i].L;
        float d = w[i].dx * x + w[i].dz * z;
        float phase = k * d;                 /* t = 0, same as wave.c */
        float a = w[i].s * w[i].A;           /* steepness * amplitude */
        float si = sinf(phase), co = cosf(phase);
        px += a * w[i].dx * co;
        pz += a * w[i].dz * co;
        py += w[i].A * si;
    }
    *ox = px; *oy = py; *oz = pz;
}

int main(void) {
    const float L = 1.0f;
    const float k = 2.0f * M_PI / L;
    W w[2] = {
        {1.0f, 0.0f, 1.0f / k, L, 0.6f},
        {1.0f, 0.0f, 1.0f / k, L, 0.6f},
    };
    /* rest-space preimages from the displacement-field back-solve */
    const float ua = 0.5440580354f, ub = 2.5975346182f;
    float xa = ua / k, xb = ub / k;

    float ax, ay, az, bx, by, bz;
    gerstner_like(w, 2, xa, 0.0f, &ax, &ay, &az);
    gerstner_like(w, 2, xb, 0.0f, &bx, &by, &bz);

    printf("rest x_a = %.10f -> world (%.10f, %.10f, %.10f)\n", xa, ax, ay, az);
    printf("rest x_b = %.10f -> world (%.10f, %.10f, %.10f)\n", xb, bx, by, bz);
    printf("world-point separation = %.3e m\n",
           hypotf(ax - bx, hypotf(ay - by, az - bz)));
    printf("analytic target        = (0.25, 0.1647611317, 0)\n");
    return 0;
}
