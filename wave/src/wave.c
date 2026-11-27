
/* wave: sum of Gerstner waves, height and normal at a point. */
#include <stdio.h>
#include <string.h>
#include <math.h>

#include "crest_selftest.h"

#define MAXW 8
#ifndef M_PI
#define M_PI 3.14159265358979f
#endif

typedef struct {
    float dir_x, dir_z;   /* normalized direction */
    float amplitude;
    float wavelength;
    float speed;
    float steepness;      /* 0..1, sum over waves should stay < 1 */
} Gerstner;

typedef struct { float x, y, z; } V3;

static int gerstner_sum(const Gerstner* w, int n, float x, float z, float t,
                        V3* out_pos, V3* out_normal) {
    if (n <= 0 || n > MAXW) return -1;
    float px = x, py = 0.0f, pz = z;
    float nx = 0.0f, ny = 1.0f, nz = 0.0f;
    float steep_total = 0.0f;
    for (int i = 0; i < n; i++) {
        if (w[i].wavelength <= 0.0f) return -2;
        if (w[i].steepness < 0.0f || w[i].steepness > 1.0f) return -3;
        float k = 2.0f * M_PI / w[i].wavelength;
        float c = sqrtf(9.81f / k);
        float d = w[i].dir_x * x + w[i].dir_z * z;
        float phase = k * d - k * c * w[i].speed * t;
        float a = w[i].steepness * w[i].amplitude;
        float s = sinf(phase), co = cosf(phase);
        px += a * w[i].dir_x * co;
        pz += a * w[i].dir_z * co;
        py += w[i].amplitude * s;
        nx -= w[i].dir_x * k * a * s;
        nz -= w[i].dir_z * k * a * s;
        steep_total += w[i].steepness;
    }
    float len = sqrtf(nx*nx + ny*ny + nz*nz);
    if (len < 1e-9f) return -4;
    out_pos->x = px; out_pos->y = py; out_pos->z = pz;
    out_normal->x = nx / len; out_normal->y = ny / len; out_normal->z = nz / len;
    return 0;
}

static int steepness_valid(const Gerstner* w, int n) {
    float s = 0.0f;
    for (int i = 0; i < n; i++) s += w[i].steepness;
    return s < 1.0f ? 1 : 0;
}

static int failures = 0;
static void check(const char* name, int ok) {
    printf("%s=%d\n", name, ok ? 1 : 0);
    if (!ok) failures++;
}

int main(void) {
    Gerstner w[2];
    memset(w, 0, sizeof(w));
    w[0].dir_x = 1.0f; w[0].dir_z = 0.0f;
    w[0].amplitude = 0.5f; w[0].wavelength = 10.0f; w[0].speed = 1.0f; w[0].steepness = 0.3f;
    w[1].dir_x = 0.0f; w[1].dir_z = 1.0f;
    w[1].amplitude = 0.3f; w[1].wavelength = 6.0f; w[1].speed = 1.0f; w[1].steepness = 0.2f;

    V3 p, nrm;
    check("sum_ok", gerstner_sum(w, 2, 0.0f, 0.0f, 0.0f, &p, &nrm) == 0);
    check("normal_normalized",
          fabsf(sqrtf(nrm.x*nrm.x + nrm.y*nrm.y + nrm.z*nrm.z) - 1.0f) < 1e-5f);
    check("normal_points_up", nrm.y > 0.0f);

    /* at the origin at t=0 all sines are zero, so height is zero */
    check("origin_height_zero", fabsf(p.y) < 1e-5f);

    /* height is bounded by the sum of amplitudes */
    float maxh = 0.0f;
    for (int i = 0; i < 200; i++) {
        float t = (float)i * 0.1f;
        gerstner_sum(w, 2, 3.0f, 4.0f, t, &p, &nrm);
        if (fabsf(p.y) > maxh) maxh = fabsf(p.y);
    }
    check("height_bounded", maxh <= 0.8f + 1e-3f);

    check("steepness_sum_ok", steepness_valid(w, 2) == 1);
    Gerstner bad[2];
    memcpy(bad, w, sizeof(w));
    bad[0].steepness = 0.9f; bad[1].steepness = 0.9f;
    check("steepness_sum_bad", steepness_valid(bad, 2) == 0);

    Gerstner zw[1];
    memset(zw, 0, sizeof(zw));
    zw[0].dir_x = 1.0f; zw[0].amplitude = 1.0f; zw[0].wavelength = 0.0f; zw[0].steepness = 0.1f;
    check("bad_wavelength", gerstner_sum(zw, 1, 0, 0, 0, &p, &nrm) == -2);

    check("bad_count", gerstner_sum(w, 0, 0, 0, 0, &p, &nrm) == -1);

    failures += crest_selftest();

    printf("all_ok=%d\n", failures == 0);
    return failures == 0 ? 0 : 1;
}
