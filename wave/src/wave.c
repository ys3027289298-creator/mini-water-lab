
/* wave: sum of Gerstner waves, height and normal at a point. */
#include <stdio.h>
#include <string.h>
#include <math.h>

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

/* ---- tiled sea ---- */

/* Phase step per tile index for one wave component. Across one tile width
   the wave advances k * tile_w * dir (k = 2*pi/wavelength), i.e.
   2*pi * (tile_w / wavelength) * dir: the periods per tile width fix the
   step. Tile indices differing by 1 differ by exactly this step, so the
   phase is a continuous function of the tile coordinate. */
static float tile_phase_step(const Gerstner* w, float tile_w, float dir) {
    return 2.0f * M_PI / w->wavelength * tile_w * dir;
}

/* Evaluate a vertex of tile (tx,tz): local (lx,lz) maps to the global
   point (tx*tile_w+lx, tz*tile_w+lz). Same global point, same phase —
   no per-tile random offset, so shared edges agree. */
static int gerstner_sum_tile(const Gerstner* w, int n, int tx, int tz,
                             float tile_w, float lx, float lz, float t,
                             V3* out_pos, V3* out_normal) {
    float gx = (float)tx * tile_w + lx;
    float gz = (float)tz * tile_w + lz;
    return gerstner_sum(w, n, gx, gz, t, out_pos, out_normal);
}

/* Largest height jump along every interior seam of a grid x grid tiling. */
static float seam_max_diff(const Gerstner* w, int n, int grid, float tile_w,
                           float t, int samples) {
    float worst = 0.0f;
    for (int tx = 0; tx < grid; tx++)
    for (int tz = 0; tz < grid; tz++) {
        for (int i = 0; i <= samples; i++) {
            float s = (float)i / (float)samples * tile_w;
            V3 a, b, na, nb;
            if (tx + 1 < grid) { /* right edge vs next tile's left edge */
                gerstner_sum_tile(w, n, tx, tz, tile_w, tile_w, s, t, &a, &na);
                gerstner_sum_tile(w, n, tx + 1, tz, tile_w, 0.0f, s, t, &b, &nb);
                float d = fabsf(a.y - b.y);
                if (d > worst) worst = d;
            }
            if (tz + 1 < grid) { /* top edge vs next tile's bottom edge */
                gerstner_sum_tile(w, n, tx, tz, tile_w, s, tile_w, t, &a, &na);
                gerstner_sum_tile(w, n, tx, tz + 1, tile_w, s, 0.0f, t, &b, &nb);
                float d = fabsf(a.y - b.y);
                if (d > worst) worst = d;
            }
        }
    }
    return worst;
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

    /* tiled sea: 4x4 = 16 tiles, phase from tile coordinates */
    const float tile_w = 8.0f;
    float step0 = tile_phase_step(&w[0], tile_w, w[0].dir_x);
    float step1 = tile_phase_step(&w[1], tile_w, w[1].dir_z);
    float worst = 0.0f;
    for (int i = 0; i < 50; i++) {
        float d = seam_max_diff(w, 2, 4, tile_w, (float)i * 0.37f, 32);
        if (d > worst) worst = d;
    }
    printf("phase_step[0]=%.6f phase_step[1]=%.6f\n", step0, step1);
    printf("seam_max_diff=%.8f\n", worst);
    check("seam_under_5cm", worst < 0.05f);

    /* degenerate case: wavelength == tile width makes the step a whole
       period (2*pi, i.e. 0 mod 2*pi); tiles repeat but still line up */
    Gerstner dw[1];
    memset(dw, 0, sizeof(dw));
    dw[0].dir_x = 1.0f; dw[0].amplitude = 0.4f;
    dw[0].wavelength = tile_w; dw[0].speed = 1.0f; dw[0].steepness = 0.3f;
    float dstep = tile_phase_step(dw, tile_w, 1.0f);
    float ddiff = seam_max_diff(dw, 1, 4, tile_w, 1.0f, 32);
    printf("degenerate_step=%.6f degenerate_seam_max_diff=%.8f\n", dstep, ddiff);
    check("degenerate_seam_under_5cm", ddiff < 0.05f);

    printf("all_ok=%d\n", failures == 0);
    return failures == 0 ? 0 : 1;
}
