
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

/* Per-wave attenuation of the SLOPE terms only, so that at distance the
 * normal stops aliasing the waves a pixel can no longer resolve.
 *
 * The kernel is the pixel footprint, treated as a Gaussian of the same
 * second moment:  sigma = footprint / sqrt(12).  footprint_par is measured
 * along the view ray, footprint_perp across it (both in metres); pass 0,0
 * for the near field and beta stays 1.
 *
 *   beta_i = exp(-1/2 * k_i^2 * sigma_i^2)
 *   sigma_i^2 = (dir_i . view)^2 sigma_par^2 + (dir_i . cross)^2 sigma_perp^2
 *
 * Displacement and height are NOT filtered: beta multiplies only the slope,
 * so the wave still moves the surface, it just stops tilting the normal by
 * more than this pixel can see. */
static void slope_filter_beta(const Gerstner* w, int n, float footprint_par,
                              float footprint_perp, float beta[MAXW]) {
    const float inv_sqrt12 = 0.28867513f;
    float s_par = footprint_par * inv_sqrt12;
    float s_perp = footprint_perp * inv_sqrt12;
    for (int i = 0; i < n; i++) {
        float k = 2.0f * M_PI / w[i].wavelength;
        float across = w[i].dir_x * s_perp;   /* caller orients view = +z */
        float along  = w[i].dir_z * s_par;
        float x = k * sqrtf(along*along + across*across);
        beta[i] = expf(-0.5f * x * x);
    }
}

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

/* Same sum, but each wave's slope term is scaled by beta[i]. With beta all 1
 * this is identical to gerstner_sum. Only the two slope lines change. */
static int gerstner_sum_filtered(const Gerstner* w, int n, float x, float z, float t,
                                 const float* beta, V3* out_pos, V3* out_normal) {
    if (n <= 0 || n > MAXW) return -1;
    float px = x, py = 0.0f, pz = z;
    float nx = 0.0f, ny = 1.0f, nz = 0.0f;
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
        nx -= w[i].dir_x * k * a * s * beta[i];
        nz -= w[i].dir_z * k * a * s * beta[i];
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

    /* ---- slope filter: far-field normals stop aliasing, near field untouched ---- */
    float b_near[MAXW], b_far[MAXW];
    slope_filter_beta(w, 2, 0.01f, 0.01f, b_near);   /* 1 cm footprint: near */
    /* 300 m away, 25 m camera: footprint ~2.4 m along the view, 0.2 m across.
     * w[1] runs along the view (dir_z=1) so it is the one that aliases;
     * w[0] runs across, where the footprint is short, and must survive. */
    slope_filter_beta(w, 2, 2.44f, 0.203f, b_far);
    check("filter_near_is_one", b_near[0] > 0.9999f && b_near[1] > 0.9999f);
    check("filter_far_attenuates_along_view", b_far[1] < 0.9f);
    check("filter_far_keeps_across_view", b_far[0] > 0.99f);

    V3 pf, nf;
    float beta_one[MAXW] = { 1.0f, 1.0f };
    gerstner_sum(w, 2, 3.0f, 4.0f, 0.7f, &p, &nrm);
    gerstner_sum_filtered(w, 2, 3.0f, 4.0f, 0.7f, beta_one, &pf, &nf);
    check("filter_unity_identical",
          fabsf(pf.x - p.x) < 1e-6f && fabsf(pf.y - p.y) < 1e-6f &&
          fabsf(nf.x - nrm.x) < 1e-6f && fabsf(nf.y - nrm.y) < 1e-6f);

    /* near field must be byte-for-byte the same surface, far field must keep
     * the same height (the filter touches the normal only) */
    gerstner_sum_filtered(w, 2, 3.0f, 4.0f, 0.7f, b_near, &pf, &nf);
    check("filter_near_keeps_normal",
          fabsf(nf.x - nrm.x) < 1e-4f && fabsf(nf.y - nrm.y) < 1e-4f);
    gerstner_sum_filtered(w, 2, 3.0f, 4.0f, 0.7f, b_far, &pf, &nf);
    check("filter_far_keeps_height", fabsf(pf.y - p.y) < 1e-6f);
    check("filter_far_normal_still_normalized",
          fabsf(sqrtf(nf.x*nf.x + nf.y*nf.y + nf.z*nf.z) - 1.0f) < 1e-5f);
    check("filter_far_flattens", nf.y > nrm.y);

    printf("all_ok=%d\n", failures == 0);
    return failures == 0 ? 0 : 1;
}
