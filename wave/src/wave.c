/* wave: sum of Gerstner waves, height and normal at a point.
 *
 * Analytic normal. The surface is
 *   P(x,z) = (x,z,0) + sum_i ( a_i D_i cos(phi_i), A_i sin(phi_i) ),
 *   phi_i = k_i D_i.(x,z) - k_i c_i speed_i t,  a_i = Q_i A_i.
 * Its tangents are
 *   Tx = dP/dx, Tz = dP/dz,     N = normalize(Tz x Tx).
 * For one wave that reduces to (-A k Dx cos phi, 1 - Q A k sin phi, -A k Dz cos phi).
 * For a sum it does NOT reduce to (-sum A k Dx cos phi, 1, -sum A k Dz cos phi):
 * each wave also shifts the other wave's tangents through the displaced
 * position. The old closed form dropped that coupling and was off by up to
 * ~25 deg for the two-wave test set.
 *
 * Finite-difference normal. Central differences with step h leave every wave's
 * tangent contribution multiplied by sinc(k_i h D_ix) (resp. D_iz), because
 * phi_i is linear in x and z. The slope is attenuated, and for pi < k h < 2 pi
 * the gain is negative: the FD slope has the wrong sign. The error bound below
 * is derived from that sinc factor; see doc/normal-error.md.
 */
#include <stdio.h>
#include <string.h>
#include <math.h>

#define MAXW 8
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif
#define GRAVITY 9.81

typedef struct {
    float dir_x, dir_z;   /* normalized direction */
    float amplitude;
    float wavelength;
    float speed;
    float steepness;      /* 0..1, sum over waves should stay < 1 */
} Gerstner;

typedef struct { float x, y, z; } V3;

static int waves_ok(const Gerstner* w, int n) {
    if (n <= 0 || n > MAXW) return 0;
    for (int i = 0; i < n; i++) {
        if (w[i].wavelength <= 0.0f) return 0;
        if (w[i].steepness < 0.0f || w[i].steepness > 1.0f) return 0;
    }
    return 1;
}

static float wave_k(const Gerstner* g) { return 2.0f * (float)M_PI / g->wavelength; }

static float wave_phase(const Gerstner* g, float x, float z, float t) {
    float k = wave_k(g);
    float c = sqrtf(GRAVITY / k);
    return k * (g->dir_x * x + g->dir_z * z) - k * c * g->speed * t;
}

/* sin(u)/u, continuous at 0. */
static float sincf(float u) {
    if (fabsf(u) < 1e-6f) return 1.0f - u * u / 6.0f;
    return sinf(u) / u;
}

static int gerstner_tangents(const Gerstner* w, int n, float x, float z, float t,
                             V3* out_tx, V3* out_tz) {
    if (!waves_ok(w, n)) return -1;
    V3 tx = { 1.0f, 0.0f, 0.0f };
    V3 tz = { 0.0f, 0.0f, 1.0f };
    for (int i = 0; i < n; i++) {
        const Gerstner* g = &w[i];
        float k = wave_k(g);
        float a = g->steepness * g->amplitude;
        float ph = wave_phase(g, x, z, t);
        float s = sinf(ph), co = cosf(ph);
        float dx = g->dir_x, dz = g->dir_z;
        tx.x += -a * k * dx * dx * s;
        tx.y +=  g->amplitude * k * dx * co;
        tx.z += -a * k * dx * dz * s;
        tz.x += -a * k * dx * dz * s;
        tz.y +=  g->amplitude * k * dz * co;
        tz.z += -a * k * dz * dz * s;
    }
    if (out_tx) *out_tx = tx;
    if (out_tz) *out_tz = tz;
    return 0;
}

static int normal_from_tangents(V3 tx, V3 tz, V3* out) {
    /* Tz x Tx has +y for the unperturbed surface. */
    V3 n = { tz.y * tx.z - tz.z * tx.y,
             tz.z * tx.x - tz.x * tx.z,
             tz.x * tx.y - tz.y * tx.x };
    float len = sqrtf(n.x * n.x + n.y * n.y + n.z * n.z);
    if (len < 1e-9f) return -4;
    n.x /= len; n.y /= len; n.z /= len;
    if (out) *out = n;
    return 0;
}

static int gerstner_sum(const Gerstner* w, int n, float x, float z, float t,
                        V3* out_pos, V3* out_normal) {
    if (!waves_ok(w, n)) return -1;
    float px = x, py = 0.0f, pz = z;
    for (int i = 0; i < n; i++) {
        const Gerstner* g = &w[i];
        float a = g->steepness * g->amplitude;
        float ph = wave_phase(g, x, z, t);
        px += a * g->dir_x * cosf(ph);
        pz += a * g->dir_z * cosf(ph);
        py += g->amplitude * sinf(ph);
    }
    if (out_pos) {
        out_pos->x = px; out_pos->y = py; out_pos->z = pz;
    }
    if (out_normal) {
        V3 tx, tz;
        gerstner_tangents(w, n, x, z, t, &tx, &tz);
        int rc = normal_from_tangents(tx, tz, out_normal);
        if (rc) return rc;
    }
    return 0;
}

/* Normal from central differences of the displaced surface, step h. */
static int gerstner_fd(const Gerstner* w, int n, float x, float z, float t,
                       float h, V3* out_normal) {
    if (!waves_ok(w, n)) return -1;
    if (!(h > 0.0f)) return -2;
    V3 pxp, pxm, pzp, pzm;
    gerstner_sum(w, n, x + h, z, t, &pxp, NULL);
    gerstner_sum(w, n, x - h, z, t, &pxm, NULL);
    gerstner_sum(w, n, x, z + h, t, &pzp, NULL);
    gerstner_sum(w, n, x, z - h, t, &pzm, NULL);
    V3 tx = { (pxp.x - pxm.x) / (2.0f * h),
              (pxp.y - pxm.y) / (2.0f * h),
              (pxp.z - pxm.z) / (2.0f * h) };
    V3 tz = { (pzp.x - pzm.x) / (2.0f * h),
              (pzp.y - pzm.y) / (2.0f * h),
              (pzp.z - pzm.z) / (2.0f * h) };
    return normal_from_tangents(tx, tz, out_normal);
}

/* atan2 form: acos of a float dot product quantizes at ~0.03 deg near 0. */
static float angle_deg(V3 a, V3 b) {
    V3 c = { a.y * b.z - a.z * b.y,
             a.z * b.x - a.x * b.z,
             a.x * b.y - a.y * b.x };
    float s = sqrtf(c.x * c.x + c.y * c.y + c.z * c.z);
    float d = a.x * b.x + a.y * b.y + a.z * b.z;
    return atan2f(s, d) * (float)(180.0 / M_PI);
}

/*
 * Rigorous bound, in degrees, on the angle between the analytic and the
 * central-difference normal for step h. Returns 180 when the bound cannot
 * certify anything (h past the aliasing limit, or the surface too steep).
 *
 * Derivation (doc/normal-error.md):
 *   Tx^h = Tx + dTx, |dTx| <= sum A k |Dx| sqrt(1+Q^2) |1 - sinc(k Dx h)|
 *   Tz^h = Tz + dTz, |dTz| <= sum A k |Dz| sqrt(1+Q^2) |1 - sinc(k Dz h)|
 *   |Tz| <= U, |Tx| <= V, N = Tz x Tx, |N| >= m = (1-Sx)(1-Sz) - P^2,
 *   Sx = sum Q A k Dx^2, Sz = sum Q A k Dz^2, P = sum Q A k |Dx Dz|.
 *   |N - N^h| <= U|dTx| + V|dTz| + |dTx||dTz| =: d.
 *   With N^h = N + E, |E| <= d, the angle satisfies
 *     tan(theta) = |N x E| / (N.N + N.E) <= d / (m - d),
 *   so theta <= atan( d / (m - d) ).  Small h: theta ~ C h^2.
 */
static int bound_terms(const Gerstner* w, int n, float h,
                       float* out_m, float* out_U, float* out_V,
                       float* out_dx, float* out_dz) {
    if (!waves_ok(w, n) || !(h > 0.0f)) return -1;
    double Sx = 0, Sz = 0, P = 0, U = 1, V = 1, dx = 0, dz = 0;
    for (int i = 0; i < n; i++) {
        const Gerstner* g = &w[i];
        double k = wave_k(g);
        double a = (double)g->steepness * g->amplitude;
        double r = sqrt(1.0 + (double)g->steepness * g->steepness);
        double ax = fabs(g->dir_x), az = fabs(g->dir_z);
        Sx += a * k * ax * ax;
        Sz += a * k * az * az;
        P  += a * k * ax * az;
        U  += g->amplitude * k * az * r;
        V  += g->amplitude * k * ax * r;
        dx += g->amplitude * k * ax * r * fabs(1.0 - sincf((float)(k * g->dir_x * h)));
        dz += g->amplitude * k * az * r * fabs(1.0 - sincf((float)(k * g->dir_z * h)));
    }
    /* N_y = (1 - Sx)(1 - Sz) - P^2 needs Sx < 1 and Sz < 1 to be positive. */
    if (Sx >= 1.0 || Sz >= 1.0) return -2;
    double m = (1.0 - Sx) * (1.0 - Sz) - P * P;
    if (m <= 0.0) return -2;
    if (out_m) *out_m = (float)m;
    if (out_U) *out_U = (float)U;
    if (out_V) *out_V = (float)V;
    if (out_dx) *out_dx = (float)dx;
    if (out_dz) *out_dz = (float)dz;
    return 0;
}

static float gerstner_fd_bound_deg(const Gerstner* w, int n, float h) {
    float m, U, V, dx, dz;
    if (bound_terms(w, n, h, &m, &U, &V, &dx, &dz)) return 180.0f;
    double d = U * dx + V * dz + dx * dz;
    if (d >= 0.5 * m) return 180.0f;
    double theta = atan(d / (m - d)) * (180.0 / M_PI);
    return (float)theta;
}

/* Leading coefficient C of theta ~ C h^2 (degrees per m^2). */
static float gerstner_fd_leading_coeff(const Gerstner* w, int n) {
    if (!waves_ok(w, n)) return -1.0f;
    double Sx = 0, Sz = 0, P = 0, U = 1, V = 1, Kx = 0, Kz = 0;
    for (int i = 0; i < n; i++) {
        const Gerstner* g = &w[i];
        double k = wave_k(g);
        double a = (double)g->steepness * g->amplitude;
        double r = sqrt(1.0 + (double)g->steepness * g->steepness);
        double ax = fabs(g->dir_x), az = fabs(g->dir_z);
        Sx += a * k * ax * ax;
        Sz += a * k * az * az;
        P  += a * k * ax * az;
        U  += g->amplitude * k * az * r;
        V  += g->amplitude * k * ax * r;
        Kx += g->amplitude * k * k * k * ax * ax * ax * r;
        Kz += g->amplitude * k * k * k * az * az * az * r;
    }
    if (Sx >= 1.0 || Sz >= 1.0) return -1.0f;
    double m = (1.0 - Sx) * (1.0 - Sz) - P * P;
    if (m <= 0.0) return -1.0f;
    return (float)((U * Kx + V * Kz) / (6.0 * m) * (180.0 / M_PI));
}

/* Largest h whose certified bound is at most tol_deg. */
static float gerstner_fd_h_max(const Gerstner* w, int n, float tol_deg) {
    if (!waves_ok(w, n) || !(tol_deg > 0.0f)) return -1.0f;
    float lo = 0.0f, hi = 1.0f;
    while (gerstner_fd_bound_deg(w, n, hi) <= tol_deg && hi < 1e6f) {
        lo = hi;
        hi *= 2.0f;
    }
    for (int i = 0; i < 100; i++) {
        float mid = 0.5f * (lo + hi);
        if (gerstner_fd_bound_deg(w, n, mid) <= tol_deg) lo = mid;
        else hi = mid;
    }
    return lo;
}

/* 1 when every wave satisfies k h < pi and the bound is usable. */
static int gerstner_fd_guard(const Gerstner* w, int n, float h) {
    if (!waves_ok(w, n) || !(h > 0.0f)) return 0;
    for (int i = 0; i < n; i++) {
        if (wave_k(&w[i]) * h >= (float)M_PI) return 0;
    }
    return gerstner_fd_bound_deg(w, n, h) < 180.0f;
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

static void two_waves(Gerstner w[2]) {
    memset(w, 0, sizeof(Gerstner) * 2);
    w[0].dir_x = 1.0f; w[0].dir_z = 0.0f;
    w[0].amplitude = 0.5f; w[0].wavelength = 10.0f; w[0].speed = 1.0f; w[0].steepness = 0.3f;
    w[1].dir_x = 0.0f; w[1].dir_z = 1.0f;
    w[1].amplitude = 0.3f; w[1].wavelength = 6.0f; w[1].speed = 1.0f; w[1].steepness = 0.2f;
}

int main(void) {
    Gerstner w[2];
    two_waves(w);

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
    check("bad_wavelength", gerstner_sum(zw, 1, 0, 0, 0, &p, &nrm) == -1);

    check("bad_count", gerstner_sum(w, 0, 0, 0, 0, &p, &nrm) == -1);

    /* --- analytic normal is the Gerstner tangent cross product ---------- */
    /* One wave has the closed form N = (-A k Dx cos, 1 - Q A k sin, -A k Dz cos). */
    Gerstner one[1];
    memset(one, 0, sizeof(one));
    one[0].dir_x = 0.6f; one[0].dir_z = 0.8f;
    one[0].amplitude = 0.4f; one[0].wavelength = 7.0f;
    one[0].speed = 1.0f; one[0].steepness = 0.5f;
    float worst_closed = 0.0f;
    for (int i = 0; i < 7; i++) {
        float t = 0.3f * (float)i;
        float x = 0.7f * (float)i, z = -0.4f * (float)i;
        V3 nn;
        gerstner_sum(one, 1, x, z, t, NULL, &nn);
        float k = wave_k(&one[0]);
        float ph = wave_phase(&one[0], x, z, t);
        float a = one[0].steepness * one[0].amplitude;
        V3 cf = { -one[0].amplitude * k * one[0].dir_x * cosf(ph),
                  1.0f - a * k * sinf(ph),
                  -one[0].amplitude * k * one[0].dir_z * cosf(ph) };
        float len = sqrtf(cf.x*cf.x + cf.y*cf.y + cf.z*cf.z);
        cf.x /= len; cf.y /= len; cf.z /= len;
        float e = angle_deg(nn, cf);
        if (e > worst_closed) worst_closed = e;
    }
    check("normal_closed_form_single", worst_closed < 1e-3f);

    /* The two-wave normal must not be the naive sum form. At x=z=t=0 the
       tangents of each wave are non-zero, so N is tilted; the naive form
       would leave x and z at zero. */
    gerstner_sum(w, 2, 0.0f, 0.0f, 0.0f, NULL, &nrm);
    check("normal_has_coupling", fabsf(nrm.x) + fabsf(nrm.z) > 0.1f);

    /* --- finite difference agrees with analytic as h -> 0 ------------- */
    float worst_fine = 0.0f;
    for (int i = 0; i < 5; i++) {
        float t = 0.4f * (float)i;
        V3 na, nf;
        gerstner_sum(w, 2, 1.3f + (float)i, -0.7f * (float)i, t, NULL, &na);
        gerstner_fd(w, 2, 1.3f + (float)i, -0.7f * (float)i, t, 1e-3f, &nf);
        float e = angle_deg(na, nf);
        if (e > worst_fine) worst_fine = e;
    }
    check("fd_matches_analytic_fine", worst_fine < 1e-2f);

    /* leading coefficient: C = theta / h^2 as h -> 0 */
    float C = gerstner_fd_leading_coeff(w, 2);
    check("leading_coeff_used", C > 6.0f && C < 8.0f);

    /* --- certified bound: shape, monotonicity, and coverage ----------- */
    float b1 = gerstner_fd_bound_deg(w, 2, 0.1f);
    float b2 = gerstner_fd_bound_deg(w, 2, 0.2f);
    float b3 = gerstner_fd_bound_deg(w, 2, 0.25f);
    check("bound_monotone", b1 < b2 && b2 < b3);
    /* quadrature: b2/b1 -> 4, first-order correction makes it a bit under. */
    check("bound_quadratic", fabsf(b2 / b1 - 4.0f) < 0.3f);

    float worst_fd = 0.0f;
    int over_bound = 0;
    for (int it = 0; it < 9; it++) {
        float t = 0.2f * (float)it;
        for (int i = 0; i < 15; i++) {
            float x = -3.0f + 6.0f * (float)i / 14.0f;
            for (int j = 0; j < 15; j++) {
                float z = -3.0f + 6.0f * (float)j / 14.0f;
                V3 na, nf;
                gerstner_sum(w, 2, x, z, t, NULL, &na);
                gerstner_fd(w, 2, x, z, t, 0.25f, &nf);
                float e = angle_deg(na, nf);
                if (e > worst_fd) worst_fd = e;
                if (e > b3) over_bound = 1;
            }
        }
    }
    check("fd_error_within_bound", over_bound == 0);
    check("bound_matches_measurement", worst_fd > 0.05f && worst_fd < b3);

    /* tolerance -> spacing, and the bound at the chosen spacing */
    float h1 = gerstner_fd_h_max(w, 2, 1.0f);
    check("h_max_for_1deg", h1 > 0.36f && h1 < 0.38f);
    check("chosen_spacing_bound", b3 < 1.0f);
    check("chosen_spacing_ok", gerstner_fd_guard(w, 2, 0.25f) == 1);

    /* --- counterexample: wave near the sample spacing ----------------- */
    /* lam = 0.3 m sampled at h = 0.25 m gives k h = 5.24 rad, sinc < 0.
       The FD slope comes out with the wrong sign. */
    Gerstner shortw[1];
    memset(shortw, 0, sizeof(shortw));
    shortw[0].dir_x = 1.0f; shortw[0].amplitude = 0.04f;
    shortw[0].wavelength = 0.3f; shortw[0].speed = 1.0f; shortw[0].steepness = 0.9f;
    V3 na, nf;
    gerstner_sum(shortw, 1, 0.0f, 0.0f, 0.0f, NULL, &na);
    gerstner_fd(shortw, 1, 0.0f, 0.0f, 0.0f, 0.25f, &nf);
    /* Surface height is A sin(kx); analytic slope at the crest is +A k = 0.754.
       Analytic normal is (-0.642, 0.767, 0); expect cos(atan 0.754) = 0.767. */
    check("counter_analytic_tilt", na.x < -0.6f && na.y > 0.74f && na.y < 0.79f);
    check("counter_fd_flips_sign", nf.x > 0.05f);
    check("counter_error_huge", angle_deg(na, nf) > 40.0f);
    check("counter_guard_rejects", gerstner_fd_guard(shortw, 1, 0.25f) == 0);
    check("counter_bound_unavailable", gerstner_fd_bound_deg(shortw, 1, 0.25f) == 180.0f);

    /* Steepness where Sx >= 1: the |N| lower bound is unusable, so the
       certified bound must refuse rather than return a number. */
    Gerstner too_steep[1];
    memset(too_steep, 0, sizeof(too_steep));
    too_steep[0].dir_x = 1.0f; too_steep[0].amplitude = 1.0f;
    too_steep[0].wavelength = 2.0f; too_steep[0].speed = 1.0f; too_steep[0].steepness = 1.0f;
    check("steep_bound_refused", gerstner_fd_bound_deg(too_steep, 1, 0.1f) == 180.0f);
    check("steep_guard_refused", gerstner_fd_guard(too_steep, 1, 0.1f) == 0);

    printf("sinc_gain_lam_over_1p2=%.6f\n", sincf(2.0f * (float)M_PI / 1.2f));

    printf("all_ok=%d\n", failures == 0);
    return failures == 0 ? 0 : 1;
}
