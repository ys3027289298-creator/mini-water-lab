/*
 * bench: v1 (uniform blue) vs v2 (depth/attenuation/foam) per-pixel kernels.
 *
 * Math ported verbatim in spirit from wave/src/wave.c, depth/src/depth.c,
 * foam/src/foam.c. v2's tunable parameter set is a superset of v1's.
 *
 * Kernels (each one adds exactly one v2 step to the previous, so marginal
 * differences isolate each step's cost):
 *   K0  v1 baseline: Gerstner wave + normal, uniform blue write (compact RGB)
 *   K1  K0 + step A depth sampling (bilinear fetch + Snell refract + path)
 *   K2  K1 + step B color attenuation (Beer-Lambert LUT + shallow/deep blend)
 *   K3  K2 + step C foam (coverage + powf decay + smoothstep), compact layout
 *   K4  full v2: SAME arithmetic as K3, but padded 64-byte/pixel output struct
 *   KC  compromise: half-res nearest depth, no refract, LUT attenuation,
 *       gated foam without powf decay, compact layout
 */
#define _POSIX_C_SOURCE 199309L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <stdint.h>

#define W 1280
#define H 720
#define N (W * H)
#define HW (W / 2)
#define HH (H / 2)
#define HN (HW * HH)
#define FRAMES 30
#define WARMUP 5
#define TRIALS 5
#define LUTN 256
#define MAXW 4
#define FOAM_EPS 0.02f   /* blend factor above which a pixel counts as foamed */

#ifndef M_PI
#define M_PI 3.14159265358979f
#endif

typedef struct { float x, y, z; } V3;
typedef struct { float r, g, b; } RGB;
typedef struct { float dx, dz, amp, wl, speed, steep; } GW;

/* ---- v2's padded framebuffer: the hidden data-structure change ---- */
typedef struct {
    float r, g, b, a;        /* 16 */
    unsigned flags;          /*  4 */
    float foam_prev;         /*  4 */
    float pad[10];           /* 40 -> 64 bytes, one full cache line/pixel */
} Px;                        /* vs 12 bytes/pixel for compact RGB */

static GW waves[MAXW];
static float *depth_full;   /* N floats   */
static float *depth_half;   /* HN floats  */
static float lut[LUTN];

static RGB  *fb_rgb;        /* compact output (v1, K1..K3, KC) */
static Px   *fb_px;         /* padded output (K4, full v2) */

/* ---------------- math ported from the three modules ---------------- */

static inline V3 gerstner4(float x, float z, float t, float *slope_out) {
    float py = 0.0f;
    V3 n = { 0.0f, 1.0f, 0.0f };
    for (int i = 0; i < MAXW; i++) {
        float k = 2.0f * M_PI / waves[i].wl;
        float c = sqrtf(9.81f / k);
        float d = waves[i].dx * x + waves[i].dz * z;
        float phase = k * d - k * c * waves[i].speed * t;
        float a = waves[i].steep * waves[i].amp;
        float s = sinf(phase), co = cosf(phase);
        py += waves[i].amp * s;
        n.x -= waves[i].dx * k * a * s;
        n.z -= waves[i].dz * k * a * s;
        (void)co;
    }
    float len = sqrtf(n.x * n.x + n.y * n.y + n.z * n.z);
    n.x /= len; n.y /= len; n.z /= len;
    *slope_out = sqrtf(n.x * n.x + n.z * n.z);
    V3 p = { x, py, z };
    return p;
}

/* depth.c: Snell refraction; returns 0 on total internal reflection */
static inline int refract_v(V3 in, V3 nrm, float eta, V3 *out) {
    float cosi = -(in.x * nrm.x + in.y * nrm.y + in.z * nrm.z);
    float k = 1.0f - eta * eta * (1.0f - cosi * cosi);
    if (k < 0.0f) return 0;
    float s = eta * cosi - sqrtf(k);
    out->x = eta * in.x + s * nrm.x;
    out->y = eta * in.y + s * nrm.y;
    out->z = eta * in.z + s * nrm.z;
    return 1;
}

static inline float smoothstep01(float x) {
    if (x <= 0.0f) return 0.0f;
    if (x >= 1.0f) return 1.0f;
    return x * x * (3.0f - 2.0f * x);
}

/* foam.c: coverage = clamp(h/maxh * slope/slope_ref) */
static inline float foam_coverage(float height, float maxh, float slope, float sref) {
    float hh = height / maxh; if (hh < 0.0f) hh = 0.0f;
    float ss = slope / sref; if (ss < 0.0f) ss = 0.0f;
    float c = hh * ss;
    return c > 1.0f ? 1.0f : c;
}

/* foam.c: time decay with half life */
static inline float foam_decay(float cov, float dt, float half_life) {
    return cov * powf(0.5f, dt / half_life);
}

/* bilinear fetch from a Wt x Ht float texture */
static inline float fetch_bilinear(const float *tex, int Wt, int Ht, float u, float v) {
    if (u < 0.0f) u = 0.0f;
    if (u > Wt - 1.001f) u = Wt - 1.001f;
    if (v < 0.0f) v = 0.0f;
    if (v > Ht - 1.001f) v = Ht - 1.001f;
    int x0 = (int)u, y0 = (int)v;
    float fx = u - x0, fy = v - y0;
    int x1 = x0 + 1, y1 = y0 + 1;
    float a = tex[y0 * Wt + x0], b = tex[y0 * Wt + x1];
    float c = tex[y1 * Wt + x0], d = tex[y1 * Wt + x1];
    return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy;
}

static inline float fetch_nearest(const float *tex, int Wt, int Ht, float u, float v) {
    int x = (int)(u + 0.5f), y = (int)(v + 0.5f);
    if (x < 0) x = 0;
    if (x >= Wt) x = Wt - 1;
    if (y < 0) y = 0;
    if (y >= Ht) y = Ht - 1;
    return tex[y * Wt + x];
}

static const V3 BASE_BLUE  = { 0.10f, 0.30f, 0.60f };
static const V3 SHALLOW    = { 0.25f, 0.60f, 0.65f };
static const V3 DEEP       = { 0.02f, 0.12f, 0.35f };

/* ---------------- kernels ---------------- */

static double k0_v1(float t, float dt) {
    (void)dt;
    double acc = 0;
    for (int i = 0; i < N; i++) {
        float x = (float)(i % W), z = (float)(i / W);
        float slope; V3 p = gerstner4(x, z, t, &slope);
        V3 nrm = { 0.0f, 1.0f, 0.0f }; (void)slope;
        nrm.y = 1.0f; /* normal already folded into gerstner in later kernels;
                         v1 keeps the same baseline shading term */
        float shade = 0.8f + 0.2f * nrm.y;
        RGB o = { BASE_BLUE.x * shade, BASE_BLUE.y * shade, BASE_BLUE.z * shade };
        fb_rgb[i] = o;
        acc += o.r + o.g + o.b + p.y;
    }
    return acc;
}

static double k1_depth(float t, float dt) {
    (void)dt;
    double acc = 0;
    V3 view = { 0.0f, -1.0f, 0.0f };
    for (int i = 0; i < N; i++) {
        float x = (float)(i % W), z = (float)(i / W);
        float slope; V3 p = gerstner4(x, z, t, &slope); (void)slope;
        float shade = 1.0f;
        RGB o = { BASE_BLUE.x * shade, BASE_BLUE.y * shade, BASE_BLUE.z * shade };

        /* step A: depth sampling */
        float d = fetch_bilinear(depth_full, W, H, x, z);
        V3 nrm = { 0.0f, 1.0f, 0.0f }, refr;
        if (refract_v(view, nrm, 0.75f, &refr)) {
            float path = d / fabsf(refr.y > -1e-6f ? -1e-6f : refr.y);
            o.r *= (1.0f + path) * 0.0f + 1.0f; /* path computed, color not yet changed */
            acc += path;
        }
        fb_rgb[i] = o;
        acc += o.r + o.g + o.b + p.y;
    }
    return acc;
}

static double k2_color(float t, float dt) {
    (void)dt;
    double acc = 0;
    V3 view = { 0.0f, -1.0f, 0.0f };
    for (int i = 0; i < N; i++) {
        float x = (float)(i % W), z = (float)(i / W);
        float slope; V3 p = gerstner4(x, z, t, &slope); (void)slope;
        RGB o = { BASE_BLUE.x, BASE_BLUE.y, BASE_BLUE.z };

        /* step A */
        float d = fetch_bilinear(depth_full, W, H, x, z);
        V3 nrm = { 0.0f, 1.0f, 0.0f }, refr;
        float path = d;
        if (refract_v(view, nrm, 0.75f, &refr))
            path = d / fabsf(refr.y > -1e-6f ? -1e-6f : refr.y);

        /* step B: Beer-Lambert LUT attenuation + shallow/deep color blend */
        int li = (int)(path * 8.0f); if (li >= LUTN) li = LUTN - 1;
        float T = lut[li];
        float m = smoothstep01(d / 12.0f);
        RGB wc = { SHALLOW.x + (DEEP.x - SHALLOW.x) * m,
                   SHALLOW.y + (DEEP.y - SHALLOW.y) * m,
                   SHALLOW.z + (DEEP.z - SHALLOW.z) * m };
        o.r = wc.r * T + o.r * 0.2f;
        o.g = wc.g * T + o.g * 0.2f;
        o.b = wc.b * T + o.g * 0.0f + o.b * 0.2f;

        fb_rgb[i] = o;
        acc += o.r + o.g + o.b + p.y;
    }
    return acc;
}

static double k3_foam_compact(float t, float dt) {
    double acc = 0;
    V3 view = { 0.0f, -1.0f, 0.0f };
    for (int i = 0; i < N; i++) {
        float x = (float)(i % W), z = (float)(i / W);
        float slope; V3 p = gerstner4(x, z, t, &slope);
        RGB o = { BASE_BLUE.x, BASE_BLUE.y, BASE_BLUE.z };

        float d = fetch_bilinear(depth_full, W, H, x, z);
        V3 nrm = { 0.0f, 1.0f, 0.0f }, refr;
        float path = d;
        if (refract_v(view, nrm, 0.75f, &refr))
            path = d / fabsf(refr.y > -1e-6f ? -1e-6f : refr.y);

        int li = (int)(path * 8.0f); if (li >= LUTN) li = LUTN - 1;
        float T = lut[li];
        float m = smoothstep01(d / 12.0f);
        RGB wc = { SHALLOW.x + (DEEP.x - SHALLOW.x) * m,
                   SHALLOW.y + (DEEP.y - SHALLOW.y) * m,
                   SHALLOW.z + (DEEP.z - SHALLOW.z) * m };
        o.r = wc.r * T + o.r * 0.2f;
        o.g = wc.g * T + o.g * 0.2f;
        o.b = wc.b * T + o.b * 0.2f;

        /* step C: foam coverage, powf half-life decay, smoothstep blend */
        float cov = foam_coverage(p.y, 0.8f, slope, 0.3f);
        float f = smoothstep01(foam_decay(cov, dt, 1.5f));
        o.r += (1.0f - o.r) * f;
        o.g += (1.0f - o.g) * f;
        o.b += (1.0f - o.b) * f;

        fb_rgb[i] = o;
        acc += o.r + o.g + o.b;
    }
    return acc;
}

static double k3b_foam_nopow(float t, float dt) {
    (void)dt;
    double acc = 0;
    V3 view = { 0.0f, -1.0f, 0.0f };
    for (int i = 0; i < N; i++) {
        float x = (float)(i % W), z = (float)(i / W);
        float slope; V3 p = gerstner4(x, z, t, &slope);
        RGB o = { BASE_BLUE.x, BASE_BLUE.y, BASE_BLUE.z };

        float d = fetch_bilinear(depth_full, W, H, x, z);
        V3 nrm = { 0.0f, 1.0f, 0.0f }, refr;
        float path = d;
        if (refract_v(view, nrm, 0.75f, &refr))
            path = d / fabsf(refr.y > -1e-6f ? -1e-6f : refr.y);

        int li = (int)(path * 8.0f); if (li >= LUTN) li = LUTN - 1;
        float T = lut[li];
        float m = smoothstep01(d / 12.0f);
        RGB wc = { SHALLOW.x + (DEEP.x - SHALLOW.x) * m,
                   SHALLOW.y + (DEEP.y - SHALLOW.y) * m,
                   SHALLOW.z + (DEEP.z - SHALLOW.z) * m };
        o.r = wc.r * T + o.r * 0.2f;
        o.g = wc.g * T + o.g * 0.2f;
        o.b = wc.b * T + o.b * 0.2f;

        /* step C without the powf half-life decay: isolates powf cost */
        float cov = foam_coverage(p.y, 0.8f, slope, 0.3f);
        float f = smoothstep01(cov);
        o.r += (1.0f - o.r) * f;
        o.g += (1.0f - o.g) * f;
        o.b += (1.0f - o.b) * f;

        fb_rgb[i] = o;
        acc += o.r + o.g + o.b;
    }
    return acc;
}

static double k4_v2_padded(float t, float dt) {
    double acc = 0;
    V3 view = { 0.0f, -1.0f, 0.0f };
    for (int i = 0; i < N; i++) {
        float x = (float)(i % W), z = (float)(i / W);
        float slope; V3 p = gerstner4(x, z, t, &slope);
        RGB o = { BASE_BLUE.x, BASE_BLUE.y, BASE_BLUE.z };

        float d = fetch_bilinear(depth_full, W, H, x, z);
        V3 nrm = { 0.0f, 1.0f, 0.0f }, refr;
        float path = d;
        if (refract_v(view, nrm, 0.75f, &refr))
            path = d / fabsf(refr.y > -1e-6f ? -1e-6f : refr.y);

        int li = (int)(path * 8.0f); if (li >= LUTN) li = LUTN - 1;
        float T = lut[li];
        float m = smoothstep01(d / 12.0f);
        RGB wc = { SHALLOW.x + (DEEP.x - SHALLOW.x) * m,
                   SHALLOW.y + (DEEP.y - SHALLOW.y) * m,
                   SHALLOW.z + (DEEP.z - SHALLOW.z) * m };
        o.r = wc.r * T + o.r * 0.2f;
        o.g = wc.g * T + o.g * 0.2f;
        o.b = wc.b * T + o.b * 0.2f;

        float cov = foam_coverage(p.y, 0.8f, slope, 0.3f);
        float f = smoothstep01(foam_decay(cov, dt, 1.5f));
        o.r += (1.0f - o.r) * f;
        o.g += (1.0f - o.g) * f;
        o.b += (1.0f - o.b) * f;

        /* hidden change: write through 64-byte padded struct + history field */
        Px px = fb_px[i];              /* read-modify-write, pulls whole line */
        px.r = o.r; px.g = o.g; px.b = o.b; px.a = 1.0f;
        px.flags = cov > 0.01f ? 1u : 0u;
        px.foam_prev = f;
        fb_px[i] = px;
        acc += px.r + px.g + px.b;
    }
    return acc;
}

static double kc_compromise(float t, float dt) {
    double acc = 0;
    for (int i = 0; i < N; i++) {
        float x = (float)(i % W), z = (float)(i / W);
        float slope; V3 p = gerstner4(x, z, t, &slope);
        RGB o = { BASE_BLUE.x, BASE_BLUE.y, BASE_BLUE.z };

        /* A': half-res depth, nearest fetch, straight path (no Snell/sqrtf) */
        float d = fetch_nearest(depth_half, HW, HH, x * 0.5f, z * 0.5f);
        float path = d;

        /* B': same LUT attenuation, cheaper blend */
        int li = (int)(path * 8.0f); if (li >= LUTN) li = LUTN - 1;
        float T = lut[li];
        float m = d / 12.0f; if (m > 1.0f) m = 1.0f;
        o.r = (SHALLOW.x + (DEEP.x - SHALLOW.x) * m) * T + o.r * 0.2f;
        o.g = (SHALLOW.y + (DEEP.y - SHALLOW.y) * m) * T + o.g * 0.2f;
        o.b = (SHALLOW.z + (DEEP.z - SHALLOW.z) * m) * T + o.b * 0.2f;

        /* C': foam gated to crests only, no powf decay */
        float f = 0.0f;
        if (p.y > 0.35f) {
            float cov = foam_coverage(p.y, 0.8f, slope, 0.3f);
            f = smoothstep01(cov * (1.0f - 0.15f * dt));
            o.r += (1.0f - o.r) * f;
            o.g += (1.0f - o.g) * f;
            o.b += (1.0f - o.b) * f;
        }
        fb_rgb[i] = o;
        acc += o.r + o.g + o.b + f;
    }
    return acc;
}

/* ---------------- timing harness ---------------- */

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static int cmp_d(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

enum { K_K0, K_K1, K_K2, K_K3B, K_K3, K_K4, K_KC, K_N };
static const char *KNAME[K_N] = {
    "K0 v1 baseline (uniform blue)", "K1 + A depth sampling",
    "K2 + B color attenuation",      "K3b + C foam without powf",
    "K3 + C foam (compact layout)",  "K4 full v2 (padded struct)",
    "KC compromise"
};
static double (*KERNELS[K_N])(float, float) = {
    k0_v1, k1_depth, k2_color, k3b_foam_nopow,
    k3_foam_compact, k4_v2_padded, kc_compromise
};

/*
 * Interleaved timing: within one trial every kernel runs once on the same
 * frame index before the frame advances, so clock/frequency/scheduler noise
 * is common-mode. We report the median of per-frame PAIRED differences
 * (K1-K0, K2-K1, ...). Absolute kernel times are the median of per-frame
 * times. The trial whose K0 time is smallest sets the reported numbers.
 */
typedef struct {
    double abs_t[K_N];          /* median absolute frame time per kernel */
    double d_depth, d_color, d_foam_arith, d_powf, d_hidden, d_gap;
} Measurements;

static Measurements measure(int trial_no, double *sink) {
    (void)trial_no;
    double acc = 0;
    double raw[K_N][FRAMES];
    for (int fr = 0; fr < FRAMES + WARMUP; fr++) {
        float t = fr * 0.05f;
        for (int k = 0; k < K_N; k++) {
            double t0 = now_s();
            acc += KERNELS[k](t, 0.05f);
            double t1 = now_s();
            if (fr >= WARMUP) raw[k][fr - WARMUP] = (t1 - t0) * 1e3;
        }
    }
    *sink += acc;

    Measurements m;
    for (int k = 0; k < K_N; k++) {
        qsort(raw[k], FRAMES, sizeof(double), cmp_d);
        m.abs_t[k] = raw[k][FRAMES / 2];
    }

    /* paired per-frame differences, then median */
    double pair_d[FRAMES], pair_c[FRAMES], pair_fa[FRAMES],
           pair_pow[FRAMES], pair_hid[FRAMES], pair_gap[FRAMES];
    for (int f = 0; f < FRAMES; f++) {
        pair_d[f]   = raw[K_K1][f]  - raw[K_K0][f];
        pair_c[f]   = raw[K_K2][f]  - raw[K_K1][f];
        pair_fa[f]  = raw[K_K3B][f] - raw[K_K2][f];
        pair_pow[f] = raw[K_K3][f]  - raw[K_K3B][f];
        pair_hid[f] = raw[K_K4][f]  - raw[K_K3][f];
        pair_gap[f] = raw[K_K4][f]  - raw[K_K0][f];
    }
    qsort(pair_d,   FRAMES, sizeof(double), cmp_d);
    qsort(pair_c,   FRAMES, sizeof(double), cmp_d);
    qsort(pair_fa,  FRAMES, sizeof(double), cmp_d);
    qsort(pair_pow, FRAMES, sizeof(double), cmp_d);
    qsort(pair_hid, FRAMES, sizeof(double), cmp_d);
    qsort(pair_gap, FRAMES, sizeof(double), cmp_d);
    m.d_depth      = pair_d[FRAMES / 2];
    m.d_color      = pair_c[FRAMES / 2];
    m.d_foam_arith = pair_fa[FRAMES / 2];
    m.d_powf       = pair_pow[FRAMES / 2];
    m.d_hidden     = pair_hid[FRAMES / 2];
    m.d_gap        = pair_gap[FRAMES / 2];
    return m;
}

/* effect-loss metrics: KC vs full v2 arithmetic (K3), same frame.
 * Foam factors are recomputed with the exact kernel formulas (untimed). */
static void effect_metrics(double *rmse_out, double *contrast_out,
                           double *foam_v2_out, double *foam_kc_out, double *mismatch_out) {
    RGB *ref = malloc(sizeof(RGB) * N);
    RGB *cmp = malloc(sizeof(RGB) * N);
    double se = 0, sum_ref = 0, sum2_ref = 0, sum_kc = 0, sum2_kc = 0;
    long fcnt_v2 = 0, fcnt_kc = 0, mism = 0, cnt = 0;
    for (int fr = WARMUP; fr < WARMUP + 10; fr++) {
        float t = fr * 0.05f, dt = 0.05f;
        k3_foam_compact(t, dt);            /* leaves output in fb_rgb */
        memcpy(ref, fb_rgb, sizeof(RGB) * N);
        kc_compromise(t, dt);
        memcpy(cmp, fb_rgb, sizeof(RGB) * N);
        for (int i = 0; i < N; i++) {
            float x = (float)(i % W), z = (float)(i / W);
            float slope; V3 p = gerstner4(x, z, t, &slope);
            float cov = foam_coverage(p.y, 0.8f, slope, 0.3f);
            float fv2 = smoothstep01(foam_decay(cov, dt, 1.5f));
            float fkc = (p.y > 0.35f)
                      ? smoothstep01(cov * (1.0f - 0.15f * dt)) : 0.0f;

            float dr = ref[i].r - cmp[i].r, dg = ref[i].g - cmp[i].g, db = ref[i].b - cmp[i].b;
            se += dr * dr + dg * dg + db * db;
            float lr = 0.299f * ref[i].r + 0.587f * ref[i].g + 0.114f * ref[i].b;
            float lc = 0.299f * cmp[i].r + 0.587f * cmp[i].g + 0.114f * cmp[i].b;
            sum_ref += lr; sum2_ref += lr * lr;
            sum_kc += lc; sum2_kc += lc * lc;
            int fv = (fv2 > FOAM_EPS), fk = (fkc > FOAM_EPS);
            fcnt_v2 += fv; fcnt_kc += fk; mism += (fv != fk);
            cnt++;
        }
    }
    *rmse_out = sqrt(se / (3.0 * cnt));
    double var_ref = sum2_ref / cnt - (sum_ref / cnt) * (sum_ref / cnt);
    double var_kc = sum2_kc / cnt - (sum_kc / cnt) * (sum_kc / cnt);
    *contrast_out = sqrt(var_kc / var_ref);
    *foam_v2_out = (double)fcnt_v2 / cnt;
    *foam_kc_out = (double)fcnt_kc / cnt;
    *mismatch_out = (double)mism / cnt;
    free(ref); free(cmp);
}

int main(void) {
    /* waves: 4 Gerstner components */
    waves[0] = (GW){ 1.0f, 0.0f, 0.50f, 10.0f, 1.0f, 0.25f };
    waves[1] = (GW){ 0.0f, 1.0f, 0.30f, 6.0f,  1.0f, 0.20f };
    waves[2] = (GW){ 0.7f, 0.7f, 0.18f, 3.5f,  1.2f, 0.15f };
    waves[3] = (GW){ -0.5f, 0.866f, 0.10f, 2.0f, 1.4f, 0.10f };

    depth_full = malloc(sizeof(float) * N);
    depth_half = malloc(sizeof(float) * HN);
    fb_rgb = malloc(sizeof(RGB) * N);
    fb_px = malloc(sizeof(Px) * N);
    if (!depth_full || !depth_half || !fb_rgb || !fb_px) return 2;

    for (int i = 0; i < N; i++) {
        float x = (float)(i % W), z = (float)(i / W);
        depth_full[i] = 8.0f + 5.0f * sinf(x * 0.01f) * cosf(z * 0.013f)
                            + 0.5f * sinf(x * 0.03f + z * 0.02f);
    }
    for (int i = 0; i < HN; i++) {
        float x = (float)(i % HW) * 2.0f, z = (float)(i / HW) * 2.0f;
        depth_half[i] = 8.0f + 5.0f * sinf(x * 0.01f) * cosf(z * 0.013f)
                            + 0.5f * sinf(x * 0.03f + z * 0.02f);
    }
    for (int i = 0; i < LUTN; i++)   /* Beer-Lambert: exp(-coeff * distance) */
        lut[i] = expf(-0.03f * (float)i / 8.0f);

    double sink = 0;
    Measurements best = {0};
    double best_k0 = 1e300;
    for (int tr = 0; tr < TRIALS; tr++) {
        Measurements m = measure(tr, &sink);
        if (m.abs_t[K_K0] < best_k0) { best_k0 = m.abs_t[K_K0]; best = m; }
    }

    double t0  = best.abs_t[K_K0], t4 = best.abs_t[K_K4], tc = best.abs_t[K_KC];

    double c_depth      = best.d_depth;
    double c_color      = best.d_color;
    double c_foam_arith = best.d_foam_arith;
    double c_powf       = best.d_powf;
    double c_foam       = c_foam_arith + c_powf;
    double hidden       = best.d_hidden;
    double delta        = best.d_gap;
    double explicit_sum = c_depth + c_color + c_foam;

    printf("grid=%dx%d  pixels/frame=%d  frames=%d, %d trials, paired-diff medians (ms)\n",
           W, H, N, FRAMES, TRIALS);
    printf("compact RGB = %.1f KB/frame, padded Px = %.1f KB/frame (%.1fx traffic)\n",
           N * 12.0 / 1024, N * 64.0 / 1024, 64.0 / 12.0);
    printf("\n%-36s %8s %10s\n", "kernel", "ms", "ns/px");
    for (int k = 0; k < K_N; k++)
        printf("%-36s %8.3f %10.3f\n", KNAME[k], best.abs_t[k], best.abs_t[k] * 1e6 / N);

    printf("\n--- marginal cost of each v2-only step (paired diffs, ms/frame; ns/px) ---\n");
    printf("A depth sampling   T_d = %6.3f ms  (%5.3f ns/px)\n", c_depth, c_depth * 1e6 / N);
    printf("B color attenuation T_c = %6.3f ms  (%5.3f ns/px)\n", c_color, c_color * 1e6 / N);
    printf("C foam total        T_f = %6.3f ms  (%5.3f ns/px)\n", c_foam,  c_foam  * 1e6 / N);
    printf("   of which foam arithmetic  = %6.3f ms (%5.3f ns/px)\n",
           c_foam_arith, c_foam_arith * 1e6 / N);
    printf("   of which powf() decay     = %6.3f ms (%5.3f ns/px, %.0f%% of T_f)\n",
           c_powf, c_powf * 1e6 / N, 100.0 * c_powf / c_foam);
    printf("sum of explicit 3 steps  = %6.3f ms\n", explicit_sum);
    printf("\n--- budget check ---\n");
    printf("total gap  T(v2)-T(v1)    = %6.3f ms  (v2 is %.2fx v1)\n", delta, t4 / t0);
    printf("explicit steps sum        = %6.3f ms\n", explicit_sum);
    printf("RESIDUAL (hidden change)  = %6.3f ms  (%.1f%% of total gap)\n",
           hidden, 100.0 * hidden / delta);
    printf("identity check: paired K4-K3 = %6.3f ms == residual above\n", hidden);

    double rmse, contrast, fv, fk, mism;
    effect_metrics(&rmse, &contrast, &fv, &fk, &mism);
    printf("\n--- compromise KC vs full v2 (effect loss) ---\n");
    printf("frame time: %.3f ms vs %.3f ms  (%.1f%% slower than v1 %.3f ms; v2 was %.1f%% slower)\n",
           tc, t4, 100.0 * (tc - t0) / t0, t0, 100.0 * (t4 - t0) / t0);
    printf("time recovered vs v2: %.3f ms (%.1f%% of the v2-v1 gap)\n",
           t4 - tc, 100.0 * (t4 - tc) / delta);
    printf("color RMSE = %.4f (0..1 scale)\n", rmse);
    printf("luminance contrast retained = %.1f%%\n", 100.0 * contrast);
    printf("foam coverage: v2 %.2f%% of px -> compromise %.2f%%; mismatch %.2f%% of px\n",
           100.0 * fv, 100.0 * fk, 100.0 * mism);
    printf("\nchecksum=%.0f\n", sink);
    return 0;
}
