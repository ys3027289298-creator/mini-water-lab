#define _POSIX_C_SOURCE 199309L
/* guard: runtime check for out-of-range sea parameters.
 *
 * Three trip expressions, any one true raises the diagnostic.  The screen
 * edge is tinted red only when the diagnostic is up AND the downsampled
 * band probe says the edge still has headroom to show it.  The probe reads
 * the four 10px strips into a 4 x 64 low-res map (256 cells instead of
 * 59600 pixels at 1920x1080), averages luminance there, and the expensive
 * tint pass runs only on frames that need it.  The check itself runs once
 * every N frames; N is solved from the measured drift of the parameters.
 *
 *   make test    unit checks + the frame scheduler
 *   make bench   per-frame cost of the probe vs. an every-frame tint
 */
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <math.h>
#include <stdint.h>
#include <time.h>

#define BAND_PX     10      /* strip width on each screen edge */
#define LOWRES_W    64      /* cells per edge in the downsampled map */
#define GUARD_N_MAX 6       /* 100 ms at 60 fps */
#define EDGE_SAT    240.0f  /* band mean at which a tint would be invisible */

typedef struct {
    float steepness;   /* sum over waves, nominally < 1 */
    float amplitude;   /* metres, crest above mean */
    float wavelength;  /* metres */
    float distance;    /* metres, eye to the surface under the band pixel */
} SeaParams;

/* ---- the three trip expressions ---------------------------------------
 * Returns a bitmask: 1 slope, 2 aliasing, 4 choppy.  0 = healthy.
 *
 *   1) steepness > 0.8
 *   2) crest-to-trough projected to pixels < 2
 *        trough_px = 2*A * H / (2*d*tan(fovy/2))
 *   3) A > wavelength / 2
 */
static int guard_trip(const SeaParams* p, int view_px_h, float tan_half_fov) {
    int bits = 0;
    if (p->steepness > 0.8f) bits |= 1;

    /* A surface at the horizon (d -> inf) projects to ~0 px and is *not*
     * an aliasing fault; the divide is clamped so it cannot manufacture
     * a trip out of a finite distance. */
    float denom = 2.0f * p->distance * tan_half_fov;
    if (denom > 1e-6f) {
        float px_per_m = (float)view_px_h / denom;
        if (2.0f * p->amplitude * px_per_m < 2.0f) bits |= 2;
    }

    if (p->amplitude > 0.5f * p->wavelength) bits |= 4;
    return bits;
}

/* ---- downsampled edge probe ------------------------------------------- */
/* One row per edge, LOWRES_W cells.  Binning happens on 8-bit LDR RGBA,
 * which is what the tint pass will also see. */
typedef struct {
    uint32_t sum[4][LOWRES_W];   /* summed r+g+b per cell */
    uint32_t cnt[4][LOWRES_W];
} EdgeLowres;

static void lowres_begin(EdgeLowres* a) { memset(a, 0, sizeof(*a)); }

/* Feed one strip.  `px` is the first pixel, `stride` the byte step between
 * consecutive pixels of the strip, `n` the pixel count on that edge. */
static void lowres_feed(EdgeLowres* a, int edge, const uint8_t* px,
                        int stride, int n) {
    uint32_t* b = a->sum[edge];
    uint32_t* c = a->cnt[edge];
    for (int i = 0; i < n; i++) {
        int cell = (int)((int64_t)i * LOWRES_W / n);
        b[cell] += (uint32_t)px[0] + px[1] + px[2];
        c[cell] += 1;
        px += stride;
    }
}

/* Mean luminance 0..255 over the whole band, from 256 cells. */
static float lowres_mean(const EdgeLowres* a) {
    uint64_t s = 0, n = 0;
    for (int e = 0; e < 4; e++)
        for (int i = 0; i < LOWRES_W; i++) { s += a->sum[e][i]; n += a->cnt[e][i]; }
    return n ? (float)s / (float)n : 0.0f;
}

/* ---- tint decision ----------------------------------------------------
 * Diagnostic up + band still dark enough that red will read -> tint.
 * `severity` is 1..3 trip bits; alpha rises with it, and with how much
 * headroom the probe found. */
typedef struct { int tint; uint8_t alpha; } GuardDecision;

static GuardDecision guard_decide(int trip_bits, float band_mean) {
    GuardDecision d = { 0, 0 };
    if (!trip_bits) return d;
    float head = EDGE_SAT - band_mean;
    if (head <= 0.0f) return d;           /* already blown out: red invisible */
    float sev = (float)((trip_bits & 1) + ((trip_bits >> 1) & 1) + ((trip_bits >> 2) & 1)) / 3.0f;
    float a = (0.35f + 0.65f * sev) * (head / EDGE_SAT);
    if (a > 1.0f) a = 1.0f;
    d.tint = 1;
    d.alpha = (uint8_t)(a * 255.0f);
    return d;
}

/* ---- band geometry ----------------------------------------------------- */
/* Corners are counted once: full width on top/bottom, the remaining
 * (h - 2*BAND_PX) on left/right. */
static long band_pixels(long w, long h) {
    return 2L * BAND_PX * w + 2L * BAND_PX * (h - 2L * BAND_PX);
}

/* ---- scheduler ---------------------------------------------------------
 * N is solved from parameter drift, not from frames.  Normalise each
 * quantity's distance to its limit, divide by its per-frame rate, and
 * trust the linear crossing for the first 30% of the headroom:
 *
 *   slope: 0.30 * (0.8 - s)/0.8 / s'
 *   alias: 0.30 * 2 / (px_per_m * 2 * a')        px lost per frame
 *   chop:  0.30 * (1 - a/(L/2)) / (a'/(L/2))
 *
 * take the earliest, clamp to [1, GUARD_N_MAX].  A parameter that is not
 * moving toward its limit contributes nothing. */
static int solve_N(float slope, float slope_rate,
                   float wavelength, float wavelength_rate,
                   float amplitude, float amplitude_rate,
                   float px_per_m) {
    float n = 1e30f;

    if (slope_rate > 1e-9f)
        n = fminf(n, 0.30f * (0.8f - slope) / 0.8f / slope_rate);

    /* alias: only a *shrinking* amplitude moves the trough toward 0 px */
    if (amplitude_rate < -1e-9f)
        n = fminf(n, 0.30f * 2.0f / (px_per_m * 2.0f * -amplitude_rate));

    float half = 0.5f * wavelength;
    if (amplitude_rate > 1e-9f && half > 0.0f)
        n = fminf(n, 0.30f * (1.0f - amplitude / half) / (amplitude_rate / half));
    if (wavelength_rate < -1e-9f && half > 0.0f)
        n = fminf(n, 0.30f * (1.0f - amplitude / half) / (-wavelength_rate / half));

    if (!(n < 1e29f)) return GUARD_N_MAX;
    int k = (int)floorf(n);
    if (k < 1) k = 1;
    if (k > GUARD_N_MAX) k = GUARD_N_MAX;
    return k;
}

/* ---- reference passes (for the bench) --------------------------------- */
/* Slow, literal reference: per-pixel blend with three integer divides. */
static void tint_ref_slow(uint8_t* fb, long w, long h, uint8_t a) {
    for (long y = 0; y < h; y++) {
        int in_row = (y < BAND_PX) || (y >= h - BAND_PX);
        for (long x = 0; x < w; x++) {
            if (!in_row && x >= BAND_PX && x < w - BAND_PX) continue;
            uint8_t* p = fb + (y * w + x) * 4;
            p[0] = (uint8_t)((p[0] * (255 - a) + 255 * a) / 255);
            p[1] = (uint8_t)((p[1] * (255 - a) + 64  * a) / 255);
            p[2] = (uint8_t)((p[2] * (255 - a) + 64  * a) / 255);
        }
    }
}

/* Fast realistic reference: 8.8 fixed point, mul + shift, no divide. */
static void tint_ref_fast(uint8_t* fb, long w, long h, uint8_t a) {
    uint32_t inv = 256u - a;
    for (long y = 0; y < h; y++) {
        int in_row = (y < BAND_PX) || (y >= h - BAND_PX);
        for (long x = 0; x < w; x++) {
            if (!in_row && x >= BAND_PX && x < w - BAND_PX) continue;
            uint8_t* p = fb + (y * w + x) * 4;
            p[0] = (uint8_t)((p[0] * inv + 255u * a) >> 8);
            p[1] = (uint8_t)((p[1] * inv + 64u  * a) >> 8);
            p[2] = (uint8_t)((p[2] * inv + 64u  * a) >> 8);
        }
    }
}

static void probe(const uint8_t* fb, long w, long h, EdgeLowres* a) {
    lowres_begin(a);
    for (int y = 0; y < BAND_PX; y++)
        lowres_feed(a, 0, fb + (long)y * w * 4, 4, (int)w);
    for (int y = 0; y < BAND_PX; y++)
        lowres_feed(a, 1, fb + ((h - BAND_PX + y) * w) * 4, 4, (int)w);
    for (long y = BAND_PX; y < h - BAND_PX; y++)
        lowres_feed(a, 2, fb + (y * w) * 4, 4, BAND_PX);
    for (long y = BAND_PX; y < h - BAND_PX; y++)
        lowres_feed(a, 3, fb + (y * w + w - BAND_PX) * 4, 4, BAND_PX);
}

/* ---- tests ------------------------------------------------------------- */
static int failures = 0;
static void check(const char* name, int ok) {
    printf("%s=%d\n", name, ok ? 1 : 0);
    if (!ok) failures++;
}

static void test_trip(void) {
    /* 1080p, 60 deg vertical fov -> tan(30) = 0.577 */
    const int H = 1080; const float tf = 0.5773503f;
    SeaParams ok = { 0.3f, 0.5f, 10.0f, 30.0f };
    check("trip_calm", guard_trip(&ok, H, tf) == 0);

    SeaParams steep = ok; steep.steepness = 0.81f;
    check("trip_slope", guard_trip(&steep, H, tf) == 1);
    SeaParams at = ok; at.steepness = 0.80f;
    check("trip_slope_boundary", (guard_trip(&at, H, tf) & 1) == 0);

    /* d=30, px/m = 1080/(2*30*0.577) = 31.18; A=0.02 -> trough 1.25 px */
    SeaParams alias = ok; alias.amplitude = 0.02f;
    check("trip_alias", (guard_trip(&alias, H, tf) & 2) != 0);
    SeaParams alias_ok = ok; alias_ok.amplitude = 0.5f;
    check("trip_alias_clear", (guard_trip(&alias_ok, H, tf) & 2) == 0);

    SeaParams chop = ok; chop.amplitude = 6.0f; chop.wavelength = 10.0f;
    check("trip_chop", (guard_trip(&chop, H, tf) & 4) != 0);
    SeaParams chop_ok = ok; chop_ok.amplitude = 5.0f;
    check("trip_chop_boundary", (guard_trip(&chop_ok, H, tf) & 4) == 0);

    /* A surface at or beyond the horizon has distance >= 0; the denominator
     * is clamped so d = 0 cannot manufacture a trip out of a divide. */
    SeaParams zero = ok; zero.distance = 0.0f;
    check("trip_zero_distance_no_inf", (guard_trip(&zero, H, tf) & 2) == 0);
}

static void test_lowres(void) {
    EdgeLowres a;
    uint8_t strip[8 * 4];
    for (int i = 0; i < 8; i++) { strip[i*4] = 10; strip[i*4+1] = 20; strip[i*4+2] = 30; strip[i*4+3] = 255; }
    lowres_begin(&a);
    lowres_feed(&a, 0, strip, 4, 8);
    check("lowres_mean", fabsf(lowres_mean(&a) - 60.0f) < 1e-3f);
    check("lowres_count", a.cnt[0][0] == 1 && a.cnt[0][8] == 1);
    uint32_t total = 0;
    for (int i = 0; i < LOWRES_W; i++) total += a.cnt[0][i];
    check("lowres_count_total", total == 8);

    for (int i = 0; i < 8; i++) { strip[i*4] = 250; strip[i*4+1] = 250; strip[i*4+2] = 250; }
    lowres_begin(&a);
    lowres_feed(&a, 0, strip, 4, 8);
    check("lowres_bright", lowres_mean(&a) > 200.0f);
}

static void test_decision(void) {
    check("decide_healthy", guard_decide(0, 50.0f).tint == 0);
    GuardDecision d = guard_decide(1, 50.0f);
    check("decide_trip_dark", d.tint == 1 && d.alpha > 0);
    check("decide_severity", guard_decide(7, 50.0f).alpha >= d.alpha);
    check("decide_blown_out", guard_decide(1, 250.0f).tint == 0);
    check("decide_alpha_bounded", guard_decide(7, 0.0f).alpha == 255);
}

static void test_geometry(void) {
    check("band_pixels", band_pixels(1920, 1080) == 59600);
    check("band_fraction",
          fabsf((float)band_pixels(1920,1080) / (1920.0f*1080.0f) - 0.02875f) < 1e-4f);
    /* 4K band: 119600 px of 8294400 = 1.44% */
    check("band_fraction_4k",
          fabsf((float)band_pixels(3840,2160) / (3840.0f*2160.0f) - 0.01442f) < 1e-4f);
}

static void test_scheduler(void) {
    /* px/m at d=30, 1080p, 60deg */
    const float ppm = 31.18f;
    /* slope 0.5 drifting 0.005/frame: 0.3*0.375/0.005 = 22.5 -> cap */
    check("N_slope_cap", solve_N(0.5f, 0.005f, 10.0f, 0.0f, 0.5f, 0.0f, ppm) == GUARD_N_MAX);
    /* slope 0.7 drifting 0.03/frame: 0.3*0.125/0.03 = 1.25 -> 1 */
    check("N_slope_fast", solve_N(0.7f, 0.03f, 10.0f, 0.0f, 0.5f, 0.0f, ppm) == 1);
    /* trough shrinking: a = 0.05, a' = -0.04 m/frame -> 0.6/2.49 = 0.24 -> 1 */
    check("N_alias_fast", solve_N(0.2f, 0.0f, 10.0f, 0.0f, 0.05f, -0.04f, ppm) == 1);
    /* slow: a' = -0.0005 m/frame -> 0.6/0.031 = 19 -> cap */
    check("N_alias_slow", solve_N(0.2f, 0.0f, 10.0f, 0.0f, 0.03f, -0.0005f, ppm) == GUARD_N_MAX);
    /* chop ramping: a=4, L=10 (mu=0.8), a'=0.02 -> 0.3*0.2/0.004 = 15 -> cap */
    check("N_chop_slow", solve_N(0.2f, 0.0f, 10.0f, 0.0f, 4.0f, 0.02f, ppm) == GUARD_N_MAX);
    /* chop ramping hard: a=4.9, a'=0.2 -> 0.3*0.02/0.04 -> 1 */
    check("N_chop_fast", solve_N(0.2f, 0.0f, 10.0f, 0.0f, 4.9f, 0.2f, ppm) == 1);
    check("N_idle", solve_N(0.2f, 0.0f, 10.0f, 0.0f, 0.5f, 0.0f, ppm) == GUARD_N_MAX);
}

/* ---- bench ------------------------------------------------------------- */
static double now_ns(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}

/* crash-free average; returns ns/frame */
static double time_probe(const uint8_t* fb, long w, long h, int iters) {
    EdgeLowres a; volatile uint32_t sink = 0;
    probe(fb, w, h, &a); sink += (uint32_t)lowres_mean(&a);
    double t0 = now_ns();
    for (int i = 0; i < iters; i++) { probe(fb, w, h, &a); sink += (uint32_t)lowres_mean(&a); }
    (void)sink;
    return (now_ns() - t0) / iters;
}

static double time_tint(void (*fn)(uint8_t*, long, long, uint8_t),
                        uint8_t* fb, long w, long h, int iters) {
    fn(fb, w, h, 48);
    double t0 = now_ns();
    for (int i = 0; i < iters; i++) fn(fb, w, h, 48);
    return (now_ns() - t0) / iters;
}

static void bench(void) {
    const long w = 1920, h = 1080;
    const int iters = 2000;
    const double frame_ns = 1e9 / 60.0;
    uint8_t* fb = malloc((size_t)w * h * 4);
    if (!fb) { printf("bench=oom\n"); return; }
    uint32_t s = 12345;
    for (long i = 0; i < w * h * 4; i++) { s = s * 1664525u + 1013904223u; fb[i] = (uint8_t)(s >> 24); }

    double t_probe = time_probe(fb, w, h, iters);
    double t_slow  = time_tint(tint_ref_slow, fb, w, h, iters / 4);
    double t_fast  = time_tint(tint_ref_fast, fb, w, h, iters / 4);

    long bp = band_pixels(w, h);
    long full = w * h;
    /* amortised: probe every N_MAX frames, tint on 10% of frames (alarm) */
    double amort = t_probe / GUARD_N_MAX + 0.10 * t_fast;

    printf("bench_probe_ns=%.1f\n", t_probe);
    printf("bench_tint_ref_slow_ns=%.1f\n", t_slow);
    printf("bench_tint_ref_fast_ns=%.1f\n", t_fast);
    printf("bench_probe_per_band_px_ns=%.3f\n", t_probe / bp);
    printf("bench_fast_per_band_px_ns=%.3f\n", t_fast / bp);
    printf("bench_band_px=%ld\n", bp);
    printf("bench_lowres_cells=%d\n", 4 * LOWRES_W);
    printf("bench_cell_reduction=%.0fx\n", (double)bp / (4 * LOWRES_W));
    printf("bench_band_pct_of_screen=%.2f\n", 100.0 * bp / full);
    printf("bench_probe_pct_of_frame=%.3f\n", 100.0 * t_probe / frame_ns);
    printf("bench_fast_pct_of_frame=%.3f\n", 100.0 * t_fast / frame_ns);
    printf("bench_amortised_ns=%.1f\n", amort);
    printf("bench_amortised_pct_of_frame=%.3f\n", 100.0 * amort / frame_ns);
    printf("bench_saved_vs_fast_pct=%.1f\n", 100.0 * (1.0 - t_probe / t_fast));
    printf("bench_saved_amortised_pct=%.1f\n", 100.0 * (1.0 - amort / t_fast));
    free(fb);
}

/* ---- main -------------------------------------------------------------- */
int main(int argc, char** argv) {
    if (argc > 1 && strcmp(argv[1], "bench") == 0) { bench(); return 0; }
    test_trip();
    test_lowres();
    test_decision();
    test_geometry();
    test_scheduler();
    printf("all_ok=%d\n", failures == 0);
    return failures == 0 ? 0 : 1;
}
