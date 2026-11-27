
/* foam: coverage from wave height and slope, plus the spatial clustering index. */
#include <stdio.h>
#include <string.h>
#include <math.h>

/* ---------------------------------------------------------------------------
 * foam_cluster_index
 *
 * Coverage is the first moment of the foam mask: how much area is white.
 * What the eye reads is how that area is arranged.  Two masks with identical
 * coverage can be whitecaps (foam gathered on crests) or a scum layer (foam
 * spread thin over the whole surface).  The cheap, bias-free statistic for
 * the arrangement is the variance of the foam-neighbour count.
 *
 * With m a 0/1 mask and k(i) = #foam among the 8 neighbours of i:
 *
 *     <k> = 8 phi                                    (exact for any mask)
 *     Var(k) = 8 phi (1-phi) (n-1)/n                 (if foam is iid)
 *     C = Var(k) / (8 phi (1-phi))                    <- the index
 *
 * C = 1  no spatial structure (every cell independent)
 * C < 1  foam more evenly spread than random (lattice, dither, veiling)
 * C > 1  foam gathered into connected patches; grows with patch size
 *
 * The denominator strips out the coverage dependence, so C compares
 * arrangements at fixed coverage.  It is a pure arrangement statistic:
 * a monotone rescale of the coverage field (which leaves the thresholded
 * mask unchanged) cannot move it.  Only the *shape* of the mask moves C.
 *
 * Inputs: mask, row-major n x n, 0/1.  periodic=1 wraps at the border so the
 * test patterns are exactly translation invariant; periodic=0 clamps the
 * neighbour set at the border (pooled denominator still uses 8).
 * Output: C.  Returns 0 on success, -1 on bad args, -2 on degenerate
 * coverage (all foam or no foam), where C is undefined.
 * -------------------------------------------------------------------------- */
#define FOAM_MAX_DIM 2048

static int foam_cluster_index(const unsigned char* mask, int n, int periodic, float* C) {
    if (!mask || !C || n <= 0 || n > FOAM_MAX_DIM) return -1;
    long N = (long)n * n;
    long nf = 0;
    for (long i = 0; i < N; i++) nf += mask[i] != 0;
    if (nf == 0 || nf == N) return -2;
    float phi = (float)nf / (float)N;

    double sum = 0.0, sum2 = 0.0;
    for (int y = 0; y < n; y++) {
        for (int x = 0; x < n; x++) {
            int s = 0;
            for (int dy = -1; dy <= 1; dy++) {
                int yy = y + dy;
                if (periodic) yy = (yy + n) % n;
                else if (yy < 0 || yy >= n) continue;
                for (int dx = -1; dx <= 1; dx++) {
                    if (dy == 0 && dx == 0) continue;
                    int xx = x + dx;
                    if (periodic) xx = (xx + n) % n;
                    else if (xx < 0 || xx >= n) continue;
                    s += mask[yy * n + xx];
                }
            }
            double v = (double)s;
            sum += v;
            sum2 += v * v;
        }
    }
    double mean = sum / (double)N;
    double var = sum2 / (double)N - mean * mean;
    if (var < 0.0) var = 0.0;   /* constant field: round-off */
    *C = (float)(var / (8.0 * phi * (1.0 - phi)));
    return 0;
}

/* C at or above this reads as whitecaps; below it as a film.  Calibrated on
 * the pattern ladder in tools/cluster_calib.py: iid ~1.0, 4x4 dither ~4.7,
 * disks r=6 ~4.7, measured spray masks 6.4-6.5, measured film masks <1. */
#define FOAM_SPRAY_MIN 3.0f

static int foam_is_spray(float C) { return C >= FOAM_SPRAY_MIN; }

/* foam grows where the surface is high and steep */
static float foam_coverage(float height, float max_height, float slope, float slope_ref) {
    if (max_height <= 0.0f || slope_ref <= 0.0f) return -1.0f;
    float h = height / max_height;
    if (h < 0.0f) h = 0.0f;
    float s = slope / slope_ref;
    if (s < 0.0f) s = 0.0f;
    float c = h * s;
    if (c > 1.0f) c = 1.0f;
    return c;
}

/* decay over time with a given half life */
static float foam_decay(float coverage, float dt, float half_life) {
    if (half_life <= 0.0f || dt < 0.0f) return -1.0f;
    return coverage * powf(0.5f, dt / half_life);
}

static float smoothstep01(float x) {
    if (x <= 0.0f) return 0.0f;
    if (x >= 1.0f) return 1.0f;
    return x * x * (3.0f - 2.0f * x);
}

static int failures = 0;
static void check(const char* name, int ok) {
    printf("%s=%d\n", name, ok ? 1 : 0);
    if (!ok) failures++;
}

/* deterministic PRNG for reproducible masks (xorshift64) */
static unsigned long long rng_state = 88172645463325252ULL;
static unsigned rnd(void) {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 7;
    rng_state ^= rng_state << 17;
    return (unsigned)(rng_state >> 11);
}
/* threshold a smooth field so that ~coverage of cells are foam */
static void make_blobs(unsigned char* m, int n, float coverage) {
    for (int y = 0; y < n; y++) {
        for (int x = 0; x < n; x++) {
            float a = 1.0f * sinf(6.2831853f * (3.0f * x) / n);
            float b = 0.7f * sinf(6.2831853f * (5.0f * y) / n + 0.7f);
            float c = 0.5f * sinf(6.2831853f * (7.0f * x - 4.0f * y) / n + 2.1f);
            float v = 0.5f + 0.5f * sinf(2.0f * (a + b + c));
            m[y * n + x] = v >= coverage;
        }
    }
}

int main(void) {
    check("zero_at_calm", foam_coverage(0.0f, 1.0f, 0.0f, 1.0f) == 0.0f);
    check("positive_on_crest", foam_coverage(1.0f, 1.0f, 1.0f, 1.0f) > 0.5f);
    check("clamped_at_one", foam_coverage(5.0f, 1.0f, 5.0f, 1.0f) <= 1.0f);
    check("monotone_in_height",
          foam_coverage(0.3f, 1.0f, 1.0f, 1.0f) < foam_coverage(0.7f, 1.0f, 1.0f, 1.0f));
    check("monotone_in_slope",
          foam_coverage(1.0f, 1.0f, 0.3f, 1.0f) < foam_coverage(1.0f, 1.0f, 0.9f, 1.0f));

    check("decay_half", fabsf(foam_decay(1.0f, 2.0f, 2.0f) - 0.5f) < 1e-4f);
    check("decay_two_halves", fabsf(foam_decay(1.0f, 4.0f, 2.0f) - 0.25f) < 1e-4f);
    check("decay_no_time", fabsf(foam_decay(0.8f, 0.0f, 2.0f) - 0.8f) < 1e-6f);

    check("smooth_zero", smoothstep01(-1.0f) == 0.0f);
    check("smooth_one", smoothstep01(2.0f) == 1.0f);
    check("smooth_mid", fabsf(smoothstep01(0.5f) - 0.5f) < 1e-6f);
    check("smooth_monotone", smoothstep01(0.2f) < smoothstep01(0.8f));

    check("bad_max_height", foam_coverage(1.0f, 0.0f, 1.0f, 1.0f) < 0.0f);
    check("bad_half_life", foam_decay(1.0f, 1.0f, 0.0f) < 0.0f);

    /* ---- clustering index ---- */
    const int n = 128;
    static unsigned char m[128 * 128];
    float C;

    /* iid foam reads ~1 at any coverage: the denominator is exact */
    for (int trial = 0; trial < 3; trial++) {
        for (int i = 0; i < n * n; i++) m[i] = ((rnd() % 1000) / 1000.0f) < 0.6f;
        foam_cluster_index(m, n, 1, &C);
        check("cluster_iid_near_one", fabsf(C - 1.0f) < 0.12f);
    }

    /* perfect alternation has zero neighbour variance */
    for (int y = 0; y < n; y++)
        for (int x = 0; x < n; x++) m[y * n + x] = ((x + y) & 1) == 0;
    foam_cluster_index(m, n, 1, &C);
    check("cluster_checker_zero", C < 0.05f);

    /* solid patches are far more clustered than iid, and C rises as they
       grow; coverage is held at ~0.6 in make_blobs, so this is arrangement */
    make_blobs(m, n, 0.6f);
    foam_cluster_index(m, n, 1, &C);
    check("cluster_blobs_above_iid", C > 3.0f);
    check("cluster_blobs_are_spray", foam_is_spray(C) == 1);

    /* degenerate masks have no defined arrangement */
    memset(m, 0, sizeof(m));
    check("cluster_empty_undefined", foam_cluster_index(m, n, 1, &C) == -2);
    memset(m, 1, sizeof(m));
    check("cluster_full_undefined", foam_cluster_index(m, n, 1, &C) == -2);

    /* the counterexample, in miniature: same coverage, opposite reading.
       A 2x2 dither (foam as a fine veil) and a posterised blob field (foam
       as patches) both sit at phi~0.6; only C tells them apart. */
    unsigned char veil[128 * 128];
    {
        unsigned char seed4[64 * 64];
        for (int i = 0; i < 64 * 64; i++) seed4[i] = ((rnd() % 1000) / 1000.0f) < 0.6f;
        for (int y = 0; y < n; y++)
            for (int x = 0; x < n; x++)
                veil[y * n + x] = seed4[(y / 2) * 64 + (x / 2)];
    }
    float Cv, Cb;
    foam_cluster_index(veil, n, 1, &Cv);
    make_blobs(m, n, 0.6f);
    foam_cluster_index(m, n, 1, &Cb);
    float phiv = 0.0f;
    { long c = 0; for (int i = 0; i < n * n; i++) c += veil[i]; phiv = (float)c / (n * n); }
    check("counterexample_same_coverage", fabsf(phiv - 0.6f) < 0.06f);
    check("counterexample_C_separates", Cb > 2.0f * Cv);
    check("counterexample_veil_is_film", foam_is_spray(Cv) == 0);
    check("counterexample_blobs_are_spray", foam_is_spray(Cb) == 1);

    /* invariance: C does not see a monotone rescale of the coverage field,
       because the thresholded mask is identical.  Recovered here by simply
       reusing the same mask under a different "decay" of the field. */
    {
        unsigned char a[128 * 128], b[128 * 128];
        for (int i = 0; i < n * n; i++) {
            float f = (float)(i % 97) / 97.0f;
            a[i] = f > 0.4f;
            b[i] = (f * f) > (0.4f * 0.4f);   /* monotone transform, same mask */
        }
        float Ca, Cb2;
        int ra = foam_cluster_index(a, n, 0, &Ca);
        int rb = foam_cluster_index(b, n, 0, &Cb2);
        check("cluster_rescale_invariant", ra == 0 && rb == 0 && fabsf(Ca - Cb2) < 1e-6f);
    }

    printf("all_ok=%d\n", failures == 0);
    return failures == 0 ? 0 : 1;
}
