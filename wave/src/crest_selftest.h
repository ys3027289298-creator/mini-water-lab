#ifndef CREST_SELFTEST_H
#define CREST_SELFTEST_H

#include "crest.h"
#include "crest_ref.h"

/* Self-checks for the crest metric and the reference-derived threshold.
 * Called from wave.c main(); returns number of failures. */
static int crest_selftest(void) {
    int failures = 0;
    int n = 0;

/* --- formula sanity ---------------------------------------------------- */
    /* single harmonic y = A sin(kx): d = lambda, kappa = A k^2, W = A k^3/2pi */
    {
        float A = 0.15f, lam = 15.0f;
        float k = 2.0f * 3.14159265358979f / lam;
        float d = crest_spacing(lam);
        float kap = crest_curvature(A, lam);
        float W = crest_W(A, lam);
        int ok = (fabsf(d - lam) < 1e-5f) &&
                 (fabsf(kap - A * k * k) < 1e-6f) &&
                 (fabsf(W - kap / d) < 1e-7f);
        printf("crest_formula=%d\n", ok ? 1 : 0);
        if (!ok) failures++;
        n++;
    }

    /* W scales as lambda^-3 when only the wavelength changes at fixed height:
     * Hs = 2*sqrt(2)*A for one sine, so A is fixed by Hs. */
    {
        float A = 0.60f / (2.0f * sqrtf(2.0f));
        float W1 = crest_W(A, 20.0f);
        float W2 = crest_W(A, 10.0f);      /* half the wavelength */
        int ok = fabsf(W2 / W1 - 8.0f) < 0.01f;   /* 2^3 = 8 */
        printf("crest_scales_lambda_cubed=%d\n", ok ? 1 : 0);
        if (!ok) failures++;
        n++;
    }

    /* kappa scales as lambda^-2 at fixed height */
    {
        float A = 0.60f / (2.0f * sqrtf(2.0f));
        float k1 = crest_curvature(A, 20.0f);
        float k2 = crest_curvature(A, 10.0f);
        int ok = fabsf(k2 / k1 - 4.0f) < 0.01f;
        printf("crest_scales_lambda_squared=%d\n", ok ? 1 : 0);
        if (!ok) failures++;
        n++;
    }

/* --- pixel form recovers the world form -------------------------------- */
    {
        /* choose a known sea, then synthesize what the pixel measure would
         * return at 32 px/m and feed it back. */
        float A = 0.15f, lam = 15.0f, ppm = 32.0f;
        float d_m = crest_spacing(lam);
        float kap_m = crest_curvature(A, lam);
        float W_world = kap_m / d_m;
        /* world -> pixel: d_px = d_m * s, kappa_px = kappa_m / s */
        float W_pix = crest_W_pixels(kap_m / ppm, d_m * ppm, ppm);
        int ok = fabsf(W_pix - W_world) < 1e-7f;
        printf("crest_pixel_form=%d\n", ok ? 1 : 0);
        if (!ok) failures++;
        n++;
    }

    /* bad inputs */
    {
        int ok = (crest_W_pixels(1.0f, 0.0f, 32.0f) < 0.0f) &&
                 (crest_W_pixels(1.0f, 10.0f, 0.0f) < 0.0f);
        printf("crest_bad_input=%d\n", ok ? 1 : 0);
        if (!ok) failures++;
        n++;
    }

/* --- references and threshold ------------------------------------------ */
    /* the world-space and pixel-space forms agree on the reference values:
     * W must equal kappa / d. */
    {
        float wp = CREST_REF_PASS_K / CREST_REF_PASS_D;
        float wf = CREST_REF_FAIL_K / CREST_REF_FAIL_D;
        int ok = (fabsf(wp - CREST_REF_PASS_W) < 1e-6f * (1.0f + CREST_REF_PASS_W)) &&
                 (fabsf(wf - CREST_REF_FAIL_W) < 1e-6f * (1.0f + CREST_REF_FAIL_W));
        printf("crest_ref_consistent=%d\n", ok ? 1 : 0);
        if (!ok) failures++;
        n++;
    }

    /* the threshold sits strictly between the two reference measurements */
    {
        int ok = (CREST_REF_FAIL_W < CREST_THRESHOLD) &&
                 (CREST_THRESHOLD < CREST_REF_PASS_W);
        printf("crest_threshold_between_refs=%d\n", ok ? 1 : 0);
        if (!ok) failures++;
        n++;
    }

    /* the threshold separates: pass reference passes, fail reference fails */
    {
        int ok = (crest_verdict(CREST_REF_PASS_W, CREST_BAND_LO, CREST_BAND_HI) == 1) &&
                 (crest_verdict(CREST_REF_FAIL_W, CREST_BAND_LO, CREST_BAND_HI) == -1);
        printf("crest_separates_refs=%d\n", ok ? 1 : 0);
        if (!ok) failures++;
        n++;
    }

    /* the hover band is symmetric and narrower than the gap between refs */
    {
        float mid = 0.5f * (CREST_BAND_LO + CREST_BAND_HI);
        int ok = (fabsf(mid - CREST_THRESHOLD) < 1e-9f) &&
                 (CREST_BAND_HI < CREST_REF_PASS_W) &&
                 (CREST_BAND_LO > CREST_REF_FAIL_W);
        printf("crest_band_tight=%d\n", ok ? 1 : 0);
        if (!ok) failures++;
        n++;
    }

/* --- counterexample: equal height, three times the sharpness ----------- */
    {
        /* one sine at lambda = 18 m versus one at lambda = 18/sqrt(3) m,
         * same amplitude => same Hs; kappa ratio is exactly 3.  Both clear
         * the height gate, W does not: the taller-W one is the one judged
         * "wave enough", showing height alone cannot decide. */
        float A = 0.60f / (2.0f * sqrtf(2.0f));
        float lam_r = 18.0f;
        float lam_s = lam_r / sqrtf(3.0f);
        float Hs_r = 4.0f * (A / sqrtf(2.0f));   /* single sine sigma = A/sqrt2 */
        float Hs_s = Hs_r;
        float k_r = crest_curvature(A, lam_r);
        float k_s = crest_curvature(A, lam_s);
        float W_r = crest_W(A, lam_r);
        float W_s = crest_W(A, lam_s);
        int ok = (fabsf(Hs_r - Hs_s) < 1e-6f) &&
                 (fabsf(k_s / k_r - 3.0f) < 0.01f) &&
                 (fabsf(W_s / W_r - 3.0f * sqrtf(3.0f)) < 0.02f);
        printf("crest_counterexample=%d\n", ok ? 1 : 0);
        if (!ok) failures++;
        n++;
        /* both would pass a height-only gate >= 0.5 m */
        int gate_r = Hs_r >= 0.5f, gate_s = Hs_s >= 0.5f;
        int verdict_r = crest_verdict(W_r, CREST_BAND_LO, CREST_BAND_HI);
        int verdict_s = crest_verdict(W_s, CREST_BAND_LO, CREST_BAND_HI);
        printf("crest_counterexample_height_gate=%d (round=%d sharp=%d)\n",
               (gate_r && gate_s) ? 1 : 0, gate_r, gate_s);
        if (!(gate_r && gate_s)) failures++;
        n++;
        /* the height gate accepts both, W accepts only the sharp one */
        int ok2 = (gate_r && gate_s) && (verdict_r != verdict_s) &&
                  (verdict_s == 1) && (verdict_r != 1);
        printf("crest_counterexample_W_splits=%d\n", ok2 ? 1 : 0);
        if (!ok2) failures++;
        n++;
    }

    printf("crest_checks=%d\n", n);
    return failures;
}

#endif
