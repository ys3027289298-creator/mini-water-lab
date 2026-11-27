#ifndef CREST_H
#define CREST_H

/*
 * Crest sharpness metric.
 *
 * Two frames can have identical wave height (same Hs) and still read
 * differently: one has crests that are close together and pointed, the
 * other has crests far apart and rounded.  Height cannot tell them apart;
 * crest spacing and crest sharpness can.
 *
 *   d      next-crest distance at a crest      [m]
 *   kappa  |d2 y / dx2| at that crest         [1/m]
 *   W      kappa / d                          [1/m^2]
 *
 * For a single harmonic  y = A sin(kx + phi):
 *   d     = 2*pi/k = lambda
 *   kappa = A k^2                    (second derivative at the crest)
 *   W     = A k^3 / (2*pi)
 * so W carries both amplitude and wavelength, and rises steeply as the
 * wavelength shortens.  It is the quantity accepted against the threshold
 * in crest_ref.h.
 *
 * Pixel-space form (what the image tool measures):
 *   W = (kappa_px / d_px) * s^2,   s = 4*sigma_px / Hs  [px per metre]
 * where sigma_px is the RMS waterline excursion in pixels.
 */

#include <math.h>

/* single-harmonic ideal values */
static float crest_spacing(float wavelength) {
    return wavelength;
}

static float crest_curvature(float amplitude, float wavelength) {
    float k = 2.0f * 3.14159265358979f / wavelength;
    return amplitude * k * k;
}

static float crest_W(float amplitude, float wavelength) {
    float k = 2.0f * 3.14159265358979f / wavelength;
    return amplitude * k * k * k / (2.0f * 3.14159265358979f);
}

/* pixel-space estimate from a measured line; s in px/m, d_px and kappa_px
 * in pixels.  Returns -1 on bad input. */
static float crest_W_pixels(float kappa_px, float d_px, float px_per_m) {
    if (d_px <= 0.0f || px_per_m <= 0.0f) return -1.0f;
    return (kappa_px / d_px) * px_per_m * px_per_m;
}

/* verdict: 1 above the threshold, 0 inside the ambiguous hover band, -1 below.
 * thr_lo / thr_hi come from crest_ref.h (CREST_BAND_LO / _HI). */
static int crest_verdict(float W, float thr_lo, float thr_hi) {
    if (W >= thr_hi) return 1;
    if (W <= thr_lo) return -1;
    return 0;
}

#endif
