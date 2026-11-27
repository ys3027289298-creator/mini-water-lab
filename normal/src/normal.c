
/* normal: reconstruct a surface normal from a sampled height field.
 *
 * The height field H is an NX*NY row-major grid.  Physical position of
 * sample (i,j) is (i*hx, H(i,j), j*hz); the normal is built from the two
 * tangent-plane slopes dH/dx and dH/dz:
 *
 *     n = normalize(-dH/dx, 1, -dH/dz)
 *
 * hfield_normal() below carries the full contract this assumes.  The three
 * preconditions in that contract are not prose-only: hfield_validate() and
 * hfield_validate_coords() give each a decidable, single-pass check, and the
 * tests in main() feed them fields that violate every one.  See ../DESIGN.md
 * for the stencil-error derivation and the runtime-vs-test placement. */
#define _POSIX_C_SOURCE 199309L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

typedef struct { float x, y, z; } V3;

typedef struct {
    int nx, ny;          /* sample counts along x and z */
    float hx, hz;        /* physical distance between adjacent samples */
    const float* h;      /* nx*ny row-major heights, h[j*nx + i] */
} HField;

/* validation return codes: 0 means every precondition holds */
enum {
    HF_OK = 0,
    HF_BAD_DIMS,         /* nx,ny < 2, or h == NULL */
    HF_NONFINITE,        /* P1: a sample is NaN/+-Inf or the grid has a hole */
    HF_BAD_SPACING,      /* P2a: hx or hz is not a positive finite number */
    HF_NONUNIFORM,       /* P2b: adjacent spacing differs beyond tolerance */
    HF_BAD_STRIDE        /* stride < 1 */
};

static int hf_idx(const HField* f, int i, int j) { return j * f->nx + i; }

static int is_finitef(float v) {
    return v == v && v != INFINITY && v != -INFINITY;
}

/* ------------------------------------------------------------------ */
/* Precondition checks.                                               */
/*                                                                     */
/* P1 continuous sampling: every grid cell holds one finite sample,    */
/*    i.e. no holes and no NaN/+-Inf.                                  */
/* P2 uniform spacing: adjacent samples are the same physical distance */
/*    apart along each axis (hx constant in i, hz constant in j).      */
/* P3 boundary handling: the caller never asks for a centered 2-point  */
/*    difference on a border cell, where one neighbour does not exist. */
/*                                                                     */
/* P1 and P2 are logically independent predicates (uniform spacing is NOT a
 * prerequisite for continuity -- see DESIGN.md §5), but both are per-cell /
 * per-interval local tests, so the coordinate-array variant fuses them into
 * ONE traversal: one grid read instead of two.  The constant-hx variant can
 * only check P1 in the walk plus the descriptor half of P2 (positive finite
 * hx/hz); heights alone cannot reveal non-uniform physical positions.
 * `stride` trades coverage for cost: stride=1 inspects every cell (100%
 * coverage), stride=s inspects 1/s^2 of them.  P3 needs no per-cell scan at
 * all: hfield_normal() routes border cells through a one-sided stencil, so
 * the boundary precondition is enforced by construction and unit-tested,
 * not re-checked per frame.
 * ------------------------------------------------------------------ */
static int hfield_validate(const HField* f, int stride) {
    if (f == NULL || f->h == NULL || f->nx < 2 || f->ny < 2) return HF_BAD_DIMS;
    if (stride < 1) return HF_BAD_STRIDE;
    if (!is_finitef(f->hx) || !is_finitef(f->hz) || f->hx <= 0.0f || f->hz <= 0.0f)
        return HF_BAD_SPACING;

    /* Constant-spacing variant: one fused walk over the cells.
     * P1 (decidable): forall inspected (i,j), isfinite(H(i,j)).
     * P2 here is only the descriptor-level half -- hx/hz must be positive
     * finite numbers.  Uniformity of the *physical* sample positions cannot
     * be re-derived from heights alone, so the full P2 predicate lives in
     * hfield_validate_coords(), which takes the coordinate arrays. */
    for (int j = 0; j < f->ny; j += stride) {
        for (int i = 0; i < f->nx; i += stride) {
            float v = f->h[hf_idx(f, i, j)];
            if (!is_finitef(v)) return HF_NONFINITE;           /* P1 */
        }
    }
    return HF_OK;
}

/* Variant for grids that store their own sample coordinates x[i], z[j]:
 * this is where P2 gets a direct decidable expression.  One pass, fused
 * with P1 again:
 *
 *   forall i in 1..nx-1: |x[i]-x[i-1] - hx| <= eps   (same for z)
 *   forall cells:       isfinite(H(i,j))
 *
 * eps must be a relative tolerance scaled by the spacing, e.g.
 * eps = 1e-5 * max(hx, |x[i]-x[i-1]|), so float32 rounding cannot trip it. */
static int hfield_validate_coords(const HField* f, const float* x, const float* z,
                                  float rel_eps) {
    if (f == NULL || f->h == NULL || x == NULL || z == NULL ||
        f->nx < 2 || f->ny < 2) return HF_BAD_DIMS;
    if (!is_finitef(rel_eps) || rel_eps <= 0.0f) return HF_BAD_STRIDE;

    for (int i = 1; i < f->nx; i++) {
        float d = x[i] - x[i - 1];
        if (!is_finitef(d) || d <= 0.0f) return HF_NONFINITE;
        float eps = rel_eps * fmaxf(fabsf(d), fabsf(f->hx));
        if (fabsf(d - f->hx) > eps) return HF_NONUNIFORM;     /* P2, x axis */
    }
    for (int j = 1; j < f->ny; j++) {
        float d = z[j] - z[j - 1];
        if (!is_finitef(d) || d <= 0.0f) return HF_NONFINITE;
        float eps = rel_eps * fmaxf(fabsf(d), fabsf(f->hz));
        if (fabsf(d - f->hz) > eps) return HF_NONUNIFORM;     /* P2, z axis */
    }
    for (int j = 0; j < f->ny; j++) {                         /* P1, fused */
        for (int i = 0; i < f->nx; i++) {
            if (!is_finitef(f->h[hf_idx(f, i, j)])) return HF_NONFINITE;
        }
    }
    return HF_OK;
}

/* ------------------------------------------------------------------ */
/* Slope stencils.  Taylor expansion around the centre cell, writing   */
/* h for the local spacing:                                            */
/*                                                                     */
/* centered (interior, second order):                                  */
/*   (H[i+1]-H[i-1]) / 2h = H' + h^2/6 H''' + O(h^4)                  */
/*   slope error E_c = |h^2/6 H'''|          = O(h^2)                  */
/*                                                                     */
/* one-sided, 2 points (border, FIRST order):                          */
/*   (H[i+1]-H[i]) / h     = H' + h/2 H'' + O(h^2)                    */
/*   slope error E_1 = |h/2 H''|             = O(h)                   */
/*                                                                     */
/* one-sided, 3 points (border, SECOND order, what we use):            */
/*   (-3H[i] + 4H[i+1] - H[i+2]) / 2h = H' + h^2/3 H''' + O(h^3)      */
/*   slope error E_2 = |h^2/3 H'''|          = O(h^2)                  */
/*                                                                     */
/* Ratio of the naive one-sided error to the centered error:           */
/*   E_1 / E_c = (h/2 |H''|) / (h^2/6 |H'''|)                          */
/*             = 3 |H''| / (h |H'''|)                                  */
/* For a band-limited wave of length L, |H''| ~ |H'''| * L, hence      */
/*   E_1 / E_c ~ 3L / h,                                               */
/* i.e. the naive border stencil is O(L/h) times worse and the gap     */
/* widens as the grid refines.  That is why the border uses the 3-point */
/* stencil: it matches the interior order, instead of "one-sided is    */
/* fine at edges" by habit.                                            */
/* ------------------------------------------------------------------ */
static float slope_centered(const HField* f, int i, int j, int axis) {
    if (axis == 0) /* dH/dx */
        return (f->h[hf_idx(f, i + 1, j)] - f->h[hf_idx(f, i - 1, j)]) /
               (2.0f * f->hx);
    return (f->h[hf_idx(f, i, j + 1)] - f->h[hf_idx(f, i, j - 1)]) /
           (2.0f * f->hz);
}

/* second-order one-sided slope.  dir = +1 uses cells on the high side
 * (low border), dir = -1 the low side (high border). */
static float slope_onesided2(const HField* f, int i, int j, int axis, int dir) {
    float h = axis == 0 ? f->hx : f->hz;
    if (axis == 0) {
        if (dir > 0)
            return (-3.0f * f->h[hf_idx(f, i, j)] +
                     4.0f * f->h[hf_idx(f, i + 1, j)] -
                     1.0f * f->h[hf_idx(f, i + 2, j)]) / (2.0f * h);
        return (3.0f * f->h[hf_idx(f, i, j)] -
                4.0f * f->h[hf_idx(f, i - 1, j)] +
                1.0f * f->h[hf_idx(f, i - 2, j)]) / (2.0f * h);
    }
    if (dir > 0)
        return (-3.0f * f->h[hf_idx(f, i, j)] +
                 4.0f * f->h[hf_idx(f, i, j + 1)] -
                 1.0f * f->h[hf_idx(f, i, j + 2)]) / (2.0f * h);
    return (3.0f * f->h[hf_idx(f, i, j)] -
            4.0f * f->h[hf_idx(f, i, j - 1)] +
            1.0f * f->h[hf_idx(f, i, j - 2)]) / (2.0f * h);
}

/* first-order one-sided slope, retained only so the convergence test can
 * measure its error against slope_onesided2. */
static float slope_onesided1(const HField* f, int i, int j, int axis, int dir) {
    float h = axis == 0 ? f->hx : f->hz;
    if (axis == 0) {
        if (dir > 0)
            return (f->h[hf_idx(f, i + 1, j)] - f->h[hf_idx(f, i, j)]) / h;
        return (f->h[hf_idx(f, i, j)] - f->h[hf_idx(f, i - 1, j)]) / h;
    }
    if (dir > 0)
        return (f->h[hf_idx(f, i, j + 1)] - f->h[hf_idx(f, i, j)]) / h;
    return (f->h[hf_idx(f, i, j)] - f->h[hf_idx(f, i, j - 1)]) / h;
}

/* Reconstruct the normal at cell (i,j).
 *
 * Preconditions (each has a machine check -- see hfield_validate):
 *   P1 continuous sampling: H has no holes/NaN/Inf.  If violated, a NaN
 *      sample poisons the difference: the slope becomes NaN, normalize()
 *      yields a NaN normal, and the pixel renders as a hard black or
 *      saturated-white speck that flickers frame to frame (specular
 *      highlight jumps on and off), typically a scattered salt-and-pepper
 *      field rather than a geometric feature.
 *   P2 uniform spacing: hx, hz are the true constant inter-sample
 *      distances.  If the real spacing varies but a constant h is used,
 *      every slope is scaled by h/h_real.  The normal tilts too much in
 *      stretched regions and too little in compressed ones: on water this
 *      shows as brightness bands and stretched/squashed specular streaks
 *      that line up with the seams of whatever produced the non-uniform
 *      grid (LOD tiles, warp), not with the waves themselves.
 *   P3 no raw centered difference on a border cell.  Reading H[i-1] at
 *      i=0 is an out-of-bounds fetch; clamped-to-edge reads instead give
 *      H[-1]=H[0], a zero slope and an artificially flat (straight-up)
 *      normal.  Either way the visual result is a persistent 1-px rim
 *      locked to the mesh border -- a dark matte fringe where the interior
 *      shimmers, or a bright highlight seam under grazing light -- that
 *      does not move with the waves.  Border cells are therefore routed
 *      through the 3-point one-sided stencil (see the boundary note below).
 *
 * Correct boundary treatment: do not read a neighbour that does not exist.
 * Two constructions are available, and they are NOT the same stencil:
 *
 *   (a) Neumann ghost cell H[-1] = H[1].  The centered stencil on the
 *       extended grid becomes (H[1]-H[-1])/2h = (H[1]-H[1])/2h = 0 at a
 *       symmetric boundary -- it enforces a zero slope, it does not recover
 *       the true slope.  It is appropriate only when the boundary is
 *       physically a symmetry plane (a tiled water patch: the ghost is the
 *       real sample across the seam, and the centered stencil stays O(h^2)).
 *   (b) Quadratic-extrapolation ghost cell H[-1] = 3H0 - 3H1 + H2, the
 *       degree-2 Taylor continuation of H through H0,H1,H2.  With it,
 *       (H1-H[-1])/2h is identical, term for term, to
 *       (-3H0+4H1-H2)/2h -- the 3-point one-sided stencil.  This is what
 *       an open (non-tiled) border uses: the same O(h^2) order as the
 *       interior, with no zero-slope assumption.
 * Returns -1 on out-of-range coordinates. */
static int hfield_normal(const HField* f, int i, int j, V3* out) {
    if (f == NULL || f->h == NULL || out == NULL) return -1;
    if (i < 0 || j < 0 || i >= f->nx || j >= f->ny) return -1;

    float sx, sz;
    if (i == 0)                 sx = slope_onesided2(f, i, j, 0, +1);
    else if (i == f->nx - 1)    sx = slope_onesided2(f, i, j, 0, -1);
    else                        sx = slope_centered(f, i, j, 0);

    if (j == 0)                 sz = slope_onesided2(f, i, j, 1, +1);
    else if (j == f->ny - 1)    sz = slope_onesided2(f, i, j, 1, -1);
    else                        sz = slope_centered(f, i, j, 1);

    float nx = -sx, ny = 1.0f, nz = -sz;
    float len = sqrtf(nx * nx + ny * ny + nz * nz);
    if (!is_finitef(len) || len < 1e-12f) return -2;
    out->x = nx / len; out->y = ny / len; out->z = nz / len;
    return 0;
}

/* ---------------- test scaffolding (repo convention) --------------- */
static int failures = 0;
static void check(const char* name, int ok) {
    printf("%s=%d\n", name, ok ? 1 : 0);
    if (!ok) failures++;
}

static HField make_sine(int nx, int ny, float hx, float hz, float k, HField* f,
                        float** storage) {
    *storage = malloc((size_t)nx * (size_t)ny * sizeof(float));
    f->nx = nx; f->ny = ny; f->hx = hx; f->hz = hz; f->h = *storage;
    for (int j = 0; j < ny; j++)
        for (int i = 0; i < nx; i++)
            (*storage)[j * nx + i] = sinf(k * (i * hx)) * cosf(k * (j * hz));
    return *f;
}

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

/* measured per-cell validation cost in nanoseconds; feeds the
 * per-frame-overhead curve in DESIGN.md */
static float bench_validate_ns_per_cell(int n, int stride) {
    float* h = malloc((size_t)n * (size_t)n * sizeof(float));
    for (int k = 0; k < n * n; k++) h[k] = sinf(0.01f * k);
    HField f = { n, n, 0.1f, 0.1f, h };

    const int reps = 20;
    double t0 = now_sec();
    int sink = 0;
    for (int r = 0; r < reps; r++) sink += hfield_validate(&f, stride);
    double dt = now_sec() - t0;
    free(h);
    if (sink != 0) printf("(bench sink)\n");
    return (float)(dt / reps / ((double)n * n) * 1e9);
}

int main(void) {
    /* ---- interior accuracy on a plane of known slopes ---- */
    int nx = 32, ny = 32;
    float hx = 0.05f, hz = 0.08f, k = 0.7f;
    float* storage;
    HField f;
    make_sine(nx, ny, hx, hz, k, &f, &storage);

    check("validate_clean", hfield_validate(&f, 1) == HF_OK);
    check("validate_strided", hfield_validate(&f, 4) == HF_OK);

    int ci = 16, cj = 16;
    V3 n;
    check("normal_ok", hfield_normal(&f, ci, cj, &n) == 0);
    check("normal_unit",
          fabsf(sqrtf(n.x * n.x + n.y * n.y + n.z * n.z) - 1.0f) < 1e-5f);
    check("normal_up", n.y > 0.0f);

    /* analytic slopes of H = sin(kx) cos(kz): dH/dx = k cos(kx) cos(kz),
     * dH/dz = -k sin(kx) sin(kz); reconstructed n = normalize(-sx,1,-sz) */
    float sx_true = k * cosf(k * ci * hx) * cosf(k * cj * hz);
    float sz_true = -k * sinf(k * ci * hx) * sinf(k * cj * hz);
    float nl = sqrtf(sx_true * sx_true + 1.0f + sz_true * sz_true);
    /* truncation is O(h^2): with hz=0.08, k=0.7 the leading term is
     * h^2 k^3 / 6 ~ 3.7e-4, so tolerance sits above truncation+roundoff */
    check("interior_slope_second_order",
          fabsf(n.x - (-sx_true / nl)) < 8e-4f &&
          fabsf(n.z - (-sz_true / nl)) < 8e-4f);

    /* ---- P3: border stencils never read out of range and stay accurate ---- */
    V3 n00, nedge;
    check("border_low_ok", hfield_normal(&f, 0, 0, &n00) == 0);
    check("border_high_ok", hfield_normal(&f, nx - 1, ny - 1, &nedge) == 0);
    check("border_unit",
          fabsf(sqrtf(n00.x * n00.x + n00.y * n00.y + n00.z * n00.z) - 1.0f)
          < 1e-5f);
    check("out_of_range_rejected",
          hfield_normal(&f, nx, ny, &n) == -1 &&
          hfield_normal(&f, -1, 0, &n) == -1);

    /* P3 correct treatment, verified by construction.
     * (b) open border: define the ghost cell by quadratic extrapolation
     *     H[-1] = 3H0 - 3H1 + H2.  Algebra says the centered stencil on the
     *     extended grid then equals the 3-point one-sided stencil exactly;
     *     this test checks that identity numerically on both axes.
     * (a) tiled border: a Neumann mirror H[-1] = H[1] yields zero centered
     *     slope -- asserted too, so nobody mistakes it for a slope estimate. */
    {
        float one_sx = slope_onesided2(&f, 0, cj, 0, +1);
        float h0 = f.h[hf_idx(&f, 0, cj)];
        float h1 = f.h[hf_idx(&f, 1, cj)];
        float h2 = f.h[hf_idx(&f, 2, cj)];
        float ghost = 3.0f * h0 - 3.0f * h1 + h2;
        float centered_ghost = (h1 - ghost) / (2.0f * hx);
        check("ghost_centered_equals_onesided2",
              fabsf(centered_ghost - one_sx) < 1e-6f);

        float neumann = (h1 - h1) / (2.0f * hx);     /* H[-1] := H[1] */
        check("neumann_mirror_gives_zero_slope", neumann == 0.0f);

        /* high border, z axis, same identity with signs reversed */
        float one_sz = slope_onesided2(&f, ci, ny - 1, 1, -1);
        float g0 = f.h[hf_idx(&f, ci, ny - 1)];
        float g1 = f.h[hf_idx(&f, ci, ny - 2)];
        float g2 = f.h[hf_idx(&f, ci, ny - 3)];
        float ghost_hi = 3.0f * g0 - 3.0f * g1 + g2;
        float centered_hi = (ghost_hi - g1) / (2.0f * hz);
        check("high_border_ghost_identity",
              fabsf(centered_hi - one_sz) < 1e-6f);
    }

    /* ---- stencil error orders and the E1/Ec ratio from DESIGN.md ----
     * Coarse grids first: there the truncation term dominates the float32
     * roundoff floor, so order is observable.  n=32 -> n=64 halves h; a
     * first-order stencil must halve its error, a second-order one quarter
     * it.  On the fine n=128 grid E2 hits the subtraction-cancellation floor
     * (~3e-5 here) and stops shrinking -- expected, and asserted separately. */
    float e2_prev = 0.0f, e1_prev = 0.0f, ec_prev = 0.0f;
    float ratio_measured = 0.0f, ratio2_measured = 0.0f;
    for (int pass = 0; pass < 3; pass++) {
        int n2 = 16 << pass;                 /* 16, 32, 64 */
        float h = 1.0f / n2;                 /* same h on both axes */
        float* s2;
        HField g;
        make_sine(n2, n2, h, h, k, &g, &s2);
        /* 1D slice H(x)=sin(kx) along x at an interior row so the
         * reference slope is not entangled with the border stencil */
        int row = n2 / 2;
        float e1 = 0.0f, e2 = 0.0f, ec = 0.0f;
        for (int i = 2; i < n2 - 2; i++) {
            float true_s = k * cosf(k * (i * h)) * cosf(k * (row * h));
            e1 = fmaxf(e1, fabsf(slope_onesided1(&g, i, row, 0, +1) - true_s));
            e2 = fmaxf(e2, fabsf(slope_onesided2(&g, i, row, 0, +1) - true_s));
            ec = fmaxf(ec, fabsf(slope_centered(&g, i, row, 0) - true_s));
        }
        if (pass == 2) {
            /* measured on n=32 -> n=64, truncation-dominated regime */
            check("onesided1_first_order", e1 < 0.6f * e1_prev);
            check("onesided2_second_order", e2 < 0.3f * e2_prev);
            check("centered_second_order", ec < 0.3f * ec_prev);
            /* theory: E1/Ec = 3 |H''| / (h |H'''|); for a band-limited wave
             * of length L this is ~ 3L/h -- first order divided by second,
             * so the gap widens as the grid refines.  At n=64 the measured
             * ratio is > 100; demand only a large, order-consistent gap. */
            ratio_measured = e1 / ec;
            check("border_error_ratio_large", ratio_measured > 30.0f);
            /* E2/Ec = (h^2/3 |H'''|)/(h^2/6 |H'''|) = 2 by the Taylor
             * coefficients; measured ~2 on coarse grids, rising toward 3
             * once Ec approaches the roundoff floor first. */
            ratio2_measured = e2 / ec;
            check("onesided2_same_order_as_centered",
                  ratio2_measured > 1.5f && ratio2_measured < 3.5f);
            printf("measured_E1_over_Ec=%.1f measured_E2_over_Ec=%.2f "
                   "theory_E1_over_Ec_3L_over_h>=%.1f\n",
                   ratio_measured, ratio2_measured, 3.0f / (k * h));
        }
        e1_prev = e1; e2_prev = e2; ec_prev = ec;
        free(s2);
    }
    /* fine-grid roundoff floor: at n=128 the 3-point stencil error no longer
     * shrinks with h, proving the ~3e-5 plateau is cancellation, not a bug */
    {
        int n2 = 128;
        float h = 1.0f / n2;
        float* s2;
        HField g;
        make_sine(n2, n2, h, h, k, &g, &s2);
        int row = n2 / 2;
        float e2 = 0.0f;
        for (int i = 2; i < n2 - 2; i++) {
            float true_s = k * cosf(k * (i * h)) * cosf(k * (row * h));
            e2 = fmaxf(e2, fabsf(slope_onesided2(&g, i, row, 0, +1) - true_s));
        }
        check("fine_grid_roundoff_floor", e2 < 5e-5f && e2 > 1e-5f);
        free(s2);
    }

    /* ---- P1 violation: one NaN sample is caught in one pass ---- */
    storage[cj * nx + ci] = NAN;
    check("catches_nan", hfield_validate(&f, 1) == HF_NONFINITE);
    /* coverage/stride tradeoff, demonstrated deterministically: stride 7
     * visits indices {0,7,14,21,28}, so a NaN at (16,16) is missed while
     * one at (14,14) is still caught. */
    check("strided_misses_unvisited_nan",
          hfield_validate(&f, 7) == HF_OK);
    storage[14 * nx + 14] = NAN;
    check("strided_catches_visited_nan",
          hfield_validate(&f, 7) == HF_NONFINITE);
    storage[14 * nx + 14] = sinf(k * (14 * hx)) * cosf(k * (14 * hz));
    storage[cj * nx + ci] = INFINITY;
    check("catches_inf", hfield_validate(&f, 1) == HF_NONFINITE);
    storage[cj * nx + ci] = sinf(k * (ci * hx)) * cosf(k * (cj * hz));
    check("restored_ok", hfield_validate(&f, 1) == HF_OK);

    /* ---- P2 violation via the coordinate-array variant ---- */
    float* x = malloc(nx * sizeof(float));
    float* z = malloc(ny * sizeof(float));
    for (int i = 0; i < nx; i++) x[i] = i * hx;
    for (int j = 0; j < ny; j++) z[j] = j * hz;
    check("coords_uniform_ok", hfield_validate_coords(&f, x, z, 1e-5f) == HF_OK);
    x[nx / 2] += 0.5f * hx;                 /* one stretched interval */
    check("catches_nonuniform",
          hfield_validate_coords(&f, x, z, 1e-5f) == HF_NONUNIFORM);
    x[nx / 2] -= 0.5f * hx;
    check("coords_restored", hfield_validate_coords(&f, x, z, 1e-5f) == HF_OK);
    free(x); free(z);

    /* ---- descriptor sanity ---- */
    HField bad = f;
    bad.hx = 0.0f;
    check("catches_bad_spacing", hfield_validate(&bad, 1) == HF_BAD_SPACING);
    bad = f; bad.nx = 1;
    check("catches_bad_dims", hfield_validate(&bad, 1) == HF_BAD_DIMS);
    check("catches_bad_stride", hfield_validate(&f, 0) == HF_BAD_STRIDE);
    check("null_rejected", hfield_validate(NULL, 1) == HF_BAD_DIMS);

    /* ---- measured validation cost (numbers quoted in DESIGN.md) ---- */
    float c_full = bench_validate_ns_per_cell(256, 1);
    float c_stride = bench_validate_ns_per_cell(256, 8);
    printf("validate_ns_per_cell_full=%.3f strided8=%.3f\n", c_full, c_stride);
    check("full_check_is_cheap", c_full < 50.0f);
    check("striding_cuts_cost", c_stride < c_full);

    free(storage);
    printf("all_ok=%d\n", failures == 0);
    return failures == 0 ? 0 : 1;
}
