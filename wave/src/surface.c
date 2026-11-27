
/* surface: height and normal of a summed sine wave heightfield at one world point.
 *
 * Model (N waves, phase speed c_i = sqrt(g/k_i), direction d_i unit length):
 *   h(x,z,t)        = sum_i A_i * sin(k_i (d_i . (x,z)) - w_i t + phi_i)
 *   grad_h          = sum_i A_i k_i cos(phase_i) d_i
 *   n               = normalize((-grad_h.x, 1, -grad_h.z))
 *
 * Precision: float by default. Compile with -DWATER_DOUBLE to use double on
 * long-accumulation paths (see surface_design.md for the bit-depth derivation).
 */
#include <stdio.h>
#include <string.h>
#include <math.h>

#define MAXW 8
#ifndef M_PI
#define M_PI 3.14159265358979f
#endif

#ifdef WATER_DOUBLE
typedef double real_t;
#define W_SQRT sqrt
#define W_SIN  sin
#define W_COS  cos
#define W_FABS fabs
#define W_PI   3.14159265358979323846
#else
typedef float real_t;
#define W_SQRT sqrtf
#define W_SIN  sinf
#define W_COS  cosf
#define W_FABS fabsf
#define W_PI   3.14159265358979f
#endif

typedef struct {
    real_t dir_x, dir_z; /* normalized propagation direction */
    real_t amplitude;    /* A_i >= 0 */
    real_t wavelength;   /* lambda_i > 0, k_i = 2 pi / lambda_i */
    real_t speed;        /* multiplier on the deep-water phase speed, >= 0 */
    real_t phase;        /* phi_i, static phase offset */
} Wave;

typedef struct { real_t x, y, z; } V3;

/* axis-aligned visible region, half open: x in [min_x,max_x), z in [min_z,max_z) */
typedef struct { real_t min_x, max_x, min_z, max_z; } ViewBox;

/* return codes; negative values follow the convention in wave.c */
enum {
    W_OK              =  0,
    E_BAD_COUNT       = -1, /* n <= 0, n > MAXW, or a null pointer */
    E_BAD_PARAM       = -2, /* wavelength <= 0, amplitude < 0, speed < 0,
                               non-finite field, or non-unit direction */
    E_VIEW_OUTSIDE    = -5, /* sample point falls outside the visible box */
    E_DEGENERATE_NORMAL = -6 /* collinear waves drive the normal vertical
                                component to zero / steepness sum >= 1 */
};

static int finite_real(real_t v) { return isfinite(v); }

/*
 * Evaluate height and unit normal at world point (x,z) and time t.
 * On success returns W_OK and fills *out_h and *out_n.
 * On error returns one of the codes above and leaves outputs untouched.
 */
static int water_surface_sample(const Wave* w, int n,
                                const ViewBox* view, real_t x, real_t z, real_t t,
                                real_t* out_h, V3* out_n) {
    if (w == NULL || view == NULL || out_h == NULL || out_n == NULL)
        return E_BAD_COUNT;
    if (n <= 0 || n > MAXW)
        return E_BAD_COUNT;

    /* boundary 1: visible-range test, half-open box */
    if (!(x >= view->min_x && x < view->max_x &&
          z >= view->min_z && z < view->max_z))
        return E_VIEW_OUTSIDE;

    real_t h       = (real_t)0;
    real_t grad_x  = (real_t)0;
    real_t grad_z  = (real_t)0;
    real_t q_total = (real_t)0; /* sum of steepnesses A_i k_i; degenerate at >= 1 */

    for (int i = 0; i < n; i++) {
        /* boundary 2: per-wave parameter validation */
        if (w[i].wavelength <= (real_t)0 ||
            w[i].amplitude  <  (real_t)0 ||
            w[i].speed      <  (real_t)0)
            return E_BAD_PARAM;
        real_t dlen2 = w[i].dir_x * w[i].dir_x + w[i].dir_z * w[i].dir_z;
        if (!finite_real(dlen2) || W_FABS(dlen2 - (real_t)1) > (real_t)1e-4)
            return E_BAD_PARAM;
        if (!finite_real(w[i].wavelength) || !finite_real(w[i].amplitude) ||
            !finite_real(w[i].speed) || !finite_real(t) ||
            !finite_real(w[i].phase))
            return E_BAD_PARAM;

        real_t k     = (real_t)2 * W_PI / w[i].wavelength;
        real_t omega = k * W_SQRT((real_t)9.81 / k) * w[i].speed;
        real_t d     = w[i].dir_x * x + w[i].dir_z * z;
        real_t phase = k * d - omega * t + w[i].phase;
        real_t s     = W_SIN(phase);
        real_t c     = W_COS(phase);

        h      += w[i].amplitude * s;
        real_t q = w[i].amplitude * k;          /* steepness of this wave */
        grad_x += q * c * w[i].dir_x;
        grad_z += q * c * w[i].dir_z;
        q_total += q;
    }

    /*
     * boundary 3: normal degeneracy.
     * n = (-grad_x, 1, -grad_z); it only loses its upward component when
     * |grad_h| reaches 1, which collinear same-k waves reach when sum A_i k_i
     * >= 1 (all cosines align). The q_total precheck catches the aligned case
     * without depending on a single sample's phase; the runtime check catches
     * whatever the precheck's margin misses.
     */
    if (q_total >= (real_t)1)
        return E_DEGENERATE_NORMAL;
    real_t ny = (real_t)1;
    real_t nlen = W_SQRT(grad_x * grad_x + ny * ny + grad_z * grad_z);
    /* nlen >= 1 always for an admissible heightfield; a tiny upward
     * component means the normal has folded into the horizontal plane. */
    if (nlen <= (real_t)1 || ny / nlen <= (real_t)1e-6)
        return E_DEGENERATE_NORMAL;

    out_h[0]   = h;
    out_n->x   = -grad_x / nlen;
    out_n->y   =  ny      / nlen;
    out_n->z   = -grad_z / nlen;
    return W_OK;
}

static int failures = 0;
static void check(const char* name, int ok) {
    printf("%s=%d\n", name, ok ? 1 : 0);
    if (!ok) failures++;
}

int main(void) {
    ViewBox box = { -100.0f, 100.0f, -100.0f, 100.0f };
    real_t tol = (real_t)1e-4;
    V3 n1, n2;
    real_t h1, h2;

    Wave one[1];
    memset(one, 0, sizeof(one));
    one[0].dir_x = 1.0f; one[0].dir_z = 0.0f;
    one[0].amplitude = 0.1f;
    one[0].wavelength = 4.0f;
    one[0].speed = 1.0f;
    one[0].phase = 0.0f;

    /* invariant 1: height invariant under time translation by one period.
     * h(x, t+T) = h(x, t) with T = 2 pi / omega; shifting time by a full
     * period adds 2 pi to the phase and leaves the sine unchanged. */
    real_t k = 2.0f * (real_t)W_PI / one[0].wavelength;
    real_t omega = k * sqrtf(9.81f / k);
    real_t T = 2.0f * (real_t)W_PI / omega;
    int r_a = water_surface_sample(one, 1, &box, 3.0f, 2.0f, 1.7f, &h1, &n1);
    int r_b = water_surface_sample(one, 1, &box, 3.0f, 2.0f, 1.7f + T, &h2, &n2);
    check("invar1_time_translation",
          r_a == W_OK && r_b == W_OK && W_FABS(h1 - h2) < tol);

    /* invariant 2: the normal is a unit vector at every admissible point. */
    int unit_ok = 1, up_ok = 1;
    for (int i = 0; i < 100; i++) {
        real_t x = -50.0f + (real_t)i;
        real_t z =  17.0f + 0.3f * (real_t)(i * i % 13);
        if (water_surface_sample(one, 1, &box, x, z, 0.5f, &h1, &n1) != W_OK) {
            unit_ok = 0; break;
        }
        real_t nl = W_SQRT(n1.x * n1.x + n1.y * n1.y + n1.z * n1.z);
        if (W_FABS(nl - (real_t)1) > tol) unit_ok = 0;
        if (n1.y <= (real_t)0) up_ok = 0;
    }
    check("invar2_normal_unit", unit_ok);
    check("invar2_normal_upward", up_ok);

    /* invariant 3: two same-direction waves equal one strengthened wave.
     * Same d, k and omega => sin(theta)+sin(theta) = 2 sin(theta), so the
     * pair (A, A) is identical in both h and grad to a single wave (2A). */
    Wave pair[2];
    memset(pair, 0, sizeof(pair));
    for (int i = 0; i < 2; i++) {
        pair[i].dir_x = 1.0f; pair[i].dir_z = 0.0f;
        pair[i].amplitude = 0.05f;
        pair[i].wavelength = 4.0f;
        pair[i].speed = 1.0f;
    }
    Wave merged[1];
    memset(merged, 0, sizeof(merged));
    merged[0] = pair[0];
    merged[0].amplitude = 0.10f;
    int eq_ok = 1;
    for (int i = 0; i < 50; i++) {
        real_t x = -20.0f + 0.7f * (real_t)i;
        if (water_surface_sample(pair, 2, &box, x, 1.0f, 2.3f, &h1, &n1) != W_OK ||
            water_surface_sample(merged, 1, &box, x, 1.0f, 2.3f, &h2, &n2) != W_OK) {
            eq_ok = 0; break;
        }
        if (W_FABS(h1 - h2) > tol ||
            W_FABS(n1.x - n2.x) > tol ||
            W_FABS(n1.y - n2.y) > tol ||
            W_FABS(n1.z - n2.z) > tol) {
            eq_ok = 0;
        }
    }
    check("invar3_collinear_merge", eq_ok);

    /* boundary 1: point outside the visible box */
    check("b1_view_outside",
          water_surface_sample(one, 1, &box, 150.0f, 0.0f, 0.0f, &h1, &n1)
          == E_VIEW_OUTSIDE);

    /* boundary 2: illegal parameters (zero wavelength, non-unit direction,
     * negative amplitude) each collapse to E_BAD_PARAM */
    Wave bad = one[0];
    bad.wavelength = 0.0f;
    check("b2_bad_wavelength",
          water_surface_sample(&bad, 1, &box, 0.0f, 0.0f, 0.0f, &h1, &n1)
          == E_BAD_PARAM);
    bad = one[0];
    bad.dir_x = 0.5f; bad.dir_z = 0.5f; /* dlen2 = 0.5, not unit */
    check("b2_bad_direction",
          water_surface_sample(&bad, 1, &box, 0.0f, 0.0f, 0.0f, &h1, &n1)
          == E_BAD_PARAM);
    bad = one[0];
    bad.amplitude = -0.1f;
    check("b2_bad_amplitude",
          water_surface_sample(&bad, 1, &box, 0.0f, 0.0f, 0.0f, &h1, &n1)
          == E_BAD_PARAM);
    check("b2_bad_count",
          water_surface_sample(one, 0, &box, 0.0f, 0.0f, 0.0f, &h1, &n1)
          == E_BAD_COUNT);
    check("b2_null_pointer",
          water_surface_sample(NULL, 1, &box, 0.0f, 0.0f, 0.0f, &h1, &n1)
          == E_BAD_COUNT);

    /* boundary 3: collinear waves whose steepness sums to >= 1 degenerate.
     * k = 2 pi / 4 ~ 1.57; A = 0.5 gives A k ~ 0.785 per wave, two waves
     * sum to ~1.57 >= 1, so the normal's upward component can vanish. */
    Wave deg[2];
    memset(deg, 0, sizeof(deg));
    for (int i = 0; i < 2; i++) {
        deg[i].dir_x = 1.0f; deg[i].dir_z = 0.0f;
        deg[i].amplitude = 0.5f;
        deg[i].wavelength = 4.0f;
        deg[i].speed = 1.0f;
    }
    check("b3_degenerate_normal",
          water_surface_sample(deg, 2, &box, 0.0f, 0.0f, 0.0f, &h1, &n1)
          == E_DEGENERATE_NORMAL);

    printf("all_ok=%d\n", failures == 0);
    return failures == 0 ? 0 : 1;
}
