
/* depth: refraction through a water surface and absorption over distance. */
#include <stdio.h>
#include <string.h>
#include <math.h>

typedef struct { float x, y, z; } V3;

/* snell: eta = n1/n2, returns refracted direction or fails on total internal reflection */
static int refract(V3 incident, V3 normal, float eta, V3* out) {
    float cosi = -(incident.x*normal.x + incident.y*normal.y + incident.z*normal.z);
    float k = 1.0f - eta * eta * (1.0f - cosi * cosi);
    if (k < 0.0f) return 0;            /* total internal reflection */
    float s = eta * cosi - sqrtf(k);
    out->x = eta * incident.x + s * normal.x;
    out->y = eta * incident.y + s * normal.y;
    out->z = eta * incident.z + s * normal.z;
    return 1;
}

/* Beer-Lambert: fraction of light surviving a path of given length */
static float absorption(float distance, float coeff) {
    if (distance < 0.0f || coeff < 0.0f) return -1.0f;
    return expf(-coeff * distance);
}

/* apparent depth of a bottom at true depth, viewed from above */
static float apparent_depth(float true_depth, float eta) {
    if (true_depth < 0.0f || eta <= 0.0f) return -1.0f;
    return true_depth * eta;
}

static int failures = 0;
static void check(const char* name, int ok) {
    printf("%s=%d\n", name, ok ? 1 : 0);
    if (!ok) failures++;
}

int main(void) {
    /* straight down through a flat surface: no bending */
    V3 in = { 0.0f, -1.0f, 0.0f };
    V3 n = { 0.0f, 1.0f, 0.0f };
    V3 out;
    check("normal_incidence", refract(in, n, 0.75f, &out) == 1);
    check("normal_no_bend", fabsf(out.x) < 1e-5f && fabsf(out.z) < 1e-5f && out.y < 0.0f);

    /* slanted ray bends toward the normal when entering denser medium */
    V3 slant = { 0.6f, -0.8f, 0.0f };
    refract(slant, n, 0.75f, &out);
    float sin_in = fabsf(slant.x);
    float sin_out = fabsf(out.x);
    check("bends_toward_normal", sin_out < sin_in);

    /* total internal reflection at shallow exit angle */
    V3 shallow = { 0.99f, -0.14f, 0.0f };
    check("tir_possible", refract(shallow, n, 1.33f, &out) == 0);

    check("absorption_full", fabsf(absorption(0.0f, 0.5f) - 1.0f) < 1e-6f);
    check("absorption_decays", absorption(4.0f, 0.5f) < 0.2f);
    check("absorption_monotone", absorption(1.0f, 0.5f) > absorption(3.0f, 0.5f));

    check("apparent_shallower", apparent_depth(10.0f, 0.75f) < 10.0f);
    check("apparent_scales", fabsf(apparent_depth(10.0f, 0.75f) - 7.5f) < 1e-4f);

    check("bad_absorption", absorption(-1.0f, 0.5f) < 0.0f);
    check("bad_apparent", apparent_depth(1.0f, 0.0f) < 0.0f);

    /* Snell's window: bisect the TIR boundary of refract() on exit (water -> air)
       and compare against asin(n_air / n_water); must agree within 2 degrees. */
    {
        const float eta_exit = 1.0f / 0.75f;   /* n_water / n_air */
        const float pi = 3.14159265358979f;
        float lo = 0.0f, hi = 90.0f;           /* incidence angle from vertical, degrees */
        for (int i = 0; i < 60; i++) {
            float mid = 0.5f * (lo + hi);
            float rad = mid * pi / 180.0f;
            V3 ray = { sinf(rad), -cosf(rad), 0.0f };
            if (refract(ray, n, eta_exit, &out)) lo = mid; else hi = mid;
        }
        float measured = 0.5f * (lo + hi);
        float expected = asinf(0.75f) * 180.0f / pi;
        printf("snell_window_measured_deg=%.2f\n", measured);
        printf("snell_window_expected_deg=%.2f\n", expected);
        check("snell_window_within_2deg", fabsf(measured - expected) <= 2.0f);
    }

    printf("all_ok=%d\n", failures == 0);
    return failures == 0 ? 0 : 1;
}
