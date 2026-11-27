
/* foam: coverage from wave height and slope. */
#include <stdio.h>
#include <string.h>
#include <math.h>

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

    printf("all_ok=%d\n", failures == 0);
    return failures == 0 ? 0 : 1;
}
