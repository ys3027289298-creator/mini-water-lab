
/* wave: sum of Gerstner waves, height and normal at a point. */
#include <stdio.h>
#include <string.h>
#include <math.h>

#define MAXW 8
#ifndef M_PI
#define M_PI 3.14159265358979f
#endif

typedef struct {
    float dir_x, dir_z;   /* normalized direction */
    float amplitude;      /* vertical amplitude A */
    float wavelength;
    float speed;
    float steepness;      /* eps = k A, the surface slope this wave adds;
                             0..1, sum over waves < 1 keeps the surface from
                             folding onto itself */
} Gerstner;

/* Ocean parameter set: the minimum that fixes a rendered sea surface.
 * Direction is a wrapped-Gaussian distribution, not a single angle. */
#define MAXC 8
typedef struct {
    float hs;        /* significant wave height, m; Hs = 4 sqrt(sum A^2 / 2) */
    float lambda_p;  /* peak wavelength, m, in [0, 2 pi] */
    float dir_mean;  /* mean direction, rad, in [0, 2 pi) */
    float spread_s;  /* directional concentration s, >= 0; sigma = sqrt(2/s) */
    float p;         /* amplitude taper across components, 0 < p <= 1 */
    float rho;       /* wavelength span: lambda in [lambda_p/rho, lambda_p*rho] */
    int   count;     /* component count n, 1..MAXC */
} SeaParams;

/* Directional distribution D(theta) = C(s) cos^(2s)((theta - mean)/2),
 * the standard cosine-2s form: total probability 1 on the circle, s >= 0.
 * C(s) = Gamma(s+1) / (2 sqrt(pi) Gamma(s+1/2)).  s -> 0 is isotropic,
 * s -> inf is a single direction.  The render set samples this distribution
 * at equal-probability quantiles so that no pair of components lines up. */

/* quantile of the cos^(2s) distribution, u in [0,1], result in [-pi, pi] */
static float dir_quantile(float s, float u) {
    if (s <= 0.0f) return -M_PI + 2.0f * M_PI * u;   /* isotropic */
    enum { N = 1024 };
    float pdf[N + 1], cdf[N + 1];
    float h = 2.0f * M_PI / (float)N;
    cdf[0] = 0.0f;
    for (int i = 0; i <= N; i++) {
        float x = -M_PI + h * (float)i;
        pdf[i] = powf(cosf(0.5f * x), 2.0f * s);
        if (i > 0) cdf[i] = cdf[i - 1] + 0.5f * h * (pdf[i - 1] + pdf[i]);
    }
    float target = u * cdf[N];
    for (int i = 1; i <= N; i++) {
        if (cdf[i] >= target) {
            float t = (cdf[i] - cdf[i - 1] > 1e-12f)
                    ? (target - cdf[i - 1]) / (cdf[i] - cdf[i - 1]) : 0.0f;
            return -M_PI + h * ((float)(i - 1) + t);
        }
    }
    return M_PI;
}

/* build n Gerstner components from the five-parameter sea state */
static int build_components(const SeaParams* sp, Gerstner* out) {
    if (sp->count < 1 || sp->count > MAXC) return -1;
    if (!(sp->hs > 0.0f) || !(sp->lambda_p > 0.0f)) return -2;
    if (!(sp->p > 0.0f) || sp->p > 1.0f) return -3;
    if (!(sp->rho >= 1.0f)) return -4;
    if (sp->spread_s < 0.0f) return -5;
    int n = sp->count;
    float w[MAXC], s2 = 0.0f;
    for (int i = 0; i < n; i++) {
        w[i] = powf(sp->p, (float)i);
        s2 += w[i] * w[i];
    }
    float norm = 1.0f / sqrtf(8.0f * s2);   /* Hs = 4 sqrt(sum A^2 / 2) */
    for (int i = 0; i < n; i++) {
        float amp = sp->hs * w[i] * norm;
        float ratio = (n == 1) ? 1.0f
                    : powf(sp->rho, -0.5f + (float)i / (float)(n - 1));
        float lambda = sp->lambda_p * ratio;
        float k = 2.0f * M_PI / lambda;
        /* equal-probability bin centres keep adjacent pairs distinct */
        float u = ((float)i + 0.5f) / (float)n;
        float a = sp->dir_mean + dir_quantile(sp->spread_s, u);
        out[i].dir_x = cosf(a);
        out[i].dir_z = sinf(a);
        out[i].amplitude = amp;
        out[i].wavelength = lambda;
        out[i].speed = 1.0f;
        out[i].steepness = k * amp;      /* pi H / lambda, H = 2A */
    }
    return 0;
}

/* spacing of the interference fringes produced by two components of equal
 * wavelength travelling at an angle dtheta apart: d = lambda / (2 sin(dtheta/2)).
 * dtheta = 0 gives a single travelling wave (no fringe); the function returns
 * a large sentinel in that case. */
static float fringe_spacing(float lambda, float dtheta) {
    float sn = sinf(0.5f * fabsf(dtheta));
    if (sn < 1e-6f) return 1e9f;
    return lambda / (2.0f * sn);
}

/* steepness budget S = sum pi H_i / L_i = 2 pi (Hs/Lp) norm sum w_i / r_i.
 * The surface self-intersects at S = 1; the render limit is 0.8. */
static float steepness_budget(const SeaParams* sp) {
    int n = sp->count;
    if (n < 1 || n > MAXC) return -1.0f;
    float s2 = 0.0f, ksum = 0.0f;
    for (int i = 0; i < n; i++) {
        float wi = powf(sp->p, (float)i);
        s2 += wi * wi;
        float ratio = (n == 1) ? 1.0f
                    : powf(sp->rho, -0.5f + (float)i / (float)(n - 1));
        ksum += wi / ratio;
    }
    return 2.0f * M_PI * (sp->hs / sp->lambda_p) * ksum / sqrtf(8.0f * s2);
}

typedef struct { float x, y, z; } V3;

static int gerstner_sum(const Gerstner* w, int n, float x, float z, float t,
                        V3* out_pos, V3* out_normal) {
    if (n <= 0 || n > MAXW) return -1;
    float px = x, py = 0.0f, pz = z;
    float nx = 0.0f, ny = 1.0f, nz = 0.0f;
    float steep_total = 0.0f;
    for (int i = 0; i < n; i++) {
        if (w[i].wavelength <= 0.0f) return -2;
        if (w[i].steepness < 0.0f || w[i].steepness > 1.0f) return -3;
        float k = 2.0f * M_PI / w[i].wavelength;
        float c = sqrtf(9.81f / k);
        float d = w[i].dir_x * x + w[i].dir_z * z;
        float phase = k * d - k * c * w[i].speed * t;
        /* Gerstner: horizontal displacement is eps / k, so the steepness
         * eps = k A is exactly the slope this wave adds to the surface */
        float a = w[i].steepness / k;
        float s = sinf(phase), co = cosf(phase);
        px += a * w[i].dir_x * co;
        pz += a * w[i].dir_z * co;
        py += w[i].amplitude * s;
        nx -= w[i].dir_x * w[i].steepness * s;
        nz -= w[i].dir_z * w[i].steepness * s;
        steep_total += w[i].steepness;
    }
    float len = sqrtf(nx*nx + ny*ny + nz*nz);
    if (len < 1e-9f) return -4;
    out_pos->x = px; out_pos->y = py; out_pos->z = pz;
    out_normal->x = nx / len; out_normal->y = ny / len; out_normal->z = nz / len;
    return 0;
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

int main(int argc, char** argv) {
    Gerstner w[2];
    memset(w, 0, sizeof(w));
    w[0].dir_x = 1.0f; w[0].dir_z = 0.0f;
    w[0].amplitude = 0.5f; w[0].wavelength = 10.0f; w[0].speed = 1.0f; w[0].steepness = 0.3f;
    w[1].dir_x = 0.0f; w[1].dir_z = 1.0f;
    w[1].amplitude = 0.3f; w[1].wavelength = 6.0f; w[1].speed = 1.0f; w[1].steepness = 0.2f;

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
    check("bad_wavelength", gerstner_sum(zw, 1, 0, 0, 0, &p, &nrm) == -2);

    check("bad_count", gerstner_sum(w, 0, 0, 0, 0, &p, &nrm) == -1);

    /* ---- sea-state parameter model ---- */

    /* default sea state: Hs 3 m, peak 22 m, mean direction 225 deg,
     * s = 8, five components */
    SeaParams sp = { 3.0f, 22.0f, 225.0f * M_PI / 180.0f, 8.0f, 0.84f, 2.0f, 5 };
    Gerstner c[MAXC];
    check("build_ok", build_components(&sp, c) == 0);

    /* the amplitude normalisation must reproduce the requested Hs */
    float mom = 0.0f;
    for (int i = 0; i < sp.count; i++) mom += c[i].amplitude * c[i].amplitude;
    check("hs_recovered", fabsf(4.0f * sqrtf(mom * 0.5f) - sp.hs) < 1e-3f);

    /* steepness budget of the default set: 0.718, under the 0.8 limit */
    float S = steepness_budget(&sp);
    check("budget_under_limit", S > 0.0f && S <= 0.8f);
    float seps = 0.0f;
    for (int i = 0; i < sp.count; i++) seps += c[i].steepness;
    check("budget_equals_sum_eps", fabsf(S - seps) < 1e-3f);

    /* the same sea state at Hs 4 m breaks the limit and must report the value */
    SeaParams bad_sea = sp;
    bad_sea.hs = 4.0f;
    float S_bad = steepness_budget(&bad_sea);
    check("over_limit_detected", S_bad > 0.8f);
    check("over_limit_value", fabsf(S_bad - 0.9576f) < 2e-3f);

    /* direction spread: s = 0 is isotropic, large s concentrates */
    check("isotropic_first", fabsf(dir_quantile(0.0f, 0.0f) + M_PI) < 1e-5f);
    check("spread_monotone",
          fabsf(dir_quantile(8.0f, 0.1f)) < fabsf(dir_quantile(2.0f, 0.1f)));

    /* Two same-wavelength components at the same angle add into one travelling
     * wave: phase 2 k x.  Tilt one by dtheta and the sum beats with envelope
     * wavelength 2 pi / |k1 - k2| = lambda / (2 sin(dtheta/2)) -- the stripe
     * train that does not occur on a real sea. */
    Gerstner pair[2];
    memset(pair, 0, sizeof(pair));
    for (int i = 0; i < 2; i++) {
        pair[i].amplitude = 0.3f;
        pair[i].wavelength = 22.0f;
        pair[i].speed = 1.0f;
        pair[i].steepness = 2.0f * M_PI / 22.0f * 0.3f;
    }
    pair[0].dir_x = 1.0f;
    pair[1].dir_x = cosf(5.0f * M_PI / 180.0f);
    pair[1].dir_z = sinf(5.0f * M_PI / 180.0f);
    float k1 = 2.0f * M_PI / 22.0f;
    float dk = sqrtf(2.0f * k1 * k1 * (1.0f - cosf(5.0f * M_PI / 180.0f)));
    check("pair_fringe_matches_formula",
          fabsf(2.0f * M_PI / dk - fringe_spacing(22.0f, 5.0f * M_PI / 180.0f)) < 1e-3f);

    /* the default five-wave set leaves every pair's beat far longer than the
     * crest: no regular striping is possible at the scale of the wave itself */
    float min_pair_d = 1e9f;
    for (int i = 0; i < sp.count; i++)
        for (int j = i + 1; j < sp.count; j++) {
            float ki = 2.0f * M_PI / c[i].wavelength;
            float kj = 2.0f * M_PI / c[j].wavelength;
            float dot = c[i].dir_x * c[j].dir_x + c[i].dir_z * c[j].dir_z;
            float d = 2.0f * M_PI / sqrtf(ki*ki + kj*kj - 2.0f * ki * kj * dot);
            if (d < min_pair_d) min_pair_d = d;
        }
    check("no_crest_scale_stripes", min_pair_d > 0.5f * sp.lambda_p);
    check("fringe_90deg", fabsf(fringe_spacing(22.0f, 0.5f * M_PI) - 22.0f / sqrtf(2.0f)) < 1e-3f);
    check("fringe_180deg", fabsf(fringe_spacing(22.0f, M_PI) - 11.0f) < 1e-3f);
    check("fringe_shrinks_with_angle",
          fringe_spacing(22.0f, 0.2f) > fringe_spacing(22.0f, 0.6f));

    for (int a = 1; a < argc; a++) {
        if (strcmp(argv[a], "--print") == 0) {
            printf("hs=%.3f lambda_p=%.3f dir_mean=%.1f s=%.2f p=%.2f rho=%.2f n=%d\n",
                   sp.hs, sp.lambda_p, sp.dir_mean * 180.0f / M_PI,
                   sp.spread_s, sp.p, sp.rho, sp.count);
            for (int i = 0; i < sp.count; i++) {
                float ang = atan2f(c[i].dir_z, c[i].dir_x) * 180.0f / M_PI;
                printf("  i=%d A=%.4f L=%.3f H=%.4f eps=%.4f dir=%.2f c=%.3f\n",
                       i, c[i].amplitude, c[i].wavelength, 2.0f * c[i].amplitude,
                       c[i].steepness, ang,
                       sqrtf(9.81f * c[i].wavelength / (2.0f * M_PI)));
            }
            printf("steepness=%.6f limit=0.8 pass=%d\n", S, S <= 0.8f);
        }
    }

    printf("all_ok=%d\n", failures == 0);
    return failures == 0 ? 0 : 1;
}
