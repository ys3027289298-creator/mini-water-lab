/* refl: how much of a water reflection screen-space sampling can actually see,
 * whether a six-times-cost mirror pass is worth it, and where the switch lies.
 *
 * The model: a camera looking down at a flat sea. Every water pixel whose ray
 * misses the frustum is still rendered, but its mirror direction points at
 * geometry that was never drawn. Coverage is the share of mirror rays that
 * land back on screen, measured both unweighted and by Fresnel reflectance.
 */
#include <stdio.h>
#include <string.h>
#include <math.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define SCREEN_COST 1.0   /* trace the depth buffer already on hand */
#define MIRROR_COST 6.0   /* six faces of a cube map, or a planar pass plus its scene */
#define WATER_IOR   1.333

typedef struct { double x, y, z; } V3;

typedef struct {
    V3 right, up, fwd;
    double tan_h, tan_v;   /* half-frame tangents */
} Camera;

typedef struct {
    double water;              /* share of the frame covered by sea */
    double coverage;           /* mirror rays that land back on screen */
    double coverage_energy;    /* same, weighted by Fresnel reflectance */
    double coverage_near;      /* bottom third of the frame, count weighted */
    double coverage_cone;      /* fixed inscribed half-angle instead of the frustum */
    double miss_behind, miss_above, miss_side;
    long cone_mismatch;        /* per-azimuth cone test vs exact frustum test */
} SsrStats;

static V3 v3(double x, double y, double z) { V3 v = { x, y, z }; return v; }
static double dot(V3 a, V3 b) { return a.x*b.x + a.y*b.y + a.z*b.z; }
static V3 add(V3 a, V3 b) { return v3(a.x+b.x, a.y+b.y, a.z+b.z); }
static V3 scale(V3 a, double s) { return v3(a.x*s, a.y*s, a.z*s); }
static V3 normalize(V3 a) { double l = sqrt(dot(a, a)); return scale(a, 1.0/l); }

/* camera above the sea, pitched down by pitch_deg */
static void camera_init(Camera* c, double pitch_deg, double vfov_deg, double aspect) {
    double p = pitch_deg * M_PI / 180.0;
    c->right = v3(1.0, 0.0, 0.0);
    c->up    = v3(0.0, cos(p), -sin(p));
    c->fwd   = v3(0.0, -sin(p), -cos(p));
    c->tan_v = tan(vfov_deg * M_PI / 360.0);
    c->tan_h = aspect * c->tan_v;
}

/* exact frustum test on a direction: |x| <= tan_h*z and |y| <= tan_v*z */
static int on_screen(const Camera* c, V3 dir) {
    double z = dot(dir, c->fwd);
    if (z <= 0.0) return 0;
    return fabs(dot(dir, c->right)) <= c->tan_h * z &&
           fabs(dot(dir, c->up))    <= c->tan_v * z;
}

/* half-angle of the frustum at azimuth phi, measured from the forward axis.
 * The frustum is star-shaped about its axis, so "angle to the axis <= this"
 * is not an approximation: it is the frustum, exactly, in polar form. */
static double frustum_half_angle(const Camera* c, double phi) {
    double cs = fabs(cos(phi)), sn = fabs(sin(phi));
    double a = cs > 1e-12 ? c->tan_h / cs : INFINITY;
    double b = sn > 1e-12 ? c->tan_v / sn : INFINITY;
    return atan(fmin(a, b));
}

/* half-angle of the largest cone that fits inside the frame, i.e. the
 * inscribed one, tan_v on the narrow axis for a 16:9 frame */
static double frustum_inscribed_angle(const Camera* c) {
    return atan(fmin(c->tan_h, c->tan_v));
}

/* the criterion the picture asks for: the angle between the reflected
 * direction and the camera axis, against the local frustum half-angle */
static int off_screen_by_angle(const Camera* c, V3 dir) {
    double z = dot(dir, c->fwd);
    double theta = acos(fmax(-1.0, fmin(1.0, z)));
    double phi = atan2(dot(dir, c->up), dot(dir, c->right));
    return theta > frustum_half_angle(c, phi);
}

static int off_screen_by_inscribed_cone(const Camera* c, V3 dir) {
    double z = dot(dir, c->fwd);
    return acos(fmax(-1.0, fmin(1.0, z))) > frustum_inscribed_angle(c);
}

/* Schlick with F0 from the water/air index ratio */
static double fresnel_schlick(double cos_theta, double n) {
    double f0 = (n - 1.0) / (n + 1.0);
    f0 *= f0;
    double m = 1.0 - cos_theta;
    return f0 + (1.0 - f0) * m*m*m*m*m;
}

/* first-order miss ratio, counting elevation bands. The visible sea spans
 * elevations down to -(pitch + half_v); its mirror image spans up to
 * +(pitch + half_v) while the frame only reaches half_v - pitch above the
 * horizon. The band that misses is 2*pitch tall, so
 *   rho = 2*pitch / min(pitch + half_v, pi/2), clamped to [0,1]. */
static double frustum_miss_vertical(double pitch_deg, double vfov_deg) {
    double p = pitch_deg * M_PI / 180.0;
    double h = vfov_deg * M_PI / 360.0;
    if (p <= 0.0) return 0.0;
    double wedge = fmin(p + h, M_PI / 2.0);
    return fmin(1.0, 2.0 * p / wedge);
}

/* pitch at which the bottom band v <= -band keeps its reflection at all:
 * its top row reflects to 2*pitch + atan(band*tan(half_v)) above the horizon,
 * which stays in frame only while that is below half_v - pitch. */
static double near_band_gate_pitch(double band, double vfov_deg) {
    double h = vfov_deg * M_PI / 360.0;
    return ((h - atan(band * tan(h))) / 2.0) * 180.0 / M_PI;
}

/* cost side: the cheap scheme only breaks even on raw coverage per unit cost
 * while coverage beats the price ratio */
static double break_even_coverage(double cost_ratio) { return 1.0 / cost_ratio; }

/* a miss does not scale the image down, it tears holes in it, so coverage is
 * raised to gamma > 1 before dividing by cost; gamma = 1 is the raw ratio */
static double utility(double coverage, double cost, double gamma) {
    if (cost <= 0.0 || coverage < 0.0) return -1.0;
    return pow(coverage, gamma) / cost;
}

/* keep the cheap scheme only while it clears both the price ratio and the
 * quality floor; gamma = 1 turns the first term into the raw 1/cost */
static double threshold_coverage(double cost_ratio, double quality_floor,
                                 double gamma) {
    double be = pow(break_even_coverage(cost_ratio), 1.0 / gamma);
    return be > quality_floor ? be : quality_floor;
}

static void ssr_stats(double pitch_deg, double vfov_deg, double aspect,
                      int n, SsrStats* s) {
    Camera c;
    camera_init(&c, pitch_deg, vfov_deg, aspect);
    memset(s, 0, sizeof(*s));
    double du = 2.0 * c.tan_h / n, dv = 2.0 * c.tan_v / n;
    double water = 0.0, covered = 0.0, energy = 0.0, energy_cov = 0.0;
    double near_px = 0.0, near_cov = 0.0, cone_px = 0.0, miss = 0.0;

    for (int i = 0; i < n; i++) {
        double u = -c.tan_h + (i + 0.5) * du;
        for (int j = 0; j < n; j++) {
            double v = -c.tan_v + (j + 0.5) * dv;
            V3 d = normalize(add(add(scale(c.right, u), scale(c.up, v)), c.fwd));
            if (d.y >= 0.0) continue;              /* ray does not reach the sea */
            water += 1.0;

            V3 r = v3(d.x, -d.y, d.z);             /* mirror about the up normal */
            int hit = on_screen(&c, r);
            if (hit) {
                covered += 1.0;
            } else {
                miss += 1.0;
                if (dot(r, c.fwd) <= 0.0)              s->miss_behind += 1.0;
                else if (fabs(dot(r, c.up)) > c.tan_v * dot(r, c.fwd))
                                                       s->miss_above += 1.0;
                else                                   s->miss_side += 1.0;
            }
            if (off_screen_by_angle(&c, r) != !hit) s->cone_mismatch++;
            if (!off_screen_by_inscribed_cone(&c, r)) cone_px += 1.0;

            double f = fresnel_schlick(fabs(d.y), WATER_IOR);
            energy += f;
            if (hit) energy_cov += f;

            if (v <= -c.tan_v / 3.0) {              /* bottom third */
                near_px += 1.0;
                if (hit) near_cov += 1.0;
            }
        }
    }

    s->water = water / (double)(n * n);
    s->coverage = water > 0.0 ? covered / water : 0.0;
    s->coverage_energy = energy > 0.0 ? energy_cov / energy : 0.0;
    s->coverage_near = near_px > 0.0 ? near_cov / near_px : 0.0;
    s->coverage_cone = water > 0.0 ? cone_px / water : 0.0;
    if (miss > 0.0) {
        s->miss_behind /= miss;
        s->miss_above /= miss;
        s->miss_side /= miss;
    }
}

/* first pitch at which energy coverage falls under the threshold */
static double switch_pitch(double vfov_deg, double aspect, double quality_floor,
                           double gamma, int n) {
    double thr = threshold_coverage(MIRROR_COST, quality_floor, gamma);
    SsrStats s;
    for (double p = 0.0; p <= 90.0; p += 0.25) {
        ssr_stats(p, vfov_deg, aspect, n, &s);
        if (s.coverage_energy < thr) return p;
    }
    return 90.0;
}

static int failures = 0;
static void check(const char* name, int ok) {
    printf("%s=%d\n", name, ok ? 1 : 0);
    if (!ok) failures++;
}

static void table(void) {
    double pitches[] = { 0, 4, 8, 9.55, 10, 15, 21.5, 23.8, 28, 30 };
    double thr = threshold_coverage(MIRROR_COST, 0.5, 2.0);
    SsrStats s;
    printf("%6s %7s %7s %7s %7s %7s | %7s %7s %7s | %7s\n",
           "pitch", "water", "cov", "covE", "near", "missV",
           "SSR_u", "MIR_u", "cov/thr", "winner");
    for (size_t i = 0; i < sizeof(pitches)/sizeof(pitches[0]); i++) {
        double p = pitches[i];
        ssr_stats(p, 60.0, 16.0/9.0, 320, &s);
        double u_screen = utility(s.coverage_energy, SCREEN_COST, 2.0);
        double u_mirror = utility(1.0, MIRROR_COST, 2.0);
        printf("%6.2f %7.3f %7.3f %7.3f %7.3f %7.3f | %7.3f %7.3f %7.3f | %7s\n",
               p, s.water, s.coverage, s.coverage_energy, s.coverage_near,
               frustum_miss_vertical(p, 60.0), u_screen, u_mirror,
               s.coverage_energy / thr,
               s.coverage_energy >= thr ? "screen" : "mirror");
    }
}

int main(int argc, char** argv) {
    SsrStats s, s2;
    Camera c;
    camera_init(&c, 0.0, 60.0, 16.0/9.0);

    ssr_stats(0.0, 60.0, 16.0/9.0, 400, &s);
    check("zero_pitch_sees_all", fabs(s.coverage - 1.0) < 1e-9);
    check("zero_pitch_water_half", fabs(s.water - 0.5) < 0.01);

    /* the picture's own criterion must agree with the frustum test exactly */
    ssr_stats(0.0, 60.0, 16.0/9.0, 240, &s);
    check("azimuth_cone_matches_frustum", s.cone_mismatch == 0);
    /* the single inscribed half-angle is conservative: at level pitch it
     * throws away the frame corners and claims misses that do not exist */
    check("inscribed_cone_conservative", s.coverage_cone < 0.5 && s.coverage > 0.99);
    check("inscribed_angle_is_30", fabs(frustum_inscribed_angle(&c) * 180.0/M_PI - 30.0) < 1e-9);

    ssr_stats(8.0, 60.0, 16.0/9.0, 400, &s);
    ssr_stats(20.0, 60.0, 16.0/9.0, 400, &s2);
    check("coverage_falls_with_pitch", s.coverage > s2.coverage);
    check("energy_above_count", s.coverage_energy > s.coverage);
    check("energy_above_count_steep", s2.coverage_energy > s2.coverage);

    ssr_stats(90.0, 60.0, 16.0/9.0, 200, &s);
    check("straight_down_sees_nothing", s.coverage < 1e-9 && s.coverage_energy < 1e-9);

    ssr_stats(18.0, 60.0, 16.0/9.0, 400, &s);
    check("miss_parts_sum",
          fabs(s.miss_above + s.miss_side + s.miss_behind - 1.0) < 1e-9);
    check("misses_are_mostly_above", s.miss_above > 0.9);

    check("vertical_formula_zero", frustum_miss_vertical(0.0, 60.0) == 0.0);
    check("vertical_formula_matches",
          fabs(1.0 - s2.coverage - frustum_miss_vertical(20.0, 60.0)) < 0.05);
    check("vertical_formula_saturates", frustum_miss_vertical(30.0, 60.0) == 1.0);

    double gate = near_band_gate_pitch(1.0/3.0, 60.0);
    check("near_gate_9_5", fabs(gate - 9.55) < 0.1);
    ssr_stats(gate - 1.0, 60.0, 16.0/9.0, 320, &s);
    check("near_alive_before_gate", s.coverage_near > 0.02);
    ssr_stats(gate + 1.0, 60.0, 16.0/9.0, 320, &s);
    check("near_dead_after_gate", s.coverage_near < 1e-9);

    /* cost ratio alone: 1/6 coverage is "break even", absurdly permissive */
    check("break_even_one_sixth", fabs(break_even_coverage(MIRROR_COST) - 1.0/6.0) < 1e-12);
    check("raw_ratio_threshold", threshold_coverage(MIRROR_COST, 0.0, 1.0) == break_even_coverage(MIRROR_COST));
    check("gamma2_threshold", fabs(threshold_coverage(MIRROR_COST, 0.0, 2.0) - sqrt(1.0/6.0)) < 1e-12);
    check("quality_floor_binds", threshold_coverage(MIRROR_COST, 0.5, 2.0) == 0.5);

    double p_raw = switch_pitch(60.0, 16.0/9.0, 0.0, 1.0, 240);
    double p_gamma = switch_pitch(60.0, 16.0/9.0, 0.0, 2.0, 240);
    double p_floor = switch_pitch(60.0, 16.0/9.0, 0.5, 2.0, 240);
    check("raw_ratio_switch_at_28", fabs(p_raw - 28.0) < 1.0);
    check("gamma_switch_at_24", fabs(p_gamma - 23.8) < 1.0);
    check("floor_switch_at_21", fabs(p_floor - 21.5) < 1.0);
    check("thresholds_are_ordered", p_floor < p_gamma && p_gamma < p_raw);

    /* at 21.5 deg the raw ratio still prefers screen while half the mirror is
     * missing, which is why the floor, not the ratio, has to decide */
    ssr_stats(21.5, 60.0, 16.0/9.0, 400, &s);
    check("ratio_still_screen",
          utility(s.coverage_energy, SCREEN_COST, 1.0) >= utility(1.0, MIRROR_COST, 1.0));
    check("floor_demands_mirror", s.coverage_energy < 0.5);

    /* a raw 6x saving does not buy back a broken near field: the bottom third
     * is already blind at 9.55 deg while global coverage is still 0.80 */
    ssr_stats(gate + 0.5, 60.0, 16.0/9.0, 400, &s);
    check("near_blind_while_global_high", s.coverage_near < 1e-9 && s.coverage_energy > 0.75);

    if (argc > 1 && strcmp(argv[1], "table") == 0) table();

    printf("all_ok=%d\n", failures == 0);
    return failures == 0 ? 0 : 1;
}
