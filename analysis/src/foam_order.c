/*
 * foam_order.c
 *
 * Per-frame water pipeline ordering analysis, driven by the exact formulas
 * in wave/src/wave.c (Gerstner sum, code's simplified normal) and
 * foam/src/foam.c (coverage = clamp(h * s), decay).
 *
 * Questions answered by the numbers below:
 *   1. displacement-based foam vs normal-based foam: coverage difference,
 *      measured against one 8-bit quantization level q = 1/255.
 *   2. one-frame lag (foam pass reads frame n-1 wave state): error per wind
 *      regime / frame rate, against the same q.
 *
 * Build: gcc -O2 -std=c11 -Wall -Wextra foam_order.c -o foam_order -lm
 */
#include <stdio.h>
#include <math.h>

#define M_PI 3.14159265358979f
#define G 9.81f
#define NW 2
#define NGRID 256            /* per axis, domain 20m x 20m */
#define DOMAIN 20.0f
#define NFRAMES 120
#define QLEVEL (1.0f / 255.0f)

typedef struct { float dx, dz, amp, lambda, speed, steep; } Wave;

typedef struct {
    float H;        /* crest height                       (step 2 output) */
    float dHdx;     /* height-field slope components      (step 2 output) */
    float dHdz;
    float nx, nz;   /* code normal, ny = 1 pre-normalize  (step 3 output) */
} Surf;

static void eval_surface(const Wave* w, float x, float z, float t, Surf* s) {
    float H = 0, dHdx = 0, dHdz = 0, nx = 0, nz = 0;
    for (int i = 0; i < NW; i++) {
        float k = 2.0f * M_PI / w[i].lambda;
        float c = sqrtf(G / k);
        float d = w[i].dx * x + w[i].dz * z;
        float phi = k * d - k * c * w[i].speed * t;
        float a = w[i].steep * w[i].amp;       /* Gerstner horiz. amplitude */
        float si = sinf(phi), co = cosf(phi);
        H += w[i].amp * si;                                   /* wave.c py  */
        dHdx += w[i].amp * k * w[i].dx * co;  /* analytic dH/dx at grid pt */
        dHdz += w[i].amp * k * w[i].dz * co;
        nx -= w[i].dx * k * a * si;                          /* wave.c nx  */
        nz -= w[i].dz * k * a * si;
    }
    s->H = H; s->dHdx = dHdx; s->dHdz = dHdz; s->nx = nx; s->nz = nz;
}

static float clamp01(float v) { return v < 0 ? 0 : (v > 1 ? 1 : v); }

/* foam_coverage from foam/src/foam.c, h = max(H/Hmax,0), c = clamp(h*s/ref) */
static float coverage(const Surf* s, float Hmax, int use_normal,
                      float slope_ref) {
    float h = s->H / Hmax;
    if (h < 0) h = 0;
    float slope = use_normal ? hypotf(s->nx, s->nz)      /* tan tilt, ny=1 */
                             : hypotf(s->dHdx, s->dHdz); /* height slope  */
    float sr = slope / slope_ref;
    if (sr < 0) sr = 0;
    return clamp01(h * sr);
}

typedef struct {
    double mean_d, mean_n, mad, rms, maxd;
    double frac_over_q, flip_frac;
} StaticMetrics;

typedef struct {
    double lag_d, lag_n;           /* mean |c(t) - c(t-dt)| */
    double frac_d_over_q, frac_n_over_q;
} LagMetrics;

static void run_scenario(const char* name, const Wave* base,
                         float amp_mul, float dt, int verbose) {
    Wave w[NW];
    for (int i = 0; i < NW; i++) w[i] = base[i], w[i].amp *= amp_mul;

    float Hmax = 0, ref_common = 0;
    for (int i = 0; i < NW; i++) {
        float k = 2.0f * M_PI / w[i].lambda;
        Hmax += w[i].amp;
        ref_common += w[i].amp * k;          /* max aligned height slope */
    }

    long npts = 0;
    double sum_d = 0, sum_n = 0, sum_ad = 0, sum_sq = 0, maxd = 0;
    long over_q = 0, flips = 0;

    /* calibration B: 99th-percentile references, collected first */
    enum { NB = 4096 };
    float buf_d[NB], buf_n[NB];
    int nb = 0;
    for (int f = 0; f < NFRAMES && nb < NB; f++) {
        float t = f * dt;
        for (int ix = 0; ix < NGRID && nb < NB; ix += 7)
            for (int iz = 0; iz < NGRID && nb < NB; iz += 7) {
                Surf s;
                eval_surface(w, ix * DOMAIN / NGRID, iz * DOMAIN / NGRID,
                             t, &s);
                buf_d[nb] = hypotf(s.dHdx, s.dHdz);
                buf_n[nb] = hypotf(s.nx, s.nz);
                nb++;
            }
    }
    /* simple rank via insertion-free selection: sort small buffers */
    for (int i = 1; i < nb; i++)
        for (int j = i; j > 0 && buf_d[j-1] > buf_d[j]; j--) {
            float tmp = buf_d[j]; buf_d[j] = buf_d[j-1]; buf_d[j-1] = tmp;
        }
    for (int i = 1; i < nb; i++)
        for (int j = i; j > 0 && buf_n[j-1] > buf_n[j]; j--) {
            float tmp = buf_n[j]; buf_n[j] = buf_n[j-1]; buf_n[j-1] = tmp;
        }
    float ref_d99 = buf_d[(int)(0.99f * nb)];
    float ref_n99 = buf_n[(int)(0.99f * nb)];

    double sum_ad_cal = 0; long over_q_cal = 0;

    /* lag accumulators: frame n vs frame n-1 at the same grid point */
    double lag_d = 0, lag_n = 0;
    long lag_frac_d = 0, lag_frac_n = 0, lag_npts = 0;

    for (int f = 0; f < NFRAMES; f++) {
        float t = f * dt;
        for (int ix = 0; ix < NGRID; ix++) {
            for (int iz = 0; iz < NGRID; iz++) {
                Surf s, sp;
                eval_surface(w, ix * DOMAIN / NGRID,
                             iz * DOMAIN / NGRID, t, &s);
                float cd = coverage(&s, Hmax, 0, ref_common);
                float cn = coverage(&s, Hmax, 1, ref_common);
                float cd2 = coverage(&s, Hmax, 0, ref_d99);
                float cn2 = coverage(&s, Hmax, 1, ref_n99);

                sum_d += cd; sum_n += cn;
                float ad = fabsf(cd - cn);
                sum_ad += ad; sum_sq += ad * ad;
                if (ad > maxd) maxd = ad;
                if (ad > QLEVEL) over_q++;
                if ((cd > QLEVEL) != (cn > QLEVEL)) flips++;

                float ad2 = fabsf(cd2 - cn2);
                sum_ad_cal += ad2;
                if (ad2 > QLEVEL) over_q_cal++;
                npts++;

                if (f > 0) {
                    eval_surface(w, ix * DOMAIN / NGRID,
                                 iz * DOMAIN / NGRID, t - dt, &sp);
                    float pd = coverage(&sp, Hmax, 0, ref_common);
                    float pn = coverage(&sp, Hmax, 1, ref_common);
                    float ed = fabsf(cd - pd), en = fabsf(cn - pn);
                    lag_d += ed; lag_n += en;
                    if (ed > QLEVEL) lag_frac_d++;
                    if (en > QLEVEL) lag_frac_n++;
                    lag_npts++;
                }
            }
        }
    }

    /* phase propagation per frame */
    float k0 = 2.0f * M_PI / w[0].lambda, k1 = 2.0f * M_PI / w[1].lambda;
    float v0 = sqrtf(G / k0) * w[0].speed;
    float v1 = sqrtf(G / k1) * w[1].speed;
    float texel = DOMAIN / NGRID;

    if (verbose) printf("==== %s (amp x%.2f, speed x%.0f, dt=1/%d) ====\n",
                        name, amp_mul, base[0].speed,
                        (int)(0.5f + 1.0f / dt));
    if (verbose) {
        printf("  Hmax=%.3f  common slope_ref=%.4f  | 99pct refs: sd=%.4f "
               "sn=%.4f\n", Hmax, ref_common, ref_d99, ref_n99);
        printf("  crest travel/frame: w0 %.4f m (%.2f%% lambda, %.2f texel), "
               "w1 %.4f m (%.2f%% lambda)\n",
               v0 * dt, 100 * v0 * dt / w[0].lambda, v0 * dt / texel,
               v1 * dt, 100 * v1 * dt / w[1].lambda);
        printf("  phase shift/frame:   dphi0=%.4f rad  dphi1=%.4f rad\n",
               k0 * v0 * dt, k1 * v1 * dt);
        printf("  -- static: displacement-based vs normal-based foam --\n");
        printf("  mean coverage  disp=%.5f  normal=%.5f\n",
               sum_d / npts, sum_n / npts);
        printf("  mean |delta c| = %.5f   rms=%.5f   max=%.5f   "
               "(q=1/255=%.5f)\n", sum_ad / npts, sqrt(sum_sq / npts),
               maxd, QLEVEL);
        printf("  fraction |delta|>q = %.4f   foam-on flip fraction=%.4f\n",
               (double)over_q / npts, (double)flips / npts);
        printf("  [own 99pct calibration] mean |delta c|=%.5f  "
               "fraction>q=%.4f\n", sum_ad_cal / npts,
               (double)over_q_cal / npts);
        printf("  -- one-frame lag: c(t) vs c(t-dt) at same point --\n");
        printf("  mean lag error  disp=%.5f  normal=%.5f\n",
               lag_d / lag_npts, lag_n / lag_npts);
        printf("  fraction lag>q  disp=%.4f  normal=%.4f\n",
               (double)lag_frac_d / lag_npts,
               (double)lag_frac_n / lag_npts);
        printf("  verdict: formulation delta %s q -> %s reorder; "
               "lag(disp) %s q -> lag %s\n\n",
               sum_ad / npts > QLEVEL ? ">" : "<=",
               sum_ad / npts > QLEVEL ? "MUST" : "need not",
               lag_d / lag_npts > QLEVEL ? ">" : "<=",
               lag_d / lag_npts > QLEVEL ? "VISIBLE" : "invisible");
    }
    fflush(stdout);
}

int main(void) {
    /* wave.c main() parameters */
    Wave base[NW] = {
        {1, 0, 0.5f, 10.0f, 1.0f, 0.3f},
        {0, 1, 0.3f,  6.0f, 1.0f, 0.2f},
    };

    /* analytic single-wave check of phase relationship */
    float A = 0.5f, Q = 0.3f, k = 2.0f * M_PI / 10.0f;
    float sd_crest = A * k * fabsf(cosf(M_PI / 2));      /* height slope at crest */
    float sn_crest = Q * A * k * fabsf(sinf(M_PI / 2));  /* normal tilt at crest */
    printf("single-wave (A=%.2f,Q=%.1f): at crest phi=pi/2 -> "
           "height slope=%.4f, normal tilt=%.4f\n", A, Q, sd_crest, sn_crest);
    float phi_flank = 0;
    printf("single-wave: at zero-crossing phi=0 -> height slope=%.4f, "
           "normal tilt=%.4f\n", A * k * fabsf(cosf(phi_flank)),
           Q * A * k * fabsf(sinf(phi_flank)));
    printf("mean coverage ratio cn/cd (analytic, single wave) = "
           "Q*pi/2 = %.4f\n\n", Q * M_PI / 2);

    run_scenario("calm  @60fps", base, 1.0f, 1.0f / 60, 1);

    Wave windy[NW];
    for (int i = 0; i < NW; i++) windy[i] = base[i], windy[i].speed *= 4.0f;
    run_scenario("windy @60fps", windy, 2.5f, 1.0f / 60, 1);
    run_scenario("windy @30fps", windy, 2.5f, 1.0f / 30, 1);

    /* invariance check: steady-state formulation delta must not depend on
       amplitude scaling (formula inputs are normalized) */
    run_scenario("calm  @60fps amp x2.5 (invariance check)", base,
                 2.5f, 1.0f / 60, 1);
    return 0;
}
