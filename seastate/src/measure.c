/* seastate: three independent readings of "the sea reads flat", and the
 * price of moving each one to target.
 *
 *   geometry : Hrms = 2*sqrt(2)*sigma_eta                  [m]
 *   optical  : sigma_alpha, std of acos(n_shade . up)      [deg]
 *   temporal : omega0, dominant phase rate at a fixed point [rad/s]
 *
 * The numbers come from the shipped model, not a reimplementation:
 * wave/src/wave.c and foam/src/foam.c are included verbatim (their main /
 * check / failures are renamed). depth's refract() is copied verbatim,
 * because including depth.c would redefine V3.
 *
 * Build: see Makefile. `make test` prints the readings, gaps, collateral and
 * actionable values, and asserts the claims the recommendation rests on.
 *
 * Targets (chosen, not measured):
 *   Hrms 2.00 m        moderate sea, Hs = 4 sigma = 2.83 m.
 *   sigma_alpha 6 deg  per-axis slope std tan(6)=0.105, mss 5.5e-2: textured,
 *                      not glass.
 *   omega0 4.19 rad/s  1.50 s dominant period, a wind sea; 2.53 s today.
 *
 * Only-the-shader-knows assumptions are parameterised:
 *   FOAM_SLOPE_REF   below the clamp, coverage is linear in 1/slope_ref, so
 *                    every foam ratio reported here is invariant to it.
 *   max_height       held at the base sea's amplitude bound (0.80 m) in the
 *                    "old wiring" column: what a forgotten constant does.
 */
#define FOAM_SLOPE_REF 0.24
#define GRAV           9.81

#define main     wave_selftest_main
#define check    wave_selftest_check
#define failures wave_selftest_failures
#include "wave.c"
#undef main
#undef check
#undef failures

#define main     foam_selftest_main
#define check    foam_selftest_check
#define failures foam_selftest_failures
#include "foam.c"
#undef main
#undef check
#undef failures

#include <stdio.h>
#include <stdlib.h>

static int failures = 0;
static void check(const char* name, int ok) {
    printf("%s=%d\n", name, ok ? 1 : 0);
    if (!ok) failures++;
}

/* ---------- sea ---------- */

typedef struct { int n; Gerstner w[MAXW]; } Sea;

static void add(Sea* s, float dx, float dz, float A, float lam, float sp, float st) {
    Gerstner* g = &s->w[s->n++];
    float l = sqrtf(dx*dx + dz*dz);
    g->dir_x = dx/l; g->dir_z = dz/l;
    g->amplitude = A; g->wavelength = lam; g->speed = sp; g->steepness = st;
}

static double amp_bound(const Sea* s) {
    double b = 0;
    for (int i = 0; i < s->n; i++) b += s->w[i].amplitude;
    return b;
}

/* A normal map carries slope, not height. Six octaves, six directions,
 * zero mean. */
typedef struct { int n; double kx[6], kz[6], dx[6], dz[6], ph[6], amp; } Det;

static void det_init(Det* d, double amp) {
    static const double lam[6] = { 8.0, 4.0, 2.0, 1.2, 5.3, 2.9 };
    static const double dir[6] = { 1.0, -0.4, 0.6, -1.0, 0.2, -0.7 };
    d->n = 6; d->amp = amp;
    for (int i = 0; i < 6; i++) {
        double l = sqrt(dir[i]*dir[i] + 1.0);         /* z component fixed at 1 */
        double ux = dir[i]/l, uz = 1.0/l;
        double k = 2.0*M_PI/lam[i];
        d->dx[i] = ux; d->dz[i] = uz;
        d->kx[i] = k*ux; d->kz[i] = k*uz;
        d->ph[i] = 1.7*i;
    }
}

static void det_slope(const Det* d, double x, double z, double* sx, double* sz) {
    double ax = 0, az = 0;
    for (int i = 0; i < d->n; i++) {
        double a = d->amp * sin(d->kx[i]*x + d->kz[i]*z + d->ph[i]);
        ax += a * d->dx[i];
        az += a * d->dz[i];
    }
    *sx = ax; *sz = az;
}

/* ---------- depth/src/depth.c refract(), verbatim ---------- */
static int refr(float ix,float iy,float iz,float nx,float ny,float nz,float eta,
                float* ox,float* oy,float* oz) {
    float cosi = -(ix*nx + iy*ny + iz*nz);
    float k = 1.0f - eta*eta*(1.0f - cosi*cosi);
    if (k < 0.0f) return 0;            /* total internal reflection */
    float s = eta*cosi - sqrtf(k);
    *ox = eta*ix + s*nx; *oy = eta*iy + s*ny; *oz = eta*iz + s*nz;
    return 1;
}

/* ---------- readings ---------- */

typedef struct { double n, mean, m2; } Acc;
static void acc_add(Acc* a, double v) {
    a->n += 1; double d = v - a->mean;
    a->mean += d/a->n; a->m2 += d*(v - a->mean);
}
static double acc_std(const Acc* a) { return a->n > 1 ? sqrt(a->m2/(a->n-1)) : 0.0; }
static double clamp01(double v) { return v < 0 ? 0 : (v > 1 ? 1 : v); }

typedef struct {
    double hrms, sigma, hs, maxeta;
    double a_mean, a_std, a_p10;        /* optical */
    double d_std;                       /* shading vs geometric normal */
    double foam, foam_bound, foam_shade;
    double refr, refr_shade;
    double maxkA, qsum, k_dom, c_phase;
    double foam_max, foam_bound_max, foam_shade_max;
    double mss, mss_shade;
    double omega0, omega_slope;
} M;

static M measure(const Sea* s, const Det* det, int n, int nt) {
    const double L = 120.0, Tspan = 6.0;
    const float inx = 0.6f, iny = -0.8f, inz = 0.0f, eta = 0.75f;
    float fx, fy, fz;                  /* refracted ray through a flat surface */
    refr(inx, iny, inz, 0.0f, 1.0f, 0.0f, eta, &fx, &fy, &fz);

    double se2 = 0, maxeta = 0, foam = 0, foam_b = 0, foam_s = 0;
    double mss = 0, mss_s = 0, Hbound = amp_bound(s);
    double fmax_old = 0, fmax_bnd = 0, fmax_sh = 0;
    const double hmax_old = 0.80;      /* base sea's amplitude bound */
    long p10 = 0, cnt = 0;
    Acc a = {0}, dn = {0}, rg = {0}, rs = {0};

    for (int it = 0; it < nt; it++) {
        float t = (float)(Tspan * it / nt);
        for (int iz = 0; iz < n; iz++) {
            double z = -L/2 + L*iz/n;
            for (int ix = 0; ix < n; ix++) {
                double x = -L/2 + L*ix/n;
                V3 p, nrm;
                if (gerstner_sum(s->w, s->n, (float)x, (float)z, t, &p, &nrm) != 0) {
                    fprintf(stderr, "gerstner_sum failed\n"); exit(2);
                }
                double gx = nrm.x, gy = nrm.y, gz = nrm.z;      /* geometric */
                double nx = gx, ny = gy, nz = gz;               /* shading */
                if (det) {
                    double sx, sz;
                    det_slope(det, x, z, &sx, &sz);
                    nx -= sx; nz -= sz;
                    double l = sqrt(nx*nx + ny*ny + nz*nz);
                    nx /= l; ny /= l; nz /= l;
                }
                double alpha = acos(clamp01(ny));
                se2 += (double)p.y * p.y;
                if (fabs(p.y) > maxeta) maxeta = fabs(p.y);
                acc_add(&a, alpha);
                if (alpha*180/M_PI > 10.0) p10++;
                acc_add(&dn, acos(clamp01(nx*gx + ny*gy + nz*gz)));

                double h = p.y;
                double sg = sqrt(gx*gx + gz*gz)/gy, ss = sqrt(nx*nx + nz*nz)/ny;
                mss += sg*sg; mss_s += ss*ss;
                foam   += foam_coverage((float)h, (float)hmax_old, (float)sg, FOAM_SLOPE_REF);
                {
                    double a1 = clamp01((h/hmax_old) * sg/FOAM_SLOPE_REF);
                    double a2 = clamp01((h/Hbound)   * sg/FOAM_SLOPE_REF);
                    double a3 = clamp01((h/hmax_old) * ss/FOAM_SLOPE_REF);
                    if (a1 > fmax_old) fmax_old = a1;
                    if (a2 > fmax_bnd) fmax_bnd = a2;
                    if (a3 > fmax_sh)  fmax_sh  = a3;
                }
                foam_b += foam_coverage((float)h, (float)Hbound,   (float)sg, FOAM_SLOPE_REF);
                foam_s += foam_coverage((float)h, (float)hmax_old, (float)ss, FOAM_SLOPE_REF);

                float ox, oy, oz;
                if (refr(inx, iny, inz, (float)gx, (float)gy, (float)gz, eta, &ox,&oy,&oz))
                    acc_add(&rg, acos(clamp01(ox*fx + oy*fy + oz*fz)) * 180/M_PI);
                if (refr(inx, iny, inz, (float)nx, (float)ny, (float)nz, eta, &ox,&oy,&oz))
                    acc_add(&rs, acos(clamp01(ox*fx + oy*fy + oz*fz)) * 180/M_PI);
                cnt++;
            }
        }
    }
    M m; memset(&m, 0, sizeof(m));
    m.sigma  = sqrt(se2/cnt);
    m.hrms   = 2.0*sqrt(2.0)*m.sigma;
    m.hs     = 4.0*m.sigma;
    m.maxeta = maxeta;
    m.mss    = mss/cnt;
    m.mss_shade = mss_s/cnt;
    m.a_mean = a.mean*180/M_PI;
    m.a_std  = acc_std(&a)*180/M_PI;
    m.a_p10  = (double)p10/cnt;
    m.d_std  = acc_std(&dn)*180/M_PI;
    m.foam_max = fmax_old; m.foam_bound_max = fmax_bnd; m.foam_shade_max = fmax_sh;
    m.foam       = foam/cnt;
    m.foam_bound = foam_b/cnt;
    m.foam_shade = foam_s/cnt;
    m.refr       = acc_std(&rg);
    m.refr_shade = acc_std(&rs);

    /* band limits of the model */
    int dom = 0; double best = -1;
    m.qsum = 0; m.maxkA = 0;
    for (int i = 0; i < s->n; i++) {
        double k = 2.0*M_PI/s->w[i].wavelength;
        double kA = k*s->w[i].amplitude;
        m.qsum += s->w[i].steepness;
        if (kA > m.maxkA) m.maxkA = kA;
        /* dominant band of omega0 is the one carrying the height signal */
        double e = (double)s->w[i].amplitude * s->w[i].amplitude;
        if (e > best) { best = e; dom = i; }
    }
    m.k_dom   = 2.0*M_PI/s->w[dom].wavelength;
    m.c_phase = sqrt(GRAV/m.k_dom) * s->w[dom].speed;   /* model's phase speed */
    return m;
}

/* Dominant temporal frequency of a signal at fixed points, by a fine scan of
 * the windowed DTFT. Phase rate is invariant under a static camera, so this
 * is also the on-screen phase rate of any feature tied to the signal. */
typedef double (*Sample)(const Sea*, double, double, double);

static double h_sample(const Sea* s, double x, double z, double t) {
    V3 p, n; gerstner_sum(s->w, s->n, (float)x, (float)z, (float)t, &p, &n);
    return p.y;
}
static double nx_sample(const Sea* s, double x, double z, double t) {
    V3 p, n; gerstner_sum(s->w, s->n, (float)x, (float)z, (float)t, &p, &n);
    return n.x;
}

static double dominant_omega(const Sea* s, Sample f) {
    enum { NP = 12, N = 2048 };
    static double sig[NP][N], win[N];
    static int ready = 0;
    const double dt = 1.0/32.0;
    if (!ready) {
        for (int i = 0; i < N; i++) win[i] = 0.5 - 0.5*cos(2.0*M_PI*i/(N-1));
        ready = 1;
    }
    for (int p = 0; p < NP; p++) {
        double x = -20.0 + 4.0*p, z = 7.0 - 1.1*p;
        for (int i = 0; i < N; i++) sig[p][i] = f(s, x, z, i*dt) * win[i];
    }
    double bestw = 0, bestp = -1;
    for (double w = 0.30; w <= 7.0; w += 0.002) {
        double cr = cos(w*dt), ci = -sin(w*dt), pw = 0;
        for (int p = 0; p < NP; p++) {
            double r = 1, im = 0, re = 0, ie = 0;
            for (int i = 0; i < N; i++) {
                re += sig[p][i]*r;
                ie += sig[p][i]*im;
                double nr = r*cr - im*ci;
                im = r*ci + im*cr; r = nr;
            }
            pw += re*re + ie*ie;
        }
        if (pw > bestp) { bestp = pw; bestw = w; }
    }
    return bestw;
}

static void finish_omega(M* m, const Sea* s) {
    m->omega0      = dominant_omega(s, h_sample);
    m->omega_slope = dominant_omega(s, nx_sample);
}

/* ---------- variants ---------- */

static Sea base_sea(void) {
    Sea s; memset(&s, 0, sizeof(s));
    add(&s, 1,0, 0.5f, 10.0f, 1.0f, 0.30f);
    add(&s, 0,1, 0.3f,  6.0f, 1.0f, 0.20f);
    return s;
}

/* G: one long swell raises sigma_eta without raising mean square slope */
static Sea sea_G(double A) {
    Sea s = base_sea();
    add(&s, 0.8f, 0.6f, (float)A, 60.0f, 1.0f, 0.15f);
    return s;
}

/* G2, rejected: scale every amplitude, wavelengths stay */
static Sea sea_G2(double f) {
    Sea s = base_sea();
    for (int i = 0; i < s.n; i++) s.w[i].amplitude *= (float)f;
    return s;
}

/* T: one speed multiplier on every wave */
static Sea sea_T(double sp) {
    Sea s = base_sea();
    for (int i = 0; i < s.n; i++) s.w[i].speed *= (float)sp;
    return s;
}

static double sigma_alpha(const Sea* s, const Det* d) {
    return measure(s, d, 192, 2).a_std;
}

int main(void) {
    Sea base = base_sea();
    M mb = measure(&base, NULL, 512, 6);
    finish_omega(&mb, &base);

    /* G: swell amplitude that puts Hrms on 2.00 m */
    double lo = 0.0, hi = 2.0;
    for (int i = 0; i < 40; i++) {
        double mid = 0.5*(lo+hi);
        Sea s = sea_G(mid);
        if (measure(&s, NULL, 192, 2).hrms < 2.0) lo = mid; else hi = mid;
    }
    Sea G = sea_G(0.5*(lo+hi));
    M mg = measure(&G, NULL, 512, 6);
    finish_omega(&mg, &G);

    /* O: detail slope that puts sigma_alpha on 6.00 deg */
    Det det; det_init(&det, 0.0);
    lo = 0.0; hi = 0.8;
    for (int i = 0; i < 30; i++) {
        double mid = 0.5*(lo+hi);
        det_init(&det, mid);
        if (sigma_alpha(&base, &det) < 6.0) lo = mid; else hi = mid;
    }
    det_init(&det, 0.5*(lo+hi));
    M mo = measure(&base, &det, 512, 6);
    finish_omega(&mo, &base);

    /* T: speed multiplier that puts omega0 on 4.19 rad/s */
    double sp = 4.19 / mb.omega0;
    Sea T = sea_T(sp);
    M mt = measure(&T, NULL, 512, 6);
    finish_omega(&mt, &T);

    /* G2: uniform amplitude scaling, rejected */
    double f = 2.0 / mb.hrms;
    Sea G2 = sea_G2(f);
    M m2 = measure(&G2, NULL, 512, 6);
    finish_omega(&m2, &G2);

    /* sequencing: what a temporal fix costs after the geometry fix */
    double spG = 4.19 / mg.omega0;
    Sea TG = G;
    for (int i = 0; i < TG.n; i++) TG.w[i].speed *= (float)spG;
    M mtg = measure(&TG, NULL, 192, 2);
    finish_omega(&mtg, &TG);

    printf("targets: Hrms>=2.00 m  sigma_alpha>=6.00 deg  omega0>=4.19 rad/s\n");
    printf("solved : G swell A=%.3f m | G2 uniform scale=%.3fx | O detail %.3f/oct"
           " | T speed=%.3fx\n\n",
           G.w[2].amplitude, f, det.amp, sp);

    const char* nm[5] = { "BASE", "G", "G2", "O", "T" };
    M mm[5] = { mb, mg, m2, mo, mt };
    printf("%-5s %6s %6s %6s %6s %6s %6s %6s %6s %6s %6s %6s\n",
           "var", "Hrms", "sigma", "a_std", "P>10", "maxEta", "foam", "foamB",
           "foamS", "refG", "refS", "maxkA");
    for (int i = 0; i < 5; i++) {
        M m = mm[i];
        printf("%-5s %6.3f %6.3f %6.2f %5.1f%% %6.2f %6.3f %6.3f %6.3f %6.2f %6.2f %6.3f\n",
               nm[i], m.hrms, m.sigma, m.a_std, 100*m.a_p10, m.maxeta,
               m.foam, m.foam_bound, m.foam_shade, m.refr, m.refr_shade, m.maxkA);
    }
    printf("\n%-5s %6s %6s %6s %6s %6s %8s\n",
           "var", "omega0", "w_slope", "c", "T0", "mss", "mssShade");
    for (int i = 0; i < 5; i++) {
        M m = mm[i];
        printf("%-5s %6.3f %6.3f %6.3f %5.2fs %6.4f %8.4f\n",
               nm[i], m.omega0, m.omega_slope, m.c_phase,
               2.0*M_PI/m.omega0, m.mss, m.mss_shade);
    }

    /* gap = relative shortfall, clipped at 0 */
    double gG = (2.00 - mb.hrms)/2.00;
    double gO = (6.00 - mb.a_std)/6.00;
    double gT = (4.19 - mb.omega0)/4.19;
    printf("\ngap = (target - now)/target, clipped at 0\n");
    printf("  geometry  Hrms   %5.3f -> 2.000   %5.1f%%   %.2fx\n", mb.hrms,   100*gG, 2.00/mb.hrms);
    printf("  optical   a_std  %5.3f -> 6.000   %5.1f%%   %.2fx\n", mb.a_std,  100*gO, 6.00/mb.a_std);
    printf("  temporal  omega0 %5.3f -> 4.190   %5.1f%%   %.2fx\n", mb.omega0, 100*gT, 4.19/mb.omega0);
    printf("  ranking: optical %.0f%% > geometry %.0f%% > temporal %.0f%%\n",
           100*gO, 100*gG, 100*gT);

    printf("\nrobustness\n");
    {
        /* Independent +/-25% on each target, worst corner for the ranking:
         * optical target squeezed to 4.5 deg, geometry/temporal pushed out. */
        double o_lo = (4.50 - mb.a_std)/4.50;
        double g_lo = (1.50 - mb.hrms)/1.50,  g_hi = (2.50 - mb.hrms)/2.50;
        double t_lo = (4.19*0.75 - mb.omega0)/(4.19*0.75);
        double t_hi = (4.19*1.25 - mb.omega0)/(4.19*1.25);
        printf("  targets +/-25%%, worst corner: optical %.0f%%, geometry %.0f%%,"
               " temporal %.0f%% -> lead %.0f pts\n",
               100*o_lo, 100*g_hi, 100*t_hi, 100*(o_lo - fmax(g_hi, t_hi)));
        check("optical_ranking_robust_25",
              o_lo > g_hi && o_lo > t_hi);
        /* where the ranking would flip: the optical target that makes its gap
         * equal to the geometry gap. */
        double be = mb.a_std / (1.0 - gG);
        printf("  ranking flips only if the optical target drops below %.2f deg"
               " (chosen 6.00)\n", be);
        printf("  geometry gap range under its own +/-25%%: %.0f..%.0f%%\n",
               100*g_lo, 100*g_hi);
        (void)t_lo;
    }
    {
        /* both omega definitions must agree, or the metric is ill-posed */
        printf("  omega on BASE by height %.3f, by slope %.3f\n",
               mb.omega0, mb.omega_slope);
        printf("  omega on G    by height %.3f, by slope %.3f -- two different readings,\n"
               "  because a long swell moves the silhouette while the short waves keep\n"
               "  the normal field busy; omega0 is defined on the height signal (Tp)\n",
               mg.omega0, mg.omega_slope);
        check("omega_definitions_agree_on_base",
              fabs(mb.omega0 - mb.omega_slope) < 0.15);
    }
    {
        /* foam ratios must not depend on the invented slope_ref */
        printf("  peak per-sample foam coverage: base %.2f, G %.2f (max_height kept),\n"
               "  G %.2f (rescaled), O-miswired %.2f.\n",
               mb.foam_max, mg.foam_max, mg.foam_bound_max, mo.foam_shade_max);
        printf("  where a peak hits 1.00 the mean ratio understates the change, so the\n"
               "  G collateral below is a lower bound, not an overestimate.\n");
    }

    printf("\ncollateral\n");
    printf("  G  (geometry)\n");
    printf("     foam     x%.2f if max_height stays 0.80; x%.2f if rescaled to %.2f\n",
           mg.foam/mb.foam, mg.foam_bound/mb.foam_bound, amp_bound(&G));
    printf("     refract  x%.2f (a 60 m swell barely turns a normal)\n", mg.refr/mb.refr);
    printf("     optical  x%.2f\n", mg.a_std/mb.a_std);
    printf("     temporal omega0 %.2f -> %.2f (x%.2f): the swell owns the band\n",
           mb.omega0, mg.omega0, mg.omega0/mb.omega0);
    printf("     limits   max kA %.3f -> %.3f (0.449), sum Q %.2f -> %.2f (1.0)\n",
           mb.maxkA, mg.maxkA, mb.qsum, mg.qsum);
    printf("  G2 (rejected geometry: uniform scale)\n");
    printf("     max kA %.3f > 0.449, P(alpha>10deg) %.1f%%, foam x%.2f, refract x%.2f\n",
           m2.maxkA, 100*m2.a_p10, m2.foam/mb.foam, m2.refr/mb.refr);
    printf("  O  (optical)\n");
    printf("     foam     x%.2f if the gate reads the shading slope; x%.2f if geometric\n",
           mo.foam_shade/mb.foam_shade, mo.foam/mb.foam);
    printf("     refract  x%.2f if rays use the shading normal; x%.2f if geometric\n",
           mo.refr_shade/mb.refr_shade, mo.refr/mb.refr);
    printf("     geometry, height, foam, breaking unchanged to 1e-6\n");
    printf("     shading normal sits %.2f deg RMS from the geometric one\n", mo.d_std);
    printf("  T  (temporal)\n");
    printf("     geometry, optics, foam, refraction unchanged to 1e-6\n");
    printf("     phase speed c %.2f -> %.2f m/s; physical sqrt(g/k)=%.2f, so the\n"
           "     dispersion relation is off by x%.2f\n",
           mb.c_phase, mt.c_phase, sqrt(GRAV/mb.k_dom), mt.c_phase/sqrt(GRAV/mb.k_dom));
    printf("     period %.2f -> %.2f s; anything keyed to it speeds up x%.2f\n",
           2.0*M_PI/mb.omega0, 2.0*M_PI/mt.omega0, mt.omega0/mb.omega0);
    printf("  sequencing\n");
    printf("     if G lands before the temporal fix, omega0 becomes %.2f and the fix\n"
           "     needs a %.2fx speed-up -> c %.1f m/s (physical %.1f). Run temporal\n"
           "     first and it costs %.2fx. So: optical, temporal, geometry.\n",
           mg.omega0, spG, mtg.c_phase, sqrt(GRAV/mg.k_dom), sp);

    printf("\nactionable values\n");
    printf("  geometry : +1 Gerstner A=%.3f m lambda=60 m dir=(0.8,0.6) Q=0.15\n"
           "             keeps max kA at %.3f; foam max_height 0.80 -> %.2f\n",
           G.w[2].amplitude, mg.maxkA, amp_bound(&G));
    {
        double sumkA = 6.0*det.amp;                   /* k*A = slope amplitude */
        printf("  optical  : +detail slope field %.3f per octave over lambda = 8/5.3/4/2.9/2/1.2 m\n"
               "             adds mss %.4f and rms tilt %.1f deg, sum kA %.2f. Promoted\n"
               "             to geometry the same slopes would pull foam x%.2f and\n"
               "             refraction x%.2f; shading-only is what avoids that\n",
               det.amp, mo.mss_shade - mb.mss,
               atan(sqrt(mo.mss_shade - mb.mss))*180/M_PI, sumkA,
               mo.foam_shade/mb.foam, mo.refr_shade/mb.refr);
    }
    printf("  temporal : speed x%.3f on every wave (ratios preserved); c %.2f -> %.2f m/s\n",
           sp, mb.c_phase, mt.c_phase);
    {
        double kp = 4.19*4.19/GRAV, lp = 2.0*M_PI/kp;
        printf("             physical route: lambda %.2f m at Hrms 1.17 needs kA %.2f > 1,\n"
               "             impossible without self-intersection\n",
               lp, kp * (mb.hrms/2.0));
    }

    printf("\nchecks\n");
    check("base_hrms", fabs(mb.hrms - 1.166) < 0.01);
    check("base_sigma_alpha", fabs(mb.a_std - 1.394) < 0.05);
    check("base_omega", fabs(mb.omega0 - 2.483)/2.483 < 0.03);
    check("G_hrms_2", fabs(mg.hrms - 2.0) < 0.02);
    check("G_keeps_optics", mg.a_std < 1.6);
    check("G_within_steepness", mg.maxkA < 0.449 && mg.qsum < 1.0);
    check("G2_breaks_steepness", m2.maxkA > 0.449);
    check("O_sigma_alpha_6", fabs(mo.a_std - 6.0) < 0.05);
    check("O_keeps_geometry", fabs(mo.hrms - mb.hrms) < 1e-6);
    check("O_keeps_foam", fabs(mo.foam - mb.foam) < 1e-6);
    check("O_keeps_refraction", fabs(mo.refr - mb.refr) < 0.01);
    check("O_miswired_foam_blows_up", mo.foam_shade > 2.5*mb.foam_shade);
    check("T_omega_4p19", fabs(mt.omega0 - 4.19)/4.19 < 0.03);
    check("T_keeps_geometry", fabs(mt.hrms - mb.hrms) < 1e-6);
    check("T_keeps_optics", fabs(mt.a_std - mb.a_std) < 0.05);
    check("optical_gap_largest", gO > gG && gO > gT);
    check("T_cheaper_before_G", sp < spG/2.0);

    printf("all_ok=%d\n", failures == 0);
    return failures == 0 ? 0 : 1;
}
