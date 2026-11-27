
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
    float amplitude;
    float wavelength;
    float speed;
    float steepness;      /* 0..1, sum over waves should stay < 1 */
} Gerstner;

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
        float a = w[i].steepness * w[i].amplitude;
        float s = sinf(phase), co = cosf(phase);
        px += a * w[i].dir_x * co;
        pz += a * w[i].dir_z * co;
        py += w[i].amplitude * s;
        /* normal of the displaced surface: dP/dx0 and dP/dz0 give, with
         * D=(dir_x,dir_z), T = D.k.A.cos(phase) in y and -D.D.Q.A.k.sin in xz.
         * Cross product yields n -= D.A.k.cos(phase), ny -= Q.A.k.sin(phase). */
        nx -= w[i].dir_x * w[i].amplitude * k * co;
        nz -= w[i].dir_z * w[i].amplitude * k * co;
        ny -= w[i].steepness * w[i].amplitude * k * s;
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

int main(void) {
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

    /* the returned normal must match the surface it displaces: compare against
     * finite differences of the displaced position over the domain. A mismatch
     * here means the lighting is computed for a surface that is not drawn. */
    int fd_ok = 1;
    const float h = 1e-3f;
    for (int i = 0; i <= 20 && fd_ok; i++) {
        for (int j = 0; j <= 20 && fd_ok; j++) {
            float x = (float)i * 0.5f, z = (float)j * 0.5f, t = 0.7f;
            V3 xa, xb, za, zb, q;
            gerstner_sum(w, 2, x - h, z, t, &xa, &q);
            gerstner_sum(w, 2, x + h, z, t, &xb, &q);
            gerstner_sum(w, 2, x, z - h, t, &za, &q);
            gerstner_sum(w, 2, x, z + h, t, &zb, &q);
            float tx[3] = { (xb.x - xa.x) / (2*h), (xb.y - xa.y) / (2*h), (xb.z - xa.z) / (2*h) };
            float tz[3] = { (zb.x - za.x) / (2*h), (zb.y - za.y) / (2*h), (zb.z - za.z) / (2*h) };
            float cx = tz[1]*tx[2] - tz[2]*tx[1];
            float cy = tz[2]*tx[0] - tz[0]*tx[2];
            float cz = tz[0]*tx[1] - tz[1]*tx[0];
            float cl = sqrtf(cx*cx + cy*cy + cz*cz);
            V3 rn, pn;
            gerstner_sum(w, 2, x, z, t, &pn, &rn);
            /* normal vs finite-difference normal (linearized Gerstner differs by
             * O((sum k a)^2) ~ 2 deg at this sea state; allow 4 deg) */
            float dot = (rn.x*cx + rn.y*cy + rn.z*cz) / cl;
            if (dot < cosf(4.0f * (float)M_PI / 180.0f)) fd_ok = 0;
        }
    }
    check("normal_matches_surface", fd_ok);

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

    printf("all_ok=%d\n", failures == 0);
    return failures == 0 ? 0 : 1;
}
