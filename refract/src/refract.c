/* refract */
#include <math.h>
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#include <stdio.h>
#include <math.h>
static int failures=0;
static void check(const char*n,int ok){printf("%s=%d\n",n,ok?1:0);if(!ok)failures++;}

/* refract: snell with total internal reflection */
static int refract(double n1, double n2, double cos_i, double* cos_t) {
    if (!cos_t || n1 <= 0.0 || n2 <= 0.0 || cos_i < -1.0 || cos_i > 1.0) return -1;
    double eta = n1 / n2;
    double k = 1.0 - eta*eta*(1.0 - cos_i*cos_i);
    if (k < 0.0) { *cos_t = 0.0; return 1; }   /* total internal reflection */
    *cos_t = sqrt(k);
    return 0;
}
/* offset seen through a slab grows with depth and angle */
static double offset(double depth, double tan_i, double tan_t) {
    if (depth < 0.0) return -1.0;
    return depth * (tan_i - tan_t);
}
int main(void) {
    double ct = 0.0;
    check("air_to_water", refract(1.0, 1.33, 0.9, &ct) == 0);
    check("bends_toward", ct > 0.9);
    check("tir", refract(1.33, 1.0, 0.1, &ct) == 1);
    check("bad", refract(1.0, 1.33, 2.0, &ct) == -1);
    check("offset", offset(1.0, 0.5, 0.3) > 0.0);
    check("o_bad", offset(-1.0, 0.5, 0.3) < 0.0);

    printf("all_ok=%d\n", failures==0);
    return failures==0?0:1;
}
