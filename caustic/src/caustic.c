/* caustic */
#include <math.h>
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#include <stdio.h>
#include <math.h>
static int failures=0;
static void check(const char*n,int ok){printf("%s=%d\n",n,ok?1:0);if(!ok)failures++;}

/* caustic: focus from refraction over a height field */
static double curvature(double h_xx, double h_yy) {
    return h_xx + h_yy;
}
/* light concentrates where the surface is concave */
static double concentration(double k, double depth) {
    if (depth <= 0.0) return -1.0;
    double d = 1.0 + k * depth;
    if (fabs(d) < 1e-6) return 1e9;
    return 1.0 / d;
}
/* the caustic sheet folds where concentration goes negative */
static int folds(double k, double depth) { return (1.0 + k*depth) < 0.0 ? 1 : 0; }
int main(void) {
    check("curv", fabs(curvature(1.0, -1.0)) < 1e-9);
    check("flat", fabs(concentration(0.0, 2.0) - 1.0) < 1e-9);
    check("focus", concentration(-0.3, 2.0) > 1.0);   /* concave surface concentrates */
    check("spread", concentration(1.0, 2.0) < 1.0);
    check("fold", folds(-1.0, 2.0) == 1);
    check("no_fold", folds(1.0, 2.0) == 0);
    check("bad", concentration(0.0, 0.0) < 0.0);

    printf("all_ok=%d\n", failures==0);
    return failures==0?0:1;
}
