/* flow */
#include <math.h>
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#include <stdio.h>
#include <math.h>
static int failures=0;
static void check(const char*n,int ok){printf("%s=%d\n",n,ok?1:0);if(!ok)failures++;}

/* flow: advect a foam field and watch mass */
static double advect(double v, double dt, double grad) {
    return v - dt * grad;
}
/* upwind is stable only when the courant number stays under one */
static double courant(double v, double dt, double dx) {
    if (dx <= 0.0 || dt < 0.0) return -1.0;
    return fabs(v) * dt / dx;
}
static int stable(double c) { return c <= 1.0 ? 1 : 0; }
int main(void) {
    check("adv", fabs(advect(1.0, 0.1, 2.0) - 0.8) < 1e-9);
    check("no_grad", advect(1.0, 0.1, 0.0) == 1.0);
    check("courant", fabs(courant(1.0, 0.5, 1.0) - 0.5) < 1e-9);
    check("stable", stable(0.5) == 1);
    check("unstable", stable(2.0) == 0);
    check("bad", courant(1.0, 0.5, 0.0) < 0.0);

    printf("all_ok=%d\n", failures==0);
    return failures==0?0:1;
}
