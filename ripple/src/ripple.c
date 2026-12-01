/* ripple */
#include <math.h>
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#include <stdio.h>
#include <math.h>
static int failures=0;
static void check(const char*n,int ok){printf("%s=%d\n",n,ok?1:0);if(!ok)failures++;}

/* ripple: wave speed from depth (shallow water is slower) */
static double speed(double g, double depth) {
    if (g <= 0.0 || depth < 0.0) return -1.0;
    return sqrt(g * depth);
}
/* the wavelength seen from above is shortened by the view angle */
static double apparent(double wavelength, double cos_view) {
    if (wavelength <= 0.0 || cos_view <= 0.0) return -1.0;
    return wavelength * cos_view;
}
int main(void) {
    check("speed", fabs(speed(9.8, 1.0) - 3.1305) < 1e-3);
    check("deeper_faster", speed(9.8, 4.0) > speed(9.8, 1.0));
    check("zero", speed(9.8, 0.0) == 0.0);
    check("bad", speed(9.8, -1.0) < 0.0);
    check("apparent", fabs(apparent(2.0, 0.5) - 1.0) < 1e-9);
    check("a_bad", apparent(2.0, 0.0) < 0.0);

    printf("all_ok=%d\n", failures==0);
    return failures==0?0:1;
}
