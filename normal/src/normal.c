/* normal */
#include <math.h>
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#include <stdio.h>
#include <math.h>
static int failures=0;
static void check(const char*n,int ok){printf("%s=%d\n",n,ok?1:0);if(!ok)failures++;}

/* normal: derive a water normal from two slopes */
static void normal_from(double dx, double dy, double* nx, double* ny, double* nz) {
    double len = sqrt(dx*dx + dy*dy + 1.0);
    *nx = -dx/len; *ny = -dy/len; *nz = 1.0/len;
}
/* amplitude controls how steep the slopes get */
static double slope(double amp, double freq, double phase) {
    return amp * freq * cos(phase);
}
int main(void) {
    double nx=0, ny=0, nz=0;
    normal_from(0,0,&nx,&ny,&nz);
    check("flat_up", fabs(nz - 1.0) < 1e-9);
    normal_from(1,0,&nx,&ny,&nz);
    check("tilt", nz < 1.0 && nx < 0.0);
    check("unit", fabs(nx*nx+ny*ny+nz*nz - 1.0) < 1e-9);
    check("slope_zero", fabs(slope(1.0, 1.0, M_PI/2)) < 1e-9);
    check("slope_max", fabs(slope(1.0, 2.0, 0.0) - 2.0) < 1e-9);

    printf("all_ok=%d\n", failures==0);
    return failures==0?0:1;
}
