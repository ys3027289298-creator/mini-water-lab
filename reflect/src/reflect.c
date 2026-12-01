/* reflect */
#include <math.h>
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#include <stdio.h>
#include <math.h>
static int failures=0;
static void check(const char*n,int ok){printf("%s=%d\n",n,ok?1:0);if(!ok)failures++;}

/* reflect: fresnel split between reflection and refraction */
static double fresnel(double n1, double n2, double cos_i) {
    if (n1 <= 0.0 || n2 <= 0.0 || cos_i < 0.0) return -1.0;
    double eta = n1/n2;
    double s2 = eta*eta*(1.0 - cos_i*cos_i);
    if (s2 > 1.0) return 1.0;
    double cos_t = sqrt(1.0 - s2);
    double rs = (n1*cos_i - n2*cos_t) / (n1*cos_i + n2*cos_t);
    double rp = (n2*cos_i - n1*cos_t) / (n2*cos_i + n1*cos_t);
    return (rs*rs + rp*rp) * 0.5;
}
int main(void) {
    check("head_on", fresnel(1.0, 1.33, 1.0) < 0.05);
    check("grazing", fresnel(1.0, 1.33, 0.05) > 0.5);
    check("tir", fresnel(1.33, 1.0, 0.01) > 0.99);
    check("bad", fresnel(0.0, 1.33, 0.5) < 0.0);
    check("monotone", fresnel(1.0,1.33,0.2) > fresnel(1.0,1.33,0.8));

    printf("all_ok=%d\n", failures==0);
    return failures==0?0:1;
}
