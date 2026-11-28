#!/usr/bin/env python3
"""Regenerate wave/doc/error-data.json.

The certified bound and the leading coefficient mirror
gerstner_fd_bound_deg / gerstner_fd_leading_coeff in wave/src/wave.c.
`make test` checks the C implementation against the same properties.

Usage:  python3 wave/doc/gen_error_data.py
"""
import json
import math
import os

G = 9.81

# Test wave set: same one as wave.c's self-test.
W = [(1.0, 0.0, 0.5, 10.0, 0.3),
     (0.0, 1.0, 0.3,  6.0, 0.2)]


def kof(lam):
    return 2.0 * math.pi / lam


def sinc(u):
    return 1.0 if abs(u) < 1e-15 else math.sin(u) / u


def constants():
    r = lambda Q: math.sqrt(1.0 + Q * Q)
    Sx = sum(Q*A*kof(l)*dx*dx for dx, _, A, l, Q in W)
    Sz = sum(Q*A*kof(l)*dz*dz for _, dz, A, l, Q in W)
    P = sum(Q*A*kof(l)*abs(dx*dz) for dx, dz, A, l, Q in W)
    m = (1.0 - Sx)*(1.0 - Sz) - P*P
    U = 1.0 + sum(A*kof(l)*abs(dz)*r(Q) for _, dz, A, l, Q in W)
    V = 1.0 + sum(A*kof(l)*abs(dx)*r(Q) for dx, _, A, l, Q in W)
    Kx = sum(A*kof(l)**3*abs(dx)**3*r(Q) for dx, _, A, l, Q in W)
    Kz = sum(A*kof(l)**3*abs(dz)**3*r(Q) for _, dz, A, l, Q in W)
    C = (U*Kx + V*Kz) / (6.0*m)
    return dict(Sx=Sx, Sz=Sz, P=P, m=m, U=U, V=V, Kx=Kx, Kz=Kz, C=C)


K = constants()


def D(h):
    r = lambda Q: math.sqrt(1.0 + Q*Q)
    dx = sum(A*kof(l)*abs(Dx)*r(Q)*abs(1.0 - sinc(kof(l)*Dx*h)) for Dx, _, A, l, Q in W)
    dz = sum(A*kof(l)*abs(Dz)*r(Q)*abs(1.0 - sinc(kof(l)*Dz*h)) for _, Dz, A, l, Q in W)
    return K['U']*dx + K['V']*dz + dx*dz


def bound(h):
    d = D(h)
    if d >= 0.5*K['m']:
        return None
    return math.degrees(math.atan(d / (K['m'] - d)))


def h_max(tol):
    lam_min = min(l for _, _, _, l, _ in W)
    lo, hi = 0.0, lam_min/2.0
    if bound(hi) is not None and bound(hi) <= tol:
        return hi
    for _ in range(200):
        mid = 0.5*(lo + hi)
        b = bound(mid)
        if b is not None and b <= tol:
            lo = mid
        else:
            hi = mid
    return lo


# --- measured worst case over a grid, for the "bound is conservative" table ---
def tangents(W_, x, z, t):
    tx = [1.0, 0.0, 0.0]
    tz = [0.0, 0.0, 1.0]
    for dx, dz, A, lam, Q in W_:
        k = kof(lam); c = math.sqrt(G/k); a = Q*A
        ph = k*(dx*x + dz*z) - k*c*t
        s, co = math.sin(ph), math.cos(ph)
        tx[0] += -a*k*dx*dx*s; tx[1] += A*k*dx*co; tx[2] += -a*k*dx*dz*s
        tz[0] += -a*k*dx*dz*s; tz[1] += A*k*dz*co; tz[2] += -a*k*dz*dz*s
    return tx, tz


def cross(a, b):
    return [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]]


def unit(v):
    n = math.sqrt(sum(c*c for c in v))
    return [c/n for c in v]


def analytic_normal(x, z, t):
    tx, tz = tangents(W, x, z, t)
    return unit(cross(tz, tx))


def point(x, z, t):
    px, py, pz = x, 0.0, z
    for dx, dz, A, lam, Q in W:
        k = kof(lam); c = math.sqrt(G/k); a = Q*A
        ph = k*(dx*x + dz*z) - k*c*t
        px += a*dx*math.cos(ph); pz += a*dz*math.cos(ph); py += A*math.sin(ph)
    return [px, py, pz]


def fd_normal(x, z, t, h):
    tx = [(point(x+h, z, t)[i]-point(x-h, z, t)[i])/(2*h) for i in range(3)]
    tz = [(point(x, z+h, t)[i]-point(x, z-h, t)[i])/(2*h) for i in range(3)]
    n = unit(cross(tz, tx))
    return [-c for c in n] if n[1] < 0 else n


def angle(a, b):
    return math.degrees(math.acos(max(-1.0, min(1.0, sum(u*v for u, v in zip(a, b))))))


def measured(h, n=61, tsteps=13):
    mx = 0.0
    for it in range(tsteps):
        t = 1.8*it/(tsteps-1)
        for i in range(n):
            x = -3.0 + 6.0*i/(n-1)
            for j in range(n):
                z = -3.0 + 6.0*j/(n-1)
                e = angle(analytic_normal(x, z, t), fd_normal(x, z, t, h))
                if e > mx:
                    mx = e
    return mx


def main():
    hs = [0.02, 0.03, 0.05, 0.075, 0.1, 0.125, 0.15, 0.1875, 0.2, 0.25, 0.3,
          0.375, 0.4, 0.5, 0.6, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 2.99]
    curve = []
    for h in hs:
        b = bound(h)
        curve.append([h, b, math.degrees(K['C']*h*h), (100/h)**2, 6/h])

    hmaxes = {str(t): h_max(t) for t in (2, 1.5, 1, 0.75, 0.5, 0.35, 0.25, 0.1)}
    meas = {str(h): measured(h) for h in (0.1, 0.1875, 0.25, 0.375, 0.5)}

    # Counterexample: one short wave, crest at the sample point.
    # Gerstner height at the crest has dP_y/dx = A k; the FD shrinks that
    # derivative by sinc(k h), which is negative for pi < k h < 2 pi.
    lam, A, Q, h = 0.30, 0.04, 0.9, 0.25
    k = kof(lam)
    slope = A*k
    gain = sinc(k*h)
    sfd = slope*gain
    na = unit([-slope, 1.0, 0.0])
    nf = unit([-sfd, 1.0, 0.0])

    data = dict(
        Sx=K['Sx'], Sz=K['Sz'], P=K['P'], m=K['m'], U=K['U'], V=K['V'],
        Kx=K['Kx'], Kz=K['Kz'], C=K['C'], Cdeg=math.degrees(K['C']),
        hmax=hmaxes, curve=curve, measured=meas,
        counter=dict(lam=lam, A=A, Q=Q, h=h, gain=gain, slope=slope, sfd=sfd,
                     tilt=math.degrees(math.atan(slope)),
                     tilt_fd=math.degrees(math.atan(sfd)),
                     angle=angle(na, nf), kh=k*h),
    )
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "error-data.json")
    with open(out, "w") as f:
        json.dump(data, f, indent=2)
    print("wrote", out)
    print(f"  C = {K['C']:.9f} rad/m^2 = {math.degrees(K['C']):.6f} deg/m^2")
    print(f"  h_max(1 deg) = {hmaxes['1']:.6f} m")


if __name__ == "__main__":
    main()
