#!/usr/bin/env python3
"""Counterexample and sharp fold condition for summed Gerstner waves.

Conventions match wave/src/wave.c:
  horizontal displacement radius of wave i:  a_i = steepness_i * amplitude_i
  height:                                    h_i = amplitude_i * sin(phase_i)

Setting amplitude = 1/k makes `steepness` exactly the physical steepness
s = k * (horizontal radius), which is the quantity that governs the
horizontal Jacobian J = I - sum_i s_i D_i sin(phase_i),  D_i = d_i d_i^T.

The script:
  1. builds the two-wave counterexample (s1 = s2 = 0.6, same direction);
  2. back-solves the self-intersection from the composed displacement field
     (not from an assumed formula), using 1-D bisection;
  3. verifies both preimages map to the same world point;
  4. tessellates the rest-space line like a mesh grid and confirms the
     polyline self-intersects there, with error below one vertex spacing;
  5. sweeps the angle between the two waves to locate the safe threshold;
  6. prints the sum/direction-distribution inequality and the N-wave cap.
"""

import math

G = 9.81


class Wave:
    def __init__(self, steepness, wavelength, angle_deg=0.0, amplitude=None):
        self.s = float(steepness)
        self.L = float(wavelength)
        self.k = 2.0 * math.pi / self.L
        # amplitude = 1/k  =>  code steepness == physical steepness k*a
        self.A = 1.0 / self.k if amplitude is None else amplitude
        self.theta = math.radians(angle_deg)
        self.dx = math.cos(self.theta)
        self.dz = math.sin(self.theta)
        self.c = math.sqrt(G / self.k)

    def phase(self, x, z, t=0.0):
        d = self.dx * x + self.dz * z
        return self.k * (d - self.c * t)

    def displace(self, x, z, t=0.0):
        """Exact displacement field used in wave.c gerstner_sum."""
        ph = self.phase(x, z, t)
        r = self.s * self.A  # horizontal radius a_i = steepness * amplitude
        return (r * self.dx * math.cos(ph),
                self.A * math.sin(ph),
                r * self.dz * math.cos(ph))


def compose(waves, x, z, t=0.0):
    """World position of rest-space point (x, z): (x,0,z) + sum displacements."""
    px, py, pz = x, 0.0, z
    for w in waves:
        dx, dy, dz = w.displace(x, z, t)
        px += dx
        py += dy
        pz += dz
    return px, py, pz


def bisect(f, lo, hi, tol=1e-14, maxit=200):
    flo, fhi = f(lo), f(hi)
    assert flo * fhi < 0.0, f"no sign change: f({lo})={flo}, f({hi})={fhi}"
    for _ in range(maxit):
        mid = 0.5 * (lo + hi)
        fm = f(mid)
        if abs(hi - lo) < tol or fm == 0.0:
            return mid
        if flo * fm <= 0.0:
            hi, fhi = mid, fm
        else:
            lo, flo = mid, fm
    return 0.5 * (lo + hi)


def seg_intersection(p, q, r, s_):
    """Intersection of segments pq and rs in 2D, or None. Returns (x, y)."""
    rx, ry = q[0] - p[0], q[1] - p[1]
    sx, sy = s_[0] - r[0], s_[1] - r[1]
    denom = rx * sy - ry * sx
    if abs(denom) < 1e-15:
        return None
    qpx, qpy = r[0] - p[0], r[1] - p[1]
    t = (qpx * sy - qpy * sx) / denom
    u = (qpx * ry - qpy * rx) / denom
    if -1e-12 <= t <= 1.0 + 1e-12 and -1e-12 <= u <= 1.0 + 1e-12:
        return (p[0] + t * rx, p[1] + t * ry)
    return None


def lambda_max_pair(s1, s2, gamma):
    """Largest eigenvalue of sum s_i d_i d_i^T (2-D horizontal plane)."""
    S = s1 + s2
    R2 = math.hypot(s1 + s2 * math.cos(2.0 * gamma),
                    s2 * math.sin(2.0 * gamma))
    return 0.5 * (S + R2), S, R2


def main():
    # ------------------------------------------------------------------
    # 1. Counterexample: two waves, each steepness 0.6, same direction.
    # ------------------------------------------------------------------
    L = 1.0
    w1 = Wave(0.6, L, angle_deg=0.0)
    w2 = Wave(0.6, L, angle_deg=0.0)
    waves = [w1, w2]
    k = w1.k

    print("=" * 72)
    print("1. COUNTEREXAMPLE  (each wave s_i = 0.6 < 1, directions identical)")
    print("=" * 72)
    print(f"wavelength L = {L} m, k = 2*pi/L = {k:.10f}")
    print(f"amplitude A = 1/k = {w1.A:.10f} m  -> horizontal radius a_i = s_i*A")
    print("each wave alone: s_i = 0.6 < 1  (single-wave Jacobian 1 - 0.6 sin >= 0.4)")
    S = w1.s + w2.s
    print(f"sum S = s1 + s2 = {S:.2f} > 1")

    # Collinear waves reduce the surface to a trochoid in the (x, y) plane:
    #   X(u) = u/k + S/k cos(u),  Y(u) = (2/k) sin(u),  u = k x
    A_tot = w1.A + w2.A

    def X_of_u(u):
        return u / k + S / k * math.cos(u)

    def Y_of_u(u):
        return A_tot * math.sin(u)

    # Self-intersection: Y(u1) = Y(u2) gives u2 = pi - u1; equality of X
    # then reduces to  f(u) = u + S cos(u) - pi/2 = 0,  u in (0, pi/2).
    def f(u):
        return u + S * math.cos(u) - math.pi / 2.0

    # f(0) < 0; f rises, crosses zero once, peaks at u_fold (f' = 0),
    # then falls back to 0 at pi/2. The unique interior root is in (0, u_fold).
    u_fold = math.asin(1.0 / S)
    u_a = bisect(f, 0.0, u_fold)
    u_b = math.pi - u_a
    print("\nback-solving from the composed displacement field")
    print("  fold interval where J(u) = 1 - S sin(u) < 0:")
    print(f"    u in ({math.degrees(u_fold):.4f} deg, {180.0 - math.degrees(u_fold):.4f} deg)")
    print(f"  root u_a = {u_a:.10f} rad ({math.degrees(u_a):.6f} deg)")
    print(f"  root u_b = pi - u_a = {u_b:.10f} rad ({math.degrees(u_b):.6f} deg)")
    print(f"  f(u_a) residual = {abs(f(u_a)):.3e}")

    # Convert back to rest-space x, then push through the FULL displacement
    # field (both waves, general 3-D compose()), never the reduced formula.
    x_a, x_b = u_a / k, u_b / k
    Pa = compose(waves, x_a, 0.0)
    Pb = compose(waves, x_b, 0.0)
    print("\npreimages pushed through the full 2-wave displacement field:")
    print(f"  rest x_a = {x_a:.10f} m -> world P_a = ({Pa[0]:.10f}, {Pa[1]:.10f}, {Pa[2]:.10f})")
    print(f"  rest x_b = {x_b:.10f} m -> world P_b = ({Pb[0]:.10f}, {Pb[1]:.10f}, {Pb[2]:.10f})")
    print(f"  |P_a - P_b| = {math.dist(Pa, Pb):.3e} m  (distinct rest points, identical world point)")

    X_star = X_of_u(u_a)
    Y_star = Y_of_u(u_a)
    print("\nself-intersection world coordinates (one period, t = 0):")
    print(f"  X* = pi/(2k) = L/4 = {X_star:.10f} m")
    print(f"  Y* = (2/k) sin(u_a) = {Y_star:.10f} m")
    print(f"  cross-check vs composed field: dX = {abs(Pa[0]-X_star):.3e}, "
          f"dY = {abs(Pa[1]-Y_star):.3e}")

    # ------------------------------------------------------------------
    # 2. Mesh-level verification: tessellate and find the polyline crossing.
    # ------------------------------------------------------------------
    print("\n" + "=" * 72)
    print("2. GRID VERIFICATION (tessellated vertices, error vs one vertex)")
    print("=" * 72)

    for n in (32, 64, 128, 256):
        dx = L / n
        verts = [compose(waves, i * dx, 0.0)[:2] for i in range(n + 1)]
        crossing = None
        for i in range(n):
            for j in range(i + 2, n):          # non-adjacent segments only
                hit = seg_intersection(verts[i], verts[i + 1],
                                       verts[j], verts[j + 1])
                if hit is not None:
                    crossing, pair = hit, (i, j)
                    break
            if crossing:
                break
        assert crossing is not None, "no grid crossing found"
        grid_err = math.hypot(crossing[0] - X_star, crossing[1] - Y_star)
        nearest = min(math.hypot(v[0] - X_star, v[1] - Y_star) for v in verts)
        print(f"  N={n:4d}  vertex spacing={dx:.2e} m | grid crossing=({crossing[0]:.8f}, "
              f"{crossing[1]:.8f}) | error={grid_err:.3e} m | "
              f"nearest-vertex dist={nearest:.3e} | within one vertex: "
              f"{grid_err <= dx and nearest <= dx}")

    # folded edges: consecutive rest vertices whose world X order reverses
    n = 256
    dx = L / n
    verts = [compose(waves, i * dx, 0.0) for i in range(n + 1)]
    folded = [i for i in range(n) if verts[i + 1][0] < verts[i][0]]
    print(f"\n  folded edges (world X reverses): rest x in "
          f"[{folded[0]*dx:.5f}, {(folded[-1]+1)*dx:.5f}] m, "
          f"analytic fold interval [{u_fold/k:.5f}, {(math.pi-u_fold)/k:.5f}] m")

    # ------------------------------------------------------------------
    # 3. Angle sweep: same steepnesses, direction spread removes the fold.
    # ------------------------------------------------------------------
    print("\n" + "=" * 72)
    print("3. ANGLE SWEEP (s1 = s2 = 0.6, varying direction angle)")
    print("=" * 72)

    # sharp condition: lambda_max <= 1  <=>  S + R2 <= 2
    g_crit = bisect(lambda g: lambda_max_pair(0.6, 0.6, g)[0] - 1.0,
                    0.0, math.pi / 2.0 - 1e-9)
    print(f"  critical angle gamma* = arccos(2/3) = {math.degrees(g_crit):.6f} deg")
    for deg in (0, 30, 45, 48.189685, 60, 90):
        g = math.radians(deg)
        lam, S_, R2 = lambda_max_pair(0.6, 0.6, g)
        print(f"  gamma={deg:8.4f} deg  S={S_:.2f}  R2={R2:.6f}  "
              f"lambda_max={lam:.6f}  fold? {'YES' if lam > 1.0 else 'no'}")

    print("\n  numerical check at gamma = 90 deg (dense grid over one period):")
    wa = Wave(0.6, L, 0.0)
    wb = Wave(0.6, L, 90.0)
    min_eig = float("inf")
    for i in range(401):
        for j in range(401):
            u = 2 * math.pi * i / 400.0
            v = 2 * math.pi * j / 400.0
            # J is diagonal in the orthogonal direction basis
            a = 1.0 - wa.s * math.sin(u)
            d = 1.0 - wb.s * math.sin(v)
            min_eig = min(min_eig, a, d)
    print(f"  min eigenvalue of J over grid = {min_eig:.6f} (>= 0, injective)")

    # ------------------------------------------------------------------
    # 4. General inequality and the N-wave cap.
    # ------------------------------------------------------------------
    print("\n" + "=" * 72)
    print("4. GENERAL FOLD CONDITION AND STEEPNESS CAP vs NUMBER OF WAVES")
    print("=" * 72)
    print("""
Horizontal Jacobian of the map rest point -> world point:

    J = I - sum_i s_i (d_i d_i^T) sin(phase_i)

Worst phase (all sin = 1 with the right alignment): J = I - M,
    M = sum_i s_i d_i d_i^T.
Injectivity (no fold/self-intersection) is guaranteed iff  M <= I (PSD):

    S + R2 <= 2,
    S  = sum_i s_i                       (sum of steepnesses),
    R2 = |sum_i s_i e^{2 i theta_i}|     (direction-distribution term).

Direction-independent sufficient bound (R2 <= S always):

    S <= 1        <=>        sum_i s_i <= 1.
""")

    print("Equal steepness s_i = s for N waves:")
    print("  universal cap (any directions, sharp when collinear):  s <= 1/N")
    print("  best spread (uniform directions, R2 = 0):              s <= 2/N")
    for n in range(1, 9):
        extra = "   single wave s <= 1" if n == 1 else \
                f"   best-spread s_max = 2/{n} = {2.0/n:.6f}"
        print(f"  N={n}: universal s_max = 1/{n} = {1.0/n:.6f}{extra}")

    print("\nN = 3 waves:")
    print(f"  universal parameter cap (the safe limit to ship): s <= 1/3 "
          "= 0.333333 per wave, total S <= 1")
    print("  direction-spread relaxation (120 deg spacing):    s <= 2/3 "
          "= 0.666667 per wave, total S <= 2")
    ws = [Wave(2.0 / 3.0, L, angle_deg=a) for a in (0.0, 120.0, 240.0)]
    M00 = sum(w.s * w.dx * w.dx for w in ws)
    M01 = sum(w.s * w.dx * w.dz for w in ws)
    M11 = sum(w.s * w.dz * w.dz for w in ws)
    tr = M00 + M11
    disc = math.hypot(M00 - M11, 2.0 * M01)
    print(f"  check 3 x 120deg waves, s=2/3: lambda_max(M) = "
          f"{0.5*(tr+disc):.6f} (= 1, boundary of safety)")


if __name__ == "__main__":
    main()
