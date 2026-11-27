"""
Sea-surface 2 ms frame budget allocation.

Variables: t_W, t_N, t_F, t_R >= 0, sum = B (ms).

Cost side (work linear in time):
  wave:       N = t_W / a_W waves,            N <= N_MAX (MAXW = 8 in wave/src/wave.c)
  normals:    M = t_N / a_N samples
  foam:       coverage work proportional to t_F
  reflection: ray samples proportional to t_R

Benefit side (QU = quality units, common scale so marginal returns are comparable):
  B_W(t) = A_W * ln(1 + t / a_W)                logarithmic in wave count
  B_N(t) = mu_N * t                              linear in samples (mu_N = k_N / a_N)
  B_F(t) = A_F * (1 - exp(-t / tau_F))           saturates fast at low coverage
  B_R(t) = A_R * (1 - exp(-t / tau_R))           saturates slower; distance decay
                                                 folded into large tau_R / modest A_R

Calibration anchored at the current equal split (t = 0.5 ms each):
  a_W = 0.125 ms/wave   -> 4 waves at 0.5 ms, cap N_MAX=8 -> cap at 1.0 ms
  mu_N = 12 QU/ms       -> 0.5 ms buys 6 QU (reference shading fidelity unit)
  foam 90% saturated at 0.5 ms -> tau_F = 0.5 / ln 10
  refl 40% of potential at 0.5 ms -> tau_R = -0.5 / ln 0.6
  A_W = 14, A_F = 6, A_R = 24 QU (relative visual weights)
"""
import math

BUDGET = 2.0

A_W, A_W0, N_MAX = 14.0, 0.125, 8
MU_N0 = 12.0
TAU_F0 = 0.5 / math.log(10.0)
A_F = 6.0
TAU_R0 = -0.5 / math.log(0.6)
A_R = 24.0


def benefits(tW, tN, tF, tR, a_w=A_W0, mu_n=MU_N0, tau_f=TAU_F0, tau_r=TAU_R0):
    bW = A_W * math.log(1.0 + tW / a_w)
    bN = mu_n * tN
    bF = A_F * (1.0 - math.exp(-tF / tau_f))
    bR = A_R * (1.0 - math.exp(-tR / tau_r))
    return bW, bN, bF, bR


def concave_allocations(lam, a_w, tau_f, tau_r):
    """Interior KKT allocations of the three concave items at shadow price lam."""
    tW = max(0.0, A_W / lam - a_w)
    tF = max(0.0, tau_f * math.log((A_F / tau_f) / lam))
    tR = max(0.0, tau_r * math.log((A_R / tau_r) / lam))
    return tW, tF, tR


def solve_concaves(target, a_w, tau_f, tau_r, cap_w=None):
    """Bisection on lambda so the three concave items spend exactly `target` ms."""
    lo, hi = 1e-6, 1e4
    for _ in range(200):
        mid = math.sqrt(lo * hi)
        tW, tF, tR = concave_allocations(mid, a_w, tau_f, tau_r)
        if cap_w is not None:
            tW = min(tW, cap_w)
        if tW + tF + tR > target:
            lo = mid
        else:
            hi = mid
    lam = math.sqrt(lo * hi)
    tW, tF, tR = concave_allocations(lam, a_w, tau_f, tau_r)
    if cap_w is not None:
        tW = min(tW, cap_w)
    return lam, tW, tF, tR


def report(tag, tW, tN, tF, tR, **kw):
    bW, bN, bF, bR = benefits(tW, tN, tF, tR, **kw)
    tot = bW + bN + bF + bR
    print(f"\n=== {tag} ===")
    print(f"  time  ms: wave={tW:6.3f}  normal={tN:6.3f}  foam={tF:6.3f}  refl={tR:6.3f}  "
          f"sum={tW + tN + tF + tR:6.3f}")
    print(f"  benefit : wave={bW:6.2f}  normal={bN:6.2f}  foam={bF:6.2f}  refl={bR:6.2f}  "
          f"total={tot:6.2f} QU")
    print(f"  of pot. : wave={bW / (A_W * math.log(1 + N_MAX)):5.1%}  "
          f"foam={bF / A_F:5.1%}  refl={bR / A_R:5.1%}  (normal: linear, no ceiling)")
    return tot


print("constants: tau_F =", round(TAU_F0, 4), " tau_R =", round(TAU_R0, 4))
print("initial marginals (QU/ms) at t=0: "
      f"wave={A_W / A_W0:.1f} foam={A_F / TAU_F0:.1f} refl={A_R / TAU_R0:.1f} normal={MU_N0:.1f}")

# 0. baseline: equal split -----------------------------------------------------
report("baseline: equal 0.5 ms split", 0.5, 0.5, 0.5, 0.5)

# 1. pure KKT ------------------------------------------------------------------
# concaves first over the whole budget to find their shadow price;
# normals (linear, constant MB) only take residual if lambda_c < mu_N.
cap0 = A_W0 * N_MAX
lam_c, tW, tF, tR = solve_concaves(BUDGET, A_W0, TAU_F0, TAU_R0, cap_w=cap0)
print(f"\n[pure KKT] shadow price if normals get nothing: lambda_c = {lam_c:.2f} QU/ms "
      f"vs mu_N = {MU_N0:.1f}")
if lam_c >= MU_N0:
    tN = 0.0
else:
    # pin concave marginals at mu_N, normals absorb the residual
    tW, tF, tR = concave_allocations(MU_N0, A_W0, TAU_F0, TAU_R0)
    tW = min(tW, cap0)
    tN = BUDGET - tW - tF - tR
report("pure KKT (equal marginal per ms, wave capped at 8)", tW, tN, tF, tR)

# 2. KKT + floor: degraded normals are the least acceptable artifact ------------
FLOOR_N = 0.5
lam_f, tW2, tF2, tR2 = solve_concaves(BUDGET - FLOOR_N, A_W0, TAU_F0, TAU_R0, cap_w=cap0)
tN2 = FLOOR_N
print(f"[floored] concave shadow price after reserving {FLOOR_N} ms for normals: "
      f"lambda = {lam_f:.2f} QU/ms")
report(f"KKT + normal floor {FLOOR_N} ms", tW2, tN2, tF2, tR2)

# 3. doubled load: every work unit costs 2x, budget still 2 ms ------------------
a_w2, a_n2 = 2 * A_W0, 2 * A_W0  # wave per-wave cost doubles
mu_n2 = MU_N0 / 2.0              # k_N fixed, a_N doubled
tau_f2, tau_r2 = 2 * TAU_F0, 2 * TAU_R0
cap2 = a_w2 * N_MAX

lam_c2, tW3, tF3, tR3 = solve_concaves(BUDGET, a_w2, tau_f2, tau_r2, cap_w=cap2)
print(f"\n[2x load] concave shadow price over full budget: lambda_c = {lam_c2:.2f} "
      f"vs new mu_N = {mu_n2:.1f}")
if lam_c2 >= mu_n2:
    tN3 = 0.0
    print("          -> lambda_c > mu_N: normals priced out entirely (corner solution)")
else:
    tN3 = BUDGET - tW3 - tF3 - tR3
report("2x load, unconstrained (normals eliminated)", tW3, tN3, tF3, tR3,
       a_w=a_w2, mu_n=mu_n2, tau_f=tau_f2, tau_r=tau_r2)

# 3b. doubled load but keep the normal floor anyway ------------------------------
lam_f2, tW4, tF4, tR4 = solve_concaves(BUDGET - FLOOR_N, a_w2, tau_f2, tau_r2, cap_w=cap2)
tN4 = FLOOR_N
report("2x load, normal floor held at 0.5 ms", tW4, tN4, tF4, tR4,
       a_w=a_w2, mu_n=mu_n2, tau_f=tau_f2, tau_r=tau_r2)
