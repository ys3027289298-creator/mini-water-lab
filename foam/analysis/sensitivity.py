#!/usr/bin/env python3
"""Foam half-life sensitivity analysis.

Model (mirrors foam_decay() in foam/src/foam.c):
    C(t; T) = C0 * 0.5 ** (t / T) = C0 * exp(-ln2 * t / T)
Nominal half-life T = 2.0 s is the value used by the C self-test.
Run with the project venv:  .venv/bin/python -I foam/analysis/sensitivity.py
"""
import numpy as np

LN2 = np.log(2.0)
T_HAT = 2.0          # nominal half-life [s], from foam.c self-test
T_PROBE = 3.0        # art-team review probe [s]
EPS = 0.20           # half-life estimation error band

# ---------------------------------------------------------------- model
def coverage(t, T, C0=1.0):
    return C0 * np.power(0.5, t / T)

def dC_dT(t, T, C0=1.0):
    """Partial derivative of coverage w.r.t. half-life [coverage per s of T]."""
    return coverage(t, T, C0) * (LN2 * t / T**2)

# ----------------------------------------------- 1. most sensitive instant
t_star = T_HAT / LN2
peak = dC_dT(t_star, T_HAT)
at_probe = dC_dT(T_PROBE, T_HAT)
print("== sensitivity timing (T = %.1f s) ==" % T_HAT)
print("t*        = T/ln2   = %.4f s" % t_star)
print("C(t*)/C0  = 1/e     = %.4f" % np.exp(-1))
print("peak dC/dT= C0/(eT) = %.5f /s" % peak)
print("dC/dT(3s)          = %.5f /s  (%.2f%% of peak)" %
      (at_probe, 100 * at_probe / peak))
print("relative sensitivity at 3s = t ln2 / T = %.4f" % (LN2 * T_PROBE / T_HAT))

# ----------------------------------------------- 2. +/-20% tolerance at 3 s
print("\n== tolerance: T mis-estimated by 20%%, probe at t = %g s ==" % T_PROBE)
rows = []
for label, T in [("under  -20%", T_HAT * (1 - EPS)),
                 ("nominal", T_HAT),
                 ("over   +20%", T_HAT * (1 + EPS))]:
    c = coverage(T_PROBE, T)
    rows.append((label, T, c))
nom = rows[1][2]
for label, T, c in rows:
    print("%-12s T=%5.2f s  C/C0=%.5f  delta vs nominal=%+.5f (%+.2f%%)" %
          (label, T, c, c - nom, 100 * (c / nom - 1)))
linear = dC_dT(T_PROBE, T_HAT) * (EPS * T_HAT)
print("first-order band  +/-%.5f C0 (%+.2f%%); concavity makes real moves smaller"
      % (linear, 100 * linear / nom))
# inflection of C vs T at the probe
t_inflect = 2 * T_HAT / LN2
print("C(T) concave at probe (t=%.2f < 2T/ln2=%.2f); under-estimate hurts more"
      % (T_PROBE, t_inflect))

# ----------------------------------------------- 3. trade-off curves
print("\n== visible duration t_vis = T*log2(1/kappa) ==")
Tv = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 4.0])
for kappa in (0.10, 0.05):
    tvis = Tv * np.log2(1.0 / kappa)
    print("kappa=%.2f:" % kappa, "  ".join("T=%.1f -> %.2fs" % (T, v)
                                          for T, v in zip(Tv, tvis)))

print("\n== pulsed accumulation A/C0 = 1/(1-2^(-P/T)), clamp at 1 ==")
for P in (2.0, 2.5):
    A = 1.0 / (1.0 - np.power(0.5, P / Tv))
    print("P=%.1fs:" % P, "  ".join("T=%.1f -> %.3f" % (T, a)
                                    for T, a in zip(Tv, A)))
print("continuous steady state C_ss = gT/ln2, ratio C_ss(T)/C_ss(2s) = T/2:",
      "  ".join("T=%.1f -> %.2f" % (T, T / 2.0) for T in Tv))

# ----------------------------------------------- 4. feasible window example
t_vis_req, kappa, A_cap, P = 5.0, 0.10, 1.5, 2.5
T_min = t_vis_req / np.log2(1.0 / kappa)
T_max = P * LN2 / np.log(A_cap / (A_cap - 1.0))
T_max_loose = P * LN2 / np.log(2.0 / (2.0 - 1.0))
print("\n== feasible window (t_vis>=%.1fs @ kappa=%.2f, A_cap=%.1f, P=%.1fs) =="
      % (t_vis_req, kappa, A_cap, P))
print("T_min = %.3f s ; T_max = %.3f s (cap 1.5), %.3f s (cap 2.0)"
      % (T_min, T_max, T_max_loose))

# ---------------------------------------------------------------- plotting
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, AQUA, RED = "#2a78d6", "#eb6834", "#1baf7a", "#e34948"
MUTED, GRID, INK, SEC, SURF = "#898781", "#e1e0d9", "#0b0b0b", "#52514e", "#fcfcfb"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10,
    "text.color": INK, "axes.edgecolor": "#c3c2b7",
    "axes.labelcolor": SEC, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.facecolor": SURF, "figure.facecolor": SURF,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
})

# Figure 1: sensitivity
fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 4.4))
t = np.linspace(0, 8, 400)
for T, col, name, lw in [(1.6, ORANGE, "T = 1.6 s (-20%)", 2),
                         (2.0, BLUE, "T = 2.0 s (nominal)", 2.6),
                         (2.4, AQUA, "T = 2.4 s (+20%)", 2)]:
    ax1.plot(t, coverage(t, T), color=col, lw=lw, label=name)
    ax1.scatter([T_PROBE], [coverage(T_PROBE, T)], color=col, s=36, zorder=5)
ax1.axvline(T_PROBE, color=MUTED, ls="--", lw=1.2)
ax1.annotate("3 s probe\n0.273 / 0.354 / 0.420", xy=(3.02, 0.08),
             color=SEC, fontsize=9)
ax1.set(title="Coverage decay  C/C0 = 2^(-t/T)", xlabel="t [s]",
        ylabel="coverage / C0", ylim=(0, 1.02))
ax1.legend(frameon=False, fontsize=9, loc="upper right")

a = dC_dT(t, T_HAT)
ax2.plot(t, a, color=BLUE, lw=2.2)
ax2.scatter([t_star], [peak], color=RED, s=52, zorder=5)
ax2.scatter([T_PROBE], [at_probe], facecolors="none", edgecolors=INK, s=70, zorder=5)
ax2.annotate("peak t* = T/ln2 = 2.89 s\n|dC/dT|max = C0/(eT) = 0.184 /s",
             xy=(t_star, peak), xytext=(3.5, 0.135), color=SEC, fontsize=9,
             arrowprops=dict(arrowstyle="->", color=MUTED))
ax2.annotate("3 s: 99.9% of peak", xy=(T_PROBE, at_probe),
             xytext=(0.35, 0.075), color=SEC, fontsize=9)
ax2.set(title="Absolute sensitivity (T = 2 s)", xlabel="t [s]",
        ylabel="(1/C0) dC/dT [1/s]")

ax3.plot(t, LN2 * t / T_HAT, color=BLUE, lw=2.2, label="T = 2 s")
ax3.plot(t, LN2 * t / 1.6, color=ORANGE, lw=1.6, ls="--", label="T = 1.6 s")
ax3.plot(t, LN2 * t / 2.4, color=AQUA, lw=1.6, ls="--", label="T = 2.4 s")
ax3.axvline(t_star, color=MUTED, ls=":", lw=1.2)
ax3.annotate("grows without bound,\nbut little foam remains late",
             xy=(5.2, 1.75), color=SEC, fontsize=9)
ax3.set(title="Relative sensitivity  (T/C) dC/dT = t ln2/T",
        xlabel="t [s]", ylabel="elasticity")
ax3.legend(frameon=False, fontsize=9)
fig.tight_layout()
fig.savefig("foam/analysis/fig1_sensitivity.png", dpi=150)

# Figure 2: accumulation vs visible duration trade-off
fig, (axA, axB) = plt.subplots(1, 2, figsize=(11.5, 4.5))
Tg = np.linspace(0.5, 4.0, 300)
for P, col, name in [(2.5, BLUE, "pulsed buildup, wave period P = 2.5 s"),
                     (2.0, AQUA, "pulsed buildup, P = 2.0 s")]:
    A = 1.0 / (1.0 - np.power(0.5, P / Tg))
    axA.plot(Tg, A, color=col, lw=2.2, label=name)
axA.plot(Tg, Tg / 2.0, color=ORANGE, lw=2.0, ls="--",
         label="continuous steady state, normalized = T/2")
for cap, ls in [(1.5, "-"), (2.0, ":")]:
    axA.axhline(cap, color=MUTED, ls=ls, lw=1.3)
    axA.annotate("dirt cap %.1f" % cap, xy=(3.55, cap + 0.05),
                 color=MUTED, fontsize=8.5)
axA.axhline(1.0, color=RED, ls="--", lw=1.2)
axA.annotate("coverage clamp = 1 (saturated)", xy=(0.6, 1.05),
             color=RED, fontsize=8.5)
axA.axvspan(T_min, T_max, color=BLUE, alpha=0.10)
axA.axvline(T_HAT, color=MUTED, ls=":", lw=1.2)
axA.set(title="Accumulation (dirtiness) vs half-life", xlabel="half-life T [s]",
        ylabel="buildup index A/C0", ylim=(0.8, 3.1))
axA.legend(frameon=False, fontsize=8.8, loc="upper left")

axB.plot(Tg, Tg * np.log2(10), color=BLUE, lw=2.2,
         label="visible above 10% of C0")
axB.plot(Tg, Tg * np.log2(20), color=ORANGE, lw=2.0,
         label="visible above 5% of C0")
axB.axhline(t_vis_req, color=MUTED, ls="--", lw=1.3)
axB.annotate("required 5 s", xy=(3.4, 5.15), color=MUTED, fontsize=8.5)
axB.axvspan(T_min, T_max, color=BLUE, alpha=0.10)
axB.axvline(T_HAT, color=MUTED, ls=":", lw=1.2)
axB.annotate("feasible window\n1.51 - 1.58 s", xy=(1.55, 12.5),
             color=SEC, fontsize=9, ha="center")
axB.set(title="Visible duration vs half-life", xlabel="half-life T [s]",
        ylabel="visible duration [s]")
axB.legend(frameon=False, fontsize=9, loc="upper left")
fig.tight_layout()
fig.savefig("foam/analysis/fig2_tradeoff.png", dpi=150)
print("\nfigures written: foam/analysis/fig1_sensitivity.png, fig2_tradeoff.png")
