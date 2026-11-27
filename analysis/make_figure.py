#!/usr/bin/env python3
"""Figure: folded two-wave trochoid (self-intersection) vs spread directions."""
import math
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from steepness_fold import Wave, compose  # noqa: E402

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, AQUA, RED = "#2a78d6", "#1baf7a", "#d03b3b"
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e1e0d9", "#fcfcfb"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Ubuntu Sans", "DejaVu Sans"],
    "font.size": 10,
    "text.color": INK,
    "axes.edgecolor": "#c3c2b7",
    "axes.labelcolor": MUTED,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.facecolor": SURFACE,
    "figure.facecolor": SURFACE,
})

L = 1.0
k = 2.0 * math.pi / L
S = 1.2
u_a = 0.5440580354
u_b = math.pi - u_a
X_star, Y_star = 0.25, (2.0 / k) * math.sin(u_a)

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 8.2))

# --- panel 1: collinear 0.6 + 0.6, folded trochoid with the loop ----------
w1 = Wave(0.6, L, 0.0)
w2 = Wave(0.6, L, 0.0)
us = [2 * math.pi * i / 2000.0 for i in range(2001)]
pts = [compose([w1, w2], u / k, 0.0) for u in us]
xs = [p[0] for p in pts]
ys = [p[1] for p in pts]
ax1.plot(xs, ys, color=BLUE, lw=2.0,
         label="two collinear waves, s1 = s2 = 0.6 (S = 1.2)")

# single-wave 0.6 reference: same vertical scale, no loop
single = [compose([w1], u / k, 0.0) for u in us]
ax1.plot([p[0] for p in single], [p[1] for p in single],
         color=AQUA, lw=1.6, ls="--",
         label="one wave alone, s = 0.6 (injective, no fold)")

ax1.scatter([X_star], [Y_star], s=70, color=RED, zorder=5,
            label=f"self-intersection P* = ({X_star:.3f}, {Y_star:.4f}) m")
xa, xb = u_a / k, u_b / k
ax1.scatter([xa, xb], [0, 0], s=45, color=INK, zorder=5, marker="x")
ax1.annotate("two distinct rest points\nmap to the same world point",
             xy=(X_star, Y_star), xytext=(0.40, 0.205),
             arrowprops=dict(arrowstyle="->", color=RED, lw=1.2),
             color=RED, fontsize=9)
ax1.axhline(0, color=GRID, lw=1.0)
ax1.set_title("Counterexample: each steepness 0.6 < 1, yet the surface self-intersects",
              color=INK, fontsize=11, loc="left")
ax1.set_xlabel("world X (m)  —  one wavelength L = 1 m")
ax1.set_ylabel("height Y (m)")
ax1.set_aspect("equal", adjustable="datalim")
ax1.grid(color=GRID, lw=0.7)
ax1.legend(loc="lower left", frameon=False, fontsize=8.5, labelcolor=INK)

# --- panel 2: same steepnesses, directions 90 deg apart: grid stays valid --
wa = Wave(0.6, L, 0.0)
wb = Wave(0.6, L, 90.0)
n = 26
grid = [L * i / n for i in range(n + 1)]
for x0 in grid:
    line = [compose([wa, wb], x0, z)[:3] for z in grid]
    ax2.plot([p[0] for p in line], [p[2] for p in line],
             color=BLUE, lw=0.8, alpha=0.85)
for z0 in grid:
    line = [compose([wa, wb], x, z0)[:3] for x in grid]
    ax2.plot([p[0] for p in line], [p[2] for p in line],
             color=AQUA, lw=0.8, alpha=0.85)
ax2.plot([], [], color=BLUE, lw=1.6, label="mapped lines of constant x")
ax2.plot([], [], color=AQUA, lw=1.6, label="mapped lines of constant z")
ax2.set_title("Same steepnesses with orthogonal directions (gamma = 90 deg): "
              "no crossing, min Jacobian eigenvalue = 0.4",
              color=INK, fontsize=11, loc="left")
ax2.set_xlabel("world X (m)")
ax2.set_ylabel("world Z (m)")
ax2.set_aspect("equal", adjustable="datalim")
ax2.grid(color=GRID, lw=0.7)
ax2.legend(loc="upper right", frameon=False, fontsize=8.5, labelcolor=INK)

fig.tight_layout()
out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "fold_counterexample.png")
fig.savefig(out, dpi=160)
print("wrote", out)
