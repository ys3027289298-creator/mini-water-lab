#!/usr/bin/env python3
"""Reproduce every number quoted in foam/README.md.

  python3 tools/cluster_calib.py

Requires numpy + scipy + matplotlib.  The mask convention matches
foam/src/foam.c: k = #foam among the 8 neighbours, periodic wrap,
C = Var(k) / (8 phi (1-phi)).
"""
import numpy as np
from scipy import ndimage as ndi

# ---------------- the index, exactly as implemented in C ----------------
def neighbour_count(mask):
    a = mask.astype(np.float64)
    k = np.zeros_like(a)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            k += np.roll(np.roll(a, dy, 0), dx, 1)      # periodic
    return k

def cluster_index(mask):
    n = mask.size
    nf = int(mask.sum())
    if nf == 0 or nf == n:
        return None, nf / n
    phi = nf / n
    k = neighbour_count(mask)
    C = k.var() / (8.0 * phi * (1.0 - phi))
    return C, phi

def patch_stats(mask):
    lab, nl = ndi.label(mask, structure=np.ones((3, 3), int))
    sz = np.bincount(lab.ravel())[1:]
    if not len(sz):
        return dict(ncomp=0, med=0.0, largest=0.0)
    return dict(ncomp=int(nl), med=float(np.median(sz)),
                largest=float(sz.max() / sz.sum()))

# ---------------- deterministic surfaces (fixed phase tables) ----------------
# (amplitude, wavelength in texels, direction deg) -- phases are fixed literals
SWELL = [(1.00, 48.0, -8.0, 0.31), (0.75, 29.0, 18.0, 1.73),
         (0.55, 19.0, -34.0, 4.02), (0.22, 7.0, 61.0, 2.20),
         (0.15, 4.5, -77.0, 0.90)]
# chop-heavy surface: every component is at or below the texel scale
CHOP = [(1.0, 2.4, 12.0, 0.4), (0.9, 1.9, -40.0, 1.9),
        (0.8, 1.6, 73.0, 3.1), (0.7, 1.3, 128.0, 5.0), (1.0, 3.6, 160.0, 2.4)]

def surface(n, spec):
    y, x = np.mgrid[0:n, 0:n]
    h = np.zeros((n, n))
    for A, lam, deg, ph in spec:
        k = 2 * np.pi / lam
        th = np.deg2rad(deg)
        h += A * np.sin(k * (np.cos(th) * x + np.sin(th) * y) + ph)
    hn = (h - h.min()) / (h.max() - h.min())
    gy = 0.5 * (np.roll(hn, -1, 0) - np.roll(hn, 1, 0))
    gx = 0.5 * (np.roll(hn, -1, 1) - np.roll(hn, 1, 1))
    return hn, np.hypot(gx, gy)

def foam_mask(hn, slope, Href, Sref, phi_target):
    """c = clamp(h/Href) * clamp(s/Sref); tau chosen so coverage == phi_target."""
    c = np.clip(hn / Href, 0, 1) * np.clip(slope / Sref, 0, 1)
    tau = float(np.quantile(c, 1 - phi_target))
    return c >= tau, tau

def line(tag, mask):
    C, phi = cluster_index(mask)
    p = patch_stats(mask)
    if C is None:
        print(f"  {tag:<26} phi={phi:5.3f}  C=  n/a  {p}")
        return None
    print(f"  {tag:<26} phi={phi:5.3f}  C={C:5.2f}  ncomp={p['ncomp']:5d}  "
          f"med={p['med']:5.0f}  largest={p['largest']:.2f}")
    return C

# ======================= 1. calibration =======================
def calibration():
    n = 256
    rng = np.random.default_rng(20261128)
    yy, xx = np.mgrid[0:n, 0:n]
    rep = lambda a, k: np.repeat(np.repeat(a, k, 0), k, 1)
    print("== calibration, all near phi=0.60 (checkerboard 0.50) ==")
    line("iid random", rng.random((n, n)) < 0.60)
    line("2x2 block dither", rep(rng.random((n // 2, n // 2)) < 0.60, 2))
    line("4x4 block dither", rep(rng.random((n // 4, n // 4)) < 0.60, 4))
    line("checkerboard", ((xx + yy) % 2) == 0)
    for r in (2, 3, 4, 6, 8):
        m = np.zeros((n, n), bool)
        g = int(np.ceil(np.sqrt(0.60 * n * n / (np.pi * r * r))))
        for i in range(g):
            for j in range(g):
                cy, cx = (i + .5) * n / g, (j + .5) * n / g
                dy = np.minimum(abs(yy - cy), n - abs(yy - cy))
                dx = np.minimum(abs(xx - cx), n - abs(xx - cx))
                m |= (dx * dx + dy * dy) <= r * r
        line(f"disks r={r} texels", m)

# ======================= 2. counterexample =======================
def counterexample(n=256):
    hn_s, s_s = surface(n, SWELL)
    hn_c, s_c = surface(n, CHOP)
    # "spray": gate on the swell-scale slope (textbook whitecaps)
    s_lp = ndi.gaussian_filter(s_s, 3.0, mode='wrap')
    m_spray, t_spray = foam_mask(hn_s, s_lp, Href=0.70, Sref=0.030, phi_target=0.60)
    # "film": texel-scale chop dominates the slope -> speckle everywhere
    m_film, t_film = foam_mask(hn_c, s_c, Href=0.95, Sref=0.020, phi_target=0.60)
    print("\n== counterexample: two productions, both tuned to phi=0.60 ==")
    print(f"  spray: Href=0.70 Sref=0.030 slope=lowpass(sigma=3) tau={t_spray:.3f}")
    Cs = line("  SPRAY  (swell surface)", m_spray)
    print(f"  film : Href=0.95 Sref=0.020 slope=raw           tau={t_film:.3f}")
    Cf = line("  FILM   (chop surface)", m_film)
    return m_spray, m_film, Cs, Cf

# ======================= 3. the trade-off =======================
def gate_family(n=256):
    """A hard slope gate alone caps coverage at 1-q; C rises as q rises."""
    print("\n== trade-off A: foam = [slope >= q-quantile] (gate is the only mechanism) ==")
    print(f"  {'q':>5}{'phi=1-q':>9}{'C':>7}{'ncomp':>7}{'med':>6}")
    for label, spec, sfun in (("swell", SWELL, lambda s: ndi.gaussian_filter(s, 3.0, mode='wrap')),
                              ("chop", CHOP, lambda s: s)):
        hn, s = surface(n, spec)
        sf = sfun(s)
        print(f"  -- {label} surface --")
        for q in (0.05, 0.20, 0.40, 0.55, 0.70, 0.85):
            thr = np.quantile(sf, q)
            m = sf >= thr
            C, phi = cluster_index(m)
            p = patch_stats(m)
            print(f"  {q:>5.2f}{phi:>9.3f}{C:>7.2f}{p['ncomp']:>7}{p['med']:>6.0f}")

def fixed_phi_levers(n=256):
    print("\n== trade-off B: hold phi=0.60, change ONE thing ==")
    hn, s = surface(n, SWELL)
    print("  (i) slope reference Sref, raw slope -- monotone rescale => identical mask")
    for Sref in (0.02, 0.05, 0.12, 0.30):
        m, _ = foam_mask(hn, s, 0.80, Sref, 0.60)
        C, phi = cluster_index(m)
        print(f"      Sref={Sref:<5} phi={phi:.3f} C={C:.2f}")
    print("  (ii) scale at which slope is measured -- the real lever")
    for sig in (0.0, 0.5, 1.0, 2.0, 3.0):
        sf = ndi.gaussian_filter(s, sig, mode='wrap') if sig else s
        m, _ = foam_mask(hn, sf, 0.80, 0.030, 0.60)
        C, phi = cluster_index(m)
        p = patch_stats(m)
        print(f"      sigma={sig:<4.1f} phi={phi:.3f} C={C:5.2f} ncomp={p['ncomp']:4d} med={p['med']:.0f}")
    print("  (iii) chop surface: what is the CEILING of C at phi=0.60?")
    hnc, sc = surface(n, CHOP)
    for sig in (0.0, 1.0, 3.0):
        sf = ndi.gaussian_filter(sc, sig, mode='wrap') if sig else sc
        m, _ = foam_mask(hnc, sf, 0.90, 0.150, 0.60)
        C, phi = cluster_index(m)
        print(f"      sigma={sig:<4.1f} phi={phi:.3f} C={C:.2f}")

# ======================= 4. three parameter sets =======================
def three_sets(n=256):
    print("\n== three parameter sets ==")
    hn_s, s_s = surface(n, SWELL)
    s_lp = ndi.gaussian_filter(s_s, 3.0, mode='wrap')
    hn_c, s_c = surface(n, CHOP)
    rows = []
    # A: 60% coverage, but texel-scale chop -> film
    m, tau = foam_mask(hn_c, s_c, 0.95, 0.020, 0.60)
    rows.append(("A  film:  chop surface, raw slope", 0.95, 0.020, "raw", 0.60, m))
    # B: 60% coverage, swell-scale slope -> spray
    m, tau = foam_mask(hn_s, s_lp, 0.70, 0.030, 0.60)
    rows.append(("B  spray: swell surface, low-pass slope", 0.70, 0.030, "lp3", 0.60, m))
    # C: high slope gate -> clean spray but only ~30% coverage
    thr = np.quantile(s_lp, 0.70)
    m = s_lp >= thr
    rows.append(("C  high gate: swell, slope>=q70", 0.70, 0.030, "gate q=0.70", 0.30, m))
    print(f"  {'set':<40}{'phi':>7}{'C':>7}{'prog':>6}{'art':>6}")
    for tag, H, S, sl, pt, m in rows:
        C, phi = cluster_index(m)
        prog = "PASS" if abs(phi - 0.60) <= 0.05 else "FAIL"
        art = "PASS" if (C is not None and C >= 3.0) else "FAIL"
        print(f"  {tag:<40}{phi:>7.3f}{C:>7.2f}{prog:>6}{art:>6}")

if __name__ == "__main__":
    calibration()
    m_spray, m_film, Cs, Cf = counterexample()
    gate_family()
    fixed_phi_levers()
    three_sets()
    # side-by-side render of the counterexample
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(9, 4.6), dpi=140)
        for a, tag, m, C in ((ax[0], "FILM  $\\phi$=0.60", m_film, Cf),
                             (ax[1], "SPRAY $\\phi$=0.60", m_spray, Cs)):
            a.imshow(m, cmap="Blues", interpolation="nearest")
            a.set_title(f"{tag}   C={C:.2f}", fontsize=11)
            a.axis("off")
        fig.suptitle("same coverage 0.60, opposite reading", fontsize=11)
        fig.tight_layout()
        out = __file__.rsplit("/", 1)[0] + "/counterexample.png"
        fig.savefig(out)
        print(f"\nwrote {out}")
    except Exception as e:
        print("(render skipped:", e, ")")
