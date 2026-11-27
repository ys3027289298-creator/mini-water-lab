#!/usr/bin/env python3
"""Crest sharpness metric  W = kappa / d  measured from a waterline silhouette.

World-space definition
    d      : distance between neighbouring crests        [m]
    kappa  : |d2y/dx2| at a crest                        [1/m]
    W      : kappa / d                                   [1/m^2]

Pixel-space identity (what is actually measured on an image)
    W = (kappa_px / d_px) * (4 * sigma_px / Hs)^2
where sigma_px is the RMS waterline excursion in pixels and Hs is the known
significant wave height.  The factor 4*sigma_px/Hs is the pixel scale [px/m].

Run:
    .venv/bin/python -I wave/analysis/crest_metric.py --all
Sub-commands: --render  --measure  --stats  --emit-header  --figures  --all
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REFS = os.path.join(HERE, "refs")
FIGS = os.path.join(HERE, "figs")

HS_REF = 0.60          # significant wave height, both reference images [m]
HOVER_FRAC = 0.15      # ambiguous band either side of the threshold
VIEW_M = 100.0         # orthographic frame width [m]
IMG_W, IMG_H = 3200, 800
ROW0 = 400.0           # mean waterline row [px]
G = 9.81

# --------------------------------------------------------------------------
# reference sea states: (amplitude weight, wavelength [m], phase [rad])
# amplitudes are renormalised so that 4*sigma = HS_REF exactly.
# --------------------------------------------------------------------------
PASS_SPEC = [(0.115, 8.0, 0.0), (0.075, 10.0, 2.1), (0.045, 12.5, 4.3)]
FAIL_SPEC = [(0.115, 18.0, 0.0), (0.075, 22.0, 2.1), (0.045, 28.0, 4.3)]
# counterexample: same Hs, same crest spacing, sharpness x3 (phase-locked 2nd harmonic)
CE_ROUND_SPEC = [(1.0, 12.0, 0.0)]
CE_SHARP_SPEC = [(1.0, 12.0, 0.0), (0.6408, 6.0, 0.0)]


def normalize(spec, Hs):
    """Scale the amplitudes so the frame's own RMS excursion gives 4*sigma = Hs.

    The components are not orthogonal over the finite 100 m frame, so the
    closed-form sum(A^2)/2 is only approximate; scale numerically instead and
    verify against the sampled frame."""
    A = np.array([s[0] for s in spec], dtype=float)
    base = [(float(a), float(lam), float(ph)) for a, lam, ph in
            zip(A, [s[1] for s in spec], [s[2] for s in spec])]
    x = np.linspace(0, VIEW_M, 200001)
    sigma = np.std(eta(base, x))
    scale = (Hs / 4.0) / sigma
    return [(float(a * scale), lam, ph) for a, lam, ph in base]


def components(spec, Hs=HS_REF):
    return normalize(spec, Hs)


def eta(comps, x):
    y = np.zeros_like(np.asarray(x, dtype=float))
    for A, lam, ph in comps:
        y += A * np.sin(2 * np.pi / lam * x + ph)
    return y


def eta_d2(comps, x):
    y = np.zeros_like(np.asarray(x, dtype=float))
    for A, lam, ph in comps:
        k = 2 * np.pi / lam
        y += -A * k * k * np.sin(k * x + ph)
    return y


# --------------------------------------------------------------------------
# rendering: orthographic side elevation, analytic antialiasing
# --------------------------------------------------------------------------
def render(comps, path, W=IMG_W, H=IMG_H, view=VIEW_M, row0=ROW0):
    ppm = W / view
    x = (np.arange(W) + 0.5) / ppm
    h = eta(comps, x)
    yline = row0 - h * ppm                       # float waterline row per column
    rows = np.arange(H)[:, None].astype(float)
    alpha = np.clip(rows + 1.0 - yline[None, :], 0.0, 1.0)   # analytic coverage
    alpha = np.clip(alpha, 0.0, 1.0)

    # sky: blue-grey vertical gradient
    g = np.linspace(0, 1, H)[:, None]
    sky = np.concatenate([150 - 45 * g, 190 - 45 * g, 212 - 40 * g], axis=1)
    sky = np.repeat(sky[:, None, :], W, axis=1)
    # water: dark teal, brighter just below the local surface (subsurface glow)
    depth = np.clip(rows + 1.0 - yline[None, :], 0.0, None)
    glow = 0.22 * np.exp(-depth / 9.0)
    base = np.array([13, 54, 76])
    deep = np.array([4, 20, 34])
    frac = np.clip(depth / 300.0, 0.0, 1.0)[:, :, None]
    water = (base[None, None, :] * (1 - frac) + deep[None, None, :] * frac)
    water = water + glow[:, :, None] * np.array([40, 70, 60])
    img = sky * (1 - alpha[:, :, None]) + water * alpha[:, :, None]
    img = np.clip(img, 0, 255).astype(np.uint8)
    from PIL import Image
    Image.fromarray(img).save(path)
    return dict(path=path, ppm=ppm, view=view, W=W, H=H, row0=row0)


# --------------------------------------------------------------------------
# extraction: subpixel waterline from luminance
# --------------------------------------------------------------------------
def extract_waterline(path, half=0.06):
    from PIL import Image
    rgb = np.asarray(Image.open(path).convert("RGB")).astype(np.float64)
    H, W, _ = rgb.shape
    L = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    band = max(4, int(H * half))
    rows = np.full(W, np.nan)
    for c in range(W):
        col = L[:, c]
        sky = np.median(col[:band])
        wat = np.median(col[-band:])
        mid = 0.5 * (sky + wat)
        below = np.where(col < mid)[0]
        if len(below) == 0:
            continue
        b = int(below[0])
        if b == 0:
            rows[c] = 0.0
            continue
        a = b - 1
        while a > 0 and col[a] < mid:
            a -= 1
        la, lb = col[a], col[b]
        rows[c] = a + (la - mid) / (la - lb) if la != lb else 0.5 * (a + b)
    return rows


# --------------------------------------------------------------------------
# filtering / measurement
# --------------------------------------------------------------------------
def _fft_lowpass(y, k1, k2):
    """Zero-phase low-pass via reflect padding + FFT; k in rad/px."""
    n = len(y)
    pad = n // 8
    yy = np.concatenate([y[pad:0:-1], y, y[-2:-pad - 2:-1]])
    Y = np.fft.rfft(yy)
    f = np.fft.rfftfreq(len(yy))            # cycles/px
    k = 2 * np.pi * f
    Hf = np.ones_like(k)
    taper = (k > k1) & (k < k2)
    Hf[taper] = 0.5 * (1 + np.cos(np.pi * (k[taper] - k1) / (k2 - k1)))
    Hf[k >= k2] = 0.0
    out = np.fft.irfft(Y * Hf, n=len(yy))[pad:pad + n]
    return out


def dominant_wavenumber(y):
    """Peak wavenumber [rad/px] from a Hann-windowed spectrum."""
    n = len(y)
    w = np.hanning(n)
    Y = np.fft.rfft((y - y.mean()) * w)
    f = np.fft.rfftfreq(n)
    P = np.abs(Y) ** 2
    P[0] = 0.0
    # ignore very low frequencies (detrended already) and the top 5%
    hi = int(0.95 * len(P))
    i = int(np.argmax(P[1:hi]) + 1)
    # parabolic refinement on log power
    if 0 < i < len(P) - 1:
        a, b, c = np.log(P[i - 1] + 1e-30), np.log(P[i] + 1e-30), np.log(P[i + 1] + 1e-30)
        den = (a - 2 * b + c)
        d = 0.5 * (a - c) / den if den != 0 else 0.0
    else:
        d = 0.0
    k_px = 2 * np.pi * (f[i] + d * (f[1] - f[0]))
    return k_px


def find_crests(x, y):
    d = np.gradient(y, x)
    cr = []
    for i in range(1, len(x)):
        if d[i - 1] > 0 and d[i] <= 0:
            t = d[i - 1] / (d[i - 1] - d[i])
            cr.append(x[i - 1] + t * (x[i] - x[i - 1]))
    cr = np.array(cr)
    if len(cr):
        cr = cr[np.interp(cr, x, y) > np.mean(y)]     # crests above mean only
    return cr


def measure_image(path, Hs=HS_REF, taper_lo=1.2, taper_hi=1.9,
                  edge_frac=0.04, return_profile=False):
    rows = extract_waterline(path)
    W = len(rows)
    x = np.arange(W) + 0.5
    y = -(rows - np.nanmedian(rows))          # px, up positive
    if np.isnan(y).any():
        y = np.where(np.isnan(y), np.nanmedian(y), y)
    sigma_px = float(np.std(y))
    s = 4.0 * sigma_px / Hs                   # px per metre
    k_pk = dominant_wavenumber(y)
    yf = _fft_lowpass(y, taper_lo * k_pk, taper_hi * k_pk)
    cr = find_crests(x, yf)
    cr = cr[(cr > edge_frac * W) & (cr < (1 - edge_frac) * W)]
    d_px = float(np.median(np.diff(cr)))
    # curvature: quadratic fit on the band-limited profile over +-d/12.
    # The window trades averaging bias (wide -> flatter fit, kappa low) against
    # jitter (narrow -> noisy); d/12 keeps the bias near 2% at <0.5% scatter.
    hw = d_px / 12.0
    kap = []
    for c in cr:
        m = np.abs(x - c) <= hw
        p = np.polyfit(x[m] - c, yf[m], 2)
        kap.append(abs(2 * p[0]))
    kappa_px = float(np.median(kap))
    d_m = d_px / s
    kappa_m = kappa_px * s
    Wm = kappa_px * s * s / d_px
    out = dict(path=path, n_crest=int(len(cr)), d_px=d_px, d_m=d_m,
               kappa_px=kappa_px, kappa_m=kappa_m, W=Wm,
               sigma_px=sigma_px, px_per_m=s, k_peak_px=k_pk,
               lambda_dom_m=2 * np.pi / (k_pk * s))
    if return_profile:
        out["profile"] = dict(x=x, y=y, yf=yf, crests=cr)
    return out


def truth(comps, view=VIEW_M, n=400000):
    x = np.linspace(0, view, n)
    y = eta(comps, x)
    sig = np.std(y)
    cr = find_crests(x, y)
    cr = cr[(cr > 0.04 * view) & (cr < 0.96 * view)]
    d = np.median(np.diff(cr))
    kap = np.median([-np.interp(c, x, eta_d2(comps, x)) for c in cr])
    return dict(d_m=float(d), kappa_m=float(kap), W=float(kap / d),
                Hs=float(4 * sig), n_crest=int(len(cr)))


# --------------------------------------------------------------------------
# reports
# --------------------------------------------------------------------------
def analyze_references():
    from PIL import Image  # noqa: F401  (availability check)
    os.makedirs(REFS, exist_ok=True)
    out = {}
    for name, spec in (("pass", PASS_SPEC), ("fail", FAIL_SPEC)):
        comps = components(spec)
        path = os.path.join(REFS, f"ref_{name}.png")
        render(comps, path)
        t = truth(comps)
        m = measure_image(path)
        out[name] = dict(components=comps, truth=t, measured=m)
    gp = out["pass"]["measured"]["W"]
    gf = out["fail"]["measured"]["W"]
    thr = float(np.sqrt(gp * gf))
    out["threshold"] = thr
    out["ratio"] = gp / gf
    return out


def fmt_components(comps):
    return " + ".join(f"{a:.4f}·sin(2πx/{lam:g} + {ph:.2f})" for a, lam, ph in comps)


def emit_header(res, path):
    thr = res["threshold"]
    gp = res["pass"]["measured"]["W"]
    gf = res["fail"]["measured"]["W"]
    dp = res["pass"]["measured"]["d_m"]
    df = res["fail"]["measured"]["d_m"]
    kp = res["pass"]["measured"]["kappa_m"]
    kf = res["fail"]["measured"]["kappa_m"]
    with open(path, "w") as f:
        f.write("/* auto-generated by wave/analysis/crest_metric.py -- do not edit */\n")
        f.write("#ifndef CREST_REF_H\n#define CREST_REF_H\n\n")
        f.write("/* Reference images: orthographic silhouettes, Hs = %.2f m for both,\n"
                "   frame width %.1f m, %dx%d px. Values are measured from the PNGs. */\n"
                % (HS_REF, VIEW_M, IMG_W, IMG_H))
        f.write("#define CREST_HS_REF        %.4ff\n" % HS_REF)
        f.write("#define CREST_REF_PASS_D    %.6ff   /* crest spacing [m] */\n" % dp)
        f.write("#define CREST_REF_PASS_K    %.8ff   /* crest curvature [1/m] */\n" % kp)
        f.write("#define CREST_REF_PASS_W    %.8ff   /* W = kappa/d [1/m^2] */\n" % gp)
        f.write("#define CREST_REF_FAIL_D    %.6ff\n" % df)
        f.write("#define CREST_REF_FAIL_K    %.8ff\n" % kf)
        f.write("#define CREST_REF_FAIL_W    %.8ff\n" % gf)
        f.write("#define CREST_THRESHOLD     %.8ff   /* geometric mean of the two refs */\n" % thr)
        f.write("\n/* hover-band: 15 percent either side of the threshold is ambiguous */\n")
        f.write("#define CREST_HOVER_FRAC    %.2ff\n" % HOVER_FRAC)
        f.write("#define CREST_BAND_LO       (CREST_THRESHOLD * (1.0f - CREST_HOVER_FRAC))\n")
        f.write("#define CREST_BAND_HI       (CREST_THRESHOLD * (1.0f + CREST_HOVER_FRAC))\n\n")
        f.write("#endif\n")


def print_report(res):
    for key in ("pass", "fail"):
        r = res[key]
        m, t = r["measured"], r["truth"]
        print(f"== {key.upper()} ==")
        print("  components  :", fmt_components(r["components"]))
        print("  truth       : d=%.3f m  kappa=%.5f /m  W=%.4e /m2  Hs=%.4f" %
              (t["d_m"], t["kappa_m"], t["W"], t["Hs"]))
        print("  measured    : d=%.3f m  kappa=%.5f /m  W=%.4e /m2  n=%d" %
              (m["d_m"], m["kappa_m"], m["W"], m["n_crest"]))
        print("  px scale    : %.3f px/m  dominant lambda=%.2f m" %
              (m["px_per_m"], m["lambda_dom_m"]))
        print("  rel. error  : d %+.1f%%  kappa %+.1f%%  W %+.1f%%" %
              (100 * (m["d_m"] / t["d_m"] - 1),
               100 * (m["kappa_m"] / t["kappa_m"] - 1),
               100 * (m["W"] / t["W"] - 1)))
    print()
    print("ratio W_pass / W_fail = %.2f" % res["ratio"])
    print("threshold = sqrt(W_pass*W_fail) = %.4e /m2" % res["threshold"])


def cmd_measure_file(path, hs=HS_REF, view_m=None):
    """Measure a real screenshot.  Scale comes from Hs (4*sigma_px/Hs); the
    horizontal scale is assumed isotropic with the vertical one."""
    m = measure_image(path, Hs=hs)
    print(f"file        : {path}")
    print(f"crests      : {m['n_crest']}")
    print(f"px scale    : {m['px_per_m']:.3f} px/m  (from Hs = {hs:.2f} m)")
    print(f"d           : {m['d_m']:.3f} m   ({m['d_px']:.1f} px)")
    print(f"kappa       : {m['kappa_m']:.5f} /m")
    print(f"W           : {m['W']:.4e} /m^2")
    print(f"dominant lam: {m['lambda_dom_m']:.2f} m")
    if view_m:
        print(f"frame width : {view_m:.1f} m")
    # threshold from the two reference measurements (same rule as crest_ref.h)
    gp = measure_image(os.path.join(REFS, "ref_pass.png"), Hs=HS_REF)["W"]
    gf = measure_image(os.path.join(REFS, "ref_fail.png"), Hs=HS_REF)["W"]
    thr = float(np.sqrt(gp * gf))
    lo, hi = thr * (1 - HOVER_FRAC), thr * (1 + HOVER_FRAC)
    if m["W"] >= hi:
        verdict = "PASS (够浪)"
    elif m["W"] <= lo:
        verdict = "FAIL (不够浪)"
    else:
        verdict = "HOVER (灰带，交人工)"
    print(f"threshold   : {thr:.4e} /m^2  (band {lo:.4e} .. {hi:.4e})")
    print(f"verdict     : {verdict}")
    m["verdict"] = verdict
    return m


def cmd_all():
    res = analyze_references()
    print_report(res)
    return res


# --------------------------------------------------------------------------
# counterexample: same height, sharpness x3
# --------------------------------------------------------------------------
def counterexample():
    """Two pure waves with identical Hs = 0.60 m.
    kappa = A k^2, so kappa ratio 3 needs lambda ratio sqrt(3)."""
    A = HS_REF / (2 * np.sqrt(2))            # single sine, 4*sigma = Hs
    lam_round = 18.0
    lam_sharp = lam_round / np.sqrt(3.0)
    c_round = [(A, lam_round, 0.0)]
    c_sharp = [(A, lam_sharp, 0.0)]
    rows = []
    for name, comps in (("round", c_round), ("sharp", c_sharp)):
        path = os.path.join(REFS, f"counterexample_{name}.png")
        render(comps, path)
        t = truth(comps)
        # calibrate the pixel scale with this frame's own Hs (as one would when
        # the wave-height statistic is supplied together with the screenshot)
        rows.append((name, comps, t, measure_image(path, Hs=t["Hs"])))
    return rows


# --------------------------------------------------------------------------
# figures
# --------------------------------------------------------------------------
def _style(plt):
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10,
        "text.color": "#0b0b0b", "axes.edgecolor": "#c3c2b7",
        "axes.labelcolor": "#52514e", "xtick.color": "#898781",
        "ytick.color": "#898781", "axes.facecolor": "#fcfcfb",
        "figure.facecolor": "#fcfcfb", "axes.grid": True,
        "grid.color": "#e1e0d9", "grid.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
    })


def figure_references(res):
    """Side-by-side reference crops.  The measurement runs on the full 1:1
    frame; the figure crops 40 m and stretches vertically 3x so the crests
    are legible in print."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    _style(plt)
    fig, axes = plt.subplots(2, 1, figsize=(12.4, 6.0))
    crop_m = 40.0
    vstretch = 3.0
    for ax, key, title in ((axes[0], "pass", "PASS reference"),
                           (axes[1], "fail", "FAIL reference")):
        p = os.path.join(REFS, f"ref_{key}.png")
        img = np.asarray(Image.open(p))
        m = res[key]["measured"]
        s_px = m["px_per_m"]
        crop_px = int(crop_m * s_px)
        x0 = int(0.06 * img.shape[1])
        img = img[:, x0:x0 + crop_px]
        ax.imshow(img, extent=[0, crop_m, -IMG_H / 4 * vstretch, 0],
                  aspect="auto")
        cr = find_crests(np.arange(IMG_W) + 0.5, m["profile_yf"])
        for c in cr:
            xm = (c - x0) / s_px
            if 0.5 < xm < crop_m - 0.5:
                ax.axvline(xm, color="#e34948", lw=1.0, alpha=0.8, ymax=0.34)
        ax.set_xlim(0, crop_m)
        ax.set_ylim(-IMG_H / 4 * vstretch, 0)
        ax.set_yticks([])
        ax.set_title(f"{title}   Hs = {HS_REF:.2f} m   d = {m['d_m']:.2f} m   "
                     f"kappa = {m['kappa_m']:.4f} /m   W = {m['W']:.2e} /m$^2$",
                     loc="left", fontsize=10.5, color="#0b0b0b")
    axes[-1].set_xlabel("world x [m] — 40 m crop, vertical 3x exaggerated; "
                        "red ticks = detected crests (measured on full 1:1 frame)")
    fig.tight_layout()
    out = os.path.join(FIGS, "fig1_references.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def figure_tradeoff(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _style(plt)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.6))
    lams = np.linspace(6, 40, 300)
    Hs = HS_REF
    A = Hs / (2 * np.sqrt(2))
    kappa = A * (2 * np.pi / lams) ** 2
    Wp = kappa / lams

    # left: the two raw quantities vs wavelength
    ax1.plot(lams, np.full_like(lams, Hs), color="#2a78d6", lw=2.4,
             label="wave height H (flat)")
    ax1.set_xlabel("wavelength lambda [m]")
    ax1.set_ylabel("H [m]", color="#2a78d6")
    ax1.set_ylim(0, 0.75)
    ax1.tick_params(axis="y", colors="#2a78d6")
    ax1b = ax1.twinx()
    ax1b.plot(lams, kappa, color="#eb6834", lw=2.4, label="crest curvature kappa")
    ax1b.set_ylabel("kappa [1/m]", color="#eb6834")
    ax1b.tick_params(axis="y", colors="#eb6834")
    ax1b.spines["right"].set_visible(True)
    ax1b.spines["right"].set_color("#c3c2b7")
    ax1b.grid(False)
    for key, col in (("pass", "#1baf7a"), ("fail", "#e34948")):
        m = res[key]["measured"]
        ax1.axvline(m["d_m"], color=col, ls="--", lw=1.1)
        ax1b.scatter([m["d_m"]], [m["kappa_m"]], color=col, s=42, zorder=5)
    ax1b.annotate("PASS", xy=(res["pass"]["measured"]["d_m"], res["pass"]["measured"]["kappa_m"]),
                  xytext=(6, 10), textcoords="offset points", color="#1baf7a", fontsize=9)
    ax1b.annotate("FAIL", xy=(res["fail"]["measured"]["d_m"], res["fail"]["measured"]["kappa_m"]),
                  xytext=(6, 10), textcoords="offset points", color="#e34948", fontsize=9)
    ax1.set_title("Height cannot separate the two frames", loc="left")

    # right: combined W vs wavelength (log y)
    ax2.semilogy(lams, Wp, color="#0b0b0b", lw=2.4,
                 label="single harmonic, Hs = 0.60 m")
    ax2.axhline(res["threshold"], color="#e34948", ls="--", lw=1.3)
    ax2.text(6.5, res["threshold"] * 1.25, f"threshold = {res['threshold']:.2e} /m$^2$",
             color="#e34948", fontsize=9)
    for key, col in (("pass", "#1baf7a"), ("fail", "#e34948")):
        m = res[key]["measured"]
        ax2.scatter([m["d_m"]], [m["W"]], color=col, s=52, zorder=5)
        ax2.annotate(key.upper(), xy=(m["d_m"], m["W"]), xytext=(7, 4),
                     textcoords="offset points", color=col, fontsize=9)
    ax2.legend(frameon=False, fontsize=8.5, loc="lower left")
    ax2.set_xlabel("crest spacing d [m]")
    ax2.set_ylabel("W = kappa / d  [1/m$^2$]")
    ax2.set_title("W separates them; threshold splits the references", loc="left")
    fig.tight_layout()
    out = os.path.join(FIGS, "fig2_separation.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def figure_counterexample(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _style(plt)
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.2, 4.3))
    colors = {"round": "#2a78d6", "sharp": "#eb6834"}
    x = np.linspace(0, 60, 6000)
    for name, comps, t, m in rows:
        lam = comps[0][1]
        ax1.plot(x, eta(comps, x) + (1.6 if name == "sharp" else 0.0),
                 color=colors[name], lw=1.8,
                 label=f"{name}: lambda={lam:.1f} m")
    ax1.set_xlim(0, 50)
    ax1.set_xlabel("world x [m]")
    ax1.set_ylabel("surface y [m] (offset)")
    ax1.set_title("Same Hs = 0.600 m, crest sharpness 3x apart", loc="left")
    ax1.legend(frameon=True, facecolor="#fcfcfb", edgecolor="none",
               fontsize=8.5, loc="center right")

    names = [r[0] for r in rows]
    hs = [r[2]["Hs"] for r in rows]
    kap = [r[2]["kappa_m"] for r in rows]
    ax2.bar(names, hs, color=[colors[n] for n in names], width=0.55)
    ax2.set_ylim(0, 0.8)
    ax2.axhline(HS_REF, color="#898781", lw=1.0, ls=":")
    ax2.set_ylabel("Hs [m]")
    for i, v in enumerate(hs):
        ax2.text(i, v + 0.02, f"{v:.3f}", ha="center", fontsize=9)
    ax2.set_title("Height gate: both pass", loc="left")

    ax3.bar(names, kap, color=[colors[n] for n in names], width=0.55)
    for i, v in enumerate(kap):
        ax3.text(i, v * 1.02, f"{v:.4f}", ha="center", fontsize=9)
    ax3.set_ylabel("crest curvature kappa [1/m]")
    ax3.set_title(f"Sharpness ratio = {kap[1]/kap[0]:.2f}x", loc="left")
    fig.tight_layout()
    out = os.path.join(FIGS, "fig3_counterexample.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def cmd_render():
    res = analyze_references()
    print("wrote", os.path.join(REFS, "ref_pass.png"))
    print("wrote", os.path.join(REFS, "ref_fail.png"))
    return res


def cmd_measure():
    res = analyze_references()
    print_report(res)
    return res


def cmd_stats():
    res = analyze_references()
    for key in ("pass", "fail"):
        m = res[key]["measured"]
        t = res[key]["truth"]
        print(f"{key}: Hs={HS_REF:.2f} d={m['d_m']:.3f} kappa={m['kappa_m']:.5f} "
              f"W={m['W']:.4e}  (truth W={t['W']:.4e}, err={100*(m['W']/t['W']-1):+.1f}%)")
    print(f"ratio={res['ratio']:.2f} threshold={res['threshold']:.4e}")
    return res


def cmd_header():
    res = analyze_references()
    path = os.path.join(HERE, "..", "src", "crest_ref.h")
    path = os.path.normpath(path)
    emit_header(res, path)
    print("wrote", path)
    return res


def cmd_counterexample():
    rows = counterexample()
    for name, comps, t, m in rows:
        print(f"{name}: Hs={t['Hs']:.4f} d={m['d_m']:.3f} kappa={m['kappa_m']:.5f} "
              f"W={m['W']:.4e} (truth W={t['W']:.4e})")
    print(f"kappa ratio = {rows[1][2]['kappa_m']/rows[0][2]['kappa_m']:.3f}"
          f"   W ratio = {rows[1][3]['W']/rows[0][3]['W']:.3f}")
    score = {name: ("PASS" if m["W"] >= 0 else "") for name, _, _, m in rows}
    del score
    return rows


def cmd_figures():
    os.makedirs(FIGS, exist_ok=True)
    res = analyze_references()
    # attach band-limited profiles for figure ticks
    for key in ("pass", "fail"):
        m = res[key]["measured"]
        p = os.path.join(REFS, f"ref_{key}.png")
        rows = extract_waterline(p)
        x = np.arange(len(rows)) + 0.5
        y = -(rows - np.nanmedian(rows))
        res[key]["measured"]["profile_yf"] = _fft_lowpass(y, 1.2 * m["k_peak_px"],
                                                         1.9 * m["k_peak_px"])
    outs = [figure_references(res), figure_tradeoff(res),
            figure_counterexample(counterexample())]
    for o in outs:
        print("wrote", o)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--measure", action="store_true")
    ap.add_argument("--stats", action="store_true")
    ap.add_argument("--emit-header", action="store_true")
    ap.add_argument("--counterexample", action="store_true")
    ap.add_argument("--figures", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--measure-file", metavar="PNG",
                    help="measure an arbitrary screenshot (needs --hs)")
    ap.add_argument("--hs", type=float, default=HS_REF,
                    help="significant wave height of that screenshot [m]")
    a = ap.parse_args(argv)
    if a.measure_file:
        cmd_measure_file(a.measure_file, a.hs)
        return 0
    if not any(vars(a).values()):
        a.measure = True
    if a.all:
        a.render = a.measure = a.stats = a.emit_header = True
        a.counterexample = a.figures = True
    if a.render:
        cmd_render()
    if a.measure:
        cmd_measure()
    if a.stats:
        cmd_stats()
    if a.emit_header:
        cmd_header()
    if a.counterexample:
        cmd_counterexample()
    if a.figures:
        cmd_figures()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
