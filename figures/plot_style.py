import re
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

MM = 1 / 25.4
WIDTHS = {"double": 183}

COLORS = {
    "blue": "#0072B2", "orange": "#E69F00", "green": "#009E73", "vermillion": "#D55E00",
    "sky": "#56B4E9", "purple": "#CC79A7", "yellow": "#F0E442", "black": "#000000", "gray": "#8C8C8C",
    "light_gray": "#D9D9D9", "light_blue": "#A6CEE3",
}

PRODUCT_COLORS = {"LSTM-PM": "#1F5FAF", "GLEAM4": "#EE9B00", "PMLv2": "#2A9D8F"}

FONT_BODY, FONT_TICK, FONT_PANEL = 7, 6, 8


def font_in_use():
    path = font_manager.findfont(font_manager.FontProperties(family=plt.rcParams["font.sans-serif"]))
    return font_manager.FontProperties(fname=path).get_name()


def use_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "Helvetica", "Nimbus Sans", "DejaVu Sans"],
        "font.size": FONT_BODY,
        "axes.labelsize": FONT_BODY, "axes.titlesize": FONT_BODY,
        "xtick.labelsize": FONT_TICK, "ytick.labelsize": FONT_TICK,
        "legend.fontsize": FONT_TICK, "legend.frameon": False, "legend.handlelength": 1.2,
        "legend.borderaxespad": 0.3, "legend.labelspacing": 0.3,
        "axes.linewidth": 0.5, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "black", "axes.labelcolor": "black", "axes.labelpad": 2.5,
        "axes.grid": False, "axes.unicode_minus": False, "axes.axisbelow": True,
        "xtick.direction": "out", "ytick.direction": "out",
        "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "xtick.minor.width": 0.4, "ytick.minor.width": 0.4, "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
        "xtick.major.pad": 2, "ytick.major.pad": 2, "xtick.color": "black", "ytick.color": "black",
        "lines.linewidth": 1.0, "lines.markersize": 3, "patch.linewidth": 0.5,
        "hatch.linewidth": 0.4,
        "figure.facecolor": "white", "savefig.facecolor": "white", "figure.dpi": 150, "savefig.dpi": 600,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "mathtext.default": "regular",
    })

    fam = font_in_use()
    plt.rcParams.update({
        "mathtext.fontset": "custom", "mathtext.rm": fam, "mathtext.it": f"{fam}:italic", "mathtext.bf": f"{fam}:bold",
        "mathtext.sf": fam, "mathtext.cal": f"{fam}:italic", "mathtext.tt": fam, "mathtext.fallback": "stixsans",
    })


def figure(nrows=1, ncols=1, width="double", height_mm=80, **kwargs):
    w = WIDTHS.get(width, width)
    kwargs.setdefault("constrained_layout", True)
    return plt.subplots(nrows, ncols, figsize=(w * MM, height_mm * MM), **kwargs)


def panel_label(ax, letter, text=None, x=0.0, y=1.04):
    t = ax.text(x, y, letter, transform=ax.transAxes, fontsize=FONT_PANEL, fontweight="bold", va="bottom", ha="left")
    if text:
        text = re.sub(r"\$(.+?)\$", lambda m: r"$\mathbf{" + m.group(1) + "}$", text)
        ax.annotate(text, xy=(1, 0), xycoords=t, xytext=(4, 0), textcoords="offset points", fontsize=FONT_BODY, fontweight="bold", va="bottom", ha="left")


def end_on_ticks(ax, which="xy", lower=False):
    for name in which:
        axis = ax.xaxis if name == "x" else ax.yaxis
        get, put = (ax.get_xlim, ax.set_xlim) if name == "x" else (ax.get_ylim, ax.set_ylim)
        if axis.get_scale() != "linear":
            continue
        for _ in range(5):
            lo, hi = get()
            t = axis.get_majorticklocs()
            if lo > hi or len(t) < 2:
                break
            step = t[1] - t[0]
            new_hi = step * np.ceil(hi / step - 1e-6)
            new_lo = step * np.floor(lo / step + 1e-6) if lower else lo
            if np.isclose(new_hi, hi) and np.isclose(new_lo, lo):
                break
            put(new_lo, new_hi)
        lo, hi = get()
        if lo < hi:
            t = axis.get_majorticklocs()
            eps = 1e-9 * (hi - lo)
            axis.set_major_locator(plt.matplotlib.ticker.FixedLocator(t[(t >= lo - eps) & (t <= hi + eps)]))


def scatter_points(ax, x, y, cmap, kde=False, vmin=None):
    from matplotlib.colors import LogNorm
    from scipy.interpolate import RegularGridInterpolator
    from scipy.ndimage import gaussian_filter

    x, y = np.asarray(x, float), np.asarray(y, float)
    n = len(x)
    size = 0.6 if n > 200000 else 1.0 if n > 20000 else 2.5 if n > 2000 else 6.0
    with np.errstate(invalid="ignore", divide="ignore"):
        u = np.log10(x) if ax.get_xscale() == "log" else x
        v = np.log10(y) if ax.get_yscale() == "log" else y
    ok = np.isfinite(u) & np.isfinite(v)
    x, y, u, v = x[ok], y[ok], u[ok], v[ok]
    if kde:
        pts = np.column_stack([u, v])
        chol = np.linalg.cholesky(np.cov(pts.T))
        wht = np.linalg.solve(chol, (pts - pts.mean(0)).T).T
        bw = len(pts) ** (-1.0 / 6.0)
        rng = [[wht[:, k].min() - 4 * bw, wht[:, k].max() + 4 * bw] for k in (0, 1)]
        h, xe, ye = np.histogram2d(wht[:, 0], wht[:, 1], bins=500, range=rng)
        h = gaussian_filter(h, (bw / (xe[1] - xe[0]), bw / (ye[1] - ye[0])), mode="constant")
        f = RegularGridInterpolator(((xe[:-1] + xe[1:]) / 2, (ye[:-1] + ye[1:]) / 2), h, bounds_error=False, fill_value=None)
        z = np.clip(f(wht), 0, None)
        z = z / z.max()
        norm = LogNorm(vmin=vmin, vmax=1.0)
    else:
        h, xe, ye = np.histogram2d(u, v, bins=150)
        h = gaussian_filter(h, 1.0)
        f = RegularGridInterpolator(((xe[:-1] + xe[1:]) / 2, (ye[:-1] + ye[1:]) / 2), h, bounds_error=False, fill_value=None)
        z = np.clip(f(np.column_stack([u, v])), 1e-3, None)
        norm = LogNorm(vmin=max(z.min(), 1.0), vmax=z.max()) if z.max() > 50 else None
    order = np.argsort(z)
    return ax.scatter(x[order], y[order], c=z[order], cmap=cmap, norm=norm, linewidths=0, rasterized=len(x) > 5000, s=size)


def save(fig, path):
    base = os.path.splitext(path)[0]
    fig.savefig(base + ".png", dpi=600)
    plt.close(fig)
