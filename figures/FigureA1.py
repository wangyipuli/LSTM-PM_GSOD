import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

from plot_style import COLORS, MM, panel_label, save, use_style

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "FigureA1")
OUT = os.path.join(HERE, "output")
IGBP_TYPES = ["ENF", "EBF", "DNF", "DBF", "MF", "CSH", "OSH", "WSA", "SAV", "GRA", "WET", "CRO", "CVM"]
SHORT_LEN, SEG_LEN, N_SEG = 30, 7, 26
NAMES = ["TA", "TD", "VPD", "WS", "PA", "P", "NDVI", "LSWI", "NIRv", "RA", "TMAX", "TMIN", "DTR"]
NV = len(NAMES)
NIN = 2 * NV
INK_H, SURFACE_H = "#000000", "#ffffff"
CMAP_VAL = LinearSegmentedColormap.from_list("val", [COLORS["blue"], "#9fc8e2", "#e9e9e9", "#f0b08a", COLORS["vermillion"]])
CMAP_MASK = LinearSegmentedColormap.from_list("mask", ["#dedede", COLORS["green"]])
VLIM = 2.5


def heat(ax, data, hatch_missing):
    nr, nc = data.shape
    rows = np.arange(nr)[:, None]
    val = np.ma.masked_array(data, mask=np.broadcast_to(rows >= NV, data.shape))
    msk = np.ma.masked_array(data, mask=np.broadcast_to(rows < NV, data.shape))
    im_v = ax.imshow(val, cmap=CMAP_VAL, vmin=-VLIM, vmax=VLIM, aspect="auto", interpolation="nearest")
    im_m = ax.imshow(msk, cmap=CMAP_MASK, vmin=0, vmax=1, aspect="auto", interpolation="nearest")
    if hatch_missing:
        for r, c in zip(*np.where(data[NV:] == 0)):
            ax.add_patch(Rectangle((c - 0.5, r - 0.5), 1, 1, fc="none", ec="#7f7f7f", hatch="//////", lw=0))
    ax.set_xticks(np.arange(-0.5, nc, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, nr, 1), minor=True)
    ax.grid(which="minor", color=SURFACE_H, lw=0.6)
    ax.axhline(NV - 0.5, color=INK_H, lw=0.6)
    ax.tick_params(which="both", length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    return im_v, im_m


def draw_inputs(xs, xl, site):
    Wf = 183.0
    hh = round(NIN * 2.45, 1)
    top2 = 7 + hh + 15
    Hf = top2 + hh + 33
    fig = plt.figure(figsize=(Wf * MM, Hf * MM))

    def place(left, top, width, height):
        return fig.add_axes([left / Wf, 1 - (top + height) / Hf, width / Wf, height / Hf])

    x0, w = 24.0, 142.0
    x_lab = -(x0 - 1.5) / w
    ax1 = place(x0, 7, w, hh)
    im_v, im_m = heat(ax1, xs, hatch_missing=True)
    ax1.set_yticks(range(NIN), NAMES + [f"Mask: {n}" for n in NAMES])
    T_, W_ = r"$\mathit{t}$", r"$\mathit{w}$"
    xt = sorted(set(range(SHORT_LEN - 1, -1, -5)) | {0})
    ax1.set_xticks(xt, [T_ if SHORT_LEN - 1 - k == 0 else f"{T_} − {SHORT_LEN - 1 - k}" for k in xt])
    ax1.set_xlabel("Day")
    panel_label(ax1, "a", f"Short-term sequence of one sample: last {SHORT_LEN} days (hatched, missing)", x=x_lab, y=1.03)
    ax2 = place(x0, top2, w, hh)
    heat(ax2, xl, hatch_missing=False)
    ax2.set_yticks(range(NIN), NAMES + [f"Valid fraction: {n}" for n in NAMES])
    span = SEG_LEN * N_SEG
    ticks = [0] + [k for k in range(4, N_SEG) if (N_SEG - 1 - k) % 10 == 0]
    lab = [W_ if N_SEG - 1 - k == 0 else f"{W_} − {N_SEG - 1 - k}" for k in ticks]
    lab[0] += f"\n(days {T_} − {span - 1} to {T_} − {span - SEG_LEN})"
    lab[-1] += f"\n(days {T_} − {SEG_LEN - 1} to {T_})"
    ax2.set_xticks(ticks, lab)
    ax2.set_xlabel(f"{SEG_LEN}-day segment")
    panel_label(ax2, "b", f"Long-term sequence of the same sample: {N_SEG} segments of {SEG_LEN} days (means; precipitation, sums)",
                x=x_lab, y=1.03)
    for top, im, lab in ((7, im_v, "Standardized value"), (top2, im_m, "Mask / valid fraction")):
        cb = fig.colorbar(im, cax=place(x0 + w + 2.5, top, 2.2, hh))
        cb.set_label(lab)
        cb.outline.set_visible(False)
        cb.ax.tick_params(length=0)

    n = len(IGBP_TYPES)
    cell, cw = 4.2, 6.6
    top3 = top2 + hh + 19
    grid = dict(edgecolors=SURFACE_H, linewidth=0.6)
    ax3 = place(x0, top3, n * cw, cell)
    onehot = np.zeros((1, n))
    onehot[0, IGBP_TYPES.index(site["land_cover_type"])] = 1
    ax3.pcolormesh(np.arange(n + 1), [0, 1], onehot, cmap=CMAP_MASK, vmin=0, vmax=1, **grid)
    ax3.set_xticks(np.arange(n) + 0.5, IGBP_TYPES)
    ax3.set_yticks([])
    ax3.set_xlabel("Land-cover type (one-hot)")
    panel_label(ax3, "c", f"Static attributes of the site ({site['site_id']})", x=-(x0 - 1.5) / (n * cw), y=1.75)
    items = [("Latitude / 90°", float(site["latitude"]) / 90.0, f"{float(site['latitude']):.2f}°", 1.0),
             ("Elevation / 1000 m", float(site["elevation_m"]) / 1000.0, f"{float(site['elevation_m']):.0f} m", VLIM)]
    axes3 = [ax3]
    for k, (lab, val, raw, lim) in enumerate(items):
        a = place(x0 + n * cw + 12 + k * 26, top3, cell, cell)
        a.pcolormesh([0, 1], [0, 1], [[val]], cmap=CMAP_VAL, vmin=-lim, vmax=lim, **grid)
        a.set_xticks([0.5], [f"{val:.2f}"])
        a.set_yticks([])
        a.set_xlabel(lab)
        a.set_title(raw, fontsize=6, pad=2)
        axes3.append(a)
    for a in axes3:
        a.tick_params(which="both", length=0)
        for sp in a.spines.values():
            sp.set_visible(False)

    os.makedirs(OUT, exist_ok=True)
    save(fig, os.path.join(OUT, "FigureA1.png"))


def main():
    use_style()
    xs = pd.read_csv(os.path.join(DATA, "short_term_sequence.csv"), index_col=0).to_numpy()
    xl = pd.read_csv(os.path.join(DATA, "long_term_sequence.csv"), index_col=0).to_numpy()
    site = pd.read_csv(os.path.join(DATA, "static_attributes.csv")).iloc[0]
    draw_inputs(xs, xl, site)


if __name__ == "__main__":
    main()
