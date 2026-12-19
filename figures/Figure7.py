import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from plot_style import COLORS, FONT_TICK, end_on_ticks, figure, panel_label, save, scatter_points, use_style

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "Figure7")
OUT = os.path.join(HERE, "output")

PAIR_KM = 25.0
DIST_EDGES = [0, 10, 25, 50]
W_M2 = r"W m$^{-2}$"
LE_LIM = (0, 250)
FIG1_CMAP = LinearSegmentedColormap.from_list("rdylbu_soft", plt.cm.RdYlBu_r(np.linspace(0.14, 1.0, 256)))
GS_GROUPS = {"Forests": ["ENF", "EBF", "DNF", "DBF", "MF"], "Shrublands and savannas": ["CSH", "OSH", "WSA", "SAV"],
             "Grasslands": ["GRA"], "Croplands": ["CRO", "CVM"], "Wetlands": ["WET"]}
GS_COLORS = dict(zip(GS_GROUPS, [COLORS["green"], COLORS["orange"], COLORS["yellow"], COLORS["vermillion"], COLORS["blue"]]))
BOX_WHIS = (10, 90)
BOX = dict(facecolor="white", alpha=0.75, edgecolor="none", pad=1.5)


def stats(o, s):
    k, b = np.polyfit(o, s, 1)
    return dict(R2=np.corrcoef(o, s)[0, 1] ** 2, RMSE=np.sqrt(np.mean((s - o) ** 2)), BIAS=np.mean(s - o), SLOPE=k, INTERCEPT=b, N=len(o))


def points(ax, o, s, lim, unit, name, cmap="viridis"):
    g = stats(o, s)
    lo, hi = lim
    first = f"CC = {np.sign(g['SLOPE']) * np.sqrt(g['R2']):.2f}"
    sc = scatter_points(ax, o, s, cmap)
    text = f"{first}\nRMSE = {g['RMSE']:.1f} {unit}\nbias = {g['BIAS']:+.1f} {unit}"
    ax.plot([lo, hi], [lo, hi], color=COLORS["gray"], lw=0.6, zorder=3)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.set_xlabel(f"Observed {name} ({unit})")
    ax.set_ylabel(f"Predicted {name} ({unit})")
    ax.text(0.03, 0.98, text, transform=ax.transAxes, ha="left", va="top", fontsize=FONT_TICK, bbox=BOX, zorder=6)
    return sc


def group_scatter(ax, m, x, y, lim):
    group = {t: g for g, ts in GS_GROUPS.items() for t in ts}
    for g, c in GS_COLORS.items():
        k = m["IGBP"].map(group) == g
        if k.any():
            ax.plot(m.loc[k, x], m.loc[k, y], ls="none", marker="o", ms=3.2, mfc=c, mec="black", mew=0.3, alpha=0.9, label=g)
    ax.plot(lim, lim, color=COLORS["gray"], lw=0.6, zorder=1)
    ax.set_xlim(*lim)
    ax.set_ylim(*lim)
    ax.set_box_aspect(1)


def note(ax, text, loc="upper left"):
    x, ha = (0.03, "left") if "left" in loc else (0.97, "right")
    y, va = (0.97, "top") if "upper" in loc else (0.03, "bottom")
    ax.text(x, y, text, transform=ax.transAxes, ha=ha, va=va, fontsize=FONT_TICK, bbox=BOX, zorder=6)


def main():
    use_style()
    os.makedirs(OUT, exist_ok=True)
    m = pd.read_csv(os.path.join(DATA, "site_pairs.csv"), dtype={"GSOD_ID": str})
    dn = pd.read_csv(os.path.join(DATA, "daily_pairs.csv"))
    near = m[m["DIST_KM"] <= PAIR_KM]

    fig, axes = figure(1, 3, width="double", height_mm=66)
    ax = axes[0]
    points(ax, dn["LE_OBS"].to_numpy(float), dn["LE_GSOD"].to_numpy(float), LE_LIM, W_M2, "LE", cmap=FIG1_CMAP)
    ax.set_xlabel(f"Observed daily LE at tower ({W_M2})")
    ax.set_ylabel(f"Estimated daily LE at GSOD station ({W_M2})")
    ax.set_box_aspect(1)
    note(ax, f"{len(near)} site pairs\n{len(dn):,} site-days", "lower right")
    cax = ax.inset_axes([0.64, 0.885, 0.31, 0.03])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0, 1), cmap=FIG1_CMAP), cax=cax, orientation="horizontal", ticks=[0, 1])
    cb.ax.set_xticklabels(["Low", "High"])
    cb.ax.tick_params(length=0, labelsize=FONT_TICK, pad=1.5)
    cb.ax.set_title("Point density", fontsize=FONT_TICK, pad=2)
    cb.outline.set_visible(False)
    ax = axes[1]
    labels = [f"{a}–{b}" for a, b in zip(DIST_EDGES[:-1], DIST_EDGES[1:])]
    cut = pd.cut(m["DIST_KM"], DIST_EDGES, labels=labels, include_lowest=True)
    data = [m.loc[cut == lab, "CC_GSOD"].to_numpy() for lab in labels]
    ax.boxplot(data, positions=np.arange(len(labels)), widths=0.55, patch_artist=True, showfliers=False, whis=BOX_WHIS, showcaps=False,
               medianprops=dict(color="black", lw=0.9), whiskerprops=dict(lw=0.5), boxprops=dict(lw=0.5, facecolor="#D9D9D9"))
    ax.set_xticks(np.arange(len(labels)), [f"{lab}\n(n = {len(x)})" for lab, x in zip(labels, data)])
    ax.set_xlabel("Distance between tower and GSOD station (km)")
    ax.set_ylabel("CC of daily LE per site pair")
    ax.set_ylim(top=1.0)
    end_on_ticks(ax, "y", lower=True)
    ax.set_box_aspect(1)
    ax = axes[2]
    group_scatter(ax, near, "RMSE_TOWER_INPUT", "RMSE_GSOD", (0, 60))
    note(ax, f"median\nflux tower: {near['RMSE_TOWER_INPUT'].median():.1f}\nGSOD station: {near['RMSE_GSOD'].median():.1f}", "upper left")
    ax.set_xlabel(f"RMSE at flux tower ({W_M2})")
    ax.set_ylabel(f"RMSE at GSOD station ({W_M2})")
    ax.legend(loc="lower right", handletextpad=0.3)
    for ax, letter, title in zip(axes.ravel(), "abc", ("Daily LE", "Agreement against distance", "RMSE of daily LE")):
        panel_label(ax, letter, title)
    save(fig, os.path.join(OUT, "Figure7.png"))


if __name__ == "__main__":
    main()
