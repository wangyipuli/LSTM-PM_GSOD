import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from plot_style import COLORS, FONT_TICK, end_on_ticks, figure, panel_label, save, scatter_points, use_style

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "Figure6")
OUT = os.path.join(HERE, "output")

IGBP_TYPES = ["ENF", "EBF", "DNF", "DBF", "MF", "CSH", "OSH", "WSA", "SAV", "GRA", "WET", "CRO", "CVM"]
FIG1_CMAP = LinearSegmentedColormap.from_list("rdylbu_soft", plt.cm.RdYlBu_r(np.linspace(0.14, 1.0, 256)))
FIG1_LIMS = {"A": (-50, 300), "ga": (1e-2, 1.0)}
FIG1_VMIN = {"A": 0.06, "ga": 0.08}
GS_GROUPS = {"Forests": ["ENF", "EBF", "DNF", "DBF", "MF"], "Shrublands and savannas": ["CSH", "OSH", "WSA", "SAV"],
             "Grasslands": ["GRA"], "Croplands": ["CRO", "CVM"], "Wetlands": ["WET"]}
GS_COLORS = dict(zip(GS_GROUPS, [COLORS["green"], COLORS["orange"], COLORS["yellow"], COLORS["vermillion"], COLORS["blue"]]))
BOX_WHIS = (10, 90)
W_M2 = r"W m$^{-2}$"
BOX = dict(facecolor="white", alpha=0.75, edgecolor="none", pad=1.5)


def points(ax, o, s, lim, unit, name, shown, vmin, log=False):
    lo, hi = lim
    if log:
        ax.set_xscale("log")
        ax.set_yscale("log")
    scatter_points(ax, o[shown], s[shown], FIG1_CMAP, kde=True, vmin=vmin)
    text = f"CC = {np.corrcoef(o, s)[0, 1]:.2f}\nRMSE = {np.sqrt(np.mean((s - o) ** 2)):.1f} {unit}\nbias = {np.mean(s - o):+.1f} {unit}"
    ax.plot([lo, hi], [lo, hi], color=COLORS["gray"], lw=0.6, zorder=3)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.set_xlabel(f"Observed {name} ({unit})")
    ax.set_ylabel(f"Predicted {name} ({unit})")
    ax.text(0.03, 0.98, text, transform=ax.transAxes, ha="left", va="top", fontsize=FONT_TICK, bbox=BOX, zorder=6)


def count_note(ax, sites, n):
    ax.text(0.98, 0.03, f"{sites} sites\n{n:,} site-days", transform=ax.transAxes, ha="right", va="bottom", fontsize=FONT_TICK, bbox=BOX, zorder=6)


def type_boxes(ax, site, col, obs):
    types = [t for t in IGBP_TYPES if (site["IGBP"] == t).any()]
    data = [site.loc[site["IGBP"] == t, col].to_numpy() for t in types]
    bp = ax.boxplot(data, positions=np.arange(len(types)), vert=False, widths=0.62, patch_artist=True, showfliers=False, whis=BOX_WHIS, showcaps=False,
                    medianprops=dict(color="black", lw=0.9), whiskerprops=dict(lw=0.5), boxprops=dict(lw=0.5))
    type_group = {t: g for g, ts in GS_GROUPS.items() for t in ts}
    for box, t in zip(bp["boxes"], types):
        box.set_facecolor(GS_COLORS[type_group[t]])
        box.set_alpha(0.8)
    ax.plot([site.loc[site["IGBP"] == t, obs].median() for t in types], np.arange(len(types)), ls="none", marker="o", ms=3.2, mfc="white", mec="black", mew=0.7, zorder=5)
    ax.set_yticks(np.arange(len(types)), [f"{t} ({len(d)})" for t, d in zip(types, data)])
    ax.set_ylim(len(types) - 0.4, -0.6)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(left=0)
    return max(np.percentile(d, BOX_WHIS[1]) for d in data)


def main():
    use_style()
    pairs_a = pd.read_csv(os.path.join(DATA, "panel_a_daily_A_pairs.csv.gz"))
    pairs_d = pd.read_csv(os.path.join(DATA, "panel_d_daily_ga_pairs.csv.gz"))
    counts = pd.read_csv(os.path.join(DATA, "panel_ad_counts.csv")).set_index("panel")
    season = pd.read_csv(os.path.join(DATA, "panel_be_seasonal_cycle.csv"))
    site = pd.read_csv(os.path.join(DATA, "panel_cf_site_medians.csv"))

    fig, axes = figure(2, 3, width="double", height_mm=133)
    gray = COLORS["gray"]
    L = plt.matplotlib.lines.Line2D
    MM_S = r"mm s$^{-1}$"
    points(axes[0, 0], pairs_a["observed"].to_numpy(float), pairs_a["predicted"].to_numpy(float), FIG1_LIMS["A"], W_M2, "$A_e$",
           pairs_a["shown"].to_numpy() == 1, FIG1_VMIN["A"])
    count_note(axes[0, 0], counts.loc["a", "n_sites"], int(counts.loc["a", "n_site_days"]))
    points(axes[1, 0], pairs_d["observed"].to_numpy(float) * 1000.0, pairs_d["predicted"].to_numpy(float) * 1000.0, tuple(1000.0 * x for x in FIG1_LIMS["ga"]), MM_S, "$g_a$",
           pairs_d["shown"].to_numpy() == 1, FIG1_VMIN["ga"], log=True)
    count_note(axes[1, 0], counts.loc["d", "n_sites"], int(counts.loc["d", "n_site_days"]))
    for ax in (axes[1, 0].xaxis, axes[1, 0].yaxis):
        ax.set_major_formatter(plt.matplotlib.ticker.FormatStrFormatter("%g"))
    for r, (name, sym, unit, key) in enumerate((("A", "$A_e$", W_M2, "A"), ("ga", "$g_a$", MM_S, "GA"))):
        ax = axes[r, 1]
        for g in GS_GROUPS:
            t = season[(season["variable"] == name) & (season["group"] == g)].set_index("month")
            ax.plot(t.index, t["predicted"], color=GS_COLORS[g], lw=1.0, zorder=3)
            ax.plot(t.index, t["observed"], ls="none", marker="o", ms=2.6, mfc="white", mec=GS_COLORS[g], mew=0.7, zorder=4)
        ax.set_xticks(range(1, 13), list("JFMAMJJASOND"))
        ax.set_xlim(0.5, 12.5)
        ax.set_xlabel("Month")
        ax.set_ylabel(f"{sym} ({unit})")
        ax.set_ylim(bottom=0)
        end_on_ticks(ax, "y")
        panel_label(ax, "be"[r], f"Seasonal cycle of {sym}")
        ax = axes[r, 2]
        st = site.rename(columns={"igbp": "IGBP", f"{name}_predicted": key, f"{name}_observed": f"{key}_OBS"}).dropna(subset=[key])
        ax.set_xlim(0, max(type_boxes(ax, st, key, f"{key}_OBS"), st.groupby("IGBP")[f"{key}_OBS"].median().max()))
        end_on_ticks(ax, "x")
        ax.set_xlabel(f"{sym}, site median ({unit})")
        panel_label(ax, "cf"[r], f"{sym} by land-cover type")
    for ax in axes.ravel():
        ax.set_box_aspect(1)
    panel_label(axes[0, 0], "a", "Available energy $A_e$, daily")
    panel_label(axes[1, 0], "d", "Aerodynamic conductance $g_a$, daily")
    fig.legend(handles=[L([], [], color=GS_COLORS[g], lw=1.0, label=g) for g in GS_GROUPS] +
                       [L([], [], color=gray, lw=1.0, label="Predicted"), L([], [], ls="none", marker="o", ms=2.8, mfc="white", mec=gray, mew=0.7, label="Observed")],
               loc="outside upper right", ncol=7, handletextpad=0.4, handlelength=1.3, columnspacing=1.2)
    fig.canvas.draw()
    y0 = fig.legends[0].get_window_extent().transformed(fig.transFigure.inverted())
    yc, x0 = (y0.y0 + y0.y1) / 2, axes[0, 0].get_position().x0
    cax = fig.add_axes([x0 + 0.098, yc - 0.004, 0.07, 0.008])
    cax.set_in_layout(False)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0, 1), cmap=FIG1_CMAP), cax=cax, orientation="horizontal", ticks=[])
    cb.outline.set_visible(False)
    fig.text(x0 + 0.093, yc, "Point density: low", ha="right", va="center", fontsize=FONT_TICK)
    fig.text(x0 + 0.173, yc, "high", ha="left", va="center", fontsize=FONT_TICK)
    os.makedirs(OUT, exist_ok=True)
    save(fig, os.path.join(OUT, "Figure6.png"))


if __name__ == "__main__":
    main()
