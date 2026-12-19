import os

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm, ListedColormap

from plot_style import FONT_BODY, FONT_TICK, MM, PRODUCT_COLORS, panel_label, save, use_style

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "Figure4")
OUT = os.path.join(HERE, "output")
W_M2 = r"W m$^{-2}$"
BOX = dict(facecolor="white", alpha=0.75, edgecolor="none", pad=1.5)
C_PM, C_GL, C_PML = PRODUCT_COLORS["LSTM-PM"], PRODUCT_COLORS["GLEAM4"], PRODUCT_COLORS["PMLv2"]
LINES = {"lstm_pm_daily": ("LSTM-PM (daily)", C_PM, "-"), "gleam4_daily": ("GLEAM4 (daily)", C_GL, "-"),
         "lstm_pm_8day": ("LSTM-PM (8-day)", C_PM, (0, (4, 2))), "pmlv2_8day": ("PMLv2 (8-day)", C_PML, "-")}
DIST_LIMS = {"cc": (0.4, 1.0), "rmse": (0, 50), "bias": (-30, 30)}
DIST_TICKS = {"cc": np.arange(0.4, 1.01, 0.1), "rmse": np.arange(0, 51, 10), "bias": np.arange(-30, 31, 10)}


def line_handles(keys=LINES):
    return [plt.matplotlib.lines.Line2D([], [], color=LINES[k][1], ls=LINES[k][2], lw=1.1, label=LINES[k][0]) for k in keys]


def base_map(ax):
    ax.set_extent([-180, 180, -58, 84], crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.NaturalEarthFeature("physical", "land", "50m"), facecolor="#EDEDED", edgecolor="#BDBDBD", linewidth=0.2, zorder=1)
    ax.spines["geo"].set_linewidth(0.4)
    ax.spines["geo"].set_edgecolor("#8C8C8C")


def main():
    use_style()
    cmp = pd.read_csv(os.path.join(DATA, "site_metrics.csv"))
    TOP, PH = 9.0, 46.0
    MAP_TOP = TOP + PH + 21.0
    w = 183.0
    LEFT, RIGHT, GAP = 6.0, 179.0, 7.0
    MAP_W = (RIGHT - LEFT - GAP) / 2
    MAP_H = MAP_W / 2.343
    h = MAP_TOP + MAP_H + 15.0
    fig = plt.figure(figsize=(w * MM, h * MM))

    def place(left, top, width, height, **kw):
        return fig.add_axes([left / w, 1 - (top + height) / h, width / w, height / h], **kw)

    P0, PW, PSTEP = 17.0, 50.0, 56.0
    for k, (letter, col, lab, title) in enumerate((("a", "cc", "Per-site CC", "Correlation"), ("b", "rmse", f"Per-site RMSE ({W_M2})", "RMSE"),
                                                   ("c", "bias", f"Per-site bias, estimated − observed ({W_M2})", "Bias"))):
        ax = place(P0 + k * PSTEP, TOP, PW, PH)
        for key in ("pmlv2_8day", "lstm_pm_8day", "gleam4_daily", "lstm_pm_daily"):
            name, c, ls = LINES[key]
            v = np.sort(cmp[f"{col}_{key}"].dropna().to_numpy())
            ax.step(v, np.arange(1, len(v) + 1) / len(v), where="post", color=c, ls=ls, lw=1.4 if key.startswith("lstm_pm") else 1.0, zorder=3)
        if col == "bias":
            ax.axvline(0, color="black", lw=0.4, zorder=0)
        ax.set_xlim(*DIST_LIMS[col])
        ax.set_xticks(DIST_TICKS[col])
        ax.set_xlabel(lab)
        ax.set_ylim(0, 1)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0", "0.25", "0.5", "0.75", "1"] if k == 0 else [])
        if k == 0:
            ax.set_ylabel("Cumulative fraction of sites")
            ax.legend(handles=line_handles(), loc="upper left", handlelength=1.8, borderaxespad=0.3)
        panel_label(ax, letter, title, y=1.03, x=(LEFT - P0) / PW if k == 0 else 0.0)
    edges = [-12, -8, -4, 0, 4, 8, 12]
    div = ListedColormap(np.vstack([plt.cm.PuOr(np.array([0.20, 0.30, 0.40])), plt.cm.RdBu(np.array([0.60, 0.72, 0.84]))]))
    div.set_under(plt.cm.PuOr(0.07))
    div.set_over(plt.cm.RdBu(0.95))
    norm = BoundaryNorm(edges, div.N)
    proj = ccrs.Robinson()
    for letter, a, b, title, left in (("d", "gleam4_daily", "lstm_pm_daily", "Daily RMSE, GLEAM4 minus LSTM-PM", LEFT),
                                      ("e", "pmlv2_8day", "lstm_pm_8day", "8-day RMSE, PMLv2 minus LSTM-PM", LEFT + MAP_W + GAP)):
        d = cmp.assign(D=cmp[f"rmse_{a}"] - cmp[f"rmse_{b}"]).dropna(subset=["D"])
        d = d.reindex(d["D"].abs().sort_values().index)
        ax = place(left, MAP_TOP, MAP_W, MAP_H, projection=proj)
        base_map(ax)
        sc = ax.scatter(d["longitude"], d["latitude"], c=d["D"], cmap=div, norm=norm, s=5, linewidths=0.15, edgecolors="white",
                        transform=ccrs.PlateCarree(), zorder=3)
        ax.text(0.105, 0.03, f"LSTM-PM lower at {(d['D'] > 0).mean():.0%}\nof {len(d)} sites", transform=ax.transAxes, ha="left", va="bottom", fontsize=FONT_TICK, bbox=BOX, zorder=6)
        fig.text(left / w, 1 - (MAP_TOP - 2.5) / h, letter, fontsize=8, fontweight="bold", va="bottom", ha="left")
        fig.text((left + 4) / w, 1 - (MAP_TOP - 2.5) / h, title, fontsize=FONT_BODY, fontweight="bold", va="bottom", ha="left")
    CB_W = 56.0
    cax = place((w - CB_W) / 2, MAP_TOP + MAP_H + 4.0, CB_W, 1.5)
    cb = fig.colorbar(sc, cax=cax, orientation="horizontal", extend="both", ticks=edges, spacing="proportional", extendfrac=0.08)
    cb.set_label(f"Difference in per-site RMSE, product − LSTM-PM ({W_M2})", labelpad=2)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0)
    cax.text(-0.17, 0.5, "Product better", transform=cax.transAxes, ha="right", va="center", fontsize=FONT_TICK)
    cax.text(1.17, 0.5, "LSTM-PM better", transform=cax.transAxes, ha="left", va="center", fontsize=FONT_TICK)
    os.makedirs(OUT, exist_ok=True)
    save(fig, os.path.join(OUT, "Figure4.png"))


if __name__ == "__main__":
    main()
