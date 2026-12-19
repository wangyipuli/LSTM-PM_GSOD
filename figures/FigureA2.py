import os

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from plot_style import FONT_BODY, FONT_TICK, MM, PRODUCT_COLORS, save, use_style

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "FigureA2")
OUT = os.path.join(HERE, "output")
REGION_NAMES = ("North America", "Europe", "Tropics", "Other regions")
REGION_COLORS = dict(zip(REGION_NAMES, ("#7B5EA7", "#D1495B", "#3A9D5D", "#8C8C8C")))
PAIRS = (("gleam4_daily", "lstm_pm_daily", "GLEAM4 (daily)", PRODUCT_COLORS["GLEAM4"]), ("pmlv2_8day", "lstm_pm_8day", "PMLv2 (8-day)", PRODUCT_COLORS["PMLv2"]))


def site_region(d):
    """North America: north of 23.5°N and west of 50°W. Europe: north of 35°N, 15°W to 45°E. Tropics: 23.5°S to 23.5°N."""
    lat, lon = d["latitude"].to_numpy(float), d["longitude"].to_numpy(float)
    return np.where((lat > 23.5) & (lon < -50), "North America", np.where((lat > 35) & (lon > -15) & (lon < 45), "Europe", np.where(np.abs(lat) <= 23.5, "Tropics", "Other regions")))


def base_map(ax):
    ax.set_extent([-180, 180, -58, 84], crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.NaturalEarthFeature("physical", "land", "50m"), facecolor="#EDEDED", edgecolor="#BDBDBD", linewidth=0.2, zorder=1)
    ax.spines["geo"].set_linewidth(0.4)
    ax.spines["geo"].set_edgecolor("#8C8C8C")


def main():
    use_style()
    d = pd.read_csv(os.path.join(DATA, "site_metrics.csv"))
    d["region"] = site_region(d)
    w, TOP = 183.0, 8.0
    MAP_W = 104.0
    MAP_H = MAP_W / 2.343
    h = TOP + MAP_H + 8.0
    fig = plt.figure(figsize=(w * MM, h * MM))

    def place(left, top, width, height, **kw):
        return fig.add_axes([left / w, 1 - (top + height) / h, width / w, height / h], **kw)

    def title(left, letter, text):
        fig.text(left / w, 1 - (TOP - 2.5) / h, letter, fontsize=8, fontweight="bold", va="bottom", ha="left")
        fig.text((left + 4) / w, 1 - (TOP - 2.5) / h, text, fontsize=FONT_BODY, fontweight="bold", va="bottom", ha="left")

    ax = place(2.0, TOP, MAP_W, MAP_H, projection=ccrs.Robinson())
    base_map(ax)
    for r in REGION_NAMES[::-1]:
        x = d[d["region"] == r]
        ax.scatter(x["longitude"], x["latitude"], c=REGION_COLORS[r], s=5, linewidths=0.15, edgecolors="white", transform=ccrs.PlateCarree(), zorder=3)
    fig.legend(handles=[Line2D([], [], ls="none", marker="o", ms=3.0, mfc=REGION_COLORS[r], mec="none", label=f"{r} ({(d['region'] == r).sum()})") for r in REGION_NAMES],
               loc="upper center", bbox_to_anchor=((2.0 + MAP_W / 2) / w, 1 - (TOP + MAP_H + 2.0) / h), ncol=4, handletextpad=0.2, columnspacing=1.2, borderaxespad=0)
    title(2.0, "a", "Flux towers by region")
    BX = 2.0 + MAP_W + 16.0
    ax = place(BX, TOP + 2.0, w - BX - 3.0, MAP_H - 4.0)
    for j, (a, b, name, c) in enumerate(PAIRS):
        x = d.dropna(subset=[f"rmse_{a}", f"rmse_{b}"])
        x = x.assign(win=x[f"rmse_{b}"] < x[f"rmse_{a}"])
        for i, r in enumerate(REGION_NAMES):
            g = x.loc[x["region"] == r, "win"]
            pos = i + (j - 0.5) * 0.38
            ax.bar(pos, 100 * g.mean(), width=0.34, color=c, lw=0, zorder=3, label=name if i == 0 else None)
            ax.text(pos, 100 * g.mean() + 1.5, f"{100 * g.mean():.0f}%\n({len(g)})", ha="center", va="bottom", fontsize=FONT_TICK - 0.5, linespacing=1.0)
    ax.axhline(50, color="black", lw=0.5, ls=(0, (3, 2)), zorder=2)
    ax.set_xticks(range(len(REGION_NAMES)), [r.replace(" ", "\n") for r in REGION_NAMES])
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.6, len(REGION_NAMES) - 0.4)
    ax.set_ylim(0, 120)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.spines["left"].set_bounds(0, 100)
    ax.set_ylabel("Sites with lower RMSE for LSTM-PM (%)")
    ax.legend(title="Compared with", loc="upper right", ncol=2, handlelength=1.0, columnspacing=1.0, borderaxespad=0, bbox_to_anchor=(1.0, 1.02), alignment="right")
    title(BX - 12.0, "b", "Share of sites where LSTM-PM is more accurate")
    os.makedirs(OUT, exist_ok=True)
    save(fig, os.path.join(OUT, "FigureA2.png"))


if __name__ == "__main__":
    main()
