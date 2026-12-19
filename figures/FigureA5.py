import os

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Rectangle

from plot_style import FONT_BODY, FONT_TICK, MM, save, use_style

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "FigureA5")
OUT = os.path.join(HERE, "output")
REGIONS = {"S United States": (-106.0, -80.0, 25.0, 37.0), "SE South America": (-66.0, -45.0, -40.0, -22.0),
           "S Africa": (14.0, 36.0, -35.0, -15.0), "NE Australia": (138.0, 154.0, -27.0, -15.0)}      # west, east, south, north; the regions of Figure 11
AI_BOUNDS = (0.5, 0.75, 1.0, 1.5)                  # classes of P/PET after McVicar et al. (2012)
AI_COLORS = ("#8C3B0C", "#DE8F2D", "#F3E24F", "#8CC63F", "#2F6DB5")
RED, BLUE = "#C8281E", "#1F4FB4"


def base_map(ax):
    ax.set_extent([-180, 180, -58, 84], crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.NaturalEarthFeature("physical", "land", "50m"), facecolor="#EDEDED", edgecolor="#BDBDBD", linewidth=0.2, zorder=1)
    ax.spines["geo"].set_linewidth(0.4)
    ax.spines["geo"].set_edgecolor("#8C8C8C")


def in_box(x, box):
    return x["longitude"].between(box[0], box[1]) & x["latitude"].between(box[2], box[3])


def main():
    use_style()
    f = np.load(os.path.join(DATA, "p_pet_2001_2023.npz"))
    lat, lon, ai = f["lat"], f["lon"], f["p_pet"]
    s = pd.read_csv(os.path.join(DATA, "gsod_sites.csv"))
    w, MW, TOP0, L0 = 183.0, 118.0, 7.0, 2.0
    MH = MW / 2.343
    h = TOP0 + MH + 15.0
    fig = plt.figure(figsize=(w * MM, h * MM))

    def place(left, top, width, height, **kw):
        return fig.add_axes([left / w, 1 - (top + height) / h, width / w, height / h], **kw)

    def title(left, letter, text):
        fig.text(left / w, 1 - (TOP0 - 2.0) / h, letter, fontsize=8, fontweight="bold", va="bottom", ha="left")
        fig.text((left + 4) / w, 1 - (TOP0 - 2.0) / h, text, fontsize=FONT_BODY, fontweight="bold", va="bottom", ha="left")

    ax = place(L0, TOP0, MW, MH, projection=ccrs.Robinson())
    base_map(ax)
    ax.pcolormesh(lon, lat, ai, cmap=ListedColormap(AI_COLORS), norm=BoundaryNorm([0, *AI_BOUNDS, 1e9], len(AI_COLORS)), transform=ccrs.PlateCarree(), zorder=1.5, rasterized=True)
    ax.add_feature(cfeature.NaturalEarthFeature("physical", "lakes", "50m"), facecolor="white", edgecolor="none", zorder=1.8)
    ax.add_feature(cfeature.NaturalEarthFeature("physical", "coastline", "50m"), facecolor="none", edgecolor="#5F5F5F", linewidth=0.25, zorder=2)
    for i, box in enumerate(REGIONS.values()):
        ax.add_patch(Rectangle((box[0], box[2]), box[1] - box[0], box[3] - box[2], fill=False, ec="black", lw=0.8, transform=ccrs.PlateCarree(), zorder=4))
        ax.text(box[0], box[3] + 2, str(i + 1), transform=ccrs.PlateCarree(), ha="left", va="bottom", fontsize=FONT_TICK, fontweight="bold", zorder=5)
    title(L0, "a", "Ratio of precipitation to potential evapotranspiration")
    # legend: five color classes with the class limits, split at 1.0 into water-limited and energy-limited
    LW, LH = 50.0, 3.0
    lg = place(L0 + (MW - LW) / 2, TOP0 + MH + 5.5, LW, LH)
    for k, c in enumerate(AI_COLORS):
        lg.add_patch(Rectangle((k, 0), 1, 1, fc=c, ec="none"))
    lg.set_xlim(0, 5)
    lg.set_ylim(0, 1)
    lg.set_yticks([])
    lg.set_xticks(range(1, 5), labels=[f"{b:g}" if b != 1 else "1.0" for b in AI_BOUNDS])
    lg.tick_params(axis="x", length=0, pad=1.5)
    for sp in lg.spines.values():
        sp.set_visible(False)
    lg.plot([3, 3], [0, 2.3], color="black", lw=0.6, ls=(0, (1.5, 1.5)), clip_on=False)
    lg.annotate("", xy=(1.55, 1.42), xytext=(2.85, 1.42), xycoords="data", annotation_clip=False, arrowprops=dict(arrowstyle="-|>", color=RED, lw=1.0, mutation_scale=6))
    lg.annotate("", xy=(4.45, 1.42), xytext=(3.15, 1.42), xycoords="data", annotation_clip=False, arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=1.0, mutation_scale=6))
    lg.text(2.85, 1.75, "Water-limited", ha="right", va="bottom", fontsize=FONT_TICK, color=RED, clip_on=False)
    lg.text(3.15, 1.75, "Energy-limited", ha="left", va="bottom", fontsize=FONT_TICK, color=BLUE, clip_on=False)
    lg.text(-0.25, 0.5, "Drier", ha="right", va="center", fontsize=FONT_TICK, color=RED, fontstyle="italic", clip_on=False)
    lg.text(5.25, 0.5, "Wetter", ha="left", va="center", fontsize=FONT_TICK, color=BLUE, fontstyle="italic", clip_on=False)
    fig.text((L0 + MW / 2) / w, 1.2 / h, "P/PET", ha="center", va="bottom", fontsize=FONT_BODY)
    # panel b: P/PET at the GSOD sites of each region (box: quartiles, whiskers: 5th to 95th percentile)
    BX = L0 + MW + 22.0
    ax = place(BX, TOP0 + 3.0, w - BX - 4.0, MH - 4.0)
    names = list(REGIONS)
    groups = [s.loc[in_box(s, REGIONS[n]), "p_pet"].dropna() for n in names]
    ax.axvline(1, color="black", lw=0.6, ls=(0, (1.5, 1.5)), zorder=1)
    ax.boxplot(groups, positions=range(len(names), 0, -1), orientation="horizontal", whis=(5, 95), showfliers=False, widths=0.5, patch_artist=True,
               boxprops=dict(facecolor="#D9D9D9", edgecolor="black", linewidth=0.6), medianprops=dict(color="black", linewidth=1.0),
               whiskerprops=dict(color="black", linewidth=0.6), capprops=dict(linewidth=0))
    ax.set_xscale("log")
    ax.set_xlim(0.1, 2)
    ax.set_xticks([0.1, 0.25, 0.5, 1, 2], labels=["0.1", "0.25", "0.5", "1.0", "2.0"])
    ax.minorticks_off()
    ax.set_yticks(range(len(names), 0, -1), labels=[f"{i + 1}  {n}\n(n = {len(g):,})" for i, (n, g) in enumerate(zip(names, groups))])
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(0.4, len(names) + 1.0)
    ax.set_xlabel("P/PET at GSOD stations")
    ax.text(0.93, len(names) + 0.95, "Water-\nlimited", ha="right", va="top", fontsize=FONT_TICK, color=RED)
    ax.text(1.08, len(names) + 0.95, "Energy-\nlimited", ha="left", va="top", fontsize=FONT_TICK, color=BLUE)
    title(BX - 20.0, "b", "The four regions")
    os.makedirs(OUT, exist_ok=True)
    save(fig, os.path.join(OUT, "FigureA5.png"))


if __name__ == "__main__":
    main()
