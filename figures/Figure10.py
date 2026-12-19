import os

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.ndimage import distance_transform_edt, gaussian_filter, zoom

from plot_style import FONT_TICK, MM, PRODUCT_COLORS, end_on_ticks, panel_label, save, use_style

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "Figure10")
OUT = os.path.join(HERE, "output")

PRODUCTS = {"GLEAM": ("GLEAM4", PRODUCT_COLORS["GLEAM4"]), "PML": ("PMLv2", PRODUCT_COLORS["PMLv2"])}
C_OWN = PRODUCT_COLORS["LSTM-PM"]
DROUGHT_EVENTS = {"Central United States": (2012, (6, 7, 8), (-106.0, -80.0, 30.0, 49.0), 30),
                  "Europe": (2022, (6, 7, 8), (-11.0, 32.0, 36.0, 60.0), 15)}
DROUGHT_SPEI = -1.5
TOWER_MIN_N = 3
MONTH_ABBR = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
W_M2 = r"W m$^{-2}$"
NAME = "LSTM-PM"
BOX = dict(facecolor="white", alpha=0.75, edgecolor="none", pad=1.5)


def main():
    use_style()
    os.makedirs(OUT, exist_ok=True)
    events = DROUGHT_EVENTS
    C_DRY = C_OWN
    w, ROW, PH, FOOT = 183.0, 49.0, 37.0, 11.5
    last = len(events) - 1
    MAP_L, MAP_W = 11.0, 52.0
    AREA_GRAYS = ["#CFCFCF", "#E4E4E4", "#F2F2F2"]
    C_BAND = "#F6EFDD"
    h = ROW * len(events) + FOOT
    fig = plt.figure(figsize=(w * MM, h * MM))

    def place(left, top, width, height, **kw):
        return fig.add_axes([left / w, 1 - (top + height) / h, width / w, height / h], **kw)

    letters = iter("abcdefghijkl")
    months = np.arange(1, 13)
    for r, (name, (year, core, box, lim)) in enumerate(events.items()):
        lon0, lon1, lat0, lat1 = box
        slug = name.lower().replace(" ", "_")
        c = pd.read_csv(os.path.join(DATA, f"gsod_sites_{slug}.csv"), dtype={"GSOD_ID": str})
        mt = pd.read_csv(os.path.join(DATA, f"monthly_anomaly_{slug}.csv")).set_index("MONTH").reindex(months)
        field = np.load(os.path.join(DATA, f"spei3_{slug}.npz"))
        top = r * ROW + 7.0
        ax = place(MAP_L, top, MAP_W, PH, projection=ccrs.PlateCarree())
        ax.set_extent([lon0, lon1, lat0, lat1], crs=ccrs.PlateCarree())
        ax.add_feature(cfeature.NaturalEarthFeature("physical", "land", "50m"), facecolor=AREA_GRAYS[2], edgecolor="none", zorder=1)
        v = field["spei"]
        fill = distance_transform_edt(~np.isfinite(v), return_distances=False, return_indices=True)
        v = gaussian_filter(v[tuple(fill)], 1.0)
        ax.contourf(zoom(field["lon"], 6, order=1), zoom(field["lat"], 6, order=1), zoom(v, 6, order=1), levels=[-99, DROUGHT_SPEI],
                    colors=AREA_GRAYS[:1], transform=ccrs.PlateCarree(), zorder=1.5)
        ax.add_feature(cfeature.NaturalEarthFeature("physical", "ocean", "50m"), facecolor="white", edgecolor="none", zorder=2)
        ax.add_feature(cfeature.NaturalEarthFeature("physical", "lakes", "50m"), facecolor="white", edgecolor="none", zorder=2)
        ax.add_feature(cfeature.NaturalEarthFeature("physical", "coastline", "50m"), facecolor="none", edgecolor="#BDBDBD", linewidth=0.2, zorder=2.1)
        ax.add_feature(cfeature.NaturalEarthFeature("cultural", "admin_0_boundary_lines_land", "50m"), facecolor="none", edgecolor="#BDBDBD", linewidth=0.25, zorder=2.1)
        ax.spines["geo"].set_linewidth(0.5)
        ax.spines["geo"].set_edgecolor("black")
        ax.spines["geo"].set_zorder(10)
        o = c.reindex(c["LE_ANOM"].abs().sort_values().index)
        sc = ax.scatter(o["LONGITUDE"], o["LATITUDE"], c=o["LE_ANOM"], s=6, cmap="RdBu", vmin=-lim, vmax=lim, linewidths=0.15, edgecolors="white", transform=ccrs.PlateCarree(), zorder=3)
        ax.set_aspect("auto")
        xt = np.arange(np.ceil(lon0 / 10) * 10, lon1 + 1e-6, 10)
        yt = np.arange(np.ceil(lat0 / 5) * 5, lat1 + 1e-6, 5)
        ax.set_xticks(xt, crs=ccrs.PlateCarree())
        ax.set_yticks(yt, crs=ccrs.PlateCarree())
        ax.set_xticklabels([f"{abs(x):.0f}°{'W' if x < 0 else 'E' if x > 0 else ''}" for x in xt])
        ax.set_yticklabels([f"{abs(y):.0f}°{'S' if y < 0 else 'N'}" for y in yt])
        cb = fig.colorbar(sc, cax=place(MAP_L + MAP_W + 2.0, top + 3.0, 1.5, PH - 6.0), orientation="vertical", extend="both")
        cb.outline.set_visible(False)
        cb.ax.tick_params(length=1.5)
        ax.text(0.02, 0.97, name, transform=ax.transAxes, ha="left", va="top", fontsize=FONT_TICK, bbox=BOX, zorder=6)
        panel_label(ax, next(letters), f"LE anomaly, {MONTH_ABBR[core[0] - 1]}–{MONTH_ABBR[core[-1] - 1]} {year} (W m$^{{-2}}$)", y=1.03)
        for k, (lab, unit) in enumerate((("LE anomaly", W_M2), (r"$g_s$ anomaly", "%"))):
            ax = place(84.0 + k * 56.0, top, 41.0, PH)
            ax.axvspan(core[0] - 0.5, core[-1] + 0.5, color=C_BAND, lw=0, zorder=0)
            ax.axhline(0, color="black", lw=0.4, zorder=1)
            own = "LE" if k == 0 else "GS"
            if k == 0:
                for key in PRODUCTS:
                    ax.plot(months, mt[f"{key}_MEDIAN"], color=PRODUCTS[key][1], lw=0.9, zorder=4)
            ax.fill_between(months, mt[f"{own}_Q25"], mt[f"{own}_Q75"], color=C_DRY, alpha=0.18, lw=0, zorder=2)
            ax.plot(months, mt[f"{own}_MEDIAN"], color=C_DRY, lw=1.4, zorder=5)
            if k == 0:
                gt = mt[mt["TOWER_N"] >= TOWER_MIN_N]
                ax.plot(gt.index, gt["TOWER_MEDIAN"], ls="none", marker="o", ms=3.0, mfc="white", mec="black", mew=0.7, zorder=6)
            ax.set_xticks(months, list("JFMAMJJASOND"))
            ax.set_xlim(0.5, 12.5)
            ax.set_ylabel(f"{lab} ({unit})")
            if r == last:
                ax.set_xlabel("Month")
            ax.yaxis.set_major_locator(plt.MaxNLocator(6, steps=[1, 2, 5, 10]))
            end_on_ticks(ax, "y", lower=True)
            if k == 0:
                note = f"{int((c['CLASS'] == 'drought').sum()):,} drought stations"
                if len(gt):
                    n0, n1 = int(gt["TOWER_N"].min()), int(gt["TOWER_N"].max())
                    note += "\n" + (f"{n0} flux towers" if n0 == n1 else f"{n0}–{n1} flux towers")
                ax.text(0.98, 0.97, note, transform=ax.transAxes, ha="right", va="top", fontsize=FONT_TICK, bbox=BOX, zorder=7)
            panel_label(ax, next(letters), f"{lab if lab.startswith('$') else lab[0].upper() + lab[1:]}, {year}", y=1.03)
    foot = ROW * len(events) + 3.0
    hd = [Line2D([], [], color=C_DRY, lw=1.4, label=f"{NAME}, drought stations"), Patch(facecolor=C_DRY, alpha=0.18, lw=0, label="Interquartile range across stations"),
          Line2D([], [], ls="none", marker="o", ms=3.0, mfc="white", mec="black", mew=0.7, label="Observed at flux towers in the drought area"),
          Line2D([], [], color=PRODUCTS["GLEAM"][1], lw=0.9, label="GLEAM4, drought stations"), Line2D([], [], color=PRODUCTS["PML"][1], lw=0.9, label="PMLv2, drought stations"),
          Patch(facecolor=C_BAND, lw=0, label="The three months of the event"),
          Patch(facecolor=AREA_GRAYS[0], lw=0, label=f"Map: drought area (SPEI-3 ≤ −{abs(DROUGHT_SPEI):g})")]
    fig.legend(handles=hd, loc="upper center", bbox_to_anchor=(0.5, 1 - (foot - 2.1) / h), ncol=3, borderaxespad=0.0, handlelength=1.6, columnspacing=2.2, labelspacing=0.45)
    save(fig, os.path.join(OUT, "Figure10.png"))


if __name__ == "__main__":
    main()
