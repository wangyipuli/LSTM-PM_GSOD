import os

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plot_style import FONT_BODY, FONT_PANEL, FONT_TICK, MM, save, use_style

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "Figure1")
OUT = os.path.join(HERE, "output")
IGBP_TYPES = ["ENF", "EBF", "DNF", "DBF", "MF", "CSH", "OSH", "WSA", "SAV", "GRA", "WET", "CRO", "CVM"]
IGBP_COLORS = {
    "ENF": "#0B5D1E", "EBF": "#3CB44B", "DNF": "#56B4E9", "DBF": "#A6D854", "MF": "#00897B",
    "CSH": "#7B4B94", "OSH": "#C9A66B", "WSA": "#A0522D", "SAV": "#F79256", "GRA": "#F0C808",
    "WET": "#0072B2", "CRO": "#D1495B", "CVM": "#E78AC3",
}
LAND, LAND_EDGE = "#EDEDED", "#BDBDBD"
LAT_MIN, LAT_MAX = -58, 84


def draw_map(ax, df, size, edge):
    ax.set_extent([-180, 180, LAT_MIN, LAT_MAX], crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.NaturalEarthFeature("physical", "land", "50m"), facecolor=LAND, edgecolor=LAND_EDGE,
                   linewidth=0.2, zorder=1)
    ax.spines["geo"].set_linewidth(0.4)
    ax.spines["geo"].set_edgecolor("#8C8C8C")
    gl = ax.gridlines(crs=ccrs.PlateCarree(), linewidth=0.25, color="#C8C8C8", linestyle=(0, (2, 2)), zorder=0,
                      xlocs=range(-180, 181, 60), ylocs=range(-60, 91, 30))
    gl.n_steps = 60
    d = df.sample(frac=1, random_state=0)
    ax.scatter(d["longitude"], d["latitude"], s=size, c=d["land_cover_type"].map(IGBP_COLORS), linewidths=0.15 if edge else 0,
               edgecolors="white" if edge else "none", transform=ccrs.PlateCarree(), zorder=3, rasterized=len(d) > 3000)
    for lat in (-30, 0, 30, 60):
        x, y = ax.projection.transform_point(-180, lat, ccrs.PlateCarree())
        ax.text(x, y, f"{abs(lat)}°{'N' if lat > 0 else 'S' if lat < 0 else ''} ", fontsize=FONT_TICK - 1,
                color="#6E6E6E", ha="right", va="center")


def draw_bars(ax, counts):
    y = np.arange(len(IGBP_TYPES))
    n = counts.reindex(IGBP_TYPES).fillna(0).astype(int).to_numpy()
    ax.barh(y, n, height=0.72, color=[IGBP_COLORS[t] for t in IGBP_TYPES], linewidth=0)
    for yi, ni in zip(y, n):
        ax.text(ni + n.max() * 0.025, yi, f"{ni:,}", fontsize=FONT_TICK - 0.5, va="center", ha="left")
    ax.set_yticks(y, IGBP_TYPES)
    ax.invert_yaxis()
    ax.set_xlim(0, n.max() * 1.28)
    ax.tick_params(axis="y", length=0, pad=2)
    ax.xaxis.set_major_locator(plt.MaxNLocator(3, integer=True))
    ax.xaxis.set_major_formatter(lambda v, _: f"{int(v):,}")
    ax.set_xlabel("Number of sites")


def main():
    flux = pd.read_csv(os.path.join(DATA, "flux_towers.csv"))
    gsod = pd.read_csv(os.path.join(DATA, "gsod_sites.csv"), dtype={"site_id": str})

    use_style()
    W, H = 183, 142
    fig = plt.figure(figsize=(W * MM, H * MM))
    proj = ccrs.Robinson()
    panels = (("a", f"FLUXNET flux towers used for training (n = {len(flux):,})", flux, 5.0, True),
              ("b", f"GSOD weather stations used for LE estimation (n = {len(gsod):,})", gsod, 1.3, False))
    map_w, map_h, left = 132 / W, 62 / H, 9 / W
    for k, (letter, title, df, size, edge) in enumerate(panels):
        bottom = (H - 7 - 62 - k * 70) / H
        ax = fig.add_axes([left, bottom, map_w, map_h], projection=proj)
        draw_map(ax, df, size, edge)
        fig.text(left, bottom + map_h + 1.5 / H, letter, fontsize=FONT_PANEL, fontweight="bold", va="bottom", ha="left")
        fig.text(left + 4 / W, bottom + map_h + 1.5 / H, title, fontsize=FONT_BODY, fontweight="bold", va="bottom", ha="left")
        bx = fig.add_axes([153 / W, bottom + 6 / H, 25 / W, map_h - 7 / H])
        draw_bars(bx, df["land_cover_type"].value_counts())
    os.makedirs(OUT, exist_ok=True)
    save(fig, os.path.join(OUT, "Figure1.png"))


if __name__ == "__main__":
    main()
