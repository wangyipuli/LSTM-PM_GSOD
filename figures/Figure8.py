import os

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plot_style import FONT_BODY, FONT_TICK, MM, PRODUCT_COLORS, save, use_style

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "Figure8")
OUT = os.path.join(HERE, "output")

PRODUCTS = {"GLEAM": ("GLEAM4", PRODUCT_COLORS["GLEAM4"]), "PML": ("PMLv2", PRODUCT_COLORS["PMLv2"])}
C_OWN = PRODUCT_COLORS["LSTM-PM"]
LAT_STEP = 5
LAT_MIN_N = 5
DIFF_LIM = 30
W_M2 = r"W m$^{-2}$"
NAME = "LSTM-PM"


def base_map(ax):
    ax.set_extent([-180, 180, -58, 84], crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.NaturalEarthFeature("physical", "land", "50m"), facecolor="#EDEDED", edgecolor="#BDBDBD", linewidth=0.2, zorder=1)
    ax.spines["geo"].set_linewidth(0.4)
    ax.spines["geo"].set_edgecolor("#8C8C8C")


def main():
    use_style()
    os.makedirs(OUT, exist_ok=True)
    s = pd.read_csv(os.path.join(DATA, "gsod_sites.csv"), dtype={"GSOD_ID": str})
    own = pd.read_csv(os.path.join(DATA, "gsod_sites_all.csv"), dtype={"GSOD_ID": str})
    f = pd.read_csv(os.path.join(DATA, "flux_towers.csv"))

    w = 183.0
    PW = 24.0
    AW = w - 3.0 - 11.0 - PW - 3.0
    AH = AW / 2.343
    BW, BH = 86.5, 86.5 / 2.343
    TOP_A, TOP_B = 8.0, 8.0 + AH + 22.0
    h = TOP_B + BH + 15.0
    fig = plt.figure(figsize=(w * MM, h * MM))
    proj = ccrs.Robinson()

    def place(left, top, width, height, **kw):
        return fig.add_axes([left / w, 1 - (top + height) / h, width / w, height / h], **kw)

    def title(left, top, letter, text):
        fig.text(left / w, 1 - (top - 2.5) / h, letter, fontsize=8, fontweight="bold", va="bottom", ha="left")
        fig.text((left + 4) / w, 1 - (top - 2.5) / h, text, fontsize=FONT_BODY, fontweight="bold", va="bottom", ha="left")

    def bar(sc, left, top, label, extend):
        cb = fig.colorbar(sc, cax=place(left, top, 56.0, 1.5), orientation="horizontal", extend=extend)
        cb.set_label(label, labelpad=2)
        cb.outline.set_visible(False)
        cb.ax.tick_params(length=1.5)

    maps = [("LE_GSOD", NAME, C_OWN)] + [(f"LE_{k}", v[0], v[1]) for k, v in PRODUCTS.items()]
    ax = place(3.0, TOP_A, AW, AH, projection=proj)
    base_map(ax)
    o = own.sort_values("LE_ANNUAL")
    sc = ax.scatter(o["LONGITUDE"], o["LATITUDE"], c=o["LE_ANNUAL"], s=2.8, cmap="YlGnBu", vmin=0, vmax=100, linewidths=0, transform=ccrs.PlateCarree(), zorder=3)
    title(3.0, TOP_A, "a", f"Mean annual LE, {NAME}")
    map_ylim = ax.get_ylim()
    bar(sc, 3.0 + (AW - 56.0) / 2, TOP_A + AH + 3.5, f"Mean annual LE ({W_M2})", "max")
    for (k, (name, _)), left, letter in zip(PRODUCTS.items(), (3.0, 3.0 + BW + 4.0), "bc"):
        ax = place(left, TOP_B, BW, BH, projection=proj)
        base_map(ax)
        d = s.assign(D=s["LE_GSOD"] - s[f"LE_{k}"])
        d = d.reindex(d["D"].abs().sort_values().index)
        sc = ax.scatter(d["LONGITUDE"], d["LATITUDE"], c=d["D"], s=1.5, cmap="RdBu", vmin=-DIFF_LIM, vmax=DIFF_LIM, linewidths=0, transform=ccrs.PlateCarree(), zorder=3)
        ax.text(0.105, 0.03, f"median {d['D'].median():+.1f} {W_M2}".replace("-", "−", 1), transform=ax.transAxes, ha="left", va="bottom", fontsize=FONT_TICK)
        title(left, TOP_B, letter, f"{NAME} minus {name}")
    bar(sc, (w - 56.0) / 2, TOP_B + BH + 3.5, f"Difference in mean annual LE ({W_M2})", "both")
    ax = place(3.0 + AW + 11.0, TOP_A, PW, AH)
    ypos = lambda lat: np.array([proj.transform_point(0.0, float(v), ccrs.PlateCarree())[1] for v in np.atleast_1d(lat)])
    edges = np.arange(-60, 85, LAT_STEP)
    mid = (edges[:-1] + edges[1:]) / 2
    band = pd.cut(s["LATITUDE"], edges)
    cnt = s.groupby(band, observed=False).size().to_numpy()
    for col, name, color in maps[::-1]:
        g = s.groupby(band, observed=False)[col]
        q50 = np.where(cnt >= LAT_MIN_N, g.median().to_numpy(), np.nan)
        if col == "LE_GSOD":
            ax.fill_betweenx(ypos(mid), np.where(cnt >= LAT_MIN_N, g.quantile(.25).to_numpy(), np.nan), np.where(cnt >= LAT_MIN_N, g.quantile(.75).to_numpy(), np.nan),
                             color=color, alpha=0.22, lw=0)
        ax.plot(q50, ypos(mid), color=color, label=name, lw=1.3 if col == "LE_GSOD" else 0.8, zorder=4 if col == "LE_GSOD" else 3)
    gf = f.groupby(pd.cut(f["LATITUDE"], edges), observed=False)["LE_OBS_ANNUAL"]
    qf = pd.DataFrame({"n": gf.size(), "q50": gf.median()}).set_axis(mid)
    qf = qf[qf["n"] >= LAT_MIN_N]
    ax.plot(qf["q50"], ypos(qf.index), ls="none", marker="o", ms=2.6, mfc="white", mec="black", mew=0.6, label="Flux towers", zorder=5)
    ax.set_ylim(*map_ylim)
    ticks = np.arange(-40, 81, 20)
    ax.set_yticks(ypos(ticks), [f"{abs(v)}°{'S' if v < 0 else 'N' if v > 0 else ''}" for v in ticks])
    ax.set_xlim(0, 120)
    ax.set_xticks([0, 40, 80, 120])
    ax.set_xlabel(f"LE ({W_M2})")
    hd, lb = ax.get_legend_handles_labels()
    order = [lb.index(n) for n in (NAME, "GLEAM4", "PMLv2", "Flux towers")]
    fig.legend([hd[i] for i in order], [lb[i] for i in order], loc="upper left", bbox_to_anchor=(112.0 / w, 1 - (TOP_A + AH + 2.5) / h), ncol=2, borderaxespad=0.0,
               handlelength=1.4, handletextpad=0.4, columnspacing=1.2)
    save(fig, os.path.join(OUT, "Figure8.png"))


if __name__ == "__main__":
    main()
