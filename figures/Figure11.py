import os

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from plot_style import FONT_BODY, FONT_TICK, MM, PRODUCT_COLORS, end_on_ticks, save, use_style

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "Figure11")
OUT = os.path.join(HERE, "output")
EVENTS = {"El Niño 2015–16": ("el_nino_2015_16", "El Nino 2015-16"), "La Niña 2007–08": ("la_nina_2007_08", "La Nina 2007-08")}
LABEL, SPEI_SCALE, LIM = "Jul–Jun", 12, 8
REGIONS = {"S United States": (-106.0, -80.0, 25.0, 37.0), "SE South America": (-66.0, -45.0, -40.0, -22.0),
           "S Africa": (14.0, 36.0, -35.0, -15.0), "NE Australia": (138.0, 154.0, -27.0, -15.0)}
REGION_MIN_N = 10
TOWER_MIN_N = 3
W_M2 = r"W m$^{-2}$"
SERIES = [("lstm_pm", "LSTM-PM", PRODUCT_COLORS["LSTM-PM"]), ("gleam4", "GLEAM4", PRODUCT_COLORS["GLEAM4"]), ("pmlv2", "PMLv2", PRODUCT_COLORS["PMLv2"])]


def base_map(ax):
    ax.set_extent([-180, 180, -58, 84], crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.NaturalEarthFeature("physical", "land", "50m"), facecolor="#EDEDED", edgecolor="#BDBDBD", linewidth=0.2, zorder=1)
    ax.spines["geo"].set_linewidth(0.4)
    ax.spines["geo"].set_edgecolor("#8C8C8C")


def fig_enso():
    label, lim = LABEL, LIM
    series = SERIES
    fields = np.load(os.path.join(DATA, "spei12_fields.npz"))
    regional = pd.read_csv(os.path.join(DATA, "regional_statistics.csv"))
    w = 183.0
    MW, GAP, L0 = 65.0, 3.0, 2.0
    MH = MW / 2.343
    STEP = MH + 7.0
    TOP0 = 7.0
    RX = L0 + 2 * (MW + GAP) + 3.0
    RW = w - RX - 3.0
    h = TOP0 + 4 * STEP - 5.0
    fig = plt.figure(figsize=(w * MM, h * MM))
    proj = ccrs.Robinson()

    def place(left, top, width, height, **kw):
        return fig.add_axes([left / w, 1 - (top + height) / h, width / w, height / h], **kw)

    def title(left, top, letter, text):
        fig.text(left / w, 1 - (top - 2.0) / h, letter, fontsize=8, fontweight="bold", va="bottom", ha="left")
        fig.text((left + 4) / w, 1 - (top - 2.0) / h, text, fontsize=FONT_BODY, fontweight="bold", va="bottom", ha="left")

    def bar(sc, top, text):
        cb = fig.colorbar(sc, cax=place(RX + 2.0, top, RW - 4.0, 1.5), orientation="horizontal", extend="both")
        cb.set_label(text, labelpad=2)
        cb.outline.set_visible(False)
        cb.ax.tick_params(length=1.5)

    letters = "abcdefgh"
    stats = {}
    for e, (name, (tag, key)) in enumerate(EVENTS.items()):
        a = pd.read_csv(os.path.join(DATA, f"site_anomalies_{tag}.csv"), dtype={"site_id": str})
        field = fields[f"spei12_{tag}"]
        left = L0 + e * (MW + GAP)
        ax = place(left, TOP0, MW, MH, projection=proj)
        base_map(ax)
        sp = ax.pcolormesh(fields["lon"], fields["lat"], field, cmap="RdBu", vmin=-2, vmax=2, transform=ccrs.PlateCarree(), zorder=1.5, rasterized=True)
        ax.add_feature(cfeature.NaturalEarthFeature("physical", "lakes", "50m"), facecolor="white", edgecolor="none", zorder=1.8)
        ax.add_feature(cfeature.NaturalEarthFeature("physical", "coastline", "50m"), facecolor="none", edgecolor="#5F5F5F", linewidth=0.25, zorder=2)
        for i, box in enumerate(REGIONS.values()):
            ax.add_patch(Rectangle((box[0], box[2]), box[1] - box[0], box[3] - box[2], fill=False, ec="black", lw=0.6, transform=ccrs.PlateCarree(), zorder=4))
            ax.text(box[0], box[3] + 2, str(i + 1), transform=ccrs.PlateCarree(), ha="left", va="bottom", fontsize=FONT_TICK, fontweight="bold", zorder=5)
        title(left, TOP0, letters[e], f"SPEI-{SPEI_SCALE}, {name}")
        for k, (c, nm, _) in enumerate(series):
            top = TOP0 + (k + 1) * STEP
            ax = place(left, top, MW, MH, projection=proj)
            base_map(ax)
            col = f"le_anomaly_{c}"
            o = a.reindex(a[col].abs().sort_values().index)
            sc = ax.scatter(o["longitude"], o["latitude"], c=o[col], s=1.8, cmap="RdBu", vmin=-lim, vmax=lim, linewidths=0, transform=ccrs.PlateCarree(), zorder=3)
            title(left, top, letters[2 * (k + 1) + e], f"{nm}, {name}")
        for reg in REGIONS:
            stats[(name, reg)] = regional[(regional["event"] == key) & (regional["region"] == reg)].iloc[0]
    bar(sp, TOP0 + 2.0, f"SPEI-{SPEI_SCALE} (negative: drier)")
    bar(sc, TOP0 + 16.0, f"LE anomaly, {label} ({W_M2})")
    RT = TOP0 + STEP + 2.0
    RH = 3 * STEP - 2.0 - 7.0 - 25.5
    SW = 11.0
    ax = place(RX + 1.0, RT, RW - 1.0 - SW - 1.5, RH)
    axs = place(RX + RW - SW, RT, SW, RH)
    names, ev = list(REGIONS), list(EVENTS)
    C_SPEI = "#4D4D4D"
    for i, reg in enumerate(names):
        if i % 2 == 0:
            for a_ in (axs, ax):
                a_.axhspan(i, i + 1, color="#F2F2F2", lw=0, zorder=0)
        fig.text((RX + 1.7) / w, 1 - (RT + (i + 0.08) / len(names) * RH) / h, f"{i + 1}  {reg}", ha="left", va="top", fontsize=FONT_TICK, fontweight="bold")
        for j, name in enumerate(ev):
            y, s = i + (0.50 if j == 0 else 0.80), stats[(name, reg)]
            if s["n_sites"] < REGION_MIN_N:
                continue
            axs.plot(s["spei12_median"], y, ls="none", marker="s", ms=3.4, mfc=C_SPEI if j == 0 else "white", mec=C_SPEI, mew=0.9, zorder=4)
            for k, (c, _, color) in enumerate(series):
                ax.plot(s[f"le_anomaly_median_{c}"], y + (k - 1) * 0.075, ls="none", marker="o", ms=4.0 if c == "lstm_pm" else 3.3, mfc=color if j == 0 else "white", mec=color, mew=0.9, zorder=4 if c == "lstm_pm" else 3)
            if s["n_flux_towers"] >= TOWER_MIN_N:
                ax.plot(s["flux_tower_anomaly_median"], y, ls="none", marker="D", ms=2.8, mfc="black" if j == 0 else "white", mec="black", mew=0.7, zorder=5)
    any_tower = any(s["n_flux_towers"] >= TOWER_MIN_N and s["n_sites"] >= REGION_MIN_N for s in stats.values())
    for a_ in (axs, ax):
        a_.axvline(0, color="#9A9A9A", lw=0.4, ls=(0, (3, 2)), zorder=1)
        a_.set_yticks([])
        a_.set_ylim(len(names), 0)
        a_.spines["left"].set_visible(False)
    axs.set_xlim(-2.6, 2.6)
    axs.set_xticks([-2, 0, 2])
    axs.set_xlabel(f"SPEI-{SPEI_SCALE}")
    ax.set_xlabel(f"LE anomaly ({W_M2})")
    ax.xaxis.set_major_locator(plt.MaxNLocator(5, steps=[1, 2, 5, 10]))
    end_on_ticks(ax, "x", lower=True)
    title(RX, RT, "i", "Regions affected by ENSO")
    hd = [Line2D([], [], ls="none", marker="o", ms=3.6, mfc=color, mec=color, label=nm) for _, nm, color in series]
    hd += [Line2D([], [], ls="none", marker="D", ms=2.8, mfc="black", mec="black", label="Flux towers")] * any_tower
    hd2 = [Line2D([], [], ls="none", marker="s", ms=3.2, mfc=C_SPEI, mec=C_SPEI, label="Median SPEI of the stations")]
    kw = dict(loc="upper left", borderaxespad=0.0, handlelength=1.0, handletextpad=0.4, columnspacing=1.0)
    fig.add_artist(fig.legend(handles=hd, bbox_to_anchor=((RX + 1.0) / w, 1 - (RT + RH + 10.5) / h), ncol=len(hd), **kw))
    fig.add_artist(fig.legend(handles=hd2, bbox_to_anchor=((RX + 1.0) / w, 1 - (RT + RH + 14.0) / h), ncol=1, **kw))
    fig.legend(handles=[Line2D([], [], ls="none", marker="o", ms=3.6, mfc="#7F7F7F", mec="#7F7F7F", label=ev[0]),
                        Line2D([], [], ls="none", marker="o", ms=3.6, mfc="white", mec="#7F7F7F", mew=0.9, label=ev[1])],
               bbox_to_anchor=((RX + 1.0) / w, 1 - (RT + RH + 18.5) / h), ncol=1, **kw)
    os.makedirs(OUT, exist_ok=True)
    save(fig, os.path.join(OUT, "Figure11.png"))


if __name__ == "__main__":
    use_style()
    fig_enso()
