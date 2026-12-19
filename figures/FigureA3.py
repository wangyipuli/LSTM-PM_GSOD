import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plot_style import MM, PRODUCT_COLORS, end_on_ticks, panel_label, save, use_style

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "FigureA3")
OUT = os.path.join(HERE, "output")
W_M2 = r"W m$^{-2}$"
IGBP_TYPES = ["ENF", "EBF", "DNF", "DBF", "MF", "CSH", "OSH", "WSA", "SAV", "GRA", "WET", "CRO", "CVM"]
BOX_WHIS = (10, 90)
C_PM, C_GL, C_PML = PRODUCT_COLORS["LSTM-PM"], PRODUCT_COLORS["GLEAM4"], PRODUCT_COLORS["PMLv2"]
LINES = {"lstm_pm_daily": ("LSTM-PM (daily)", C_PM), "gleam4_daily": ("GLEAM4 (daily)", C_GL),
         "lstm_pm_8day": ("LSTM-PM (8-day)", C_PM), "pmlv2_8day": ("PMLv2 (8-day)", C_PML)}


def main():
    use_style()
    cmp = pd.read_csv(os.path.join(DATA, "site_metrics.csv"))
    types = [t for t in IGBP_TYPES if (cmp["land_cover"] == t).any()]
    rows = [(t, cmp[cmp["land_cover"] == t]) for t in types]
    PH = 118.0
    w, h = 183.0, PH + 21.0
    fig = plt.figure(figsize=(w * MM, h * MM))
    LEFT = 6.0
    y = np.arange(len(rows), dtype=float)
    tint = lambda c, a: tuple(a * np.array(plt.matplotlib.colors.to_rgb(c)) + (1 - a))
    boxes = (("lstm_pm_daily", -0.30, True), ("gleam4_daily", -0.13, True), ("lstm_pm_8day", 0.11, False), ("pmlv2_8day", 0.28, True))
    face = lambda key, solid: LINES[key][1] if solid else tint(LINES[key][1], 0.4)
    for k, (letter, col, lab) in enumerate((("a", "cc", "CC"), ("b", "rmse", f"RMSE ({W_M2})"), ("c", "bias", f"Bias, estimated − observed ({W_M2})"))):
        ax = fig.add_axes([(22 + k * 54) / w, 1 - (9 + PH) / h, 49 / w, PH / h])
        for i in range(0, len(rows), 2):
            ax.axhspan(y[i] - 0.5, y[i] + 0.5, color="#F5F5F5", lw=0, zorder=0)
        for key, off, solid in boxes:
            c = LINES[key][1]
            data = [d[f"{col}_{key}"].dropna().to_numpy() for _, d in rows]
            ax.boxplot(data, positions=y + off, orientation="horizontal", widths=0.15, patch_artist=True, showfliers=False, whis=BOX_WHIS, showcaps=False,
                       boxprops=dict(facecolor=face(key, solid), edgecolor="none", lw=0), medianprops=dict(color="white" if solid else c, lw=1.0, solid_capstyle="butt"),
                       whiskerprops=dict(color=c, lw=0.6), zorder=3)
        if col == "bias":
            ax.axvline(0, color="black", lw=0.4, zorder=1)
        ax.set_xlabel(lab)
        ax.set_yticks(y, [f"{n} ({len(d)})" for n, d in rows] if k == 0 else [])
        ax.set_ylim(y[-1] + 0.6, -0.6)
        if col == "cc":
            ax.set_xlim(right=1.0)
        end_on_ticks(ax, "x", lower=True)
        ax.tick_params(axis="y", length=0)
        panel_label(ax, letter, lab.split(" (")[0].split(",")[0], y=1.012, x=(LEFT - 22) / 49 if k == 0 else 0.0)
    h_ = [plt.matplotlib.patches.Patch(facecolor=face(key, solid), edgecolor="none", label=LINES[key][0]) for key, _, solid in boxes]
    fig.legend(handles=h_, loc="upper right", bbox_to_anchor=(179 / w, 1 - 1.0 / h), ncol=4, handlelength=1.2, borderaxespad=0)
    os.makedirs(OUT, exist_ok=True)
    save(fig, os.path.join(OUT, "FigureA3.png"))


if __name__ == "__main__":
    main()
