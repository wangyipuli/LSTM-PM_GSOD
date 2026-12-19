import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plot_style import COLORS, FONT_TICK, MM, end_on_ticks, panel_label, save, use_style

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "Figure9")
OUT = os.path.join(HERE, "output")

GS_GROUPS = {"Forests": ["ENF", "EBF", "DNF", "DBF", "MF"], "Shrublands and savannas": ["CSH", "OSH", "WSA", "SAV"],
             "Grasslands": ["GRA"], "Croplands": ["CRO", "CVM"], "Wetlands": ["WET"]}
GS_COLORS = dict(zip(GS_GROUPS, [COLORS["green"], COLORS["orange"], COLORS["yellow"], COLORS["vermillion"], COLORS["blue"]]))
OREN_VPD = (1.0, 4.0)
DRY_MIN_SITES = 10
DRY_MIN_SHARE = 2 / 3
RAIN_DAY = 1.0
LABEL_STRIP = 0.0
BELOW_LABEL = (0, 0, 1, 1 - LABEL_STRIP)


def main():
    use_style()
    vpd = pd.read_csv(os.path.join(DATA, "panel_a_gs_vs_vpd.csv"))
    oren = pd.read_csv(os.path.join(DATA, "panel_b_site_sensitivity.csv")).rename(columns={"group": "GROUP_NAME", "gs_ref": "GS_REF", "m": "M"})
    dry = pd.read_csv(os.path.join(DATA, "panel_c_dry_spells.csv"))

    fig = plt.figure(figsize=(183 * MM, 66 * MM), constrained_layout=True)
    ax_vpd, ax_oren, ax_dry = fig.subplots(1, 3)
    for ax in (ax_vpd, ax_oren, ax_dry):
        ax.set_box_aspect(1)
    gray = COLORS["gray"]
    MM_S = r"mm s$^{-1}$"
    ax = ax_vpd
    top = 0.0
    for g in GS_GROUPS:
        t = vpd[vpd["group"] == g]
        mid = t["vpd_bin_mid"].to_numpy()
        ax.fill_between(mid, t["gs_q25"], t["gs_q75"], color=GS_COLORS[g], alpha=0.15, lw=0)
        ax.plot(mid, t["gs_median"], color=GS_COLORS[g], lw=1.0, marker="o", ms=2, label=g)
        top = max(top, float(np.nanmax(t["gs_q75"])))
    ax.set_xlabel("Vapor pressure deficit (kPa)")
    ax.set_ylabel(f"$g_s$ ({MM_S})")
    ax.legend(loc="upper right")
    ax.set_xlim(0, 4)
    ax.set_ylim(0, top)
    end_on_ticks(ax, "y")
    panel_label(ax, "a", r"$g_s$ response to VPD")
    ax = ax_oren
    for g in GS_GROUPS:
        x = oren[oren["GROUP_NAME"] == g]
        ax.scatter(x["GS_REF"], x["M"], s=5, color=GS_COLORS[g], linewidths=0, alpha=0.85, zorder=3)
    hi = float(np.ceil(oren["GS_REF"].quantile(0.99)))
    ratio = oren["M"] / oren["GS_REF"]
    q25, q75 = ratio.quantile(.25), ratio.quantile(.75)
    xx = np.array([0, hi])
    ax.fill_between(xx, q25 * xx, q75 * xx, color="#DCDCDC", linewidth=0, zorder=1, label=r"Interquartile range of site $m$/$g_{s,\mathrm{ref}}$")
    ax.plot(xx, 0.6 * xx, color="black", lw=0.7, ls=(0, (4, 2)), zorder=2.6, label=r"$m$ = 0.6 $g_{s,\mathrm{ref}}$ (Oren et al., 1999)")
    ax.set_xlim(0, hi)
    ax.set_ylim(min(0, oren["M"].min()), max(0.9 * hi, 1.02 * oren["M"].max()))
    ax.set_xlabel(r"Reference $g_s$ at VPD = 1 kPa, $g_{s,\mathrm{ref}}$ (mm s$^{-1}$)")
    ax.set_ylabel(r"Sensitivity $m$ = −d$g_s$/dln(VPD) (mm s$^{-1}$)")
    hd, lb = ax.get_legend_handles_labels()
    leg = ax.legend(hd[::-1], lb[::-1], loc="upper left", bbox_to_anchor=BELOW_LABEL)
    note = ax.text(0.98, 0.03, f"{len(oren)} sites, VPD {OREN_VPD[0]:g}–{OREN_VPD[1]:g} kPa\nmedian $m$/$g_{{s,\\mathrm{{ref}}}}$ = {ratio.median():.2f}\n(interquartile range {q25:.2f}–{q75:.2f})",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=FONT_TICK)

    def covered(artist, pad):
        (x0, y0), (x1, y1) = ax.transData.inverted().transform(artist.get_window_extent().expanded(*pad))
        return ((oren["GS_REF"] > x0) & (oren["GS_REF"] < x1) & (oren["M"] > y0) & (oren["M"] < y1)).any()

    for _ in range(30):
        fig.canvas.draw()
        strip = ax.transData.inverted().transform(ax.transAxes.transform((0, 1 - LABEL_STRIP)))[1]
        lo_hit, hi_hit = covered(note, (1.04, 1.25)), covered(leg, (1.02, 1.1)) or (oren["M"] > strip).any()
        if not (lo_hit or hi_hit):
            break
        ax.set_ylim(ax.get_ylim()[0] - 0.25 * lo_hit, ax.get_ylim()[1] + 0.25 * hi_hit)
    panel_label(ax, "b", r"$g_s$ sensitivity to VPD")
    end_on_ticks(ax, "y", lower=True)
    ax = ax_dry
    L = plt.matplotlib.lines.Line2D
    pred_obs = [L([], [], color=gray, lw=1.0, label="Predicted"),
                L([], [], ls="none", marker="o", ms=2.6, mfc="white", mec=gray, mew=0.7, label="Inverted from observations")]
    labels = ["0", "1", "2", "3–4", "5–7", "8–14", "15–30"]
    for name, kw in (("predicted", dict(lw=1.0, zorder=3)), ("inverted_from_observations", dict(ls="none", marker="o", ms=2.6, mfc="white", mew=0.7, zorder=4))):
        t = dry[dry["series"] == name]
        med = t.pivot(index="group", columns="bin_index", values="gs_relative")
        cnt = t.pivot(index="group", columns="bin_index", values="n_sites")
        for g in GS_GROUPS:
            ax.plot(np.arange(len(labels)), med.loc[g].where(cnt.loc[g] >= max(DRY_MIN_SITES, DRY_MIN_SHARE * cnt.loc[g, 0])).to_numpy(float), color=GS_COLORS[g], mec=GS_COLORS[g], **kw)
    ax.set_xticks(np.arange(len(labels)), labels)
    ax.set_ylim(0, 1.2 * (1 - LABEL_STRIP))
    ax.set_xlabel(f"Days since last rain (≥ {RAIN_DAY:g} mm)")
    ax.set_ylabel(r"$g_s$ relative to rain days")
    ax.legend(handles=pred_obs, loc="upper right", bbox_to_anchor=BELOW_LABEL)
    panel_label(ax, "c", r"$g_s$ during dry spells")
    os.makedirs(OUT, exist_ok=True)
    save(fig, os.path.join(OUT, "Figure9.png"))


if __name__ == "__main__":
    main()
