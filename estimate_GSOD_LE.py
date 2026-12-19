import os

import numpy as np
import pandas as pd
import torch

from LSTM_PM import LSTMPM
from train_LSTM_PM import EVAL_BATCH, MODEL_DIR, PROC, SITE_DIR, forward, input_tensors

APPLY_DIR = f"{PROC}/apply_data"
OUT_DIR = os.environ.get("VIRTUAL_ET_RESULT", "results") + "/gsod_le"
BLOCK = 300
PAD = 368


@torch.no_grad()
def main():
    device = torch.device("cuda")
    ck = torch.load(f"{MODEL_DIR}/production.pt", map_location=device, weights_only=False)
    model = LSTMPM().to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    a = dict(np.load(f"{APPLY_DIR}/gsod_arrays.npz"))
    sites = pd.read_csv(f"{SITE_DIR}/gsod_sites.csv", dtype={"STATION": str})
    sample, date = a["sample"], np.datetime64("1970-01-01") + a["date"].astype("timedelta64[D]")
    first = np.append(sites["START"].to_numpy() - PAD, len(date))
    os.makedirs(f"{OUT_DIR}/stations", exist_ok=True)
    rows = []
    for i in range(0, len(sites), BLOCK):
        j = min(i + BLOCK, len(sites))
        r0, r1 = first[i], first[j]
        d = input_tensors(a["values"][r0:r1].copy(), a["mask"][r0:r1].copy(), a["site"][r0:r1], sites, device)
        d["builder"].set_stats(ck["mean"], ck["std"], ck["p_mean"], ck["p_std"])
        k0, k1 = np.searchsorted(sample, [r0, r1])
        g = torch.as_tensor(sample[k0:k1] - r0, device=device)
        out = [forward(model, d, g[b:b + EVAL_BATCH], ck["stats"]) for b in range(0, len(g), EVAL_BATCH)]
        le, av, ga, gs = (torch.cat([o[k] for o in out]).cpu().numpy() for k in ("le", "a", "ga", "gs"))
        for s in range(i, j):
            p = slice(*(np.searchsorted(sample, first[s:s + 2]) - k0))
            day = sample[k0:k1][p]
            df = pd.DataFrame({"DATE": date[day].astype(str), "LE": np.round(le[p], 2), "A": np.round(av[p], 2),
                               "GA": ga[p], "GS": gs[p], "COV30": np.round(a["cov30"][k0:k1][p], 3)})
            df.to_csv(f"{OUT_DIR}/stations/{sites['STATION'][s]}.csv", index=False, float_format="%.5g")
            rows.append({"N_DAYS": len(df), "FIRST_DATE": df["DATE"].iloc[0], "LAST_DATE": df["DATE"].iloc[-1],
                         "LE_MEAN": le[p].mean(), "A_MEAN": av[p].mean(), "GA_MEDIAN": np.median(ga[p]), "GS_MEDIAN": np.median(gs[p])})
        print(f"{j} of {len(sites)} stations", flush=True)
    table = sites[["STATION", "NAME", "LATITUDE", "LONGITUDE", "ELEVATION", "DEM", "IGBP"]].rename(columns={"ELEVATION": "ELEVATION_REPORTED", "DEM": "ELEVATION_DEM"})
    stats = pd.DataFrame(rows)
    stats[stats.columns[3:]] = stats[stats.columns[3:]].map(lambda x: float(f"{x:.5g}"))
    pd.concat([table, stats], axis=1).to_csv(f"{OUT_DIR}/gsod_stations.csv", index=False)


if __name__ == "__main__":
    main()
