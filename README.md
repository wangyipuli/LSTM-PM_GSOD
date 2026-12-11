# LSTM-PM: daily latent heat flux at weather stations from a physics-informed LSTM

This repository contains the model code and the figure code and source data of

> Li, W., Lei, X., & Song, Y. ([year]). Leveraging Broad Distributed Meteorology Stations to Estimate Evapotranspiration Based on Physical-informed Deep Learning Method. [Journal]. [DOI]

LSTM-PM is a long short-term memory network with a Penman–Monteith output layer. It is trained with eddy covariance observations at 581 FLUXNET flux towers and applied to 4,895 weather stations of the Global Surface Summary of the Day (GSOD). The result is a record of daily latent heat flux (LE) at these stations from 2000 to 2025, together with the available energy (*A*), the aerodynamic conductance (*g*<sub>a</sub>) and the surface conductance (*g*<sub>s</sub>).

## Contents

| Path | Content |
|---|---|
| `LSTM_PM.py` | The model: network, Penman–Monteith layer and loss function |
| `train_LSTM_PM.py` | Training and evaluation in the spatial cross-validation |
| `figures/FigureN.py` | One script for each figure of the paper |
| `figures/data/FigureN/` | Source data of that figure |
| `figures/plot_style.py` | Plotting style shared by the figure scripts |
| `FLUXNET_data_attribution.md` | Acknowledgment and data product citations required by the FLUXNET data policy |
| `FLUXNET_site_citations.csv` | The same citations as a table, with site name, coordinates and land cover type |
| `LICENSE` | MIT License for the code |

The scripts for data pre-processing are not included. The original input datasets are not redistributed here and can be obtained from their providers (see [Input data](#input-data)).

## Model

`LSTM_PM.py` defines the model used in the paper. The network does not predict LE directly. It estimates *A*, *g*<sub>a</sub> and *g*<sub>s</sub>, and the Penman–Monteith equation converts them into LE. The sensible heat flux follows as *H* = *A* − LE.

| Item | Setting |
|---|---|
| Dynamic inputs (13) | TA, TD, VPD, WS, PA, P, NDVI, LSWI, NIRv, RA, TMAX, TMIN, DTR, each paired with a mask channel |
| Static inputs (3) | Latitude, elevation and IGBP land cover type (13 classes, 4-dimensional embedding) |
| Short-term sequence | 30 daily steps × 26 channels |
| Long-term sequence | 26 steps of 7-day means × 26 channels |
| Encoders | Two LSTMs with 2 layers and 32 hidden units, initialized by a static encoder |
| Outputs | *A*, *g*<sub>a</sub>, *g*<sub>s</sub>, and LE and *H* from the Penman–Monteith equation |
| Loss | *L* = *L*<sub>LE</sub> + 0.5 *L*<sub>A</sub> + 0.5 *L*<sub>ga</sub>, with site weights min(1, 365/*n*) |

The file contains the functions `penman_monteith`, `fluxes` (network outputs to physical quantities), `loss` and `site_weights`, and the class `LSTMPM`. In `fluxes`, air temperature is in °C, air pressure in kPa and VPD in kPa. Running the file executes a forward pass with random inputs.

```bash
python LSTM_PM.py
```

## Training

`train_LSTM_PM.py` trains and evaluates the model in the spatial cross-validation of the paper. It imports the model from `LSTM_PM.py` and holds the data loading, the split into training, validation and test sites, the learning rate and stopping rules and the evaluation. It contains only the settings used in the paper.

| Item | Setting |
|---|---|
| Optimizer | AdamW, batch size 512, weight decay 10<sup>−4</sup>, gradient clipping at 1.0 |
| Learning rate | 10<sup>−6</sup>, halved up to three times when training reaches a plateau |
| Monitored quantity | LE loss at the validation sites, averaged over the last 10 epochs |
| Split | 30 folds of test sites, 60 validation sites in each fold with at least one of each land cover type |
| Random seed | 1000 + fold number, with deterministic algorithms |

```bash
python train_LSTM_PM.py --folds 1
```

`--folds` accepts one or more fold numbers between 1 and 30, and `--epochs` limits the number of epochs. The script needs a GPU. For each fold it writes the training log, the predictions at the test and validation sites and the selected model.

The script reads processed arrays that are not part of this repository, because they contain the daily FLUXNET data of all sites. They are expected under `data/processed_data/`, or under the directory given by the environment variable `VIRTUAL_ET_ROOT`.

| File | Content |
|---|---|
| `train_data_NDVI_LSWI_NIRV_RA_TMAX_TMIN_DTR/fluxnet_arrays.npz` | Daily inputs, masks, LE, sample and site indices |
| `train_data_NDVI_LSWI_NIRV_RA_TMAX_TMIN_DTR/fluxnet_arrays_flux.npz` | Sensible heat flux, observed *g*<sub>a</sub> and net radiation |
| `train_data_NDVI_LSWI_NIRV_RA_TMAX_TMIN_DTR/fluxnet_sites.csv` | Site table with coordinates, elevation, land cover type, 10 km cluster and test group |
| `fluxnet_site_info.csv` | Sites in use |
| `fluxnet_val_sites_n60_min1.csv` | Validation sites of each fold. The script draws them if the file does not exist |

Results are written to `results/lstm_pm/`, or under the directory given by `VIRTUAL_ET_RESULT`, and the models to `models/lstm_pm/` under the data directory.

## Figures

Each script reads only the files in its own data folder and writes `figures/output/FigureN.png`.

```bash
cd figures
python Figure3.py
```

| Figure | Content | Source data in `figures/data/FigureN/` |
|---|---|---|
| 1 | Locations and land cover types of the flux towers and GSOD stations | Site ID, coordinates and land cover type of the two networks |
| 2 | Structure of LSTM-PM | Standardized inputs of one sample at US-MMS |
| 3 | Estimated against observed LE at flux towers, LSTM-PM, GLEAM4 and PMLv2 | Daily and 8-day value pairs |
| 4 | Site-level CC, RMSE and bias, and maps of the RMSE difference | Per-site metrics |
| 5 | Mean seasonal cycle of LE for each land cover type | Mean curves by land cover type |
| 6 | Evaluation of *A* and *g*<sub>a</sub> | Daily value pairs, seasonal cycles and per-site medians |
| 7 | LE at GSOD stations against observations at nearby flux towers | Daily value pairs and per-pair statistics |
| 8 | Mean annual LE at GSOD stations and differences from GLEAM4 and PMLv2 | Mean annual LE at all 4,895 stations (panel a), mean annual LE of the three datasets at the 4,696 stations and months they share (profile and panels b and c), and per-tower observed means |
| 9 | Behavior of the inferred *g*<sub>s</sub> | Binned *g*<sub>s</sub> against VPD, per-site sensitivity and dry-spell curves |
| 10 | Response of LE and *g*<sub>s</sub> to the 2012 and 2022 droughts | Per-station anomalies, monthly medians and quartiles, cropped SPEI-3 fields |
| 11 | LE anomalies during the 2015–16 El Niño and the 2007–08 La Niña | Per-station anomalies, SPEI-12 fields and regional statistics |
| A1 | Example of the model inputs for one sample | Standardized inputs of one sample at US-MMS |
| A2 | Per-site CC, RMSE and bias by land cover type | Per-site metrics |
| A3 | Oceanic Niño Index from 2000 to 2024 | ONI series |

Notes on the source data:

- Daily values at flux towers (Figures 3, 6 and 7) are stored as value pairs of observation and estimate without site ID and date. The column `shown` marks the points drawn in the scatter plots. The statistics printed on the panels use all pairs.
- Per-site and per-station tables keep the site IDs. LE and *A* are in W m<sup>−2</sup> and conductances in m s<sup>−1</sup> unless a column name says otherwise.
- The maps use Natural Earth layers, which cartopy downloads on first use.

## Requirements

The code was run with Python 3.12, PyTorch 2.11, NumPy 2.5, pandas 3.1, Matplotlib, SciPy and Cartopy. The figures use the Arial font when it is installed. `LSTM_PM.py` needs only PyTorch, and `train_LSTM_PM.py` needs PyTorch with CUDA, NumPy and pandas.

## Input data

| Dataset | Use | Source |
|---|---|---|
| FLUXNET data products (ONEFlux) | Training and evaluation | FLUXNET Shuttle, downloaded on 14 November 2026 |
| GSOD | Meteorological inputs at the weather stations | NOAA National Centers for Environmental Information |
| MODIS MCD43A4, Collection 6.1 | NDVI, LSWI and NIRv | NASA LP DAAC, Google Earth Engine |
| MODIS MCD12Q1, Collection 6.1 | Land cover type | NASA LP DAAC |
| Copernicus DEM GLO-30 | Elevation | https://doi.org/10.5270/ESA-c5d3d65 |
| GLEAM v4.3a | Comparison | https://www.gleam.eu |
| PML-V2.2a | Comparison | Google Earth Engine, `projects/pml_evapotranspiration/PML/OUTPUT/PML_V22a` |
| SPEIbase v2.10 | Drought and ENSO analysis | https://spei.csic.es/database.html |
| Oceanic Niño Index | ENSO analysis | NOAA Climate Prediction Center |

## License and data use

### Code

The code is released under the MIT License (see `LICENSE`).

### Figure source data

The source data of the figures and the documentation are released under the Creative Commons Attribution 4.0 International License (CC BY 4.0, https://creativecommons.org/licenses/by/4.0/). If you use them, please cite the paper above.

Part of these data are derived from third-party datasets, which remain subject to the terms of their providers.

- **FLUXNET.** The flux tower values are derived from FLUXNET data products, which are shared under CC BY 4.0. This license requires attribution with every use. Any reuse of the flux tower values must cite the data product of each site used and include the FLUXNET acknowledgment. Both are provided in `FLUXNET_data_attribution.md`.
- **GLEAM v4.3a and PML-V2.2a.** The values extracted at the sites are included for comparison only. Please obtain the full products from their providers and cite them accordingly.
- **Other datasets.** GSOD, the MODIS products, the Copernicus DEM, SPEIbase and the Oceanic Niño Index are publicly available from the providers listed above.

### Disclaimer

The code and data are provided "as is", without warranty of any kind. The LE values at the GSOD stations are model estimates and not measurements.

## Citation

If you use the code or the data, please cite

> Li, W., Lei, X., & Song, Y. ([year]). Leveraging Broad Distributed Meteorology Stations to Estimate Evapotranspiration Based on Physical-informed Deep Learning Method. [Journal]. [DOI]

## Contact

Wangyipu Li, Institute of RS and GIS, School of Earth and Space Sciences, Peking University, [email]
