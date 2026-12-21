# LSTM-PM: daily latent heat flux at weather stations from a physics-informed LSTM

This repository contains the model code and the figure code and source data of

> Li, W., Lei, X., Song, Y., & Gao, L. Leveraging Widely Distributed Meteorological Stations to Estimate Evapotranspiration Using Physics-Informed Deep Learning. Manuscript in preparation.

LSTM-PM is a long short-term memory network with a Penman–Monteith output layer. It is trained and evaluated with eddy covariance observations at 581 FLUXNET flux towers in a spatial cross-validation. The production model, trained at 523 of these towers and validated at the other 58, is applied to 4,895 weather stations of the Global Surface Summary of the Day (GSOD). The result is a record of daily latent heat flux (LE) at these stations from 2000 to 2025, together with the available energy (*A*<sub>e</sub>), the aerodynamic conductance (*g*<sub>a</sub>) and the surface conductance (*g*<sub>s</sub>).

The dataset is archived on Zenodo at https://zenodo.org/records/25402369.

## Contents

| Path | Content |
|---|---|
| `LSTM_PM.py` | The model: network and Penman–Monteith layer |
| `train_LSTM_PM.py` | Training, for the spatial cross-validation and for the production model |
| `estimate_GSOD_LE.py` | Application of the production model to the GSOD stations |
| `sites/` | Site tables read by the two scripts: flux towers, their split into training, validation and test sites, and GSOD stations |
| `dataset/` | Daily LE, *A*<sub>e</sub>, *g*<sub>a</sub> and *g*<sub>s</sub> estimated at the 4,895 GSOD stations |
| `figures/FigureN.py` | One script for each figure of the paper |
| `figures/data/FigureN/` | Source data of that figure |
| `figures/plot_style.py` | Plotting style shared by the figure scripts |
| `FLUXNET_data_attribution.md` | Acknowledgment and data product citations required by the FLUXNET data policy |
| `FLUXNET_site_citations.csv` | The same citations as a table, with site name, coordinates and land cover type |
| `LICENSE` | MIT License for the code |

The daily FLUXNET and GSOD data, the input arrays processed from them and the pre-processing scripts are not included. The original datasets can be obtained from their providers (see [Input data](#input-data)), and the arrays can be built from them with the processing described in the paper. The training and estimation scripts read these arrays from `data/processed_data/`. To use another location, set the environment variable `VIRTUAL_ET_ROOT` to the directory that contains `processed_data/`. The models are written to `models/lstm_pm/` under the same directory.

## Dataset

`dataset/` holds the estimates of the production model at the 4,895 GSOD stations, from 18 February 2000 to 27 August 2025. There are 28,133,581 station-days in total, with a median of 5,912 days per station.

| File | Content |
|---|---|
| `dataset/gsod_stations.csv` | One row per station |
| `dataset/stations/<STATION>.csv` | Daily estimates of one station, named by the GSOD station identifier |

Columns of the daily files:

| Column | Content | Unit |
|---|---|---|
| `DATE` | Day in Coordinated Universal Time | |
| `LE` | Latent heat flux | W m<sup>−2</sup> |
| `A` | Available energy | W m<sup>−2</sup> |
| `GA` | Aerodynamic conductance | m s<sup>−1</sup> |
| `GS` | Surface conductance | m s<sup>−1</sup> |
| `COV30` | Fraction of the 30 days ending on this day with valid air temperature, dew point, wind speed and pressure | |

A day is included when air temperature, dew point, wind speed, pressure and precipitation are available on that day and at least 182 days have passed since the start of the station series. Other days are absent from the files, so the files contain no missing or fill values and the dates of a station are not continuous. No estimate is interpolated in time.

Missing days inside the input sequences are not filled either. Each input variable is passed to the network together with a mask that marks whether the value was observed. A missing daily value is set to zero after standardization, which is the mean of the training data. A 7-day step of the long-term sequence is the mean of the available days, except for precipitation, which is summed over the 7 days before the log1p transformation. The mask of a 7-day step is the fraction of days available. The vegetation indices are smoothed and interpolated to daily values before use, and their mask marks the days without a valid MODIS retrieval within 16 days. `COV30` can be used to exclude estimates based on sparse input. It equals 1 for 47% of the station-days and is at least 0.8 for 82%.

The sensible heat flux is `A` − `LE`, and evapotranspiration in mm d<sup>−1</sup> is `LE` × 86400 / (2.45 × 10<sup>6</sup>).

Columns of the station table:

| Column | Content |
|---|---|
| `STATION`, `NAME` | GSOD station identifier and name |
| `LATITUDE`, `LONGITUDE` | Coordinates in degrees |
| `ELEVATION_REPORTED` | Elevation reported by GSOD, in m. It is empty for seven stations |
| `ELEVATION_DEM` | Elevation from the Copernicus DEM used as model input, in m |
| `IGBP` | Land cover type from MCD12Q1 |
| `N_DAYS`, `FIRST_DATE`, `LAST_DATE` | Number of days with estimates and their first and last date |
| `LE_MEAN`, `A_MEAN` | Mean of the daily LE and *A*<sub>e</sub> over all days, in W m<sup>−2</sup> |
| `GA_MEDIAN`, `GS_MEDIAN` | Median of the daily conductances, in m s<sup>−1</sup> |

## Model

`LSTM_PM.py` defines the model. The network does not predict LE directly. It estimates *A*<sub>e</sub>, *g*<sub>a</sub> and *g*<sub>s</sub>, and the Penman–Monteith equation converts them into LE.

| Item | Setting |
|---|---|
| Dynamic inputs (13) | TA, TD, VPD, WS, PA, P, NDVI, LSWI, NIRv, RA, TMAX, TMIN, DTR, each paired with a mask channel |
| Static inputs (3) | Latitude, elevation and IGBP land cover type (13 classes, 4-dimensional embedding) |
| Short-term sequence | 30 daily steps × 26 channels |
| Long-term sequence | 26 steps of 7 days × 26 channels (means, and sums for precipitation) |
| Encoders | Two LSTMs with 2 layers and 32 hidden units, initialized by a static encoder |
| Outputs | *A*<sub>e</sub>, *g*<sub>a</sub>, *g*<sub>s</sub>, and LE and *H* from the Penman–Monteith equation |
| Loss | *L* = *L*<sub>LE</sub> + 0.5 *L*<sub>A</sub> + 0.5 *L*<sub>ga</sub>, with site weights min(1, 365/*n*) |

The file contains the class `LSTMPM` and the functions `penman_monteith` and `fluxes` (network outputs to physical quantities). In `fluxes`, air temperature is in °C, air pressure in kPa and VPD in kPa. The VPD input channel of the network is in hPa and is divided by 10 before it enters the Penman–Monteith equation. The loss and the site weights are in `train_LSTM_PM.py`. Running the file executes a forward pass with random inputs.

```bash
python LSTM_PM.py
```

## Training

`train_LSTM_PM.py` holds the data loading, the split of the sites, the loss, the learning rate and stopping rules and the evaluation, with the settings used in the paper. With `--folds` it runs the spatial cross-validation, which gives the accuracy at test sites. With `--production` it trains the production model, which has no test sites.

| Item | Setting |
|---|---|
| Optimizer | AdamW, batch size 512, weight decay 10<sup>−4</sup>, gradient clipping at 1.0 |
| Learning rate | 10<sup>−6</sup>, halved up to three times when training reaches a plateau |
| Monitored quantity | LE loss at the validation sites, averaged over the last 10 epochs |
| Split, cross-validation | 30 folds of test sites, about 60 validation sites in each fold with at least one of each land cover type |
| Split, production model | 523 training sites and 58 validation sites |
| Random seed | 1000 + fold number, and 1000 for the production model, with deterministic algorithms |

```bash
python train_LSTM_PM.py --folds {1..30}    # the full cross-validation of the paper (Bash or zsh)
python train_LSTM_PM.py --folds 1          # one fold; also the default when no option is given
python train_LSTM_PM.py --production
```

`--folds` accepts one or more fold numbers between 1 and 30, and `--epochs` limits the number of epochs. For each fold the script writes the training log, the predictions at the test and validation sites and the selected model. For the production model it writes the training log, the predictions at the validation sites and the model `production.pt`. A fold or production model whose model file already exists is skipped. Results are written to `results/lstm_pm/`, or under the directory given by `VIRTUAL_ET_RESULT`.

The validation sites of the production model were selected in the same way as those of the cross-validation. They follow the shares of the land cover types with at least one site of each type, sites within 10 km of each other are kept together, and among the candidate draws the one is taken whose distributions of LE, air temperature, VPD, precipitation, NDVI and absolute latitude are closest to those of the training sites.

The site tables:

| File | Content |
|---|---|
| `sites/fluxnet_sites.csv` | The 581 flux towers with coordinates, elevation (`DEM`), land cover type, 10 km cluster (`CLUSTER`) and test fold (`GROUP`). `START` is the first row of the site in the input arrays |
| `sites/fluxnet_validation_sites.csv` | Validation sites of each fold of the cross-validation |
| `sites/fluxnet_production_sites.csv` | Role of each site in the production model, `train` or `val` |

The input arrays, under `processed_data/`:

| File | Content |
|---|---|
| `train_data/fluxnet_arrays.npz` | Daily inputs, masks, LE, sample and site indices |
| `train_data/fluxnet_arrays_flux.npz` | Sensible heat flux and observed *g*<sub>a</sub> |

## Estimation at the GSOD stations

`estimate_GSOD_LE.py` applies the production model `models/lstm_pm/production.pt` to the GSOD stations, with the same input preparation and forward pass as the training script.

```bash
python estimate_GSOD_LE.py
```

It reads the station table `sites/gsod_sites.csv`, in which `START` is the first row of each station in the input array, and the input array `apply_data/gsod_arrays.npz` under `processed_data/`, with the daily inputs, masks, the days to estimate and `COV30`. The output has the layout of `dataset/` and is written to `results/gsod_le/`, or under the directory given by `VIRTUAL_ET_RESULT`.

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
| 6 | Evaluation of *A*<sub>e</sub> and *g*<sub>a</sub> | Daily value pairs, seasonal cycles and per-site medians |
| 7 | LE at GSOD stations against observations at nearby flux towers | Daily value pairs and per-pair statistics |
| 8 | Mean annual LE at GSOD stations and differences from GLEAM4 and PMLv2 | Mean annual LE at all 4,895 stations (panel a), mean annual LE of the three datasets at the 4,696 stations and months they share (profile and panels b and c), and per-tower observed means |
| 9 | Behavior of the inferred *g*<sub>s</sub> | Binned *g*<sub>s</sub> against VPD, per-site sensitivity and dry-spell curves |
| 10 | Response of LE and *g*<sub>s</sub> to the 2012 and 2022 droughts | Per-station anomalies, monthly medians and quartiles, cropped SPEI-3 fields |
| 11 | LE anomalies during the 2015–16 El Niño and the 2007–08 La Niña | Per-station anomalies, SPEI-12 fields and regional statistics |
| A1 | Example of the model inputs for one sample | Standardized inputs of one sample at US-MMS |
| A2 | Share of flux towers at which LSTM-PM has a lower RMSE than GLEAM4 and PMLv2, by region | Per-site metrics |
| A3 | Per-site CC, RMSE and bias by land cover type | Per-site metrics |
| A4 | Oceanic Niño Index from 2000 to 2024 | ONI series |
| A5 | Water-limited and energy-limited regions | Ratio of mean annual precipitation to potential evapotranspiration for 2001–2023 on the 0.5° grid, and its value at the GSOD stations |

Notes on the source data:

- Daily values at flux towers (Figures 3, 6 and 7) are stored as value pairs of observation and estimate without site ID and date. In Figures 3 and 6 the column `shown` marks the points drawn in the scatter plots. The statistics printed on the panels use all pairs.
- Figure 7 uses estimates from the spatial cross-validation. For each station–tower pair, LE at the GSOD station was estimated using the model for which the paired flux tower was a test site. The 66 pairs within 25 km (Figures 7a and 7c) involve 42 GSOD stations. Of these, 12 stations were paired with more than one flux tower, and at four stations the paired towers belonged to different test folds. These stations therefore have separate LE estimates for each corresponding fold. An additional 48 pairs at 25–50 km were used only for the distance comparison in Figure 7b.
- The estimates in `dataset/` were generated by the production model, trained on 523 flux towers and validated on the remaining 58. They cannot be used directly to reproduce Figure 7. The source data for the figure are provided in `figures/data/Figure7/`.
- Per-site and per-station tables keep the site IDs. LE and *A*<sub>e</sub> are in W m<sup>−2</sup> and conductances in m s<sup>−1</sup> unless a column name says otherwise.
- The maps use Natural Earth layers, which cartopy downloads on first use.

## Requirements

The code was run with Python 3.12, PyTorch 2.11, NumPy 2.5, pandas 3.1, Matplotlib, SciPy and Cartopy. The figures use the Arial font when it is installed. `LSTM_PM.py` needs only PyTorch. `train_LSTM_PM.py` and `estimate_GSOD_LE.py` need a GPU (PyTorch with CUDA), NumPy and pandas.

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
| CRU TS 4.08 | Precipitation and potential evapotranspiration for the water-limited and energy-limited regions | https://crudata.uea.ac.uk/cru/data/hrg/ |

## License and data use

### Code

The code is released under the MIT License (see `LICENSE`).

### Dataset and figure source data

The dataset, the source data of the figures and the documentation are released under the Creative Commons Attribution 4.0 International License (CC BY 4.0, https://creativecommons.org/licenses/by/4.0/).

Part of these data are derived from third-party datasets, which remain subject to the terms of their providers.

- **FLUXNET.** The flux tower values are derived from FLUXNET data products, which are shared under CC BY 4.0. Any reuse of these values must cite the data product of each site used and include the FLUXNET acknowledgment. Both are provided in `FLUXNET_data_attribution.md`.
- **GLEAM v4.3a and PML-V2.2a.** The values extracted at the sites are included for comparison only. Please obtain the full products from their providers and cite them accordingly.

### Disclaimer

The code and data are provided "as is", without warranty of any kind. The LE values at the GSOD stations are model estimates and not measurements.

## Citation

If you use the code or the data, please cite the paper given at the top of this page. If you use the dataset, please also cite its Zenodo record, https://zenodo.org/records/25402369.

## Contact

Wangyipu Li, Institute of RS and GIS, School of Earth and Space Sciences, Peking University, richardleepupu@gmail.com
