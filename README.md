# LSTM-PM: daily latent heat flux at weather stations from a physics-guided LSTM

This repository contains the code of LSTM-PM and the source data of the figures in

> [Authors] ([year]). [Title]. [Journal]. [DOI]

LSTM-PM is a long short-term memory network with a Penman–Monteith output layer. It is trained with eddy covariance observations at 581 flux towers and applied to the weather records of 4,895 Global Surface Summary of the Day (GSOD) sites. The result is a record of daily latent heat flux (LE) at these sites from 18 February 2000 onwards, together with the available energy (*A*), the aerodynamic conductance (*g*<sub>a</sub>) and the surface conductance (*g*<sub>s</sub>).

## Contents

| Path | Content |
|---|---|
| `code/` | Data processing, model, training, evaluation and plotting scripts |
| `figure_data/` | Source data of the figures in the paper |
| `FLUXNET_data_attribution.md` | Acknowledgment and data product citations required by the FLUXNET data policy |
| `FLUXNET_site_citations.csv` | The same citations as a table, with site name, coordinates and land cover type |
| `LICENSE` | MIT License for the code |

The original input datasets are not redistributed here. They can be obtained from their providers (see [Input data](#input-data)).

## Model

LSTM-PM does not predict LE directly. The network estimates *A*, *g*<sub>a</sub> and *g*<sub>s</sub>, and the Penman–Monteith equation converts them into LE. The sensible heat flux follows as *H* = *A* − LE.

- **Dynamic inputs (13).** Air temperature, daily maximum and minimum air temperature, diurnal temperature range, dew point temperature, vapour pressure deficit, wind speed, air pressure, precipitation, extraterrestrial radiation, NDVI, LSWI and NIRv. Each input is paired with a mask that marks missing values.
- **Static inputs (3).** Latitude, land cover type (IGBP) and elevation.
- **Encoder.** Two LSTMs with two layers and 32 hidden units each. One reads the last 30 days at daily steps. The other reads the preceding 26 weeks as 7-day means.
- **Loss.** *L* = *L*<sub>LE</sub> + 0.5 *L*<sub>A</sub> + 0.5 *L*<sub>ga</sub>. *A* is constrained by the observed LE + *H*, and *g*<sub>a</sub> by the value derived from the friction velocity and the wind speed. *g*<sub>s</sub> has no constraint of its own.
- **Evaluation.** Spatially blocked 30-fold cross-validation. Flux towers within 10 km of each other are always assigned to the same fold.

## Requirements

The code was run with Python 3.12, PyTorch 2.11 (CUDA), NumPy 2.5 and pandas 3.1. The extraction of the MODIS and PML-V2 series uses the Google Earth Engine Python API and requires an Earth Engine account.

## Usage

The input channels are selected with two environment variables, and the model size and the static inputs with command-line options. The model of the paper corresponds to

```bash
VIRTUAL_ET_VI=NDVI,LSWI,NIRV VIRTUAL_ET_EXTRA=RA,TMAX,TMIN,DTR \
python [training script] --hidden 32 --layers 2 --static lat_landcover_dem --folds 1
```

`--folds` accepts one or more fold numbers between 1 and 30. The paths of the data and result directories are set by the constants `ROOT` and `RESULT_DIR` at the top of the settings section of the code.

Training requires the processed arrays of the flux tower data. These arrays are produced from the original datasets by the scripts in the data processing folder and are not included in this repository.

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

The source data of the figures are released under the Creative Commons Attribution 4.0 International License (CC BY 4.0, https://creativecommons.org/licenses/by/4.0/). If you use them, please cite the paper above.

Part of these data are derived from third-party datasets, which remain subject to the terms of their providers.

- **FLUXNET.** The flux tower values are derived from FLUXNET data products, which are shared under CC BY 4.0. This license requires attribution with every use. Any reuse of the flux tower values must cite the data product of each site used and include the FLUXNET acknowledgment. Both are provided in `FLUXNET_data_attribution.md`.
- **GLEAM v4.3a and PML-V2.2a.** The values extracted at the sites are included for comparison only. Please obtain the full products from their providers and cite them accordingly.
- **Other datasets.** GSOD, the MODIS products, the Copernicus DEM, SPEIbase and the Oceanic Niño Index are publicly available from the providers listed above.

### Disclaimer

The code and data are provided "as is", without warranty of any kind. The LE values at the GSOD sites are model estimates and not measurements.

## Citation

If you use the code or the data, please cite

> [Authors] ([year]). [Title]. [Journal]. [DOI]

## Contact
Wangyipu Li
richardleepupu@gmail.com
