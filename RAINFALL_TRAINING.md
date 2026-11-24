# Global rainfall model data

The rainfall amount and rain-chance models train on daily ERA5 reanalysis at 56
geographically distributed locations across the Americas, Europe, Africa, Asia,
and Oceania. The training cache begins in 2024 and is refreshed through the
latest complete archive date. WeatherAPI remains the source of live forecast
conditions at prediction time; its rain amount and chance are not shown as model
outputs.

## Refresh and train

```powershell
python fetch_global_rainfall_data.py
python train_models.py
```

The downloader saves a generated cache to
`data/global_era5_rainfall_cache.csv.gz`. Training compares regression models
with rolling date validation and keeps the latest period as a separate holdout.
Metrics, the selected model, and dataset coverage are written to
`models/training_report.json`.

The website passes forecast latitude, longitude, and date to the model so its
global-location and seasonal features are populated at inference time.

## Data attribution

Historical data comes from the [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api),
using the global ERA5 dataset. Attribute Open-Meteo and ERA5 data under CC BY
4.0. The free Open-Meteo API is for non-commercial use; commercial use requires
an appropriate Open-Meteo plan or another licensed source.
