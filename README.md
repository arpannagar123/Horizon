# Horizon Fire & Rainfall Models

A FastAPI application with a Leaflet dashboard for recent NASA FIRMS hotspots, experimental hotspot spread estimates, and trained seven-day rainfall model outputs.

## Setup

1. Create and activate a Python virtual environment.
2. Install dependencies:

   ```powershell
   pip install -r requirements.txt
   ```

3. Copy `.env.example` to `.env` and add your own `NASA_FIRMS_MAP_KEY` and `WEATHER_API_KEY` values. Never commit `.env`.
4. Start the application from this directory:

   ```powershell
   python -m uvicorn src.api.main:app --reload
   ```

   Open `http://127.0.0.1:8000` in a browser.

## Models and data

- Rain amount and rain chance are produced by the saved model artifacts under `models/`. Their training report describes the ERA5/Open-Meteo training data and validation results.
- Fire spread speed uses the saved NASA Global Fire Atlas model when present. Live FIRMS hotspots and weather inputs are used to make experimental spread-area estimates; these are not validated fire-perimeter forecasts.
- Downloaded FIRMS archives, ERA5/GRIB files, local caches, and generated map datasets are intentionally excluded from Git. The project does not need these large local data files to start when the model artifacts and API keys are available.

## Secrets

Put API keys only in the local `.env` file. `.gitignore` excludes `.env`, local datasets, logs, and Python cache files.
