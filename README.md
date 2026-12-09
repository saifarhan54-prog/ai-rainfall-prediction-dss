# Rainfall Outlook & Decision Support

A small FastAPI application that serves rainfall estimates and planning advisories for 12 Indian states and regions. The dashboard includes an interactive map, forecast inputs, estimated rain probability and volume, and guidance for agriculture, drainage, and travel.

> **Forecast limitation:** This is a demonstration project, not an operational weather service. The included models were trained on a generated benchmark dataset. Forecasts are estimates from the bundled model and user-supplied recent-rainfall inputs; they are not live observations or official forecasts.

## Features

- FastAPI dashboard and JSON API
- Two-stage scikit-learn model for rain occurrence and rainfall volume
- State selection and map markers
- Esri basemap tiles with source attribution
- Decision advisories for agriculture, urban drainage, and commute planning

## Run locally

Requires Python 3.10 or newer.

```bash
python -m venv .venv
```

Activate the environment, then install the dependencies:

```bash
# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

Start the server from the project directory:

```bash
python -m uvicorn app.main:app --reload
```

Open the dashboard at <http://127.0.0.1:8000> or API documentation at <http://127.0.0.1:8000/docs>.

Model binaries are generated locally on first startup rather than stored in Git. If either model file is missing, the application runs the training pipeline, using the optional CSV if present or generated benchmark data otherwise. Generated model files are ignored by Git. To train and replace the model artifacts manually:

```bash
python train_model.py
```

By default, training generates 21,600 synthetic state-day records. If `data/daily-rainfall-at-state-level.csv` is present, the training script uses that dataset instead. The optional `--full` flag generates a larger synthetic dataset when the CSV is absent:

```bash
python train_model.py --full
```

## API examples

List supported states:

```http
GET /api/states
```

Get the bundled model's evaluation metrics:

```http
GET /api/metrics
```

Request a prediction:

```bash
curl -X POST http://127.0.0.1:8000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"state_name":"Assam","target_date":"2026-12-14","prev_day_rain_mm":6.5,"rolling_3d_mean_mm":8.2,"rolling_7d_mean_mm":5.4}'
```

The request accepts `state_name`, `target_date` (`YYYY-MM-DD`), `prev_day_rain_mm`, `rolling_3d_mean_mm`, and `rolling_7d_mean_mm`.

## Project structure

```text
app/                 FastAPI application and state metadata
data/                Optional training data
models/              Bundled scikit-learn model artifacts and metrics
static/              Dashboard HTML, CSS, and JavaScript
train_model.py       Feature engineering and model training
requirements.txt     Pinned Python dependencies
```

## Map attribution

The dashboard uses Esri World Street Map tiles. The interactive map displays the associated Esri and data-source attribution.

## Author

Saif Ali — B.Tech CSE, The Assam Royal Global University, Guwahati  
GitHub: [@saifarhan54-prog](https://github.com/saifarhan54-prog)
