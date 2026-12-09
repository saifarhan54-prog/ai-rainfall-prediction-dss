"""FastAPI backend serving ML rainfall predictions, geospatial state data, and decision advisories."""

import datetime as dt
import json
import math
from pathlib import Path
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.states_data import INDIAN_STATES, STATE_NAMES
from train_model import FEATURE_COLUMNS, train_and_save

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"
STATIC_DIR = ROOT_DIR / "static"

app = FastAPI(
    title="AI-Based Rainfall Prediction & Decision Support System",
    description="Scikit-learn precipitation occurrence & volume inference API with Leaflet.js geospatial dashboard.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def ensure_models_loaded():
    cls_path = MODELS_DIR / "rain_classifier.joblib"
    reg_path = MODELS_DIR / "rain_regressor.joblib"
    metrics_path = MODELS_DIR / "metrics.json"
    if not cls_path.exists() or not reg_path.exists():
        train_and_save(full_scale=False)
    classifier = joblib.load(cls_path)
    regressor = joblib.load(reg_path)
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
    return classifier, regressor, metrics


CLASSIFIER, REGRESSOR, MODEL_METRICS = ensure_models_loaded()


class PredictionRequest(BaseModel):
    state_name: str = Field(default="Assam", description="Indian state name (e.g., Assam, Meghalaya, Maharashtra)")
    target_date: str = Field(default="2026-12-14", description="Forecast date in YYYY-MM-DD format")
    prev_day_rain_mm: float = Field(default=6.5, ge=0.0, le=500.0, description="Yesterday's rainfall in mm")
    rolling_3d_mean_mm: float = Field(default=8.2, ge=0.0, le=500.0, description="3-day rolling average rainfall in mm")
    rolling_7d_mean_mm: float = Field(default=5.4, ge=0.0, le=500.0, description="7-day rolling average rainfall in mm")


class PredictionResponse(BaseModel):
    state_name: str
    capital: str
    region: str
    lat: float
    lon: float
    target_date: str
    rain_probability_pct: float
    will_rain: bool
    predicted_rainfall_mm: float
    severity_level: str
    advisories: dict


def build_advisories(rain_prob: float, rain_mm: float, state_name: str) -> tuple[str, dict]:
    """Convert raw ML probability and mm volume into actionable domain guidance."""
    if rain_mm >= 35.0 or rain_prob >= 0.78:
        severity = "High Alert (Heavy Precipitation)"
        advisories = {
            "agriculture": f"Postpone fertilizer spraying in {state_name}; inspect field drainage channels immediately.",
            "urban_drainage": "High risk of localized waterlogging in low-lying wards; keep stormwater pumps on standby.",
            "commute_logistics": "Expect highway visibility drops and route delays; advise buffer travel windows.",
        }
    elif rain_mm >= 10.0 or rain_prob >= 0.48:
        severity = "Moderate Watch (Showers Expected)"
        advisories = {
            "agriculture": "Reduce scheduled irrigation cycles; soil moisture replenishment expected.",
            "urban_drainage": "Clear roadside catch-pits and monitor river/drain gauge levels.",
            "commute_logistics": "Carry rain gear; wet-road braking distances apply for two-wheelers and freight.",
        }
    else:
        severity = "Low Risk (Dry / Light Trace)"
        advisories = {
            "agriculture": "Favorable window for harvesting, drying, or scheduled irrigation.",
            "urban_drainage": "Normal drainage operations; no flood mitigation action required.",
            "commute_logistics": "Clear transit conditions across state highway corridors.",
        }
    return severity, advisories


@app.get("/health")
def health_check():
    return {"status": "ok", "models_loaded": True, "states_supported": len(STATE_NAMES)}


@app.get("/api/states")
def list_states():
    """Return all supported states with geospatial coordinates and baseline climatology."""
    items = []
    for name in STATE_NAMES:
        info = INDIAN_STATES[name]
        items.append({"state_name": name, **info})
    return {"count": len(items), "states": items}


@app.get("/api/metrics")
def get_metrics():
    """Return model training & evaluation metrics."""
    return MODEL_METRICS


@app.post("/api/predict", response_model=PredictionResponse)
def predict_rainfall(req: PredictionRequest):
    if req.state_name not in INDIAN_STATES:
        raise HTTPException(
            status_code=404,
            detail=f"Unsupported state '{req.state_name}'. Choose from: {', '.join(STATE_NAMES)}",
        )

    try:
        parsed_date = dt.date.fromisoformat(req.target_date)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="target_date must be YYYY-MM-DD") from exc

    state_info = INDIAN_STATES[req.state_name]
    month = parsed_date.month
    dayofyear = parsed_date.timetuple().tm_yday
    state_idx = STATE_NAMES.index(req.state_name)

    features = pd.DataFrame(
        [
            {
                "state_idx": state_idx,
                "month_sin": math.sin(2 * math.pi * month / 12.0),
                "month_cos": math.cos(2 * math.pi * month / 12.0),
                "day_sin": math.sin(2 * math.pi * dayofyear / 365.25),
                "day_cos": math.cos(2 * math.pi * dayofyear / 365.25),
                "is_monsoon": 1 if month in (6, 7, 8, 9) else 0,
                "prev_day_rain_mm": req.prev_day_rain_mm,
                "rolling_3d_mean_mm": req.rolling_3d_mean_mm,
                "rolling_7d_mean_mm": req.rolling_7d_mean_mm,
                "annual_normal_mm": state_info["annual_normal_mm"],
            }
        ]
    )[FEATURE_COLUMNS]

    prob = float(CLASSIFIER.predict_proba(features)[0][1])
    raw_mm = float(REGRESSOR.predict(features)[0])
    # Gate predicted volume smoothly when occurrence probability is very low
    predicted_mm = round(max(0.0, raw_mm if prob >= 0.30 else raw_mm * prob), 2)
    will_rain = prob >= 0.50

    severity, advisories = build_advisories(prob, predicted_mm, req.state_name)

    return PredictionResponse(
        state_name=req.state_name,
        capital=state_info["capital"],
        region=state_info["region"],
        lat=state_info["lat"],
        lon=state_info["lon"],
        target_date=req.target_date,
        rain_probability_pct=round(prob * 100.0, 1),
        will_rain=will_rain,
        predicted_rainfall_mm=predicted_mm,
        severity_level=severity,
        advisories=advisories,
    )


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def serve_dashboard():
    return FileResponse(STATIC_DIR / "index.html")
