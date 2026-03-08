# main_local.py
from contextlib import asynccontextmanager
from typing import Any, Dict, Literal, Optional
import pandas as pd
import numpy as np
import joblib
from fastapi import FastAPI, HTTPException, Header, Depends
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings
import os

# -----------------------------
# Settings
# -----------------------------
class Settings(BaseSettings):
    ESG_DATA_PATH: str = "ESG_Data.csv"
    API_KEY: Optional[str] = None
    
    class Config:
        env_file = ".env"
        extra = "ignore"  # This will ignore extra fields instead of raising an error

settings = Settings()
state: Dict[str, Any] = {}

# -----------------------------
# Custom SARIMAX Wrapper
# -----------------------------
class SARIMAXModel:
    def __init__(self, model_path):
        self.model = joblib.load(model_path)
        
    def predict(self, horizon=5):
        """Generate forecast for given horizon"""
        forecast = self.model.forecast(steps=horizon)
        return forecast.values

# -----------------------------
# Lifespan
# -----------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load ESG data
    try:
        df = pd.read_csv(settings.ESG_DATA_PATH, parse_dates=['Date'])
        df["Date"] = pd.to_datetime(df["Date"])
        state["esg_df"] = df
        print("✅ ESG data loaded")
    except Exception as e:
        print(f"⚠️ Could not load ESG data: {e}")
        state["esg_df"] = None
    
    # Load models
    try:
        state["scope1_model"] = SARIMAXModel('app/models/scope1_model.pkl')
        state["scope2_model"] = SARIMAXModel('app/models/scope2_model.pkl')
        state["model_mode"] = "dual"
        print("✅ Models loaded successfully")
    except Exception as e:
        print(f"❌ Could not load models: {e}")
        raise
    
    yield
    state.clear()

# -----------------------------
# FastAPI App
# -----------------------------
app = FastAPI(
    title="ESG Emissions Forecast API",
    description="Forecast Scope 1 and Scope 2 emissions",
    version="1.0.0",
    lifespan=lifespan,
)

# -----------------------------
# Models
# -----------------------------
Scope = Literal["Scope 1", "Scope 2"]

class ForecastRequest(BaseModel):
    scope: Scope
    horizon: int = Field(5, ge=1, le=30)

class ForecastPoint(BaseModel):
    date: str
    yhat: float

class ForecastResponse(BaseModel):
    scope: Scope
    forecast: list[ForecastPoint]

# -----------------------------
# API Key protection
# -----------------------------
def require_api_key(x_api_key: Optional[str] = Header(default=None)) -> None:
    if settings.API_KEY is None:
        return
    if x_api_key != settings.API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API key")

# -----------------------------
# Helper functions
# -----------------------------
def _select_model(scope: str):
    if scope == "Scope 1":
        return state["scope1_model"]
    else:
        return state["scope2_model"]

# -----------------------------
# Endpoints
# -----------------------------
@app.get("/health")
def health():
    return {
        "status": "ok",
        "models_loaded": "scope1_model" in state and "scope2_model" in state,
        "data_loaded": isinstance(state.get("esg_df"), pd.DataFrame),
    }

@app.post("/forecast", response_model=ForecastResponse)
def forecast(req: ForecastRequest):
    """Generate emissions forecast"""
    try:
        model = _select_model(req.scope)
        
        # Get predictions
        yhat = model.predict(horizon=req.horizon)
        
        # Generate future dates
        last_date = pd.Timestamp.now()
        if state.get("esg_df") is not None:
            df = state["esg_df"]
            scope_data = df[df["Emission_Type"] == req.scope]
            if not scope_data.empty:
                last_date = pd.to_datetime(scope_data["Date"].max())
        
        future_dates = pd.date_range(
            start=last_date + pd.DateOffset(years=1),
            periods=req.horizon,
            freq='Y'
        )
        
        # Create response
        forecast_points = [
            ForecastPoint(date=str(dt.date()), yhat=float(val))
            for dt, val in zip(future_dates, yhat)
        ]
        
        return ForecastResponse(
            scope=req.scope,
            forecast=forecast_points
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Forecast error: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001)