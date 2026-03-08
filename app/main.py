from contextlib import asynccontextmanager
from typing import Any, Dict, Literal, Optional

import pandas as pd
import mlflow
import mlflow.pyfunc

from fastapi import FastAPI, HTTPException, Header, Depends
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings


# -----------------------------
# Settings (single-file)
# -----------------------------
class Settings(BaseSettings):
    # MLflow
    MLFLOW_TRACKING_URI: str = "http://127.0.0.1:5000"

    # Option A: single model
    MODEL_URI: str = "mlflow-artifacts:/1/d87b6074e1384acfaf1eb387cff78d7b/artifacts/model"

    # Option B: two separate models (Scope 1 + Scope 2)
    SCOPE1_MODEL_URI: Optional[str] = None
    SCOPE2_MODEL_URI: Optional[str] = None

    # Local CSV path
    ESG_DATA_PATH: str = "ESG_Data.csv"

    # Optional API Key (if set, require header x-api-key)
    API_KEY: Optional[str] = None

    class Config:
        env_file = ".env"


settings = Settings()


# -----------------------------
# In-memory state
# -----------------------------
state: Dict[str, Any] = {}


def require_api_key(x_api_key: Optional[str] = Header(default=None)) -> None:
    """
    Optional API key protection:
    - If settings.API_KEY is None => authentication disabled
    - If set => request must include header: x-api-key: <API_KEY>
    """
    if settings.API_KEY is None:
        return
    if x_api_key != settings.API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API key")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Load MLflow model(s) once at startup, optionally load ESG_Data.csv, and clear on shutdown.
    """
    try:
        # MLflow tracking server
        mlflow.set_tracking_uri(settings.MLFLOW_TRACKING_URI)

        # Load ESG CSV if available (supports /history and /target-gap)
        try:
            df = pd.read_csv(settings.ESG_DATA_PATH)
            df["Date"] = pd.to_datetime(df["Date"])
            state["esg_df"] = df
        except Exception:
            state["esg_df"] = None

        # Load models:
        # Option B: separate models for each scope
        if settings.SCOPE1_MODEL_URI and settings.SCOPE2_MODEL_URI:
            state["scope1_model"] = mlflow.pyfunc.load_model(settings.SCOPE1_MODEL_URI)
            state["scope2_model"] = mlflow.pyfunc.load_model(settings.SCOPE2_MODEL_URI)
            state["model_mode"] = "dual"
        else:
            # Option A: single model handles both scopes
            state["model"] = mlflow.pyfunc.load_model(settings.MODEL_URI)
            state["model_mode"] = "single"

        yield

    except Exception as e:
        raise RuntimeError(f"Startup failure (MLflow/model load): {e}") from e
    finally:
        state.clear()


app = FastAPI(
    title="Nexygen ESG Emissions Forecast API",
    description="Forecast Scope 1 and Scope 2 emissions (tCO2e) using MLflow-tracked models.",
    version="1.0.0",
    lifespan=lifespan,
)


# -----------------------------
# Schemas
# -----------------------------
Scope = Literal["Scope 1", "Scope 2"]
Freq = Literal["D", "W", "M", "Y"]
ScenarioType = Literal["baseline", "efficiency", "renewables", "combined"]


class ScenarioInputs(BaseModel):
    scenario: ScenarioType = "baseline"

    efficiency_improvement_pct: float = Field(
        default=0.0, ge=0.0, le=100.0,
        description="Percent reduction applied to consumption (e.g., 5 means -5%)."
    )
    renewable_share_pct: float = Field(
        default=0.0, ge=0.0, le=100.0,
        description="Percent renewable share proxy (relevant to Scope 2 if model uses it)."
    )
    operational_uplift_pct: float = Field(
        default=0.0, ge=-50.0, le=200.0,
        description="Operational uplift/growth proxy (e.g., +10% demand growth)."
    )


class ForecastRequest(BaseModel):
    asset_id: Optional[str] = Field(default=None, description="If omitted, forecast portfolio aggregate.")
    scope: Scope = Field(..., description="Scope 1 or Scope 2")
    horizon: int = Field(..., ge=1, le=3650, description="Forecast horizon in units of freq.")
    freq: Freq = Field(default="D", description="D/W/M/Y")

    # Optional conditioning fields
    energy_type: Optional[str] = None
    operational_status: Optional[str] = None
    location: Optional[str] = None
    asset_type: Optional[str] = None

    scenario_inputs: ScenarioInputs = ScenarioInputs()
    start_date: Optional[str] = Field(default=None, description="ISO date string, e.g., 2026-01-01")


class ForecastPoint(BaseModel):
    date: str
    yhat: float


class ForecastResponse(BaseModel):
    asset_id: Optional[str]
    scope: Scope
    freq: Freq
    scenario: ScenarioType
    forecast: list[ForecastPoint]


class HistoryResponse(BaseModel):
    asset_id: Optional[str]
    scope: Scope
    freq: Freq
    history: list[ForecastPoint]


class TargetGapResponse(BaseModel):
    year: int
    actual_tco2e: float
    target_tco2e: float
    gap_tco2e: float


# -----------------------------
# Helpers
# -----------------------------
def _get_esg_df() -> pd.DataFrame:
    df = state.get("esg_df")
    if df is None:
        raise HTTPException(
            status_code=503,
            detail="ESG_Data.csv not loaded on server; /history and /target-gap unavailable."
        )
    return df


def _infer_start_date(req: ForecastRequest) -> pd.Timestamp:
    if req.start_date:
        return pd.to_datetime(req.start_date)

    df = state.get("esg_df")
    if isinstance(df, pd.DataFrame) and not df.empty:
        return pd.to_datetime(df["Date"].max()) + pd.Timedelta(days=1)

    return pd.Timestamp.today().normalize()


def _build_future_index(start: pd.Timestamp, horizon: int, freq: str) -> pd.DatetimeIndex:
    if freq == "Y":
        return pd.date_range(start=start, periods=horizon, freq="YE")
    return pd.date_range(start=start, periods=horizon, freq=freq)


def _apply_scenario_scaling(x: pd.DataFrame, scenario: ScenarioInputs, scope: str) -> pd.DataFrame:
    """
    Minimal scenario transform. This only helps if your model uses these fields.
    """
    out = x.copy()

    # If your model has Consumption_Units as a feature, scale it
    if "Consumption_Units" in out.columns:
        eff = 1.0 - (scenario.efficiency_improvement_pct / 100.0)
        uplift = 1.0 + (scenario.operational_uplift_pct / 100.0)
        out["Consumption_Units"] = out["Consumption_Units"] * eff * uplift

    # Renewable proxy for Scope 2 (only if your model expects it)
    if scope == "Scope 2":
        out["Renewable_Share_Pct"] = scenario.renewable_share_pct

    out["Scenario"] = scenario.scenario
    return out


def _select_model(scope: str):
    mode = state.get("model_mode")
    if mode == "dual":
        return state["scope1_model"] if scope == "Scope 1" else state["scope2_model"]
    return state["model"]


# -----------------------------
# Endpoints
# -----------------------------
@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_mode": state.get("model_mode"),
        "model_loaded": ("model" in state) or ("scope1_model" in state and "scope2_model" in state),
        "data_loaded": isinstance(state.get("esg_df"), pd.DataFrame),
    }


@app.get("/ready")
def ready():
    if not (("model" in state) or ("scope1_model" in state and "scope2_model" in state)):
        raise HTTPException(status_code=503, detail="Model not loaded")
    return {"ready": True}


@app.get("/history", response_model=HistoryResponse, dependencies=[Depends(require_api_key)])
def history(scope: Scope, freq: Freq = "D", asset_id: Optional[str] = None):
    """
    Returns actual historical emissions from ESG_Data.csv, aggregated to the requested frequency.
    """
    df = _get_esg_df()

    q = df[df["Emission_Type"] == scope].copy()
    if asset_id:
        q = q[q["Asset_ID"] == asset_id]

    if q.empty:
        raise HTTPException(status_code=404, detail="No historical data found for query")

    q = q.set_index("Date")
    s = q["Emissions_tCO2e"].resample(freq).sum()

    points = [ForecastPoint(date=str(idx.date()), yhat=float(val)) for idx, val in s.items()]
    return HistoryResponse(asset_id=asset_id, scope=scope, freq=freq, history=points)


@app.post("/forecast", response_model=ForecastResponse, dependencies=[Depends(require_api_key)])
def forecast(req: ForecastRequest):
    """
    Produces emissions forecasts for a given scope and horizon.

    Model output expectations (inside MLflow model):
    - Either returns a 1D array-like of predictions, aligned with input rows, OR
    - Returns a pandas Series, OR
    - Returns a DataFrame with a single column, or a 'yhat' column.
    """
    model = _select_model(req.scope)

    start = _infer_start_date(req)
    future_idx = _build_future_index(start, req.horizon, req.freq)

    # Build inference frame
    X = pd.DataFrame({"Date": future_idx})
    X["Emission_Type"] = req.scope

    if req.asset_id is not None:
        X["Asset_ID"] = req.asset_id
    if req.energy_type is not None:
        X["Energy_Type"] = req.energy_type
    if req.operational_status is not None:
        X["Operational_Status"] = req.operational_status
    if req.location is not None:
        X["Location"] = req.location
    if req.asset_type is not None:
        X["Asset_Type"] = req.asset_type

    X = _apply_scenario_scaling(X, req.scenario_inputs, req.scope)

    try:
        y_pred = model.predict(X)

        # Normalize output to 1D numpy-like
        if isinstance(y_pred, pd.DataFrame):
            if "yhat" in y_pred.columns:
                yhat = y_pred["yhat"].to_numpy()
            else:
                yhat = y_pred.iloc[:, 0].to_numpy()
        elif isinstance(y_pred, pd.Series):
            yhat = y_pred.to_numpy()
        else:
            yhat = y_pred  # numpy array / list

        if len(yhat) != len(future_idx):
            raise ValueError("Model output length does not match requested horizon.")

        forecast_points = [
            ForecastPoint(date=str(dt.date()), yhat=float(val))
            for dt, val in zip(future_idx, yhat)
        ]

        return ForecastResponse(
            asset_id=req.asset_id,
            scope=req.scope,
            freq=req.freq,
            scenario=req.scenario_inputs.scenario,
            forecast=forecast_points,
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Forecast inference error: {e}")


@app.get("/target-gap", response_model=list[TargetGapResponse], dependencies=[Depends(require_api_key)])
def target_gap(scope: Scope, asset_id: Optional[str] = None):
    """
    Compare annual actual emissions vs annual target emissions using ESG_Data.csv columns:
    - Emissions_tCO2e
    - Target_Emissions_tCO2e
    """
    df = _get_esg_df()

    q = df[df["Emission_Type"] == scope].copy()
    if asset_id:
        q = q[q["Asset_ID"] == asset_id]

    if q.empty:
        raise HTTPException(status_code=404, detail="No data found for query")

    q["Date"] = pd.to_datetime(q["Date"])
    q["Year"] = q["Date"].dt.year

    actual = q.groupby("Year")["Emissions_tCO2e"].sum()
    target = q.groupby("Year")["Target_Emissions_tCO2e"].mean()

    out: list[TargetGapResponse] = []
    years = sorted(set(actual.index).intersection(set(target.index)))
    for y in years:
        a = float(actual.loc[y])
        t = float(target.loc[y])
        out.append(TargetGapResponse(year=int(y), actual_tco2e=a, target_tco2e=t, gap_tco2e=a - t))

    return out