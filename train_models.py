# train_models.py
import pandas as pd
import numpy as np
from statsmodels.tsa.statespace.sarimax import SARIMAX
import mlflow
import mlflow.pyfunc
import warnings
warnings.filterwarnings('ignore')

print("=" * 60)
print("TRAINING ESG FORECAST MODELS")
print("=" * 60)

# 1. Load your data
print("\n📊 Loading ESG data...")
df = pd.read_csv(r"C:\Users\USER\Downloads\ProjectfolderSent\Projectfolder\ESG_Data.csv", parse_dates=['Date'])
print(f"Loaded {len(df)} rows")

# 2. Prepare data for Scope 1 and Scope 2
print("\n🔍 Preparing data for modeling...")

# Filter for Scope 1 and aggregate by year
scope1 = df[df['Emission_Type'] == 'Scope 1'].copy()
scope1_annual = scope1.groupby(scope1['Date'].dt.year)['Emissions_tCO2e'].sum().reset_index()
scope1_annual.columns = ['Year', 'Emissions_tCO2e']
scope1_annual['Date'] = pd.to_datetime(scope1_annual['Year'], format='%Y')
scope1_annual = scope1_annual.set_index('Date')['Emissions_tCO2e']

# Filter for Scope 2 and aggregate by year
scope2 = df[df['Emission_Type'] == 'Scope 2'].copy()
scope2_annual = scope2.groupby(scope2['Date'].dt.year)['Emissions_tCO2e'].sum().reset_index()
scope2_annual.columns = ['Year', 'Emissions_tCO2e']
scope2_annual['Date'] = pd.to_datetime(scope2_annual['Year'], format='%Y')
scope2_annual = scope2_annual.set_index('Date')['Emissions_tCO2e']

print(f"Scope 1 data: {len(scope1_annual)} years")
print(f"Scope 2 data: {len(scope2_annual)} years")

# 3. Set MLflow tracking URI
mlflow.set_tracking_uri("http://127.0.0.1:5000")
print(f"\n📡 MLflow server: http://127.0.0.1:5000")

# 4. Create a custom wrapper for SARIMAX models
class SARIMAXWrapper(mlflow.pyfunc.PythonModel):
    def __init__(self, model, scope_name):
        self.model = model
        self.scope_name = scope_name
        
    def predict(self, context, model_input):
        """
        Make predictions with the SARIMAX model.
        model_input should have 'horizon' column
        """
        # Get horizon from input
        if isinstance(model_input, pd.DataFrame):
            if 'horizon' in model_input.columns:
                steps = int(model_input['horizon'].iloc[0])
            else:
                steps = 5  # default
        else:
            steps = 5
            
        # Generate forecast
        forecast = self.model.forecast(steps=steps)
        
        # Create future dates
        last_date = self.model.data.dates[-1]
        future_dates = pd.date_range(start=last_date + pd.DateOffset(years=1), periods=steps, freq='Y')
        
        # Return as DataFrame with yhat column
        result = pd.DataFrame({
            'date': future_dates,
            'yhat': forecast.values
        })
        
        return result

# 5. Train and save Scope 1 model
print("\n🧠 Training Scope 1 SARIMAX model...")
try:
    model_scope1 = SARIMAX(
        scope1_annual, 
        order=(1, 1, 1), 
        seasonal_order=(1, 1, 1, 12),
        enforce_stationarity=False,
        enforce_invertibility=False
    )
    fit_scope1 = model_scope1.fit(disp=False)
    print("✅ Scope 1 model trained successfully!")
    
    # Save to MLflow
    with mlflow.start_run(run_name="sarimax_scope1_final") as run1:
        mlflow.log_param("model_type", "SARIMAX")
        mlflow.log_param("scope", "Scope 1")
        mlflow.log_param("order", str((1, 1, 1)))
        mlflow.log_param("seasonal_order", str((1, 1, 1, 12)))
        mlflow.log_metric("aic", fit_scope1.aic)
        mlflow.log_metric("bic", fit_scope1.bic)
        
        # Create and log wrapper
        wrapper = SARIMAXWrapper(fit_scope1, "Scope 1")
        mlflow.pyfunc.log_model(
            artifact_path="model",
            python_model=wrapper,
            registered_model_name="ESG_SARIMAX_Scope1"
        )
        
        scope1_run_id = run1.info.run_id
        print(f"✅ Scope 1 model saved to MLflow")
        print(f"   Run ID: {scope1_run_id}")
        
except Exception as e:
    print(f"❌ Error training Scope 1 model: {e}")
    scope1_run_id = None

# 6. Train and save Scope 2 model
print("\n🧠 Training Scope 2 SARIMAX model...")
try:
    model_scope2 = SARIMAX(
        scope2_annual, 
        order=(1, 1, 1), 
        seasonal_order=(1, 1, 1, 12),
        enforce_stationarity=False,
        enforce_invertibility=False
    )
    fit_scope2 = model_scope2.fit(disp=False)
    print("✅ Scope 2 model trained successfully!")
    
    # Save to MLflow
    with mlflow.start_run(run_name="sarimax_scope2_final") as run2:
        mlflow.log_param("model_type", "SARIMAX")
        mlflow.log_param("scope", "Scope 2")
        mlflow.log_param("order", str((1, 1, 1)))
        mlflow.log_param("seasonal_order", str((1, 1, 1, 12)))
        mlflow.log_metric("aic", fit_scope2.aic)
        mlflow.log_metric("bic", fit_scope2.bic)
        
        # Create and log wrapper
        wrapper = SARIMAXWrapper(fit_scope2, "Scope 2")
        mlflow.pyfunc.log_model(
            artifact_path="model",
            python_model=wrapper,
            registered_model_name="ESG_SARIMAX_Scope2"
        )
        
        scope2_run_id = run2.info.run_id
        print(f"✅ Scope 2 model saved to MLflow")
        print(f"   Run ID: {scope2_run_id}")
        
except Exception as e:
    print(f"❌ Error training Scope 2 model: {e}")
    scope2_run_id = None

# 7. Print configuration for .env file
print("\n" + "=" * 60)
print("🎉 MODELS TRAINED AND SAVED!")
print("=" * 60)
print("\n📝 UPDATE YOUR .env FILE WITH:")
print(f"""
# MLflow Tracking URI
MLFLOW_TRACKING_URI=http://127.0.0.1:5000

# Scope 1 Model (use the run ID from above)
SCOPE1_MODEL_URI=mlflow-artifacts:/0/{scope1_run_id}/artifacts/model

# Scope 2 Model (use the run ID from above)
SCOPE2_MODEL_URI=mlflow-artifacts:/0/{scope2_run_id}/artifacts/model

# ESG Data Path
ESG_DATA_PATH=data/ESG_Data.csv

# Optional API Key (uncomment to enable)
# API_KEY=your-secret-key-here
""")

# 8. Test the models
print("\n🧪 Testing model loading...")
try:
    # Test Scope 1 model
    test_model = mlflow.pyfunc.load_model(f"runs:/{scope1_run_id}/model")
    test_input = pd.DataFrame({'horizon': [5]})
    test_pred = test_model.predict(test_input)
    print("✅ Model test successful!")
    print("Sample prediction:")
    print(test_pred.head())
except Exception as e:
    print(f"❌ Model test failed: {e}")