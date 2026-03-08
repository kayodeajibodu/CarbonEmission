# train_models_local.py
import pandas as pd
import numpy as np
from statsmodels.tsa.statespace.sarimax import SARIMAX
import joblib
import warnings
warnings.filterwarnings('ignore')
import os

print("=" * 60)
print("TRAINING ESG FORECAST MODELS (LOCAL SAVE)")
print("=" * 60)

# 1. Load your data
print("\n📊 Loading ESG data...")
df = pd.read_csv(r"C:\Users\USER\Downloads\ProjectfolderSent\Projectapp\app\data\ESG_Data.csv", parse_dates=['Date'])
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

# 3. Create models directory
os.makedirs('app/models', exist_ok=True)

# 4. Train and save Scope 1 model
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
    
    # Save locally
    joblib.dump(fit_scope1, 'app/models/scope1_model.pkl')
    print("✅ Scope 1 model saved to app/models/scope1_model.pkl")
    
    # Test prediction
    forecast = fit_scope1.forecast(steps=5)
    print(f"Sample forecast (next 5 years): {forecast.values}")
    
except Exception as e:
    print(f"❌ Error training Scope 1 model: {e}")

# 5. Train and save Scope 2 model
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
    
    # Save locally
    joblib.dump(fit_scope2, 'app/models/scope2_model.pkl')
    print("✅ Scope 2 model saved to app/models/scope2_model.pkl")
    
    # Test prediction
    forecast = fit_scope2.forecast(steps=5)
    print(f"Sample forecast (next 5 years): {forecast.values}")
    
except Exception as e:
    print(f"❌ Error training Scope 2 model: {e}")

print("\n" + "=" * 60)
print("✅ MODELS TRAINED AND SAVED LOCALLY!")
print("=" * 60)
print("\n📁 Models saved in the 'models' directory:")
print("   - models/scope1_model.pkl")
print("   - models/scope2_model.pkl")