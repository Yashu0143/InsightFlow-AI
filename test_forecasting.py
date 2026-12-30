
import pandas as pd
import numpy as np

from models.forecasting import (
    train_forecasting_model,
    forecast_next_7_days
)

# Generate temporary test data
# This is only for testing the model pipeline.
dates = pd.date_range(
    start="2024-01-01",
    periods=180,
    freq="D"
)

np.random.seed(42)

revenue = (
    1000
    + np.arange(180) * 5
    + np.random.normal(0, 100, 180)
)

daily_sales = pd.Series(
    revenue,
    index=dates,
    name="Revenue"
)

# Train model
model, mae, rmse, data, features = train_forecasting_model(
    daily_sales
)

print("MODEL TRAINED SUCCESSFULLY")
print("--------------------------")
print("MAE:", round(mae, 2))
print("RMSE:", round(rmse, 2))

# Generate next 7 days forecast
forecast = forecast_next_7_days(
    model,
    daily_sales,
    features
)

print("\nNEXT 7 DAYS FORECAST")
print(forecast)

# Save model
from models.forecasting import save_model

save_model(model)

print("\nModel saved successfully!")
