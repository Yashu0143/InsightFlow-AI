
import pandas as pd
import numpy as np
import joblib

from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error


def prepare_features(daily_sales):

    if isinstance(daily_sales, pd.DataFrame):
        if "Revenue" not in daily_sales.columns:
            raise ValueError("DataFrame must contain Revenue column.")
        daily_sales = daily_sales["Revenue"]

    data = daily_sales.copy()
    data.index = pd.to_datetime(data.index)
    data = data.sort_index()
    data = data.asfreq("D", fill_value=0)
    data = data.to_frame(name="Revenue")

    data["day"] = data.index.day
    data["month"] = data.index.month
    data["year"] = data.index.year
    data["day_of_week"] = data.index.dayofweek
    data["week_of_year"] = data.index.isocalendar().week.astype(int)

    for lag in [1, 2, 3, 7, 14, 28]:
        data[f"lag_{lag}"] = data["Revenue"].shift(lag)

    data["rolling_mean_7"] = (
        data["Revenue"].shift(1).rolling(7).mean()
    )

    data["rolling_mean_28"] = (
        data["Revenue"].shift(1).rolling(28).mean()
    )

    return data.dropna()


def train_forecasting_model(daily_sales):

    data = prepare_features(daily_sales)

    if len(data) < 30:
        raise ValueError(
            "At least 30 usable daily observations are required."
        )

    feature_columns = [
        column for column in data.columns
        if column != "Revenue"
    ]

    split = int(len(data) * 0.8)

    X_train = data[feature_columns].iloc[:split]
    X_test = data[feature_columns].iloc[split:]

    y_train = data["Revenue"].iloc[:split]
    y_test = data["Revenue"].iloc[split:]

    model = XGBRegressor(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="reg:squarederror",
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))

    metrics = {
        "MAE": float(mae),
        "RMSE": float(rmse)
    }

    return model, metrics, data, feature_columns


def forecast_next_7_days(model, daily_sales, feature_columns):

    if isinstance(daily_sales, pd.DataFrame):
        daily_sales = daily_sales["Revenue"]

    history = daily_sales.copy()
    history.index = pd.to_datetime(history.index)
    history = history.sort_index()
    history = history.asfreq("D", fill_value=0)

    if len(history) < 28:
        raise ValueError(
            "At least 28 days of sales history are required."
        )

    results = []

    for _ in range(7):

        next_date = history.index[-1] + pd.Timedelta(days=1)

        row = {
            "day": next_date.day,
            "month": next_date.month,
            "year": next_date.year,
            "day_of_week": next_date.dayofweek,
            "week_of_year": int(next_date.isocalendar().week)
        }

        for lag in [1, 2, 3, 7, 14, 28]:
            row[f"lag_{lag}"] = float(history.iloc[-lag])

        row["rolling_mean_7"] = float(history.tail(7).mean())
        row["rolling_mean_28"] = float(history.tail(28).mean())

        features = pd.DataFrame(
            [row],
            columns=feature_columns
        )

        prediction = float(model.predict(features)[0])
        prediction = max(0.0, prediction)

        history.loc[next_date] = prediction

        results.append({
            "Date": next_date,
            "Predicted Revenue": prediction
        })

    return pd.DataFrame(results)


def save_model(model):

    joblib.dump(
        model,
        "models/xgboost_sales_model.pkl"
    )
