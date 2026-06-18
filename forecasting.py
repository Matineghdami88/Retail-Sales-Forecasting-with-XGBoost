# ==========================================
# RETAIL SALES FORECASTING WITH XGBOOST
# ==========================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import mean_absolute_error
from sklearn.metrics import root_mean_squared_error
from xgboost import XGBRegressor

# ==========================================
# LOAD DATA
# ==========================================

print("Loading dataset...")

df = pd.read_csv(
    "train.csv",
    parse_dates=["date"]
)

print("Dataset Shape:", df.shape)

# ==========================================
# SELECT ONE STORE AND PRODUCT FAMILY
# ==========================================

store_id = 1
family_name = "GROCERY I"

df = df[
    (df["store_nbr"] == store_id) &
    (df["family"] == family_name)
].copy()

print("\nFiltered Shape:", df.shape)

# ==========================================
# SORT BY DATE
# ==========================================

df = df.sort_values("date")

# ==========================================
# DATE FEATURES
# ==========================================

df["year"] = df["date"].dt.year
df["month"] = df["date"].dt.month
df["day"] = df["date"].dt.day
df["dayofweek"] = df["date"].dt.dayofweek
df["weekofyear"] = df["date"].dt.isocalendar().week.astype(int)

# ==========================================
# LAG FEATURES
# ==========================================

df["lag_7"] = df["sales"].shift(7)
df["lag_14"] = df["sales"].shift(14)
df["lag_30"] = df["sales"].shift(30)

# ==========================================
# ROLLING FEATURES
# ==========================================

df["rolling_mean_7"] = (
    df["sales"]
    .shift(1)
    .rolling(7)
    .mean()
)

df["rolling_mean_30"] = (
    df["sales"]
    .shift(1)
    .rolling(30)
    .mean()
)

# ==========================================
# REMOVE NULLS
# ==========================================

df = df.dropna()

print("\nFinal Shape:", df.shape)

# ==========================================
# FEATURES / TARGET
# ==========================================

features = [
    "year",
    "month",
    "day",
    "dayofweek",
    "weekofyear",
    "lag_7",
    "lag_14",
    "lag_30",
    "rolling_mean_7",
    "rolling_mean_30"
]

X = df[features]
y = df["sales"]

# ==========================================
# TIME-BASED SPLIT
# ==========================================

split_index = int(len(df) * 0.8)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

dates_test = df["date"].iloc[split_index:]

print("\nTrain Size:", len(X_train))
print("Test Size:", len(X_test))

# ==========================================
# MODEL
# ==========================================

print("\nTraining XGBoost...")

model = XGBRegressor(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42
)

model.fit(
    X_train,
    y_train
)

# ==========================================
# PREDICTIONS
# ==========================================

predictions = model.predict(X_test)

# ==========================================
# EVALUATION
# ==========================================

mae = mean_absolute_error(
    y_test,
    predictions
)

rmse = root_mean_squared_error(
    y_test,
    predictions
)

print("\n========== RESULTS ==========")
print(f"MAE  : {mae:.2f}")
print(f"RMSE : {rmse:.2f}")

# ==========================================
# FEATURE IMPORTANCE
# ==========================================

importance_df = pd.DataFrame({
    "Feature": features,
    "Importance": model.feature_importances_
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print("\nFeature Importance:")
print(importance_df)

# ==========================================
# PLOT FORECAST
# ==========================================

plt.figure(figsize=(14, 6))

plt.plot(
    dates_test,
    y_test,
    label="Actual Sales"
)

plt.plot(
    dates_test,
    predictions,
    label="Predicted Sales"
)

plt.title(
    "Retail Sales Forecasting with XGBoost"
)

plt.xlabel("Date")
plt.ylabel("Sales")

plt.legend()

plt.tight_layout()

plt.show()

# ==========================================
# SAVE MODEL
# ==========================================

import joblib

joblib.dump(
    model,
    "sales_forecast_model.pkl"
)

print("\nModel saved:")
print("sales_forecast_model.pkl")