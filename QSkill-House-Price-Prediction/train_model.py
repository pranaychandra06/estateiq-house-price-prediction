
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error
)

BASE = Path(__file__).resolve().parent

DATA = BASE / "data"
MODELS = BASE / "models"
OUTPUTS = BASE / "outputs"

MODELS.mkdir(exist_ok=True)
OUTPUTS.mkdir(exist_ok=True)

print("Loading dataset...")

df = pd.read_csv(DATA / "Bengaluru_House_Data.csv")

original_records = len(df)

df = df[
    ["location", "size", "total_sqft", "bath", "price"]
].copy()

df = df.dropna()

df["location"] = df["location"].str.strip()

df["bhk"] = pd.to_numeric(
    df["size"].str.extract(r"(\d+)")[0],
    errors="coerce"
)


def convert_sqft(value):
    try:
        parts = str(value).split("-")

        if len(parts) == 2:
            return (
                float(parts[0]) + float(parts[1])
            ) / 2

        return float(value)

    except (ValueError, TypeError):
        return np.nan


df["total_sqft"] = df["total_sqft"].apply(convert_sqft)

df["bath"] = pd.to_numeric(df["bath"], errors="coerce")
df["price"] = pd.to_numeric(df["price"], errors="coerce")

df = df.dropna()

df = df[
    (df["bhk"] >= 1)
    & (df["bhk"] <= 10)
    & (df["bath"] >= 1)
    & (df["bath"] <= 10)
    & (df["price"] > 0)
    & (df["total_sqft"] >= 300)
    & (df["total_sqft"] <= 20000)
    & (df["total_sqft"] / df["bhk"] >= 250)
    & (df["bath"] <= df["bhk"] + 2)
].copy()

df = df.drop(columns=["size"]).drop_duplicates()

df["bhk"] = df["bhk"].astype(int)
df["bath"] = df["bath"].astype(int)

features = ["location", "total_sqft", "bhk", "bath"]

X = df[features]
y = df["price"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

numeric_features = ["total_sqft", "bhk", "bath"]
categorical_features = ["location"]


def build_pipeline(model):

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                StandardScaler(),
                numeric_features
            ),
            (
                "categorical",
                OneHotEncoder(
                    handle_unknown="ignore",
                    min_frequency=10
                ),
                categorical_features
            )
        ]
    )

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])


algorithms = {
    "Linear Regression": LinearRegression(),

    "Random Forest": RandomForestRegressor(
        n_estimators=150,
        max_depth=20,
        min_samples_leaf=3,
        random_state=42,
        n_jobs=-1
    )
}

results = []
predictions = {}

for name, algorithm in algorithms.items():

    print(f"Training {name}...")

    pipeline = build_pipeline(algorithm)

    pipeline.fit(X_train, y_train)

    predicted = pipeline.predict(X_test)

    predictions[name] = predicted

    metrics = {
        "Model": name,
        "R2": float(r2_score(y_test, predicted)),
        "MAE": float(
            mean_absolute_error(y_test, predicted)
        ),
        "RMSE": float(
            np.sqrt(mean_squared_error(y_test, predicted))
        )
    }

    results.append(metrics)

    filename = name.lower().replace(" ", "_") + ".joblib"

    joblib.dump(pipeline, MODELS / filename)

    print(metrics)

results_df = pd.DataFrame(results)

results_df.to_csv(
    OUTPUTS / "model_comparison.csv",
    index=False
)

# Save metadata

metadata = {
    "original_records": original_records,
    "cleaned_records": len(df),
    "training_records": len(X_train),
    "testing_records": len(X_test),
    "locations": sorted(
        X_train["location"].unique().tolist()
    ),
    "metrics": results
}

with open(
    MODELS / "metadata.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(metadata, file, indent=4)

df.to_csv(DATA / "cleaned_data.csv", index=False)

sns.set_theme(style="whitegrid")

# Actual vs Predicted

fig, ax = plt.subplots(figsize=(10, 6))

predicted = predictions["Linear Regression"]

ax.scatter(
    y_test,
    predicted,
    alpha=0.5,
    color="#2563eb"
)

low = min(y_test.min(), predicted.min())
high = max(y_test.max(), predicted.max())

ax.plot(
    [low, high],
    [low, high],
    "r--"
)

ax.set_xlabel("Actual Price (Lakhs)")
ax.set_ylabel("Predicted Price (Lakhs)")
ax.set_title("Actual vs Predicted House Prices")

fig.tight_layout()
fig.savefig(OUTPUTS / "actual_vs_predicted.png", dpi=200)
plt.close(fig)

# Correlation Heatmap

fig, ax = plt.subplots(figsize=(8, 6))

sns.heatmap(
    df[["total_sqft", "bhk", "bath", "price"]].corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    ax=ax
)

ax.set_title("Property Feature Correlation")

fig.tight_layout()
fig.savefig(OUTPUTS / "correlation_heatmap.png", dpi=200)
plt.close(fig)

# Location Analysis

location_stats = df.groupby("location")["price"].agg(
    ["median", "count"]
)

top_locations = location_stats[
    location_stats["count"] >= 30
]["median"].nlargest(10)

fig, ax = plt.subplots(figsize=(10, 6))

top_locations.sort_values().plot(
    kind="barh",
    color="#0d9488",
    ax=ax
)

ax.set_xlabel("Median Price (Lakhs)")
ax.set_title("Highest Median Price Locations")

fig.tight_layout()
fig.savefig(OUTPUTS / "location_analysis.png", dpi=200)
plt.close(fig)

# Model Comparison

fig, ax = plt.subplots(figsize=(8, 5))

ax.bar(
    results_df["Model"],
    results_df["R2"],
    color=["#2563eb", "#0d9488"]
)

ax.set_ylabel("R² Score")
ax.set_title("Machine Learning Model Comparison")

fig.tight_layout()
fig.savefig(OUTPUTS / "model_comparison.png", dpi=200)
plt.close(fig)

print("\nTraining completed successfully!")
print(results_df.to_string(index=False))
print(f"\nOriginal records: {original_records}")
print(f"Cleaned records: {len(df)}")
print("Models and reports saved successfully.")
