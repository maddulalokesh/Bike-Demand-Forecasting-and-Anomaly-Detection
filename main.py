"""
Project B: Daily Forecast and Unusual-Day Detection
Dataset required: day.csv (daily Bike Sharing dataset)
"""

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.model_selection import TimeSeriesSplit

sns.set_theme(style="whitegrid")
plt.rcParams["figure.figsize"] = (10, 4)

os.makedirs("outputs/graphs", exist_ok=True)

# 1. Load daily data
df = pd.read_csv("day.csv")
print("Dataset shape:", df.shape)
print(df.head())

# 2. Check data quality
print("\nMissing cells:", df.isna().sum().sum())
print("Duplicate rows:", df.duplicated().sum())
print("cnt == casual + registered:",
      (df["cnt"] == df["casual"] + df["registered"]).all())
print(df[["cnt", "casual", "registered"]].describe().round(0))

# 3. Clean data and create readable features
bikes = df.copy()
bikes["date"] = pd.to_datetime(bikes["dteday"])
bikes["year"] = bikes["yr"].map({0: 2011, 1: 2012})
bikes["season_name"] = bikes["season"].map({
    1: "Winter", 2: "Spring", 3: "Summer", 4: "Fall"
})
bikes["weather"] = bikes["weathersit"].map({
    1: "Clear", 2: "Mist / cloudy", 3: "Light rain / snow"
})
bikes["day_name"] = bikes["date"].dt.day_name()
bikes["day_type"] = np.where(
    bikes["workingday"] == 1, "Working day", "Weekend / holiday"
)
bikes["temp_c"] = bikes["temp"] * 47 - 8
bikes["humidity_pct"] = bikes["hum"] * 100
bikes["wind_speed"] = bikes["windspeed"] * 67

expected_days = len(pd.date_range(bikes["date"].min(), bikes["date"].max()))
print("\nDays in data:", len(bikes))
print("Expected days:", expected_days)
print("Missing days:", expected_days - len(bikes))
bikes.to_csv("outputs/days_clean.csv", index=False)

# 4. Headline KPIs
by_year = bikes.groupby("year")["cnt"].sum()
print("\nTotal rides:", f"{bikes['cnt'].sum():,}")
print("Average rides per day:", round(bikes["cnt"].mean()))
print("Growth 2011 to 2012:",
      f"{(by_year[2012] / by_year[2011] - 1):.1%}")
print("Busiest day:",
      bikes.loc[bikes["cnt"].idxmax(), "date"].date())
print("Quietest day:",
      bikes.loc[bikes["cnt"].idxmin(), "date"].date())

# 5. Daily rides and 7-day moving average
plt.figure(figsize=(12, 4))
plt.plot(bikes["date"], bikes["cnt"], linewidth=0.8, label="Daily rides")
plt.plot(
    bikes["date"],
    bikes["cnt"].rolling(7, center=True).mean(),
    linewidth=2,
    label="7-day average"
)
plt.legend()
plt.title("Daily Bike Rentals, 2011-2012")
plt.xlabel("Date")
plt.ylabel("Number of rides")
plt.tight_layout()
plt.savefig("outputs/graphs/daily_rides.png")
plt.show()

# 6. Weather effect
weather_order = ["Clear", "Mist / cloudy", "Light rain / snow"]
sns.boxplot(data=bikes, x="weather", y="cnt", order=weather_order)
plt.title("Daily Rides by Weather")
plt.xlabel("Weather")
plt.ylabel("Number of rides")
plt.tight_layout()
plt.savefig("outputs/graphs/weather_effect.png")
plt.show()
print("\nMedian rides by weather:")
print(bikes.groupby("weather")["cnt"].agg(
    days="size", median="median"
).reindex(weather_order))

# 7. Temperature relationship
sns.scatterplot(
    data=bikes, x="temp_c", y="cnt", hue="year", s=18
)
plt.title("Daily Rides vs Temperature")
plt.xlabel("Temperature (C)")
plt.ylabel("Number of rides")
plt.tight_layout()
plt.savefig("outputs/graphs/temperature.png")
plt.show()

print("\nCorrelation with daily rides:")
print(
    bikes[["temp_c", "humidity_pct", "wind_speed"]]
    .corrwith(bikes["cnt"]).round(2)
)

# 8. Average rides by weekday
weekday_order = [
    "Monday", "Tuesday", "Wednesday", "Thursday",
    "Friday", "Saturday", "Sunday"
]
print("\nAverage rides by weekday:")
print(
    bikes.groupby("day_name")["cnt"]
    .mean().reindex(weekday_order).round(0)
)

# 9. Features and chronological train/test split
features = [
    "yr", "mnth", "season", "holiday", "weekday",
    "workingday", "weathersit", "temp_c",
    "humidity_pct", "wind_speed"
]

cutoff = pd.Timestamp("2012-09-01")
train = bikes[bikes["date"] < cutoff].copy()
test = bikes[bikes["date"] >= cutoff].copy()

print("\nTraining days:", len(train))
print("Testing days:", len(test))

# 10. Model evaluation
results = {}

def evaluate_model(name, y_true, y_pred):
    y_pred = np.clip(y_pred, 0, None)
    results[name] = {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": mean_squared_error(y_true, y_pred) ** 0.5,
        "R2": r2_score(y_true, y_pred)
    }
    print(
        f"{name:35s} "
        f"MAE: {results[name]['MAE']:.1f}  "
        f"RMSE: {results[name]['RMSE']:.1f}  "
        f"R2: {results[name]['R2']:.2f}"
    )
    return y_pred

# Baseline model
last8 = train.tail(56).groupby("workingday")["cnt"].mean()
baseline_pred = evaluate_model(
    "Baseline (last 8 weeks)",
    test["cnt"],
    test["workingday"].map(last8).values
)

# Linear Regression
categorical_cols = ["mnth", "season", "weekday", "weathersit"]
X_all = pd.get_dummies(
    bikes[features],
    columns=categorical_cols,
    drop_first=True,
    dtype=int
)

linear_model = LinearRegression()
linear_model.fit(X_all.loc[train.index], train["cnt"])
linear_pred = evaluate_model(
    "Linear Regression",
    test["cnt"],
    linear_model.predict(X_all.loc[test.index])
)

# Random Forest
rf_model = RandomForestRegressor(
    n_estimators=300,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)
rf_model.fit(train[features], train["cnt"])
rf_pred = evaluate_model(
    "Random Forest",
    test["cnt"],
    rf_model.predict(test[features])
)

# Gradient Boosting
gb_model = HistGradientBoostingRegressor(
    random_state=42,
    max_iter=300,
    learning_rate=0.05
)
gb_model.fit(train[features], train["cnt"])
gb_pred = evaluate_model(
    "Gradient Boosting",
    test["cnt"],
    gb_model.predict(test[features])
)

results_df = pd.DataFrame(results).T
print("\nModel comparison:")
print(results_df.round(2))
results_df.to_csv("outputs/model_comparison.csv")

# 11. Select best model by MAE and compare predictions
best_model_name = results_df["MAE"].idxmin()
predictions = {
    "Baseline (last 8 weeks)": baseline_pred,
    "Linear Regression": linear_pred,
    "Random Forest": rf_pred,
    "Gradient Boosting": gb_pred
}
best_pred = predictions[best_model_name]

print("\nBest model by MAE:", best_model_name)
print("Median absolute percentage error:",
      f"{np.median(np.abs(test['cnt'] - best_pred) / test['cnt']):.1%}")

plt.figure(figsize=(12, 4))
plt.plot(test["date"], test["cnt"], label="Actual", linewidth=2)
plt.plot(test["date"], best_pred, "--", label=best_model_name)
plt.legend()
plt.title("Actual vs Predicted Daily Rides (Sep-Dec 2012)")
plt.xlabel("Date")
plt.ylabel("Number of rides")
plt.tight_layout()
plt.savefig("outputs/graphs/actual_vs_predicted.png")
plt.show()

# 12. Feature importance from Random Forest
importance = pd.Series(
    rf_model.feature_importances_, index=features
).sort_values()

importance.plot.barh(
    figsize=(8, 4.5),
    title="Random Forest Feature Importance"
)
plt.xlabel("Importance")
plt.tight_layout()
plt.savefig("outputs/graphs/feature_importance.png")
plt.show()
print("\nFeature importance:")
print(importance.sort_values(ascending=False).round(3))

# 13. Detect unusual days using walk-forward predictions
oof = pd.Series(np.nan, index=bikes.index)
tscv = TimeSeriesSplit(n_splits=8, test_size=60)

for train_indices, test_indices in tscv.split(bikes):
    model = HistGradientBoostingRegressor(
        random_state=42,
        max_iter=200,
        learning_rate=0.05
    )
    model.fit(
        bikes.iloc[train_indices][features],
        bikes.iloc[train_indices]["cnt"]
    )
    oof.iloc[test_indices] = model.predict(
        bikes.iloc[test_indices][features]
    )

validation = bikes.assign(pred=oof).dropna(subset=["pred"]).copy()
validation["resid"] = validation["cnt"] - validation["pred"]

mad = (
    validation["resid"] - validation["resid"].median()
).abs().median()

if mad == 0:
    validation["z"] = 0
else:
    validation["z"] = (
        validation["resid"] - validation["resid"].median()
    ) / (1.4826 * mad)

unusual_days = validation[
    validation["z"].abs() > 3
].sort_values("z")

print("\nDays checked:", len(validation))
print("Unusual days detected:", len(unusual_days))
print(unusual_days[
    ["date", "day_name", "weather", "temp_c", "cnt", "pred", "z"]
].round(1).to_string(index=False))

unusual_days.to_csv("outputs/unusual_days.csv", index=False)

plt.figure(figsize=(12, 4))
plt.plot(validation["date"], validation["resid"], linewidth=0.8)
plt.scatter(
    unusual_days["date"],
    unusual_days["resid"],
    color="red",
    label="Unusual days"
)
plt.axhline(0, color="black", linewidth=0.5)
plt.legend()
plt.title("Forecast Error and Unusual Days")
plt.xlabel("Date")
plt.ylabel("Actual - Predicted rides")
plt.tight_layout()
plt.savefig("outputs/graphs/unusual_days.png")
plt.show()

# 14. Train and save final model
final_model = RandomForestRegressor(
    n_estimators=100,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)
final_model.fit(bikes[features], bikes["cnt"])
joblib.dump(final_model, "outputs/daily_model.joblib")
print("\nFinal model saved to outputs/daily_model.joblib")

# 15. What-if prediction function
def predict_day(
    weather,
    temp_c,
    working=1,
    month=6,
    season=3,
    weekday=3,
    humidity=60,
    wind=10
):
    row = pd.DataFrame([{
        "yr": 1,
        "mnth": month,
        "season": season,
        "holiday": 0,
        "weekday": weekday,
        "workingday": working,
        "weathersit": weather,
        "temp_c": temp_c,
        "humidity_pct": humidity,
        "wind_speed": wind
    }])[features]

    return int(final_model.predict(row)[0])

print("\nWhat-if predictions:")
print("Weekday, June, clear, 25 C:", predict_day(1, 25))
print("Weekday, June, rain, 25 C:",
      predict_day(3, 25, humidity=90))
print("Saturday, June, clear, 25 C:",
      predict_day(1, 25, working=0, weekday=6))
print("Weekday, January, clear, 5 C:",
      predict_day(1, 5, month=1, season=1))

print("\nProject completed successfully!")
