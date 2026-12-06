# Bike Demand Forecasting and Anomaly Detection

A Python machine learning project that analyzes daily bike rental demand, forecasts daily rentals, and identifies unusual days using weather and calendar information.

## Features
- Daily bike rental data analysis and cleaning
- Exploratory data analysis and visualizations
- Linear Regression, Random Forest, and Gradient Boosting comparison
- Time-based training and testing split
- Walk-forward unusual-day detection
- Saved model and what-if predictions

## Dataset
Place the daily Bike Sharing dataset file named `day.csv` in the project root folder.

The CSV should contain the daily Bike Sharing dataset columns, including `dteday`, `season`, `yr`, `mnth`, `weathersit`, `temp`, `hum`, `windspeed`, `casual`, `registered`, and `cnt`.

## Installation
```bash
pip install -r requirements.txt
```

## Run
```bash
python main.py
```

## Output
Generated CSV files, the trained model, and graphs are saved in the `outputs/` folder.

## Models
- Linear Regression
- Random Forest Regressor
- HistGradientBoostingRegressor

## Anomaly detection
Forecast errors are calculated using walk-forward time-series validation. Days with a robust standardized residual whose absolute value is greater than 3 are flagged as unusual.

## Note
Predictions and results depend on the supplied dataset and chronological train/test split.
