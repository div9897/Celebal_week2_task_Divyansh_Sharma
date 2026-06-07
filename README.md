# Tesla EV Delivery Forecasting — ML Pipeline (2015–2025)

**Author:** Divyansh Sharma
**Dataset:** Tesla EA Deliveries and Production Data (2015–2025)
**Source:** [Kaggle](https://www.kaggle.com/datasets/nalisha/tesla-ea-deliveries-and-production-data20152025)

---

## Overview

This project builds an end-to-end Machine Learning pipeline to forecast Tesla vehicle deliveries using a decade of global EV production and operational data. The pipeline covers everything from raw data ingestion to model comparison and forecasting.

---

## Dataset

The dataset contains **2,640 records** across **12 features**, broken down by year, month, region, and vehicle model.

| Feature | Description |
|---|---|
| Year, Month | Time period |
| Region | Asia, Europe, North America, Middle East |
| Model | Model S, Model 3, Model X, Model Y, Cybertruck |
| Estimated_Deliveries | Target variable |
| Production_Units | Units manufactured |
| Avg_Price_USD | Average vehicle price |
| Battery_Capacity_kWh | Battery size |
| Range_km | Driving range |
| CO2_Saved_tons | Estimated emissions saved |
| Charging_Stations | Available charging infrastructure |
| Source_Type | Data source classification |

---

## Project Structure

```
week2_Divyansh-Sharma_tesla-ml-pipeline.ipynb
tesla_deliveries_dataset_2015_2025.csv
README.md
```

---

## Pipeline Steps

1. **Data Loading** — Load CSV and inspect shape, columns, and data types
2. **Data Cleaning** — Check for missing values and duplicate rows
3. **EDA** — 5 visualizations covering model trends, regional breakdown, correlations, production vs deliveries, and time series
4. **Feature Engineering** — Label encoding, lag feature (Lag1), rolling mean (window=3)
5. **Model Training** — Ridge Regression, Random Forest, XGBoost
6. **Hyperparameter Tuning** — GridSearchCV for all three models
7. **Cross Validation** — 5-fold KFold CV on all models
8. **Stationarity Test** — Augmented Dickey-Fuller (ADF) test
9. **Forecasting** — Side-by-side prediction comparison across models

---

## Models

**Ridge Regression** — Regularised linear model that handles multicollinearity well. Alpha tuned via GridSearchCV across `[0.01, 0.1, 1, 10, 50, 100, 500]`.

**Random Forest** — Ensemble of decision trees using bagging. Tuned for `n_estimators` and `max_depth`.

**XGBoost** — Gradient boosting model that iteratively corrects errors. Tuned for `n_estimators`, `learning_rate`, and `max_depth`.

---

## Results

| Model | MAE | RMSE | R² | CV R² |
|---|---|---|---|---|
| Ridge Regression | 317.80 | 386.48 | 0.9889 | 0.9903 |
| Random Forest | 337.18 | 414.67 | 0.9872 | 0.9887 |
| XGBoost | **267.59** | **335.68** | **0.9916** | **0.9912** |

**XGBoost** achieved the best performance across all metrics.

---

## Key Findings

- Production Units is the strongest single predictor of estimated deliveries
- Lag and rolling mean features significantly boost model accuracy
- All three models achieve R² above 0.98, confirming strong predictability
- The ADF test confirmed the delivery time series is stationary (p-value ≈ 0.0)
- Delivery volumes are evenly distributed across regions globally

---

## How to Run

1. Clone or download this repository
2. Place `tesla_deliveries_dataset_2015_2025.csv` in the same folder as the notebook
3. Install dependencies:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn xgboost statsmodels
```

4. Open the notebook and run all cells top to bottom:

```bash
jupyter notebook week2_Divyansh-Sharma_tesla-ml-pipeline.ipynb
```

---

## Requirements

```
numpy
pandas
matplotlib
seaborn
scikit-learn
xgboost
statsmodels
jupyter
```
