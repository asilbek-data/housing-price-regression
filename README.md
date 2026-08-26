# House Price Prediction — Regression Hands-on Project

## 1. About the Project

This project trains and evaluates regression models that predict house prices (`median_house_value`) using the **California Housing** dataset. It started as a simple Linear-Regression-only teaching demo (`11_7_regression_hands_on 1.ipynb`) and was extended into a fuller pipeline with proper handling of missing values, categorical features, feature engineering, and a second model for comparison.

**Files:**
- `californiahousingregression.ipynb` — the current, improved notebook (main deliverable)
- `housing.csv` — dataset with 20,640 rows (California housing data)

## 2. Dataset Structure

| Column | Description |
|---|---|
| longitude, latitude | Location coordinates |
| housing_median_age | Median age of houses |
| total_rooms, total_bedrooms | Total number of rooms/bedrooms in the area |
| population, households | Population and number of households |
| median_income | Median household income (in tens of thousands of dollars) |
| median_house_value | **Target variable** — the value to predict |
| ocean_proximity | Categorical column (proximity to the ocean) |

## 3. Pipeline (`californiahousingregression.ipynb`)

1. **Load data** — reads `housing.csv` (20,640 rows, 10 columns).
2. **Feature engineering** — adds three "per household" ratios: `rooms_per_household`, `bedrooms_per_room`, `population_per_household`.
3. **One-Hot Encoding** — `ocean_proximity` is converted into numeric dummy columns instead of being dropped (final feature set: 15 columns).
4. **Train/test split** — 80/20 ratio (16,512 / 4,128 rows), `random_state=42`.
5. **Imputation** — missing `total_bedrooms` values (207 rows) are filled with the **median**, fit on train only (no data leakage), instead of being dropped.
6. **Scaling** — `StandardScaler`, fit only on train, then applied to test.
7. **Model training** — two models are trained and compared: **Linear Regression** and **Random Forest** (300 trees, max_depth=15).
8. **Evaluation** — MAE, MSE, RMSE, R² computed for train and test for both models, plus an "Actual vs Predicted" plot and a Random Forest feature-importance chart.

## 4. Results

| Model | Train R² | Test MAE | Test RMSE | Test R² |
|---|---|---|---|---|
| Linear Regression (improved features) | 0.6582 | 49,645.49 | 69,127.04 | 0.6353 |
| **Random Forest** | 0.9524 | **32,386.81** | **50,069.56** | **0.8087** |

**Feature importance (Random Forest, top 5):**

| Feature | Importance |
|---|---|
| median_income | 0.4942 |
| ocean_proximity_INLAND | 0.1436 |
| population_per_household | 0.1211 |
| longitude | 0.0556 |
| latitude | 0.0544 |

**Takeaway:** the engineered features and encoding barely moved the Linear Regression result — the relationship between price and the features is largely **non-linear** (e.g., the effect of location). Random Forest captures that relationship far better, lifting test R² from 0.64 to **0.81**. Lesson: improving the data alone isn't enough — model choice matters just as much.

*Note: if you re-run the notebook yourself, expect the numbers to match closely but not necessarily exactly — small shifts (e.g. R² landing anywhere around 0.80–0.82) can happen depending on your installed scikit-learn/pandas versions, since `random_state` only guarantees reproducibility within identical library versions.*

## 5. Comparison with the Original Notebook

| Model | Test MAE | Test RMSE | Test R² |
|---|---|---|---|
| Original (Linear Reg., `ocean_proximity` dropped, missing rows dropped) | 51,372.67 | 70,156.12 | 0.6401 |
| Improved Linear Regression (encoding + imputation + feature engineering) | 49,645.49 | 69,127.04 | 0.6353 |
| **Improved + Random Forest** | **32,386.81** | **50,069.56** | **0.8087** |

## 6. Review — Strengths and Remaining Gaps

**What's done well:**
- No data leakage — imputer and scaler are both fit on train only.
- No rows are discarded — missing values are imputed instead of dropped.
- Categorical information (`ocean_proximity`) is retained via encoding.
- Two models are trained and compared side by side, with a shared evaluation function.
- Feature importance is inspected, not just aggregate metrics.
- Runs locally (no Google Colab / Drive dependency).

**Still worth doing next:**
- Hyperparameter tuning for Random Forest (`GridSearchCV` / `RandomizedSearchCV`).
- Cross-validation instead of a single train/test split.
- Trying gradient boosting models (XGBoost / LightGBM) for a further accuracy boost.
- Saving the trained model (`joblib`/`pickle`) for reuse.

## 7. Conclusion

The notebook turns the original teaching demo into a more realistic regression workflow: no information is thrown away (all rows and all columns are used), and testing a non-linear model alongside Linear Regression reveals that model choice — not just data cleaning — is what drives the biggest jump in accuracy here (R² 0.64 → 0.81).
