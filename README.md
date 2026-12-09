# Forest Fires Prevention: Regression & Classification Analysis

## Project Overview
Wildfires in **Montesinho Natural Park (northeast Portugal)** cause severe ecological and economic damage, yet predicting fire behavior from meteorological and spatial data is notoriously challenging due to extreme skewness and rare mega-fire events. Following the **CRISP-DM** methodology, this project investigates the environmental, Fire Weather Index (FWI), temporal, and spatial drivers of wildfire severity using the **UCI Forest Fires Dataset** (`id=162`, $N = 517$ raw records; $n = 513$ after removing 4 exact duplicates).

The analysis progresses systematically from **data cleaning and exploratory analysis** through **multiple regression architectures, formal residual/influence diagnostics, L1/L2 regularization, binary risk classification, and multicollinearity verification (VIF)**.

---

## Business Problem & Research Questions
* **RQ1 (Environmental & Spatial Drivers):** Which meteorological, FWI, seasonal, and spatial factors most strongly drive wildfire burned area?
* **RQ2 (Regression & Regularization):** Do nonlinear terms, interactions, seasonal indicators, log transformations, or Ridge/Lasso regularization improve burned-area prediction over a baseline linear model?
* **RQ3 (High-Risk Classification):** Can a standardized Logistic Regression model reliably flag measurable spreading wildfires (`area > 0 ha`), and are its predictors free from severe multicollinearity?

---

## Key Visual Findings

### 1. Extreme Target Skewness & Log Stabilization
Nearly half of all incidents (`47.6%`) burn `< 100 m²` (`0.00 ha`), while extreme mega-fires reach `1,090.84 ha` (`skew = 12.80`). Applying `log(area + 1)` cuts skewness to `1.22` and unlocks statistically significant weather relationships.

![Target Distribution](images/target_distribution.png)

### 2. Peak Seasonality & Geographic Hotspots
**August and September** account for **69.0% of all wildfires** and **81.4% of total burned area**, while grid cells **`(6, 5)`** and **`(8, 6)`** alone account for over **40% of cumulative damage**.

![Temporal and Spatial Hotspots](images/temporal_spatial_hotspots.png)

### 3. Model Diagnostics & Regularization
Log transformation improves Shapiro–Wilk normality from $W = 0.238$ to $W = 0.894$ and tames the Cook's Distance leverage of extreme mega-fires (`746 ha`, `1,091 ha`). On unseen test data, **Ridge (`alpha=10`)** delivers the lowest log-scale MSE (`1.6415`), while **Lasso (`alpha=0.05`)** selects 5 core drivers (`x_coord`, `temp`, `wind`, `dc`, `dmc`).

![Regularization Coefficients](images/regularization_coefficients.png)

### 4. Binary Classification & Multicollinearity Check (VIF)
Reframing the problem to classify **measurable spreading fires (`area > 0 ha`)** yields **56.3% Accuracy, 70.4% Recall, 0.628 F1, and 0.634 ROC-AUC** at the default `0.50` threshold—and **`92.6%` Recall / `0.690` F1** at an operations-focused `0.45` alert threshold. All 10 core predictors show **VIF < 3.0**, confirming stable Odds Ratios (`wind` `+19.9%` odds/SD; `ffmc` `+15.1%`; `rain` `-55.3%`).

![Classification Evaluation](images/classification_evaluation.png)

---

## Summary of Model Results

| Model | Target | Key Metrics | Takeaway |
| :--- | :--- | :--- | :--- |
| Simple Linear (`temp`) | Raw `area` | $R^2 = 0.0096$, Adj. $R^2 = 0.0077$, $p = 0.0261$ | Significant positive slope, severe skew (`12.68`) |
| Baseline MLR (10 num) | Raw `area` | $R^2 = 0.0217$, Adj. $R^2 = 0.0022$, Test MSE = `523.84` | Overfits mega-fire outliers (`Test R² = -0.36`) |
| **Enhanced Log MLR** | `log(area + 1)` | **$R^2 = 0.0680$, Adj. $R^2 = 0.0380$, $p = 0.0034$** | Best explanatory OLS; captures `temp²`, `temp:rh`, season |
| **Ridge (`alpha=10`)** | `log(area + 1)` | **Test MSE = `1.6415`**, Test $R^2 = +0.0174$ | Best out-of-sample continuous regression model |
| Lasso (`alpha=0.05`) | `log(area + 1)` | Test MSE = `1.6778`, 5/10 features retained | Sparse feature selection; slightly higher bias |
| **Logistic Regression** | `area > 0` | **Acc = `56.3%`, Recall = `70.4%` (`92.6%` @ 0.45), AUC = `0.634`** | Most actionable early-warning alert classifier |

---

## Actionable Recommendations
1. **Peak-Season Resource Surge:** Concentrate firefighting crew standby and aerial contracts during **August–September** (`81.4%` of total area burned).
2. **Hotspot Pre-Positioning:** Prioritize sensors, patrols, and fuel breaks around Montesinho grid corridors **`(6, 5)`** and **`(8, 6)`**.
3. **High-Recall Early-Warning Dispatch:** Deploy the **Logistic Regression classifier at a `0.45` probability cutoff** (`92.6%` recall) triggered by high wind, dry fine fuels (`ffmc`), rising temperature, and zero rainfall.
4. **Next-Phase Data Collection:** Incorporate elevation/slope, vegetation density, road proximity, ignition source, and response times, then benchmark tree-based ensembles (Random Forest / XGBoost) and two-stage hurdle models.

---

## Repository Structure
```text
project_forest_fires_analysis/
├── data/
│   └── forestfires.csv          # Local backup of UCI Forest Fires dataset
├── images/                      # Auto-generated EDA, diagnostic & evaluation charts
├── forest_fires_ip.ipynb        # Complete CRISP-DM Jupyter Notebook (Steps 1–9)
├── .gitignore                   # Excludes checkpoints, cache, and OS clutter
└── README.md                    # Executive project documentation