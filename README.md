# 🏠 House Price Prediction

A complete machine learning pipeline in **R** that predicts median home values using the classic **Boston Housing** dataset. This project covers data exploration, feature engineering, model training, evaluation, and visualization — built as a beginner-friendly portfolio piece.

---

## 📋 Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Pipeline Steps](#pipeline-steps)
- [Exploratory Data Analysis](#exploratory-data-analysis)
- [Feature Engineering](#feature-engineering)
- [Models & Results](#models--results)
- [Key Findings](#key-findings)
- [Getting Started](#getting-started)
- [Tech Stack](#tech-stack)

---

## Overview

This project builds and compares two regression models — **Linear Regression** and **Random Forest** — to predict median home values in Boston-area suburbs. The end-to-end pipeline demonstrates core data science concepts:

- Exploratory Data Analysis (EDA) with rich visualizations
- Feature engineering to improve model performance
- 10-fold cross-validation for robust evaluation
- Side-by-side model comparison with multiple metrics

---

## Dataset

**Source:** Boston Housing dataset from the `MASS` R package (506 observations, 14 features).

| Feature | Description |
|---------|-------------|
| `medv`  | **Target** — Median home value ($000s) |
| `rm`    | Average number of rooms per dwelling |
| `lstat` | % population with lower socioeconomic status |
| `crim`  | Per capita crime rate by town |
| `age`   | Proportion of homes built before 1940 |
| `dis`   | Weighted distance to employment centres |
| `tax`   | Property tax rate per $10,000 |
| `ptratio` | Pupil-teacher ratio by town |
| `nox`   | Nitrogen oxide concentration |

> **Note:** The Boston Housing dataset is a widely-used benchmark for regression tasks. While dated, it remains an excellent learning dataset.

---

## Pipeline Steps

```
1. Load Data          → Boston Housing (506 rows × 14 cols)
2. Explore & Clean    → Check nulls, distributions, correlations
3. Feature Engineer   → rooms_per_person, crime_log
4. Train/Test Split   → 80/20 stratified split (seed=42)
5. Train Models       → Linear Regression + Random Forest (10-fold CV)
6. Evaluate           → RMSE, MAE, R² on held-out test set
7. Visualize          → Correlation heatmap, scatter plots, residuals
```

---

## Exploratory Data Analysis

### Target Distribution

The median home value (`medv`) shows a roughly normal distribution with a spike at $50K (the dataset cap). Most homes fall between $15K–$30K.

![Price Distribution](plots/01_price_distribution.png)

### Feature Correlations

The heatmap reveals strong relationships between features and the target. **`rm`** (rooms) has the strongest positive correlation with price, while **`lstat`** (lower status %) has the strongest negative correlation.

![Correlation Heatmap](plots/02_correlation_heatmap.png)

### Key Feature Relationships

<p align="center">
  <img src="plots/03_rooms_vs_price.png" alt="Rooms vs Price" width="48%"/>
  &nbsp;
  <img src="plots/04_lstat_vs_price.png" alt="Lower Status % vs Price" width="48%"/>
</p>

- **Left:** More rooms → higher prices, with a clear positive linear trend
- **Right:** Higher lower-status population % → lower prices, following a non-linear decay

---

## Feature Engineering

Two new features were created to boost model performance:

| Feature | Formula | Rationale |
|---------|---------|-----------|
| `rooms_per_person` | `rm / lstat` | Captures the interaction between the two strongest predictors — rooms relative to poverty level |
| `crime_log` | `log1p(crim)` | Reduces heavy right-skew in the crime rate feature for better model stability |

`rooms_per_person` turned out to be the **single most significant predictor** in the Linear Regression model (`p < 2e-16`).

---

## Models & Results

### Test Set Performance

| Model | RMSE ↓ | MAE ↓ | R² ↑ |
|-------|--------|-------|------|
| Linear Regression | 4.28 | 2.74 | 0.8105 |
| **Random Forest** | **3.04** | **2.17** | **0.9070** |

**Random Forest** outperforms Linear Regression on all metrics — **29% lower RMSE** and explains **90.7%** of price variance vs. 81%.

### Cross-Validation Comparison (10-Fold)

| Metric | Linear Regression (Mean) | Random Forest (Mean) |
|--------|--------------------------|----------------------|
| RMSE   | 4.25 | 3.44 |
| MAE    | 3.03 | 2.37 |
| R²     | 0.778 | 0.862 |

### Actual vs Predicted

<p align="center">
  <img src="plots/05_lm_actual_vs_predicted.png" alt="Linear Regression Predictions" width="48%"/>
  &nbsp;
  <img src="plots/06_rf_actual_vs_predicted.png" alt="Random Forest Predictions" width="48%"/>
</p>

- **Left (Linear Regression):** Points scatter away from the ideal red line, especially at high prices
- **Right (Random Forest):** Points hug the red line much more tightly across all price ranges

### Residual Analysis

![Residual Plot](plots/07_lm_residuals.png)

The residual plot for Linear Regression shows a clear pattern — the model **systematically underestimates** high-value homes (> $35K), suggesting non-linear relationships that a simple linear model can't capture (but Random Forest can).

---

## Key Findings

1. **`lstat` and `rm` are the strongest predictors** — lower-status population % has a strong negative correlation with price, while more rooms correlates positively.
2. **Feature engineering helps** — `rooms_per_person` (rm/lstat) became the most statistically significant predictor, capturing a meaningful interaction.
3. **Log-transforming crime rate** reduces skewness and improves model stability.
4. **Random Forest captures non-linearity** — the residual analysis shows Linear Regression fails on high-value homes, a gap that Random Forest closes.
5. **Cross-validation confirms results** — the performance gap holds across all 10 folds, validating that it's not due to a lucky train/test split.

---

## Getting Started

### Prerequisites

- **R** ≥ 4.0
- **RStudio** (recommended) or any R environment

### Installation

```r
# Install required packages (run once)
install.packages(c("caret", "ggplot2", "dplyr", "corrplot", "Metrics", "MASS", "randomForest"))
```

### Running the Script

```r
# In RStudio, open and run:
source("house_price_prediction.R")

# Or from the terminal:
Rscript house_price_prediction.R
```

All plots will be saved to the `plots/` folder automatically.

---

## Tech Stack

| Tool | Purpose |
|------|---------|
| **R** | Programming language |
| **caret** | Model training & cross-validation |
| **ggplot2** | Data visualization |
| **dplyr** | Data manipulation |
| **corrplot** | Correlation heatmaps |
| **Metrics** | RMSE, MAE calculations |
| **randomForest** | Random Forest algorithm |

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

---

*Built as a data science portfolio project. Feedback and contributions welcome!*