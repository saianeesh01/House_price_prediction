# ==============================================================================
# House Price Prediction — Boston Housing Dataset
# ==============================================================================
# A complete ML pipeline in R: data exploration, feature engineering,
# model training (Linear Regression & Random Forest), and evaluation.
# ==============================================================================

# ── Step 1: Install & Load Packages ──────────────────────────────────────────

# Uncomment the line below if running for the first time:
# install.packages(c("caret", "ggplot2", "dplyr", "corrplot", "Metrics", "MASS", "randomForest"))

library(caret)
library(ggplot2)
library(dplyr)
library(corrplot)
library(Metrics)
library(MASS)

# ── Step 2: Load the Dataset ─────────────────────────────────────────────────

data(Boston)

cat("=== Dataset Overview ===\n")
cat("Rows:", nrow(Boston), " | Columns:", ncol(Boston), "\n\n")

cat("=== First 6 Rows ===\n")
print(head(Boston))

cat("\n=== Structure ===\n")
str(Boston)

cat("\n=== Summary Statistics ===\n")
print(summary(Boston))

# ── Step 3: Data Cleaning & Exploration ──────────────────────────────────────

# Check for missing values
cat("\n=== Missing Values per Column ===\n")
print(colSums(is.na(Boston)))

# --- Plot 1: Distribution of Home Prices ---
p1 <- ggplot(Boston, aes(x = medv)) +
  geom_histogram(fill = "steelblue", color = "white", bins = 30, alpha = 0.85) +
  labs(
    title    = "Distribution of Median Home Values",
    subtitle = "Boston Housing Dataset",
    x        = "Median Value ($000s)",
    y        = "Count"
  ) +
  theme_minimal(base_size = 13) +
  theme(plot.title = element_text(face = "bold"))

print(p1)
ggsave("plots/01_price_distribution.png", p1, width = 8, height = 5, dpi = 150)

# --- Plot 2: Correlation Heatmap ---
png("plots/02_correlation_heatmap.png", width = 800, height = 700)
corrplot(
  cor(Boston),
  method  = "color",
  type    = "upper",
  tl.cex  = 0.8,
  tl.col  = "black",
  title   = "Feature Correlations",
  mar     = c(0, 0, 2, 0)
)
dev.off()

# Display heatmap in console/RStudio viewer
corrplot(
  cor(Boston),
  method  = "color",
  type    = "upper",
  tl.cex  = 0.8,
  tl.col  = "black",
  title   = "Feature Correlations",
  mar     = c(0, 0, 2, 0)
)

# --- Plot 3: Key Scatterplots ---
p_rm <- ggplot(Boston, aes(x = rm, y = medv)) +
  geom_point(color = "steelblue", alpha = 0.5) +
  geom_smooth(method = "lm", color = "red", se = FALSE) +
  labs(title = "Rooms vs Price", x = "Avg Rooms", y = "Median Value ($000s)") +
  theme_minimal(base_size = 12)

p_lstat <- ggplot(Boston, aes(x = lstat, y = medv)) +
  geom_point(color = "darkorange", alpha = 0.5) +
  geom_smooth(method = "lm", color = "red", se = FALSE) +
  labs(title = "Lower Status % vs Price", x = "% Lower Status", y = "Median Value ($000s)") +
  theme_minimal(base_size = 12)

print(p_rm)
ggsave("plots/03_rooms_vs_price.png", p_rm, width = 7, height = 5, dpi = 150)

print(p_lstat)
ggsave("plots/04_lstat_vs_price.png", p_lstat, width = 7, height = 5, dpi = 150)

# ── Step 4: Feature Engineering ──────────────────────────────────────────────

Boston <- Boston %>%
  mutate(
    rooms_per_person = rm / lstat,       # rooms relative to poverty level
    crime_log        = log1p(crim)       # log-transform to reduce skewness
  )

cat("\n=== New Features Added ===\n")
cat("rooms_per_person = rm / lstat\n")
cat("crime_log        = log1p(crim)\n\n")

# ── Step 5: Train / Test Split ───────────────────────────────────────────────

set.seed(42)

trainIndex <- createDataPartition(Boston$medv, p = 0.8, list = FALSE)

train_data <- Boston[trainIndex, ]
test_data  <- Boston[-trainIndex, ]

cat("Train set:", nrow(train_data), "rows\n")
cat("Test set: ", nrow(test_data),  "rows\n\n")

# ── Step 6: Train Models ────────────────────────────────────────────────────

# 10-fold cross-validation
ctrl <- trainControl(method = "cv", number = 10)

# --- Model A: Linear Regression ---
cat("Training Linear Regression...\n")
lm_model <- train(
  medv ~ .,
  data      = train_data,
  method    = "lm",
  trControl = ctrl
)

cat("\n=== Linear Regression Summary ===\n")
print(summary(lm_model))

# --- Model B: Random Forest ---
cat("\nTraining Random Forest (this may take a moment)...\n")
rf_model <- train(
  medv ~ .,
  data      = train_data,
  method    = "rf",
  trControl = ctrl
)

cat("\n=== Random Forest Summary ===\n")
print(rf_model)

# ── Step 7: Evaluate Models ─────────────────────────────────────────────────

evaluate_model <- function(model, test, model_name) {
  preds    <- predict(model, newdata = test)
  rmse_val <- rmse(test$medv, preds)
  mae_val  <- mae(test$medv, preds)
  r2_val   <- cor(test$medv, preds)^2

  cat(sprintf("\n=== %s — Test Set Performance ===\n", model_name))
  cat(sprintf("  RMSE : %.2f\n", rmse_val))
  cat(sprintf("  MAE  : %.2f\n", mae_val))
  cat(sprintf("  R²   : %.4f\n", r2_val))

  return(list(preds = preds, rmse = rmse_val, mae = mae_val, r2 = r2_val))
}

lm_results <- evaluate_model(lm_model, test_data, "Linear Regression")
rf_results <- evaluate_model(rf_model, test_data, "Random Forest")

# ── Step 8: Visualize Results ────────────────────────────────────────────────

# --- Actual vs Predicted: Linear Regression ---
lm_df <- data.frame(Actual = test_data$medv, Predicted = lm_results$preds)

p_lm <- ggplot(lm_df, aes(x = Actual, y = Predicted)) +
  geom_point(color = "steelblue", alpha = 0.6, size = 2) +
  geom_abline(slope = 1, intercept = 0, color = "red", linetype = "dashed", linewidth = 0.8) +
  labs(
    title    = "Linear Regression — Actual vs Predicted",
    subtitle = sprintf("RMSE: %.2f | R²: %.4f", lm_results$rmse, lm_results$r2),
    x        = "Actual Price ($000s)",
    y        = "Predicted Price ($000s)"
  ) +
  theme_minimal(base_size = 13) +
  theme(plot.title = element_text(face = "bold"))

print(p_lm)
ggsave("plots/05_lm_actual_vs_predicted.png", p_lm, width = 8, height = 6, dpi = 150)

# --- Actual vs Predicted: Random Forest ---
rf_df <- data.frame(Actual = test_data$medv, Predicted = rf_results$preds)

p_rf <- ggplot(rf_df, aes(x = Actual, y = Predicted)) +
  geom_point(color = "darkorange", alpha = 0.6, size = 2) +
  geom_abline(slope = 1, intercept = 0, color = "red", linetype = "dashed", linewidth = 0.8) +
  labs(
    title    = "Random Forest — Actual vs Predicted",
    subtitle = sprintf("RMSE: %.2f | R²: %.4f", rf_results$rmse, rf_results$r2),
    x        = "Actual Price ($000s)",
    y        = "Predicted Price ($000s)"
  ) +
  theme_minimal(base_size = 13) +
  theme(plot.title = element_text(face = "bold"))

print(p_rf)
ggsave("plots/06_rf_actual_vs_predicted.png", p_rf, width = 8, height = 6, dpi = 150)

# --- Model Comparison ---
comparison <- resamples(list(LinearReg = lm_model, RandomForest = rf_model))

cat("\n=== Cross-Validation Comparison ===\n")
print(summary(comparison))

p_compare <- bwplot(comparison, metric = "RMSE", main = "Model Comparison — RMSE (10-Fold CV)")
print(p_compare)

# --- Residual Plot: Linear Regression ---
lm_df$Residual <- lm_df$Actual - lm_df$Predicted

p_res <- ggplot(lm_df, aes(x = Predicted, y = Residual)) +
  geom_point(color = "steelblue", alpha = 0.6, size = 2) +
  geom_hline(yintercept = 0, color = "red", linetype = "dashed") +
  labs(
    title = "Linear Regression — Residual Plot",
    x     = "Predicted Price ($000s)",
    y     = "Residual (Actual − Predicted)"
  ) +
  theme_minimal(base_size = 13) +
  theme(plot.title = element_text(face = "bold"))

print(p_res)
ggsave("plots/07_lm_residuals.png", p_res, width = 8, height = 5, dpi = 150)

# --- Feature Importance: Random Forest ---
importance_df <- varImp(rf_model)

p_imp <- plot(importance_df, main = "Random Forest — Feature Importance (Top 15)", top = 15)
print(p_imp)

# ── Done ─────────────────────────────────────────────────────────────────────

cat("\n✅ Pipeline complete! Check the 'plots/' folder for all saved visualizations.\n")
cat("=======================================================================\n")
cat("Summary:\n")
cat(sprintf("  Linear Regression  →  RMSE: %.2f | R²: %.4f\n", lm_results$rmse, lm_results$r2))
cat(sprintf("  Random Forest      →  RMSE: %.2f | R²: %.4f\n", rf_results$rmse, rf_results$r2))
cat("=======================================================================\n")
