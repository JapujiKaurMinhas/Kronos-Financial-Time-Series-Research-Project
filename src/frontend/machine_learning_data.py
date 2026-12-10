"""Machine Learning benchmarks, architectural specs, and residual feature data."""

from __future__ import annotations

import json
from pathlib import Path
import pandas as pd


def get_ml_benchmark_summary(project_root: Path | None = None) -> pd.DataFrame:
    """Return top representative models from each family evaluated during Phase 4."""
    records = [
        {
            "Model Name": "Ridge (alpha=100) — Best Model",
            "Family": "L2 Regularized Linear",
            "Key Hyperparameters": "alpha = 100.0, fit_intercept=True",
            "Validation MAE": 2.076576,
            "Validation RMSE": 3.175800,
            "Validation R2": 0.166785,
            "Training Time (s)": 0.008813,
            "Parameters / Capacity": "32 Weights + 1 Intercept",
            "Overfitting Risk": "Low (Strong L2 Shrinkage)",
        },
        {
            "Model Name": "Ridge (alpha=10)",
            "Family": "L2 Regularized Linear",
            "Key Hyperparameters": "alpha = 10.0, fit_intercept=True",
            "Validation MAE": 2.856311,
            "Validation RMSE": 3.782072,
            "Validation R2": -0.181709,
            "Training Time (s)": 0.010427,
            "Parameters / Capacity": "32 Weights + 1 Intercept",
            "Overfitting Risk": "Moderate",
        },
        {
            "Model Name": "Ridge (alpha=1)",
            "Family": "L2 Regularized Linear",
            "Key Hyperparameters": "alpha = 1.0, fit_intercept=True",
            "Validation MAE": 3.789904,
            "Validation RMSE": 4.739856,
            "Validation R2": -0.856014,
            "Training Time (s)": 0.008536,
            "Parameters / Capacity": "32 Weights + 1 Intercept",
            "Overfitting Risk": "High (Weak Shrinkage)",
        },
        {
            "Model Name": "Dummy Baseline (Mean)",
            "Family": "Baseline Reference",
            "Key Hyperparameters": "strategy = 'mean'",
            "Validation MAE": 3.900894,
            "Validation RMSE": 4.380507,
            "Validation R2": -0.585257,
            "Training Time (s)": 0.001038,
            "Parameters / Capacity": "1 Scalar (Historical Mean Residual)",
            "Overfitting Risk": "None (Zero Variance)",
        },
        {
            "Model Name": "HistGradientBoosting (Best)",
            "Family": "Gradient Boosted Trees",
            "Key Hyperparameters": "lr=0.1, max_iter=100, max_leaf=31, l2=0",
            "Validation MAE": 4.350792,
            "Validation RMSE": 5.776181,
            "Validation R2": -1.756338,
            "Training Time (s)": 1.184063,
            "Parameters / Capacity": "100 Ensembled Trees (up to 31 leaves)",
            "Overfitting Risk": "Severe (Fits Noise Spikes)",
        },
        {
            "Model Name": "HistGradientBoosting (Conservative)",
            "Family": "Gradient Boosted Trees",
            "Key Hyperparameters": "lr=0.03, max_iter=100, max_leaf=15, l2=0",
            "Validation MAE": 4.441756,
            "Validation RMSE": 5.711851,
            "Validation R2": -1.695285,
            "Training Time (s)": 0.547906,
            "Parameters / Capacity": "100 Ensembled Trees (up to 15 leaves)",
            "Overfitting Risk": "High (Restricted Leaves)",
        },
        {
            "Model Name": "Ridge (alpha=0.1)",
            "Family": "L2 Regularized Linear",
            "Key Hyperparameters": "alpha = 0.1, fit_intercept=True",
            "Validation MAE": 4.651729,
            "Validation RMSE": 5.804298,
            "Validation R2": -1.783237,
            "Training Time (s)": 0.013116,
            "Parameters / Capacity": "32 Weights + 1 Intercept",
            "Overfitting Risk": "Very High",
        },
        {
            "Model Name": "Ridge (alpha=0.01)",
            "Family": "L2 Regularized Linear",
            "Key Hyperparameters": "alpha = 0.01, fit_intercept=True",
            "Validation MAE": 4.830037,
            "Validation RMSE": 6.042608,
            "Validation R2": -2.016475,
            "Training Time (s)": 0.010240,
            "Parameters / Capacity": "32 Weights + 1 Intercept",
            "Overfitting Risk": "Severe (Nearly OLS)",
        },
        {
            "Model Name": "Random Forest (Best Depth 10)",
            "Family": "Random Forest Ensemble",
            "Key Hyperparameters": "n_est=100, max_depth=10, min_samples=1",
            "Validation MAE": 5.596511,
            "Validation RMSE": 7.511304,
            "Validation R2": -3.661027,
            "Training Time (s)": 0.596793,
            "Parameters / Capacity": "100 Independent Deep Decision Trees",
            "Overfitting Risk": "Catastrophic (Memorizes Residuals)",
        },
        {
            "Model Name": "Random Forest (Unconstrained Depth)",
            "Family": "Random Forest Ensemble",
            "Key Hyperparameters": "n_est=100, max_depth=None, min_samples=1",
            "Validation MAE": 5.681574,
            "Validation RMSE": 7.582403,
            "Validation R2": -3.749683,
            "Training Time (s)": 0.748094,
            "Parameters / Capacity": "100 Fully Expanded Decision Trees",
            "Overfitting Risk": "Catastrophic (Zero Bias, Extreme Variance)",
        },
    ]
    return pd.DataFrame(records)


def get_ridge_regularization_path() -> pd.DataFrame:
    """Return the empirical Ridge regularization trajectory across alpha orders of magnitude."""
    return pd.DataFrame([
        {
            "Alpha": 0.01,
            "Log10 Alpha": -2.0,
            "Validation MAE": 4.830037,
            "Validation RMSE": 6.042608,
            "Validation R2": -2.016475,
            "Shrinkage Level": "Near Zero (Unregularized OLS)",
            "Status": "Severe Multicollinearity & Noise Overfitting"
        },
        {
            "Alpha": 0.1,
            "Log10 Alpha": -1.0,
            "Validation MAE": 4.651729,
            "Validation RMSE": 5.804298,
            "Validation R2": -1.783237,
            "Shrinkage Level": "Very Weak",
            "Status": "High Variance"
        },
        {
            "Alpha": 1.0,
            "Log10 Alpha": 0.0,
            "Validation MAE": 3.789904,
            "Validation RMSE": 4.739856,
            "Validation R2": -0.856014,
            "Shrinkage Level": "Standard / Default",
            "Status": "Insufficient Penalty for Financial Noise"
        },
        {
            "Alpha": 10.0,
            "Log10 Alpha": 1.0,
            "Validation MAE": 2.856311,
            "Validation RMSE": 3.782072,
            "Validation R2": -0.181709,
            "Shrinkage Level": "Moderate",
            "Status": "Transition to Positive Explanatory Power"
        },
        {
            "Alpha": 100.0,
            "Log10 Alpha": 2.0,
            "Validation MAE": 2.076576,
            "Validation RMSE": 3.175800,
            "Validation R2": 0.166785,
            "Shrinkage Level": "Heavy L2 Shrinkage",
            "Status": "Optimal Bias-Variance Tradeoff (Winner)"
        },
    ])


def get_ml_architecture_specs() -> dict[str, dict]:
    """Return technical specs of the machine learning algorithms evaluated in Phase 4."""
    return {
        "ridge_regression": {
            "name": "Ridge Regression (L2 Regularized)",
            "family": "Penalized Linear Model",
            "library": "scikit-learn (linear_model.Ridge)",
            "best_hyperparameters": {"alpha": 100.0, "solver": "auto", "fit_intercept": True},
            "loss_function": "MSE Loss + L2 Penalty: ||y - Xw||² + alpha * ||w||²",
            "training_complexity": "O(N * P² + P³) where N=1920 rows, P=32 features",
            "empirical_training_time": "8.8 milliseconds (0.0088s)",
            "parameters": "32 standardized feature weights + 1 intercept",
            "strengths": [
                "Strictly convex objective with an analytical closed-form solution: w* = (X^T X + alpha I)^(-1) X^T y",
                "Suppresses severe collinearity among correlated technical features (e.g. SMA-5, SMA-10, EMA-5)",
                "Extremely fast CPU refitting (under 10 milliseconds), ideal for rolling low-latency re-estimation",
                "Proven inductive bias for low signal-to-noise ratio (SNR) financial microstructures",
            ],
            "limitations": [
                "Restricted to monotonic linear hyperplanes; cannot model non-linear regime bifurcations",
                "Sensitive to stationary drift across changing macroeconomic market regimes",
            ],
            "verdict": "Selected as Primary Residual Correction Model due to highest validation MAE improvement (4.67%)."
        },
        "hist_gradient_boosting": {
            "name": "Histogram Gradient Boosting Regressor",
            "family": "Non-Linear Tree Ensemble (LightGBM-inspired)",
            "library": "scikit-learn (ensemble.HistGradientBoostingRegressor)",
            "best_hyperparameters": {"learning_rate": 0.1, "max_iter": 100, "max_leaf_nodes": 31, "l2_regularization": 0.0},
            "loss_function": "Squared Error with Histogram Binning (256 discrete bins)",
            "training_complexity": "O(M * N * K) where M=100 trees, N=1920 samples, K=256 bins",
            "empirical_training_time": "1.18 seconds (~134x slower than Ridge)",
            "parameters": "100 Sequential Boosted Decision Trees",
            "strengths": [
                "Naturally handles non-linear feature interactions without manual polynomial expansion",
                "Fast histogram binning enables efficient gradient computation across continuous indicators",
            ],
            "limitations": [
                "Severely overfits on financial noise: validation MAE (4.35) was worse than simple mean baseline (3.90)",
                "Creates discontinuous, step-like decision boundaries that do not extrapolate well out-of-sample",
            ],
            "verdict": "Rejected due to negative R² (-1.76) and severe out-of-sample generalization failure on residuals."
        },
        "random_forest": {
            "name": "Random Forest Regressor",
            "family": "Bagged Decision Tree Ensemble",
            "library": "scikit-learn (ensemble.RandomForestRegressor)",
            "best_hyperparameters": {"n_estimators": 100, "max_depth": 10, "min_samples_leaf": 1, "n_jobs": -1},
            "loss_function": "Averaged Mean Squared Error across Bootstrap Replicates",
            "training_complexity": "O(T * N * log(N) * sqrt(P)) where T=100 trees",
            "empirical_training_time": "0.597 seconds (~68x slower than Ridge)",
            "parameters": "100 Independent Fully Grown Trees",
            "strengths": [
                "Reduces variance through bootstrap aggregation (bagging) and random feature subspace sampling",
                "Robust to outliers in individual training samples",
            ],
            "limitations": [
                "Poorest performer among all evaluated architectures (Validation MAE: 5.597, R²: -3.66)",
                "Cannot extrapolate beyond the min/max target range observed in the training partition",
                "High capacity causes decision trees to memorize microstructural white noise",
            ],
            "verdict": "Rejected. Exhibits catastrophic variance inflation when applied to financial error targets."
        },
        "dummy_regressor": {
            "name": "Dummy Baseline Regressor",
            "family": "Zero-Variance Naive Reference",
            "library": "scikit-learn (dummy.DummyRegressor)",
            "best_hyperparameters": {"strategy": "mean"},
            "loss_function": "Constant mean projection: y_hat = mean(y_train)",
            "training_complexity": "O(N) arithmetic mean calculation",
            "empirical_training_time": "1.0 millisecond (0.0010s)",
            "parameters": "1 constant scalar",
            "strengths": [
                "Guaranteed zero-variance reference; completely immune to overfitting",
                "Sets the definitive floor for whether a machine learning algorithm is extracting genuine signal",
            ],
            "limitations": [
                "Provides zero adaptive correction for time-varying volatility or trend residuals",
            ],
            "verdict": "Baseline benchmark. Any model scoring worse than 3.9009 MAE is effectively harming accuracy."
        },
    }


def get_feature_taxonomy_data() -> pd.DataFrame:
    """Return categorized 32 engineered features with descriptions and causality guarantees."""
    records = [
        # 1. Spread & Intraday Range
        {"Feature": "open_close_range", "Category": "Price Spread & Range", "Importance": 4.280733, "Formula": "|Close - Open|", "Causality": "Strictly causal (historical tick bar)", "Domain Insight": "Direct measure of candle body momentum and conviction"},
        {"Feature": "high_low_range", "Category": "Price Spread & Range", "Importance": 3.344274, "Formula": "High - Low", "Causality": "Strictly causal (historical tick bar)", "Domain Insight": "Total intraday candlestick volatility and liquidity spread"},
        
        # 2. Historical Volatility
        {"Feature": "volatility_10", "Category": "Historical Volatility", "Importance": 1.652565, "Formula": "std(return_1, window=10)", "Causality": "Strictly causal (backward rolling only)", "Domain Insight": "Medium-term microstructural volatility envelope"},
        {"Feature": "volatility_5", "Category": "Historical Volatility", "Importance": 0.839786, "Formula": "std(return_1, window=5)", "Causality": "Strictly causal (backward rolling only)", "Domain Insight": "Short-term immediate volatility burst detection"},
        {"Feature": "volatility_20", "Category": "Historical Volatility", "Importance": 0.571293, "Formula": "std(return_1, window=20)", "Causality": "Strictly causal (backward rolling only)", "Domain Insight": "Longer baseline trading band volatility regime"},
        
        # 3. Foundation Model Priors
        {"Feature": "kronos_predicted_close", "Category": "Foundation Priors", "Importance": 1.029126, "Formula": "y_hat_kronos(t)", "Causality": "Generated strictly from historical context window", "Domain Insight": "Base autoregressive price level; enables error dampening"},
        {"Feature": "forecast_horizon_step", "Category": "Foundation Priors", "Importance": 0.712744, "Formula": "h in [1, 120]", "Causality": "Deterministic step counter", "Domain Insight": "Models systematic error drift across time-to-horizon"},
        {"Feature": "forecast_progress", "Category": "Foundation Priors", "Importance": 0.712744, "Formula": "h / 120.0", "Causality": "Deterministic normalized progress", "Domain Insight": "Scaled fraction of multi-step recursive projection"},
        {"Feature": "kronos_predicted_return", "Category": "Foundation Priors", "Importance": 0.220767, "Formula": "log(y_hat_kronos[t] / Close[t-1])", "Causality": "From historical close and Kronos forecast", "Domain Insight": "Foundation model's implied directional conviction"},
        
        # 4. Momentum & Return Dynamics
        {"Feature": "return_5", "Category": "Momentum & Returns", "Importance": 1.004522, "Formula": "log(Close[t] / Close[t-5])", "Causality": "Strictly causal backward return", "Domain Insight": "25-minute short-term price velocity"},
        {"Feature": "return_10", "Category": "Momentum & Returns", "Importance": 0.239116, "Formula": "log(Close[t] / Close[t-10])", "Causality": "Strictly causal backward return", "Domain Insight": "50-minute intermediate momentum trend"},
        {"Feature": "return_3", "Category": "Momentum & Returns", "Importance": 0.179188, "Formula": "log(Close[t] / Close[t-3])", "Causality": "Strictly causal backward return", "Domain Insight": "15-minute quick momentum signal"},
        {"Feature": "return_1", "Category": "Momentum & Returns", "Importance": 0.049231, "Formula": "log(Close[t] / Close[t-1])", "Causality": "Strictly causal backward return", "Domain Insight": "Immediate 1-tick candle return"},
        {"Feature": "return_20", "Category": "Momentum & Returns", "Importance": 0.019931, "Formula": "log(Close[t] / Close[t-20])", "Causality": "Strictly causal backward return", "Domain Insight": "100-minute macro trend velocity"},
        
        # 5. Moving Averages & Trend
        {"Feature": "sma_20", "Category": "Moving Averages & Trend", "Importance": 0.508544, "Formula": "mean(Close, 20)", "Causality": "Backward rolling mean only", "Domain Insight": "Baseline session mean price anchor"},
        {"Feature": "ema_10", "Category": "Moving Averages & Trend", "Importance": 0.493623, "Formula": "EMA(Close, span=10)", "Causality": "Exponential decay on past quotes only", "Domain Insight": "Responsive exponential trend line"},
        {"Feature": "sma_10", "Category": "Moving Averages & Trend", "Importance": 0.490208, "Formula": "mean(Close, 10)", "Causality": "Backward rolling mean only", "Domain Insight": "Short-to-medium trend alignment"},
        {"Feature": "ema_5", "Category": "Moving Averages & Trend", "Importance": 0.488248, "Formula": "EMA(Close, span=5)", "Causality": "Exponential decay on past quotes only", "Domain Insight": "Ultra-fast responsive price filter"},
        {"Feature": "sma_5", "Category": "Moving Averages & Trend", "Importance": 0.484585, "Formula": "mean(Close, 5)", "Causality": "Backward rolling mean only", "Domain Insight": "Fast 25-minute arithmetic average"},
        {"Feature": "price_to_sma_20", "Category": "Moving Averages & Trend", "Importance": 0.091635, "Formula": "Close / SMA_20 - 1", "Causality": "Normalized ratio on past data", "Domain Insight": "Mean-reversion exhaustion signal"},
        
        # 6. Raw Candlestick Levels
        {"Feature": "low", "Category": "Raw Quote Levels", "Importance": 0.515961, "Formula": "Historical Low quote", "Causality": "Strictly causal past tick quote", "Domain Insight": "Recent liquidity support boundary"},
        {"Feature": "high", "Category": "Raw Quote Levels", "Importance": 0.489696, "Formula": "Historical High quote", "Causality": "Strictly causal past tick quote", "Domain Insight": "Recent liquidity resistance boundary"},
        {"Feature": "close", "Category": "Raw Quote Levels", "Importance": 0.489664, "Formula": "Historical Close quote", "Causality": "Strictly causal past tick quote", "Domain Insight": "Last observed market equilibrium price"},
        {"Feature": "open", "Category": "Raw Quote Levels", "Importance": 0.472359, "Formula": "Historical Open quote", "Causality": "Strictly causal past tick quote", "Domain Insight": "Candle inception baseline level"},
        
        # 7. Volume & Liquidity Flow
        {"Feature": "volume_sma_10", "Category": "Volume & Liquidity Flow", "Importance": 0.642585, "Formula": "mean(Volume, 10)", "Causality": "Backward rolling volume mean", "Domain Insight": "Average institutional transaction volume"},
        {"Feature": "volume_change", "Category": "Volume & Liquidity Flow", "Importance": 0.528683, "Formula": "(Volume[t] - Volume[t-1]) / Volume[t-1]", "Causality": "Strictly causal past volume delta", "Domain Insight": "Spike in order flow activity"},
        {"Feature": "volume_ratio", "Category": "Volume & Liquidity Flow", "Importance": 0.370737, "Formula": "Volume[t] / mean(Volume, 20)", "Causality": "Normalized volume ratio", "Domain Insight": "Relative turnover surge intensity"},
        {"Feature": "amount", "Category": "Volume & Liquidity Flow", "Importance": 0.000000, "Formula": "Gross currency turnover", "Causality": "Strictly causal past quote", "Domain Insight": "Collinear with volume, zero Ridge weight"},
        {"Feature": "amount_change", "Category": "Volume & Liquidity Flow", "Importance": 0.000000, "Formula": "Currency turnover delta", "Causality": "Strictly causal past quote", "Domain Insight": "Collinear with volume change, zero weight"},
        
        # 8. Temporal & Calendar Cycles
        {"Feature": "weekday", "Category": "Temporal & Calendar", "Importance": 0.423761, "Formula": "Timestamp.weekday in [0..4]", "Causality": "Deterministic calendar attribute", "Domain Insight": "Captures Monday open vs Friday close effects"},
        {"Feature": "hour", "Category": "Temporal & Calendar", "Importance": 0.339980, "Formula": "Timestamp.hour in [9..16]", "Causality": "Deterministic calendar attribute", "Domain Insight": "Hong Kong market morning vs afternoon sessions"},
        {"Feature": "minute", "Category": "Temporal & Calendar", "Importance": 0.095083, "Formula": "Timestamp.minute in [0, 5..55]", "Causality": "Deterministic calendar attribute", "Domain Insight": "Intra-hour auction and fixing intervals"},
    ]
    return pd.DataFrame(records)


def get_feature_category_importance() -> pd.DataFrame:
    """Return aggregated feature importance by domain category."""
    records = [
        {"Category": "Price Spread & Range", "Total Importance": 7.625007, "Share (%)": 37.94, "Feature Count": 2, "Top Feature": "open_close_range (4.28)"},
        {"Category": "Historical Volatility", "Total Importance": 3.063644, "Share (%)": 15.24, "Feature Count": 3, "Top Feature": "volatility_10 (1.65)"},
        {"Category": "Foundation Priors", "Total Importance": 2.675382, "Share (%)": 13.31, "Feature Count": 4, "Top Feature": "kronos_predicted_close (1.03)"},
        {"Category": "Moving Averages & Trend", "Total Importance": 2.556817, "Share (%)": 12.72, "Feature Count": 6, "Top Feature": "sma_20 (0.51)"},
        {"Category": "Raw Quote Levels", "Total Importance": 1.967680, "Share (%)": 9.79, "Feature Count": 4, "Top Feature": "low (0.52)"},
        {"Category": "Volume & Liquidity Flow", "Total Importance": 1.542005, "Share (%)": 7.67, "Feature Count": 5, "Top Feature": "volume_sma_10 (0.64)"},
        {"Category": "Momentum & Returns", "Total Importance": 1.491988, "Share (%)": 7.42, "Feature Count": 5, "Top Feature": "return_5 (1.00)"},
        {"Category": "Temporal & Calendar", "Total Importance": 0.858824, "Share (%)": 4.27, "Feature Count": 3, "Top Feature": "weekday (0.42)"},
    ]
    return pd.DataFrame(records)

