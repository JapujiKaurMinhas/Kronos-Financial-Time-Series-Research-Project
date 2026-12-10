"""Deep Learning benchmarks, architectural specs, and research experiments data."""

from __future__ import annotations

import pandas as pd


def get_deep_learning_experiments() -> pd.DataFrame:
    """Return the master benchmark dataset across classical DL, foundation models, and GA."""
    records = [
        {
            "Experiment ID": "LSTM_BASELINE_001",
            "Model Architecture": "Univariate LSTM",
            "Category": "Classical Deep Learning",
            "Lookback": 400,
            "Horizon": 120,
            "MAE": 8.872696,
            "RMSE": 9.570148,
            "MAPE (%)": 7.3766,
            "Directional Acc (%)": 41.36,
            "Parameters": "24,696",
            "Key Characteristics": "64 Units, Adam (0.001), MSE Loss, Close-only",
        },
        {
            "Experiment ID": "LSTM_MULTIVARIATE_001",
            "Model Architecture": "Multivariate LSTM",
            "Category": "Classical Deep Learning",
            "Lookback": 400,
            "Horizon": 120,
            "MAE": 7.726802,
            "RMSE": 8.648305,
            "MAPE (%)": 6.3971,
            "Directional Acc (%)": 41.47,
            "Parameters": "25,720",
            "Key Characteristics": "5 Input channels (OHLCV), 64 Units, Early Stopping",
        },
        {
            "Experiment ID": "NAIVE_BASELINE_001",
            "Model Architecture": "Naive Persistence",
            "Category": "Baseline Reference",
            "Lookback": 400,
            "Horizon": 120,
            "MAE": 1.120833,
            "RMSE": 1.245090,
            "MAPE (%)": 0.6014,
            "Directional Acc (%)": 19.33,
            "Parameters": "0",
            "Key Characteristics": "y_(t+h) = y_t flat projection",
        },
        {
            "Experiment ID": "KMINI_LOOKBACK_200_001",
            "Model Architecture": "Kronos-mini (Context 200)",
            "Category": "Foundation Model",
            "Lookback": 200,
            "Horizon": 120,
            "MAE": 6.080918,
            "RMSE": 7.370340,
            "MAPE (%)": 3.1659,
            "Directional Acc (%)": 42.86,
            "Parameters": "~22M Pretrained",
            "Key Characteristics": "Short context window, Autoregressive Transformer",
        },
        {
            "Experiment ID": "KMINI_BASELINE_001",
            "Model Architecture": "Kronos-mini (Context 400)",
            "Category": "Foundation Model",
            "Lookback": 400,
            "Horizon": 120,
            "MAE": 2.061719,
            "RMSE": 2.427667,
            "MAPE (%)": 1.1031,
            "Directional Acc (%)": 36.97,
            "Parameters": "~22M Pretrained",
            "Key Characteristics": "Standard context window, Discrete 2k Tokenizer",
        },
        {
            "Experiment ID": "KMINI_LOOKBACK_800_001",
            "Model Architecture": "Kronos-mini (Context 800)",
            "Category": "Foundation Model",
            "Lookback": 800,
            "Horizon": 120,
            "MAE": 1.567323,
            "RMSE": 1.980579,
            "MAPE (%)": 0.8017,
            "Directional Acc (%)": 28.57,
            "Parameters": "~22M Pretrained",
            "Key Characteristics": "Extended context window, Captures broader trend cycles",
        },
        {
            "Experiment ID": "KMINI_HORIZON_60_001",
            "Model Architecture": "Kronos-mini (Horizon 60)",
            "Category": "Foundation Model (Horizon)",
            "Lookback": 800,
            "Horizon": 60,
            "MAE": 0.296174,
            "RMSE": 0.479986,
            "MAPE (%)": 0.1510,
            "Directional Acc (%)": 32.20,
            "Parameters": "~22M Pretrained",
            "Key Characteristics": "Short-term horizon (5 hours of 5-min intervals)",
        },
        {
            "Experiment ID": "KMINI_HORIZON_240_001",
            "Model Architecture": "Kronos-mini (Horizon 240)",
            "Category": "Foundation Model (Horizon)",
            "Lookback": 800,
            "Horizon": 240,
            "MAE": 1.219192,
            "RMSE": 2.001588,
            "MAPE (%)": 0.6138,
            "Directional Acc (%)": 32.22,
            "Parameters": "~22M Pretrained",
            "Key Characteristics": "Multi-session horizon (20 hours of 5-min intervals)",
        },
        {
            "Experiment ID": "KMINI_GA_OPTIMIZED_FINAL",
            "Model Architecture": "GA-Optimized Kronos (Frozen Test)",
            "Category": "Optimized Foundation Model",
            "Lookback": 646,
            "Horizon": 120,
            "MAE": 0.799916,
            "RMSE": 1.018809,
            "MAPE (%)": 1.1033,
            "Directional Acc (%)": 39.17,
            "Parameters": "~22M Pretrained",
            "Key Characteristics": "GA-evolved lookback (646) and temperature (1.0535)",
        },
        {
            "Experiment ID": "HYBRID_RIDGE_RESIDUAL_FINAL",
            "Model Architecture": "Hybrid (Kronos + Ridge Residual)",
            "Category": "Hybrid Neuro-Symbolic / ML",
            "Lookback": 646,
            "Horizon": 120,
            "MAE": 2.451845,
            "RMSE": 3.039446,
            "MAPE (%)": 3.3829,
            "Directional Acc (%)": 40.83,
            "Parameters": "~22M + 32 weights",
            "Key Characteristics": "Causal residual correction on top of Kronos base",
        },
    ]
    return pd.DataFrame(records)


def get_architecture_specs() -> dict[str, dict]:
    """Return technical specs of the deep learning architectures used in the research."""
    return {
        "kronos_mini": {
            "name": "Kronos-mini Foundation Transformer",
            "family": "Autoregressive Decoder-only Transformer",
            "repo_id": "NeoQuasar/Kronos-mini",
            "tokenizer_id": "NeoQuasar/Kronos-Tokenizer-2k",
            "vocab_size": 2048,
            "max_context": 512,
            "input_modalities": ["open", "high", "low", "close", "volume", "amount"],
            "sampling_technique": "Temperature-scaled Top-p Nucleus + Top-k Filtering",
            "key_innovations": [
                "Quantized 2,048 discrete token representation of multi-feature OHLCVA ticks",
                "Autoregressive next-token prediction across continuous time-series dimensions",
                "Zero-shot transfer across distinct market regimes and tickers without parameter fine-tuning",
                "Rotary Positional Embeddings (RoPE) adapted for uniform temporal candlestick intervals",
            ],
        },
        "lstm_univariate": {
            "name": "Univariate LSTM Baseline",
            "layers": [
                {"name": "Input Layer", "shape": "(Batch, 400, 1)", "type": "Close sequence"},
                {"name": "LSTM Layer", "units": 64, "activation": "tanh", "recurrent_activation": "sigmoid", "params": 16896},
                {"name": "Dropout Layer", "rate": 0.2, "type": "Regularization"},
                {"name": "Dense Output Layer", "units": 120, "activation": "linear", "params": 7800},
            ],
            "total_params": 24696,
            "optimizer": "Adam (learning_rate=0.001)",
            "loss": "Mean Squared Error (MSE)",
            "training_epochs": "20 with EarlyStopping (patience=5)",
            "lookback": 400,
            "horizon": 120,
        },
        "lstm_multivariate": {
            "name": "Multivariate LSTM Baseline",
            "layers": [
                {"name": "Input Layer", "shape": "(Batch, 400, 5)", "type": "Normalized [O, H, L, C, V]"},
                {"name": "LSTM Layer", "units": 64, "activation": "tanh", "recurrent_activation": "sigmoid", "params": 17920},
                {"name": "Dropout Layer", "rate": 0.2, "type": "Regularization"},
                {"name": "Dense Output Layer", "units": 120, "activation": "linear", "params": 7800},
            ],
            "total_params": 25720,
            "optimizer": "Adam (learning_rate=0.001)",
            "loss": "Mean Squared Error (MSE)",
            "training_epochs": "20 with EarlyStopping (patience=5)",
            "lookback": 400,
            "horizon": 120,
        },
    }


def get_lookback_sensitivity_data() -> pd.DataFrame:
    """Return scaling data for lookback window sensitivity."""
    return pd.DataFrame([
        {"Lookback": 200, "MAE": 6.080918, "RMSE": 7.370340, "MAPE": 3.1659, "Model": "Kronos-mini (Unoptimized)"},
        {"Lookback": 400, "MAE": 2.061719, "RMSE": 2.427667, "MAPE": 1.1031, "Model": "Kronos-mini (Baseline)"},
        {"Lookback": 646, "MAE": 0.799916, "RMSE": 1.018809, "MAPE": 1.1033, "Model": "GA-Optimized Kronos"},
        {"Lookback": 800, "MAE": 1.567323, "RMSE": 1.980579, "MAPE": 0.8017, "Model": "Kronos-mini (Extended)"},
    ])


def get_horizon_sensitivity_data() -> pd.DataFrame:
    """Return scaling data for forecasting horizon sensitivity."""
    return pd.DataFrame([
        {"Horizon": 60, "Duration": "5 Hours", "MAE": 0.296174, "RMSE": 0.479986, "MAPE": 0.1510},
        {"Horizon": 120, "Duration": "10 Hours", "MAE": 1.567323, "RMSE": 1.980579, "MAPE": 0.8017},
        {"Horizon": 240, "Duration": "20 Hours", "MAE": 1.219192, "RMSE": 2.001588, "MAPE": 0.6138},
    ])
