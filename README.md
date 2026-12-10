# KRONOS-MTECH

GA-Optimized Kronos Foundation Model with Machine-Learning-Based Residual Error Correction for financial time-series forecasting.

## Run the local dashboard

```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

The Streamlit app is a read-only research demonstration. It loads existing artifacts only; it never runs GA, trains ML, runs Kronos inference, or changes frozen results.

## Research architecture

Market data → Genetic Algorithm configuration search → Kronos 120-step base forecast → causal residual features → Ridge residual correction → hybrid forecast → evaluation.

The GA searched lookback 200–800 and temperature 0.7–1.3 using population 8, five generations, elite 1, tournament 3, crossover 0.8, mutation 0.2, and seed 42. It selected lookback 646 and temperature 1.0534985385235998.

Kronos uses `NeoQuasar/Kronos-mini` with `NeoQuasar/Kronos-Tokenizer-2k`, CPU execution, a 646-row lookback, and a 120-step horizon. The residual model is Ridge regression with alpha 100 and 32 causally constructed features.

## Methodology and results

The residual target is `actual_close - kronos_predicted_close`. Models were selected on chronological development data only (1,920 training and 480 validation observations), never final-test data.

Development validation improved MAE from 2.178215 to 2.076576 (4.666%) and RMSE from 3.480871 to 3.175800. The hybrid directional accuracy declined from 39.167% to 38.542%.

The frozen final test consists of indices 75129–75248 (120 observations). Kronos achieved MAE 0.799916, RMSE 1.018809, MAPE 1.103325%, and directional accuracy 39.167%. The hybrid achieved MAE 2.451845, RMSE 3.039446, MAPE 3.382854%, and directional accuracy 40.833%.

Therefore, residual correction improved development validation but did not generalize on frozen final-test MAE, RMSE, or MAPE; it slightly improved directional accuracy. Feature importance is associative, not causal.

## Project structure

- `app.py` — local Streamlit dashboard
- `src/` — data pipeline, Kronos, research scripts, and dashboard loader
- `experiments/ml_enhancement/models/` — saved selected Ridge model and metadata
- `results/ml_validation/` — development validation artifacts
- `results/final_evaluation/` — frozen final-test artifacts
- `tests/` — data-pipeline and dashboard artifact-load tests

## Historical environment baseline

Create and activate `.venv`, then install `requirements.txt`. The exact source used by the notebooks is restored at `src/kronos` from `https://github.com/shiyu-coder/Kronos.git` (commit `67b630e67f6a18c9e9be918d9b4337c960db1e9a`).

## Safe data boundary

`data/HK_ali_09988_kline_5min_all.csv` remains the original supplied file. Its verified copy is `data/raw/HK_ali_09988_kline_5min_all.csv`.

`src/kronos_smoke_test.py` uses target indices 75009–75128 only. It cannot access the protected final-test range 75129–75248.
