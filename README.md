# Favorite-Longshot Bias in Polymarket — Replication Guide

## Requirements
```
python >= 3.10
pandas, polars, numpy, matplotlib, scikit-learn, scipy, pyarrow
```
Install: `pip install pandas polars numpy matplotlib scikit-learn scipy pyarrow`

## Data
Download `markets.csv` and `trades.csv` from https://github.com/warproxxx/poly_data
and place them in the **parent directory** (one level above this folder):

```
OPUS 4.6 polymarket/
  markets.csv        ← place here
  trades.csv         ← place here
  RA Final Project/
    analysis.py      ← run this
    report.pdf
    ...
```

## Reproduce all results
```bash
cd "RA Final Project"
python analysis.py
```

This will:
1. Build `results/market_prices.parquet` from `trades.csv` (~3–5 min, polars scan of 150M rows)
2. Run calibration, logistic regression, and Monte Carlo simulations
3. Write figures to `figures/` and tables to `results/`
4. Print all key statistics to stdout

**Re-run from scratch:** Delete `results/market_prices.parquet` before running if you change the data prep logic.

## Outputs
| File | Description |
|------|-------------|
| `figures/fig1_calibration.png` | Calibration curve + logistic regression fit |
| `figures/fig2_monte_carlo.png` | Monte Carlo return distribution (favorites) |
| `figures/fig3_sensitivity.png` | Sensitivity analysis (threshold and k) |
| `results/calibration_table.csv` | Full calibration table |
| `results/calibration_pre_event.csv` | Robustness check calibration (≥24h filter) |
| `results/sensitivity_threshold.csv` | Threshold sensitivity table |
| `results/sensitivity_k.csv` | Portfolio-size sensitivity table |
| `results/summary.json` | Key statistics (β, Brier, MC summary) |
