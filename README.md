# PowerForecastMLOps

**A live, self-updating electricity-demand forecaster: every day GitHub Actions ingests EIA demand and Open-Meteo weather, re-validates, backtests and retrains the models, forecasts the next 24 hours for CAISO, and redeploys the dashboard.**

[![CI - Forecasting Pipeline](https://github.com/fekoester/PowerForecastMLOps/actions/workflows/ci.yml/badge.svg)](https://github.com/fekoester/PowerForecastMLOps/actions/workflows/ci.yml)
[![Live dashboard](https://img.shields.io/badge/dashboard-live-2ea44f.svg)](https://fekoester.github.io/PowerForecastMLOps/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue.svg)](.github/workflows/ci.yml)
[![LightGBM](https://img.shields.io/badge/model-LightGBM-9cf.svg)](https://lightgbm.readthedocs.io/)

![Two weeks of realized CAISO demand, the out-of-sample prediction for the latest day and the next-24h forecast with 80 % and 95 % bands](docs/media/hero.png)

*One daily CI run (data up to 2026-11-23): two weeks of realized hourly CAISO demand, the production model's out-of-sample prediction for the latest known 24 h, and the next-24 h forecast from weather forecasts, with 80 % / 95 % prediction intervals. `python docs/make_hero.py docs/media/hero_snapshot.json docs/media/hero.png` redraws it.*

**Walk-forward MAE 1,282 (MAPE 4.1 %), 25 % better than the best fair baseline** (CI configuration, run of 2026-11-11; see [Current result](#current-result)).

## Quick start

```bash
pip install -e ".[dev]"
make test      # unit tests + an offline end-to-end run on synthetic data
export EIA_API_KEY=...   # free key from https://www.eia.gov/opendata/
make run-all   # ingest -> validate -> features -> backtest -> train -> predict -> forecast -> monitor
xdg-open reports/monitoring/latest_report.html
```

## Overview

Live electricity-demand forecasting platform using public EIA demand data and Open-Meteo weather data.

This project demonstrates an end-to-end production-style machine learning workflow for time-series forecasting: automated data ingestion, validation, forecast-safe feature engineering, walk-forward backtesting, model comparison, batch prediction, true next-24h forecasting, monitoring, CI/CD, and GitHub Pages deployment.

## Live dashboard

**Dashboard:** https://fekoester.github.io/PowerForecastMLOps/

The dashboard is generated automatically by the pipeline and shows:

* latest 24h realized prediction performance
* next 24h future forecast
* model health status
* production model selection
* latest-window winner
* model comparison across different training windows
* baseline comparison
* feature importance
* monitoring diagnostics

## What this project demonstrates

This is not a notebook-only forecasting experiment. The goal is to build the core structure of an operational ML forecasting system.

The pipeline includes:

* automated ingestion from public APIs
* paginated EIA demand ingestion for multi-year hourly data
* raw data manifests
* schema, timestamp, missingness, and value-range validation
* forecast-safe lag and historical-demand feature engineering
* walk-forward time-series backtesting
* fair day-ahead baseline comparison
* model comparison across LightGBM, MLP, and Echo State Network models
* multiple recent-training-window variants from the same 3-year feature table
* recency-weighted LightGBM training
* model artifact serialization with feature schema metadata
* latest 24h batch prediction with realized actuals
* true next 24h future forecasting using weather forecast data
* monitoring and degradation checks
* machine-readable JSON reports
* human-readable HTML dashboard
* GitHub Actions CI/CD
* scheduled daily runs
* GitHub Pages deployment

## Current result

The live dashboard is produced by the daily CI run, which uses `configs/data_ci.yaml`: the last 180 days of hourly
CAISO demand, 30- and 90-day training windows, and 14-day walk-forward folds. The full 3-year setup is in
`configs/data.yaml`.

Walk-forward results from the CI configuration (run of 2026-11-11):

| Model / baseline | Walk-forward MAE | Walk-forward MAPE |
| --- | ---: | ---: |
| Best fair baseline: `lag_24h` | 1,705 | — |
| `lightgbm_90d` (production), v0.1 | 1,557 | 5.0% |
| **`lightgbm_90d` (production), v0.2** | **1,282** | **4.1%** |

v0.2 is **18% more accurate** than v0.1, and its margin over the best baseline grows from 9% to 25%. An ablation on the
same data shows the gain comes from the population-weighted multi-city weather:

| `lightgbm_90d` walk-forward MAE | no holiday features | with holiday features |
| --- | ---: | ---: |
| Los Angeles weather only | 1,592 | 1,610 |
| 6-city weighted weather | **1,254** | 1,277 |

Holiday features show no gain on 180 days of data, which contain only a couple of holidays. So they are off in the CI
config and on in the 3-year config.

The exact numbers change as the live API data updates.

### Latest 24h check (out-of-sample)

The monitoring report also scores the latest known 24 hours. The final models are trained **without** this window
(`train.monitoring_holdout_hours`), so it is a genuine day-ahead test. Before v0.2 the window was part of the
training data, which made short-window models look almost perfect on the latest day: `lightgbm_30d` showed an MAE of
about 40 despite a walk-forward MAE of about 1,900.

Each run's `latest_report` therefore shows:

* walk-forward MAE: the robust, long-run estimate used for model selection
* latest-24h MAE: the current-regime check, which is noisier because it covers a single day
* prediction-interval coverage: how many of the latest actuals fall inside the 80 % / 95 % bands

## Data sources

The project uses:

* **EIA Open Data API** for hourly electricity demand
* **Open-Meteo Historical Weather API** for hourly historical weather
* **Open-Meteo Forecast API** for next-24h weather forecast inputs

The current configuration uses:

* California ISO demand data
* population-weighted weather from six California locations: Los Angeles, Inland Empire, San Jose, San Diego,
  Sacramento and Fresno (`weather.locations`). The per-location temperatures and weighted degree-hours are also
  model features.

Remove `weather.locations` to fall back to a single location.

## Forecasting task

The project now separates two different tasks:

### 1. Latest 24h monitoring prediction

This predicts the latest 24 known hourly demand values.

Actual demand is already known, so the system can compute:

* MAE
* RMSE
* MAPE
* Bias

This answers:

> How well did the model perform on the latest realized day?

### 2. Next 24h future forecast

This predicts the next 24 future hourly demand values.

Actual demand is not known yet, so no realized error metrics are shown.

This answers:

> What is the model forecasting for the next 24 hours?

## Forecast-safe features

The model is designed for direct next-24h forecasting. Therefore, it avoids features that would require unknown future demand.

Unsafe for direct next-24h forecasting:

* demand_lag_1h
* demand_lag_2h
* demand_lag_3h
* rolling means immediately before each future timestamp, unless recursively constructed

Safe features include:

* weather forecast at target hour
* calendar features at target hour
* demand_lag_24h
* demand_lag_48h
* demand_lag_168h
* same-hour historical demand statistics
* origin-shifted rolling statistics

Example safe demand-history features:

```text
demand_lag_24h
demand_lag_48h
demand_lag_168h

demand_origin_roll_mean_24h
demand_origin_roll_std_24h
demand_origin_roll_min_24h
demand_origin_roll_max_24h

demand_same_hour_mean_7d
demand_same_hour_mean_14d
demand_same_hour_mean_30d
demand_same_hour_mean_60d
demand_same_hour_mean_90d
demand_same_hour_mean_180d
demand_same_hour_mean_365d
```

For a target timestamp `t`, same-hour features use historical demand from earlier days:

```text
demand(t - 24h)
demand(t - 48h)
demand(t - 72h)
...
```

This makes them valid for future forecasting.

## Model candidates

The pipeline trains and compares several model families:

* LightGBM
* MLP neural network
* Echo State Network / reservoir computer

Each model can be trained on several recent training windows from the same multi-year feature table:

```text
30 days
90 days
180 days
365 days
1095 days
```

Example candidate names:

```text
lightgbm_30d
lightgbm_90d
lightgbm_180d
lightgbm_365d
lightgbm_1095d

mlp_30d
mlp_90d
...

esn_30d
esn_90d
...
```

This allows the pipeline to explicitly compare current-regime models against longer-history models.

## Prediction intervals

Every forecast comes with 80 % and 95 % intervals for the production model. They are **split-conformal intervals**:
the empirical quantiles of the out-of-sample walk-forward errors, computed separately for each local hour of day,
because errors at the evening peak are larger than at night. They are shaded in the prediction plots, written to the
CSVs (`*_lower_80`, `*_upper_95`, ...) and checked on the latest window (`coverage_80`, `coverage_95`).

## Calendar and holiday features

Calendar features include the hour, day of week and month, with optional cyclic encodings. With
`features.use_holiday_features`, they also include US federal holidays (`is_holiday`), the days before and after them,
and `is_workday`. No extra dependency is needed.

## Production model vs latest-window winner

The dashboard distinguishes between:

### Production model

The model selected by average walk-forward validation MAE.

This is the historically robust model.

### Latest 24h winner

The model with the lowest realized MAE on the latest known 24h monitoring window.

This is the model that best fit the most recent day.

These are intentionally not always the same model.

Example:

```text
Production model:      lightgbm_1095d
Latest 24h winner:     lightgbm_30d
```

This distinction is important because selecting only by the latest day can overfit to one unusually easy or unusual window, while selecting only by long-run validation can under-adapt to the current regime.

## Recency weighting

The LightGBM model can use exponential recency weighting.

Example:

```text
weight = 0.5 ** (age_days / half_life_days)
```

With a half-life of 180 days:

* current rows have weight near 1.0
* rows 180 days old have weight around 0.5
* rows 360 days old have weight around 0.25
* older rows can be clipped to a minimum weight

This keeps the seasonal information from multi-year data while reducing the influence of stale regimes.

## Pipeline

```text
EIA + Open-Meteo APIs
        ↓
Raw data ingestion
        ↓
Data validation
        ↓
Forecast-safe feature engineering
        ↓
Fair baseline backtesting
        ↓
Walk-forward model comparison
        ↓
Train final model candidates
        ↓
Latest 24h batch prediction
        ↓
Next 24h future forecast
        ↓
Monitoring report
        ↓
GitHub Actions + GitHub Pages
```

## Main commands

Run the full local pipeline:

```bash
make run-all
```

Install for development and run lint and tests:

```bash
pip install -e ".[dev]"
make lint
make test   # includes an offline end-to-end pipeline run on synthetic data
```

Run individual steps:

```bash
make ingest
make validate
make features
make backtest
make train
make predict
make forecast
make monitor
```

Useful inspection commands:

```bash
cat reports/metrics/train_lightgbm.json
cat reports/metrics/prediction_summary.json
cat reports/metrics/future_forecast_summary.json
cat reports/metrics/monitoring_summary.json
```

Open the local dashboard:

```bash
xdg-open reports/monitoring/latest_report.html
```

## Project structure

```text
configs/
  data.yaml

src/power_forecast/
  data/
    eia.py
    weather.py
    weather_forecast.py
    validate.py
    manifest.py

  features/
    build_features.py
    future_features.py

  models/
    backtest.py
    esn.py
    forecast.py
    metrics.py
    model_zoo.py
    predict.py
    train_compare.py

  monitoring/
    report.py

  pipelines/
    ingest_pipeline.py
    validation_pipeline.py
    feature_pipeline.py
    backtest_pipeline.py
    train_pipeline.py
    predict_pipeline.py
    forecast_pipeline.py
    monitor_pipeline.py

tests/
  test_validation.py
  test_features.py
  test_backtest.py
  test_train_lightgbm.py
  test_model_zoo.py
  test_predict.py
  test_monitoring.py
```

## MLOps concepts covered

### Data ingestion

The ingestion step pulls hourly demand and weather data from public APIs.

The EIA demand fetcher supports pagination, which allows multi-year hourly demand ingestion instead of being limited to the first 5,000 rows.

### Data validation

Before feature engineering or training, the pipeline validates:

* required columns
* timestamp parsing
* duplicate timestamps
* hourly coverage
* missing-value rates
* physically plausible value ranges

If critical checks fail, the pipeline stops.

### Feature engineering

Feature engineering creates weather, calendar, lag, same-hour, and origin-shifted rolling features.

The forecasting features are designed to be safe for next-24h prediction. The model does not use future demand values.

### Walk-forward validation

Forecasting performance is evaluated with time-respecting walk-forward validation rather than random train/test splits.

This simulates the operational setting:

```text
train on past data → validate on future data
```

### Baseline comparison

The model is compared against fair day-ahead baselines, including:

* same hour yesterday
* same hour two days ago
* same hour last week
* same-hour historical averages

The strongest baseline is reported automatically.

A model is only useful if it beats the relevant operational baseline.

### Model comparison

The ensemble is linear stacking. Its meta-model is fit on the last `train.ensemble.holdout_days`, using base models
trained without those days, so it never learns from in-sample predictions. The Echo State Network is stateful, so
before predicting a window it is warmed up on the preceding two weeks of feature rows.

The training step compares:

* LightGBM
* MLP
* Echo State Network

and several recent training-window variants of each.

This turns the non-stationarity problem into an explicit experiment:

```text
Do we want robust long-history behavior or current-regime adaptation?
```

### Model artifact

The trained model artifact contains:

* selected production model
* all trained candidate models
* feature column order
* target column
* timestamp column
* training timestamp
* model configuration
* candidate training windows
* walk-forward metrics
* baseline comparison
* feature schema metadata

This makes inference safer and more reproducible.

### Prediction

The prediction step scores the latest known 24h window for all model candidates.

Because actual demand is known for this window, the pipeline computes realized per-model metrics.

### Future forecast

The forecast step scores the next 24 future hours.

It uses:

* Open-Meteo weather forecast data
* calendar features
* demand-history features available before the forecast horizon

Actual future demand is not known yet, so the dashboard shows only the forecast curves without error metrics.

### Monitoring

The monitoring report compares the latest realized prediction error against:

* the selected model’s walk-forward validation performance
* the strongest fair baseline
* all other candidate models on the latest 24h window

It assigns a health status:

* `healthy`
* `watch`
* `degraded`
* `unknown`

The local monitor output also prints a ranked latest-24h table for all candidate models.

Example:

```text
Production model:  lightgbm_1095d
Latest 24h winner: lightgbm_30d
```

## CI/CD

GitHub Actions runs the pipeline on:

* push
* pull request
* manual trigger
* daily schedule

The workflow:

1. installs the project in a clean Linux environment
2. runs lint and the test suite (including an offline end-to-end pipeline test)
3. executes the full forecasting pipeline on live data
4. uploads reports, predictions and a raw-data snapshot as artifacts
5. deploys the latest dashboard to GitHub Pages
6. re-enables its own schedule (keepalive)

GitHub disables scheduled workflows after 60 days without repository activity. This froze the dashboard from August to
November 2026. The keepalive step re-enables the workflow on every scheduled run, so this cannot happen again.

## GitHub secrets

The pipeline requires an EIA API key.

Add this repository secret:

```text
EIA_API_KEY
```

The Open-Meteo API does not require an API key for the current usage.

## Configuration

The main configuration lives in:

```text
configs/data.yaml
```

Important settings include:

```yaml
eia:
  lookback_days: 1095

weather:
  lookback_days: 1095

features:
  same_hour_windows_days:
    - 7
    - 14
    - 30
    - 60
    - 90
    - 180
    - 365

train:
  training_windows_days:
    - 30
    - 90
    - 180
    - 365
    - 1095

  recency_weighting:
    enabled: true
    half_life_days: 180
    min_weight: 0.10
    apply_to:
      - lightgbm

  prediction_intervals:
    enabled: true
    levels: [0.8, 0.95]
    by_hour: true

  monitoring_holdout_hours: 24   # default: predict.n_latest_rows

  ensemble:
    holdout_days: 30
```

## Current limitations

This project is intentionally compact and runs on GitHub Actions. Current limitations include:

* single demand region
* weather locations are fixed points with population weights, not a load-weighted grid
* no formal model registry
* no automatic model promotion rule beyond current selection logic
* no MLflow or experiment database
* dashboard is static HTML generated by the pipeline
* weather proxy is simplistic for a large balancing authority

## Planned extensions

Potential next improvements:

* adaptive production selection rule using both walk-forward and latest-window metrics
* weather forecast error monitoring
* drift metrics for feature distributions
* explicit model registry and promotion rules
* MLflow experiment tracking
* Docker deployment
* support for multiple balancing authorities
* richer dashboard filtering and model comparison controls

## Why this project exists

The purpose of this project is to demonstrate practical ML platform and forecasting engineering beyond notebook-based modeling.

It focuses on reproducibility, validation, backtesting discipline, monitoring, automation, and deployment — the pieces needed to turn a forecasting model into an operational ML workflow.

## Related projects

- [QuantCryptoKaggle](https://github.com/fekoester/QuantCryptoKaggle): walk-forward crypto return forecasting (ridge and a global MLP) for Kaggle's G-Research competition.
- [EchoMario](https://github.com/fekoester/EchoMario) and [AERes](https://github.com/fekoester/AERes): echo state networks, the reservoir models also used as a candidate here.
- [gfx1010-tuned-rocblas](https://github.com/fekoester/gfx1010-tuned-rocblas): tuned rocBLAS kernels that speed up PyTorch training on RDNA1 GPUs.

## Licence

MIT, see [`LICENSE`](LICENSE).

