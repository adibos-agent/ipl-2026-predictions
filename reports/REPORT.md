# IPL Match Prediction Model - Backtest Report

## Overview
Backtested across **7 seasons** (2019-2025) with **460 total matches**.

The model uses Logistic Regression with Elo ratings and 22 features, evaluated using strict walk-forward validation - each season is predicted using only data available before that season.

## Overall Performance

| Metric | Value |
|--------|-------|
| Accuracy | **49.8%** (229/460) |
| Brier Score | **0.2630** (lower is better; random = 0.25) |
| ROC-AUC | **0.4925** (higher is better; random = 0.50) |

## Season-by-Season Results

| Season | Matches | Correct | Accuracy | Brier Score | ROC-AUC |
|--------|---------|---------|----------|-------------|---------|
| 2019 | 57 | 36 | 63.2% | 0.2323 | 0.6390 |
| 2020 | 56 | 28 | 50.0% | 0.2579 | 0.4981 |
| 2021 | 59 | 34 | 57.6% | 0.2508 | 0.5577 |
| 2022 | 74 | 31 | 41.9% | 0.2725 | 0.4098 |
| 2023 | 73 | 31 | 42.5% | 0.2908 | 0.4765 |
| 2024 | 71 | 39 | 54.9% | 0.2564 | 0.5024 |
| 2025 | 70 | 30 | 42.9% | 0.2700 | 0.4193 |

## Honest Assessment

T20 cricket is one of the hardest sports to predict. The results above use **strict walk-forward validation** (no data leakage), which is why they differ from published papers claiming 80-95% accuracy (which typically use random train/test splits that leak future information).

Key findings:
- **Aggregate team stats provide weak signal** for individual match outcomes in T20 cricket
- Match results are heavily influenced by factors unavailable 12 hours before: toss outcome, pitch conditions on the day, dew factor, individual player performance variance
- The model performs best in seasons where team strength differentials are larger (e.g., 2019: 63.2%)
- Home advantage and Elo rating difference are the strongest predictive features
- More complex models (XGBoost, Random Forest, ensembles) consistently overfit and perform worse than simple Logistic Regression on unseen data

## Features Used (22 total)

| Feature | Description |
|---------|-------------|
| elo_diff | Elo rating difference between teams |
| team1/2_form_5 | Win rate over last 5 matches |
| form_diff | Difference in recent form |
| h2h_win_rate | Historical head-to-head record |
| h2h_matches | Number of prior H2H matches |
| team1/2_venue_wr | Win rate at the match venue |
| venue_bat_first_wr | Batting first win rate at venue |
| team1/2_season_wr | Current season win rate |
| season_wr_diff | Difference in season win rates |
| team1/2_avg_bat_sr | Team batting strike rate (last 5 matches) |
| team1/2_avg_bowl_econ | Team bowling economy (last 5 matches) |
| bat_sr_diff / bowl_econ_diff | Batting and bowling differentials |
| team1/2_is_home | Home ground advantage |
| team1/2_streak | Current win/loss streak |

## Model Details
- **Algorithm**: Logistic Regression (C=1.0) with StandardScaler
- **Training data**: Cricsheet.org ball-by-ball data (2011-2025, 973 matches)
- **Elo system**: K=20, starting rating 1500, computed across all historical IPL matches
- **Walk-forward validation**: Train on seasons before test season, predict next season
- **No toss data**: Predictions made 12 hours before match (toss hasn't happened)
- **Daily data refresh**: Re-downloads Cricsheet data and retrains every 10 new matches

## Top Predictive Signals (by coefficient magnitude)
1. Home advantage (+0.21)
2. Win streak (+0.19)
3. Elo rating difference (+0.14)
4. Recent form (+0.09)
5. Bowling economy (-0.09)

## Charts

### Accuracy by Season
![Accuracy by Season](backtest_metrics.png)

### Calibration Plot
![Calibration](calibration_plot.png)

### Accuracy by Confidence Level
![Confidence vs Accuracy](confidence_accuracy.png)
