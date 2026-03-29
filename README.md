# IPL 2026 Match Predictions

Automated IPL 2026 match prediction agent that sends Discord notifications 12 hours before each match.

## How It Works

1. **Data**: Historical IPL ball-by-ball data from [Cricsheet.org](https://cricsheet.org/) (2011-2025, 1000+ matches)
2. **Features**: 22 features including Elo ratings, team form, head-to-head records, venue stats, batting/bowling performance, and home advantage
3. **Model**: Logistic Regression with Elo foundation - simple model that avoids overfitting on inherently noisy T20 data
4. **Daily**: Cron job runs twice daily, refreshes data, retrains periodically, and sends predictions via Discord

## Backtest Performance

Evaluated using strict walk-forward validation across 7 seasons (460 matches):

| Season | Accuracy |
|--------|----------|
| 2019 | 63.2% |
| 2020 | 50.0% |
| 2021 | 57.6% |
| 2022 | 41.9% |
| 2023 | 42.5% |
| 2024 | 54.9% |
| 2025 | 42.9% |

See [full report](reports/REPORT.md) for detailed analysis and charts.

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python fetch_data.py
python process_data.py
python train.py
```

## Usage

```bash
# Run prediction for upcoming matches
python predict.py

# Backtest against historical seasons
python backtest.py
```

## Project Structure

```
config.py          # Configuration and team name mappings
fetch_data.py      # Download Cricsheet IPL data
process_data.py    # Process raw CSVs into parquet
features.py        # Feature engineering (22 features)
train.py           # Model training
backtest.py        # Walk-forward backtesting with report generation
predict.py         # Daily prediction service
notify.py          # Discord notification
daily_run.sh       # Cron entry point
schedule/          # IPL 2026 fixture list
reports/           # Backtest performance reports
```
