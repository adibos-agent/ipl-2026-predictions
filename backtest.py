"""Backtest prediction model against historical seasons."""
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, brier_score_loss, roc_auc_score,
    confusion_matrix, classification_report
)
import config
from features import build_feature_matrix, build_feature_row, compute_elo_ratings, FEATURE_COLS
from train import train_model


def backtest_season(season, matches_df, balls_df):
    """Backtest a single season using a model trained on all prior data."""
    print(f"\n{'='*60}")
    print(f"Backtesting season {season}")
    print(f"{'='*60}")

    # Build training features on all seasons before this one
    train_features = build_feature_matrix(
        matches_df, balls_df,
        min_season=config.SEASONS_CUTOFF,
        max_season=season - 1
    )

    if len(train_features) < 50:
        print(f"Not enough training data ({len(train_features)} matches), skipping.")
        return None

    # Train model
    model_path = os.path.join(config.MODELS_DIR, f"model_{season}.joblib")
    model, train_metrics = train_model(train_features, model_path=model_path)

    # Pre-compute Elo for evaluation
    elo_lookup, _ = compute_elo_ratings(matches_df)

    # Get test matches
    test_matches = matches_df[
        (matches_df["season"] == season) &
        (matches_df["winner"].notna())
    ].copy()

    print(f"\nEvaluating on {len(test_matches)} matches in season {season}...")

    predictions = []
    for _, match in test_matches.iterrows():
        features = build_feature_row(match, matches_df, balls_df, elo_lookup=elo_lookup)
        X = np.array([[features[col] for col in FEATURE_COLS]])
        prob_team1 = model.predict_proba(X)[0][1]

        predicted_winner = match["team1"] if prob_team1 > 0.5 else match["team2"]
        confidence = max(prob_team1, 1 - prob_team1)
        actual_winner = match["winner"]
        correct = predicted_winner == actual_winner

        predictions.append({
            "match_id": match["match_id"],
            "date": match["date"],
            "team1": match["team1"],
            "team2": match["team2"],
            "venue": match["venue"],
            "predicted_winner": predicted_winner,
            "actual_winner": actual_winner,
            "prob_team1": prob_team1,
            "confidence": confidence,
            "correct": correct,
        })

    results = pd.DataFrame(predictions)

    # Metrics
    y_true = results["correct"].astype(int)
    # For Brier/AUC, we need team1_won as ground truth
    team1_won = (results["actual_winner"] == results["team1"]).astype(int)

    accuracy = results["correct"].mean()
    brier = brier_score_loss(team1_won, results["prob_team1"])
    try:
        roc_auc = roc_auc_score(team1_won, results["prob_team1"])
    except ValueError:
        roc_auc = float("nan")

    print(f"\nSeason {season} Results:")
    print(f"  Accuracy:    {accuracy:.1%} ({results['correct'].sum()}/{len(results)})")
    print(f"  Brier Score: {brier:.4f}")
    print(f"  ROC-AUC:     {roc_auc:.4f}")

    # Confidence breakdown
    high_conf = results[results["confidence"] >= 0.6]
    if len(high_conf) > 0:
        print(f"  High confidence (>=60%): {high_conf['correct'].mean():.1%} ({len(high_conf)} matches)")
    low_conf = results[results["confidence"] < 0.6]
    if len(low_conf) > 0:
        print(f"  Low confidence (<60%):  {low_conf['correct'].mean():.1%} ({len(low_conf)} matches)")

    return {
        "season": season,
        "accuracy": accuracy,
        "brier_score": brier,
        "roc_auc": roc_auc,
        "n_matches": len(results),
        "correct": results["correct"].sum(),
        "predictions": results,
    }


def backtest_multiple_seasons(seasons, matches_df, balls_df):
    """Backtest across multiple seasons."""
    all_results = []
    all_predictions = []

    for season in seasons:
        result = backtest_season(season, matches_df, balls_df)
        if result is not None:
            all_results.append(result)
            all_predictions.append(result["predictions"])

    if not all_results:
        print("No backtest results!")
        return None, None

    # Summary
    summary = pd.DataFrame([{
        "season": r["season"],
        "matches": r["n_matches"],
        "correct": r["correct"],
        "accuracy": r["accuracy"],
        "brier_score": r["brier_score"],
        "roc_auc": r["roc_auc"],
    } for r in all_results])

    all_preds = pd.concat(all_predictions, ignore_index=True)

    print(f"\n{'='*60}")
    print("OVERALL BACKTEST SUMMARY")
    print(f"{'='*60}")
    print(summary.to_string(index=False))
    print(f"\nOverall Accuracy: {all_preds['correct'].mean():.1%} ({all_preds['correct'].sum()}/{len(all_preds)})")

    team1_won = (all_preds["actual_winner"] == all_preds["team1"]).astype(int)
    print(f"Overall Brier:   {brier_score_loss(team1_won, all_preds['prob_team1']):.4f}")
    try:
        print(f"Overall ROC-AUC: {roc_auc_score(team1_won, all_preds['prob_team1']):.4f}")
    except ValueError:
        pass

    return summary, all_preds


def generate_report(summary, all_preds, output_dir=None):
    """Generate backtest performance report with charts."""
    if output_dir is None:
        output_dir = os.path.join(config.PROJECT_DIR, "reports")
    os.makedirs(output_dir, exist_ok=True)

    # Save predictions CSV
    all_preds.to_csv(os.path.join(output_dir, "backtest_predictions.csv"), index=False)
    summary.to_csv(os.path.join(output_dir, "backtest_summary.csv"), index=False)

    # Chart 1: Accuracy by season
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].bar(summary["season"].astype(str), summary["accuracy"], color="#2196F3")
    axes[0].axhline(y=0.5, color="red", linestyle="--", label="Random baseline")
    axes[0].set_title("Accuracy by Season")
    axes[0].set_ylabel("Accuracy")
    axes[0].set_ylim(0.3, 0.85)
    axes[0].legend()

    axes[1].bar(summary["season"].astype(str), summary["brier_score"], color="#FF9800")
    axes[1].axhline(y=0.25, color="red", linestyle="--", label="Random baseline")
    axes[1].set_title("Brier Score by Season (lower=better)")
    axes[1].set_ylabel("Brier Score")
    axes[1].legend()

    axes[2].bar(summary["season"].astype(str), summary["roc_auc"], color="#4CAF50")
    axes[2].axhline(y=0.5, color="red", linestyle="--", label="Random baseline")
    axes[2].set_title("ROC-AUC by Season")
    axes[2].set_ylabel("ROC-AUC")
    axes[2].set_ylim(0.3, 0.85)
    axes[2].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "backtest_metrics.png"), dpi=150)
    plt.close()

    # Chart 2: Calibration plot
    fig, ax = plt.subplots(figsize=(8, 6))
    bins = np.linspace(0, 1, 11)
    bin_centers = (bins[:-1] + bins[1:]) / 2
    team1_won = (all_preds["actual_winner"] == all_preds["team1"]).astype(int)

    bin_indices = np.digitize(all_preds["prob_team1"], bins) - 1
    bin_indices = np.clip(bin_indices, 0, len(bin_centers) - 1)

    actual_rates = []
    predicted_rates = []
    counts = []
    for i in range(len(bin_centers)):
        mask = bin_indices == i
        if mask.sum() > 0:
            actual_rates.append(team1_won[mask].mean())
            predicted_rates.append(all_preds["prob_team1"][mask].mean())
            counts.append(mask.sum())
        else:
            actual_rates.append(np.nan)
            predicted_rates.append(np.nan)
            counts.append(0)

    ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
    valid = [i for i in range(len(counts)) if counts[i] > 5]
    ax.plot(
        [predicted_rates[i] for i in valid],
        [actual_rates[i] for i in valid],
        "o-", color="#2196F3", label="Model"
    )
    ax.set_xlabel("Predicted Probability")
    ax.set_ylabel("Actual Win Rate")
    ax.set_title("Calibration Plot")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "calibration_plot.png"), dpi=150)
    plt.close()

    # Chart 3: Confidence vs accuracy
    fig, ax = plt.subplots(figsize=(8, 6))
    conf_bins = [(0.5, 0.55), (0.55, 0.6), (0.6, 0.65), (0.65, 0.7), (0.7, 0.75), (0.75, 1.0)]
    conf_labels = ["50-55%", "55-60%", "60-65%", "65-70%", "70-75%", "75%+"]
    conf_accs = []
    conf_counts = []
    for lo, hi in conf_bins:
        mask = (all_preds["confidence"] >= lo) & (all_preds["confidence"] < hi)
        if mask.sum() > 0:
            conf_accs.append(all_preds.loc[mask, "correct"].mean())
            conf_counts.append(mask.sum())
        else:
            conf_accs.append(0)
            conf_counts.append(0)

    bars = ax.bar(conf_labels, conf_accs, color="#4CAF50")
    for bar, count in zip(bars, conf_counts):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f"n={count}", ha="center", va="bottom", fontsize=9)
    ax.set_xlabel("Model Confidence")
    ax.set_ylabel("Accuracy")
    ax.set_title("Accuracy by Confidence Level")
    ax.set_ylim(0, 1)
    ax.axhline(y=0.5, color="red", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "confidence_accuracy.png"), dpi=150)
    plt.close()

    # Generate markdown report
    overall_acc = all_preds["correct"].mean()
    overall_brier = brier_score_loss(team1_won, all_preds["prob_team1"])
    try:
        overall_auc = roc_auc_score(team1_won, all_preds["prob_team1"])
    except ValueError:
        overall_auc = float("nan")

    report = f"""# IPL Match Prediction Model - Backtest Report

## Overview
Backtested across **{len(summary)} seasons** ({summary['season'].min()}-{summary['season'].max()}) with **{len(all_preds)} total matches**.

The model uses XGBoost with isotonic calibration, trained on historical data (2018+) and evaluated using walk-forward validation — each season is predicted using only data available before that season.

## Overall Performance

| Metric | Value |
|--------|-------|
| Accuracy | **{overall_acc:.1%}** ({all_preds['correct'].sum()}/{len(all_preds)}) |
| Brier Score | **{overall_brier:.4f}** (lower is better; random = 0.25) |
| ROC-AUC | **{overall_auc:.4f}** (higher is better; random = 0.50) |

## Season-by-Season Results

| Season | Matches | Correct | Accuracy | Brier Score | ROC-AUC |
|--------|---------|---------|----------|-------------|---------|
"""
    for _, row in summary.iterrows():
        report += f"| {int(row['season'])} | {int(row['matches'])} | {int(row['correct'])} | {row['accuracy']:.1%} | {row['brier_score']:.4f} | {row['roc_auc']:.4f} |\n"

    report += f"""
## Features Used (15 total)

| Feature | Description |
|---------|-------------|
| team1/2_form_5 | Win rate over last 5 matches |
| h2h_win_rate | Historical head-to-head record |
| h2h_matches | Number of prior H2H matches |
| team1/2_venue_wr | Win rate at the match venue |
| venue_bat_first_wr | Batting first win rate at venue |
| team1/2_season_wr | Current season win rate |
| team1/2_avg_bat_sr | Team batting strike rate (last 5 matches) |
| team1/2_avg_bowl_econ | Team bowling economy (last 5 matches) |
| team1/2_is_home | Home ground advantage |

## Model Details
- **Algorithm**: XGBoost + Isotonic Calibration
- **Training**: Walk-forward (train on all prior seasons, predict next season)
- **No toss data**: Predictions made 12 hours before match (toss hasn't happened)

## Charts

### Accuracy by Season
![Accuracy by Season](backtest_metrics.png)

### Calibration Plot
![Calibration](calibration_plot.png)

### Accuracy by Confidence Level
![Confidence vs Accuracy](confidence_accuracy.png)
"""

    with open(os.path.join(output_dir, "REPORT.md"), "w") as f:
        f.write(report)
    print(f"\nReport saved to {output_dir}/REPORT.md")

    return report


if __name__ == "__main__":
    matches_df = pd.read_parquet(os.path.join(config.DATA_PROCESSED, "matches.parquet"))
    balls_df = pd.read_parquet(os.path.join(config.DATA_PROCESSED, "balls.parquet"))

    # Backtest seasons 2019-2025 (trained on 2018+ each time)
    seasons = [2019, 2020, 2021, 2022, 2023, 2024, 2025]
    summary, all_preds = backtest_multiple_seasons(seasons, matches_df, balls_df)

    if summary is not None:
        generate_report(summary, all_preds)
