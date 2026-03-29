"""Train IPL match prediction model.

Uses a hybrid approach:
1. Elo ratings as the foundation (team strength tracking)
2. Adjustments for home advantage, venue, and recent form
3. Logistic regression to learn optimal weights for combining signals
"""
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, brier_score_loss, roc_auc_score, log_loss,
)
import config
from features import build_feature_matrix, FEATURE_COLS


def train_model(feature_df, model_path=None):
    """Train model. Returns model and metrics."""
    X = feature_df[FEATURE_COLS].values
    y = feature_df["team1_won"].values

    # LR with moderate regularization
    # T20 cricket is inherently noisy — keep model simple to avoid overfitting
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("lr", LogisticRegression(C=1.0, max_iter=1000, random_state=42))
    ])
    model.fit(X, y)

    # Training metrics
    y_prob = model.predict_proba(X)[:, 1]
    y_pred = (y_prob > 0.5).astype(int)

    metrics = {
        "accuracy": accuracy_score(y, y_pred),
        "brier_score": brier_score_loss(y, y_prob),
        "roc_auc": roc_auc_score(y, y_prob),
        "log_loss": log_loss(y, y_prob),
    }

    print(f"Training metrics:")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")

    # Top coefficients
    lr = model.named_steps["lr"]
    print(f"\nTop coefficients:")
    coefs = sorted(zip(FEATURE_COLS, lr.coef_[0]), key=lambda x: -abs(x[1]))
    for name, coef in coefs[:10]:
        print(f"  {name}: {coef:+.4f}")

    if model_path is None:
        model_path = os.path.join(config.MODELS_DIR, "model.joblib")
    joblib.dump(model, model_path)
    print(f"\nModel saved to {model_path}")

    return model, metrics


if __name__ == "__main__":
    matches_df = pd.read_parquet(os.path.join(config.DATA_PROCESSED, "matches.parquet"))
    balls_df = pd.read_parquet(os.path.join(config.DATA_PROCESSED, "balls.parquet"))

    feature_df = build_feature_matrix(matches_df, balls_df, min_season=config.SEASONS_CUTOFF, max_season=2025)
    model, metrics = train_model(feature_df)
