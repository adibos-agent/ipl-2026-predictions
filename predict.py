"""Daily prediction service for IPL 2026 matches."""
import os
import sys
import logging
from datetime import datetime, timedelta
import joblib
import numpy as np
import pandas as pd
import config
from features import build_feature_row, compute_elo_ratings, FEATURE_COLS
from kalshi import get_match_kalshi_odds
from notify import format_prediction, send_discord
from fetch_data import download_cricsheet, extract_cricsheet
from process_data import build_matches_df, build_balls_df, save_processed
from train import train_model
from features import build_feature_matrix

logging.basicConfig(
    filename=os.path.join(config.LOGS_DIR, "daily.log"),
    level=logging.INFO,
    format="%(asctime)s %(message)s",
)
log = logging.getLogger(__name__)


def refresh_data():
    """Download latest data and reprocess."""
    downloaded = download_cricsheet()
    if downloaded:
        extract_cricsheet()
        matches_df = build_matches_df()
        balls_df = build_balls_df()
        save_processed(matches_df, balls_df)
        return True
    return False


def maybe_retrain(matches_df, balls_df):
    """Retrain model if enough new matches since last training."""
    model_path = os.path.join(config.MODELS_DIR, "model.joblib")
    retrain_marker = os.path.join(config.MODELS_DIR, "last_train_count.txt")

    total_matches = len(matches_df)
    last_count = 0
    if os.path.exists(retrain_marker):
        with open(retrain_marker) as f:
            last_count = int(f.read().strip())

    if total_matches - last_count >= config.RETRAIN_EVERY_N_MATCHES or not os.path.exists(model_path):
        log.info(f"Retraining model ({total_matches - last_count} new matches)")
        feature_df = build_feature_matrix(matches_df, balls_df, min_season=config.SEASONS_CUTOFF)
        train_model(feature_df, model_path)
        with open(retrain_marker, "w") as f:
            f.write(str(total_matches))
        return True
    return False


def get_upcoming_matches(hours_ahead=24):
    """Find matches starting within the next hours_ahead hours."""
    if not os.path.exists(config.SCHEDULE_FILE):
        log.warning("No schedule file found")
        return pd.DataFrame()

    schedule = pd.read_csv(config.SCHEDULE_FILE)

    # Schedule times are in IST (UTC+5:30). Convert to UTC for proper comparison.
    from zoneinfo import ZoneInfo
    ist = ZoneInfo("Asia/Kolkata")
    utc = ZoneInfo("UTC")

    schedule["datetime_ist"] = pd.to_datetime(schedule["date"] + " " + schedule["time_ist"])
    schedule["datetime_utc"] = schedule["datetime_ist"].apply(
        lambda dt: dt.replace(tzinfo=ist).astimezone(utc)
    )

    now_utc = datetime.now(utc)
    upcoming = schedule[
        (schedule["datetime_utc"] > now_utc) &
        (schedule["datetime_utc"] <= now_utc + timedelta(hours=hours_ahead))
    ]
    return upcoming


def already_predicted(match_id):
    """Check if we already predicted this match."""
    pred_log = os.path.join(config.LOGS_DIR, "predictions.csv")
    if not os.path.exists(pred_log):
        return False
    preds = pd.read_csv(pred_log)
    return match_id in preds["match_id"].values


def log_prediction(pred, match_info):
    """Log prediction to CSV."""
    pred_log = os.path.join(config.LOGS_DIR, "predictions.csv")
    row = {
        "timestamp": datetime.now().isoformat(),
        "match_id": match_info.get("match_id", f"{pred['team1']}_vs_{pred['team2']}"),
        "date": match_info.get("date", ""),
        "team1": pred["team1"],
        "team2": pred["team2"],
        "predicted_winner": pred["predicted_winner"],
        "team1_prob": f"{pred['team1_prob']:.4f}",
        "team2_prob": f"{pred['team2_prob']:.4f}",
        "model_team1_prob": f"{pred.get('model_team1_prob', 0):.4f}",
        "kalshi_team1_prob": f"{pred['kalshi_team1_prob']:.4f}" if pred.get("kalshi_team1_prob") is not None else "",
    }
    df = pd.DataFrame([row])
    if os.path.exists(pred_log):
        df.to_csv(pred_log, mode="a", header=False, index=False)
    else:
        df.to_csv(pred_log, index=False)


def predict_match(team1, team2, venue, date, model, matches_df, balls_df, elo_lookup):
    """Generate prediction blending our model with Kalshi market odds."""
    match_row = {
        "team1": team1,
        "team2": team2,
        "venue": venue,
        "date": pd.Timestamp(date),
        "match_id": f"{team1}_vs_{team2}_{date}",
    }

    # Our model prediction
    features = build_feature_row(match_row, matches_df, balls_df, elo_lookup=elo_lookup)
    X = np.array([[features[col] for col in FEATURE_COLS]])
    prob = model.predict_proba(X)[0]
    model_t1_prob = prob[1]

    # Kalshi market odds
    kalshi_t1_prob = None
    kalshi_data = None
    try:
        kalshi_odds = get_match_kalshi_odds(team1, team2, date)
        if kalshi_odds:
            prices = kalshi_odds["prices"]
            # Use last_price if active, previous_price for pre-match snapshot
            t1_price = prices.get(team1, {})
            t2_price = prices.get(team2, {})
            # Prefer last_price (current), fall back to previous_price
            t1_p = t1_price.get("last_price", 0) or t1_price.get("previous_price", 0)
            t2_p = t2_price.get("last_price", 0) or t2_price.get("previous_price", 0)
            if t1_p + t2_p > 0:
                # Normalize (Kalshi prices may not sum to 1.0 exactly)
                total = t1_p + t2_p
                kalshi_t1_prob = t1_p / total
                kalshi_data = {
                    "event_ticker": kalshi_odds["event_ticker"],
                    "team1_price": t1_p,
                    "team2_price": t2_p,
                }
                log.info(f"Kalshi odds: {team1}={t1_p:.0%}, {team2}={t2_p:.0%}")
    except Exception as e:
        log.warning(f"Kalshi fetch failed: {e}")

    # Blend: 70% Kalshi (market wisdom), 30% our model
    if kalshi_t1_prob is not None:
        blended_t1 = 0.7 * kalshi_t1_prob + 0.3 * model_t1_prob
    else:
        blended_t1 = model_t1_prob

    blended_t2 = 1 - blended_t1

    return {
        "team1": team1,
        "team2": team2,
        "team1_prob": blended_t1,
        "team2_prob": blended_t2,
        "predicted_winner": team1 if blended_t1 > 0.5 else team2,
        "model_team1_prob": model_t1_prob,
        "kalshi_team1_prob": kalshi_t1_prob,
        "kalshi_data": kalshi_data,
    }


def main():
    log.info("=== Daily prediction run started ===")

    # Refresh data
    try:
        refresh_data()
    except Exception as e:
        log.warning(f"Data refresh failed (using cached): {e}")

    # Load data
    matches_df = pd.read_parquet(os.path.join(config.DATA_PROCESSED, "matches.parquet"))
    balls_df = pd.read_parquet(os.path.join(config.DATA_PROCESSED, "balls.parquet"))

    # Maybe retrain
    maybe_retrain(matches_df, balls_df)

    # Load model
    model_path = os.path.join(config.MODELS_DIR, "model.joblib")
    if not os.path.exists(model_path):
        log.error("No model found. Run train.py first.")
        sys.exit(1)
    model = joblib.load(model_path)

    # Compute Elo
    elo_lookup, _ = compute_elo_ratings(matches_df)

    # Get upcoming matches
    upcoming = get_upcoming_matches(hours_ahead=24)
    if len(upcoming) == 0:
        log.info("No upcoming matches in the next 24 hours.")
        return

    log.info(f"Found {len(upcoming)} upcoming match(es)")

    for _, match in upcoming.iterrows():
        match_id = f"{match['team1']}_vs_{match['team2']}_{match['date']}"
        if already_predicted(match_id):
            log.info(f"Already predicted: {match_id}")
            continue

        pred = predict_match(
            team1=match["team1"],
            team2=match["team2"],
            venue=match["venue"],
            date=match["date"],
            model=model,
            matches_df=matches_df,
            balls_df=balls_df,
            elo_lookup=elo_lookup,
        )

        # Send Discord notification
        msg = format_prediction(pred)
        success = send_discord(msg)
        if success:
            log.info(f"Prediction sent: {pred['predicted_winner']} ({max(pred['team1_prob'], pred['team2_prob']):.0%})")
        else:
            log.error(f"Failed to send prediction for {match_id}")

        # Log prediction
        log_prediction(pred, {"match_id": match_id, "date": match["date"]})

    log.info("=== Daily prediction run completed ===")


if __name__ == "__main__":
    main()
