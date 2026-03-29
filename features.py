"""Feature engineering for IPL match prediction."""
import os
import numpy as np
import pandas as pd
import config


def team_recent_form(team, date, matches_df, window=config.FORM_WINDOW):
    """Win rate over last N matches for a team."""
    past = matches_df[
        (matches_df["date"] < date) &
        ((matches_df["team1"] == team) | (matches_df["team2"] == team))
    ].tail(window)
    if len(past) == 0:
        return 0.5  # no history, neutral
    wins = (past["winner"] == team).sum()
    return wins / len(past)


def head_to_head(team1, team2, date, matches_df):
    """Head-to-head win rate for team1 against team2."""
    past = matches_df[
        (matches_df["date"] < date) &
        (
            ((matches_df["team1"] == team1) & (matches_df["team2"] == team2)) |
            ((matches_df["team1"] == team2) & (matches_df["team2"] == team1))
        )
    ]
    n = len(past)
    if n == 0:
        return 0.5, 0
    wins = (past["winner"] == team1).sum()
    return wins / n, n


def venue_stats(team, venue, date, matches_df):
    """Team's win rate at a specific venue."""
    past = matches_df[
        (matches_df["date"] < date) &
        (matches_df["venue"] == venue) &
        ((matches_df["team1"] == team) | (matches_df["team2"] == team))
    ]
    if len(past) == 0:
        return 0.5, 0
    wins = (past["winner"] == team).sum()
    return wins / len(past), len(past)


def venue_bat_first_win_rate(venue, date, matches_df):
    """Percentage of matches won by team batting first at this venue."""
    past = matches_df[
        (matches_df["date"] < date) &
        (matches_df["venue"] == venue)
    ]
    if len(past) < 3:
        # Not enough data, return neutral
        return 0.5
    # Team batting first = toss winner who chose bat, or toss loser when toss winner chose field
    bat_first_wins = 0
    for _, row in past.iterrows():
        if pd.isna(row.get("toss_winner")) or pd.isna(row.get("toss_decision")):
            continue
        if row["toss_decision"] == "bat":
            batting_first = row["toss_winner"]
        else:
            batting_first = row["team1"] if row["toss_winner"] == row["team2"] else row["team2"]
        if row["winner"] == batting_first:
            bat_first_wins += 1
    return bat_first_wins / len(past) if len(past) > 0 else 0.5


def season_win_rate(team, date, matches_df):
    """Team's win rate in the current season so far."""
    year = date.year if hasattr(date, 'year') else pd.Timestamp(date).year
    season_matches = matches_df[
        (matches_df["date"] < date) &
        (matches_df["season"] == year) &
        ((matches_df["team1"] == team) | (matches_df["team2"] == team))
    ]
    if len(season_matches) == 0:
        # Fall back to previous season
        prev = matches_df[
            (matches_df["season"] == year - 1) &
            ((matches_df["team1"] == team) | (matches_df["team2"] == team))
        ]
        if len(prev) == 0:
            return 0.5, 0
        wins = (prev["winner"] == team).sum()
        return wins / len(prev), len(prev)
    wins = (season_matches["winner"] == team).sum()
    return wins / len(season_matches), len(season_matches)


def is_home(team, venue):
    """Check if the venue is a home ground for the team."""
    home_venues = config.HOME_VENUES.get(team, [])
    return 1 if venue in home_venues else 0


def team_batting_stats(team, date, balls_df, matches_df, last_n=5):
    """Average batting strike rate for the team over last N matches."""
    past_matches = matches_df[
        (matches_df["date"] < date) &
        ((matches_df["team1"] == team) | (matches_df["team2"] == team))
    ].tail(last_n)

    if len(past_matches) == 0:
        return 130.0  # league average T20 SR

    match_ids = set(past_matches["match_id"].astype(str).values)
    team_batting = balls_df[
        (balls_df["match_id"].astype(str).isin(match_ids)) &
        (balls_df["batting_team"] == team)
    ]

    if len(team_batting) == 0:
        return 130.0

    total_runs = team_batting["runs_off_bat"].sum() + team_batting["extras"].sum()
    total_balls = len(team_batting) - team_batting["wides"].fillna(0).gt(0).sum()
    if total_balls == 0:
        return 130.0

    return (total_runs / total_balls) * 100


def team_bowling_stats(team, date, balls_df, matches_df, last_n=5):
    """Average bowling economy for the team over last N matches."""
    past_matches = matches_df[
        (matches_df["date"] < date) &
        ((matches_df["team1"] == team) | (matches_df["team2"] == team))
    ].tail(last_n)

    if len(past_matches) == 0:
        return 8.0  # league average economy

    match_ids = set(past_matches["match_id"].astype(str).values)
    team_bowling = balls_df[
        (balls_df["match_id"].astype(str).isin(match_ids)) &
        (balls_df["bowling_team"] == team)
    ]

    if len(team_bowling) == 0:
        return 8.0

    total_runs = team_bowling["runs_off_bat"].sum() + team_bowling["extras"].sum()
    total_balls = len(team_bowling) - team_bowling["wides"].fillna(0).gt(0).sum()
    if total_balls == 0:
        return 8.0

    overs = total_balls / 6
    return total_runs / overs if overs > 0 else 8.0


def win_streak(team, date, matches_df):
    """Current win/loss streak. Positive = wins, negative = losses."""
    past = matches_df[
        (matches_df["date"] < date) &
        ((matches_df["team1"] == team) | (matches_df["team2"] == team))
    ].tail(10)
    if len(past) == 0:
        return 0
    streak = 0
    for _, match in past.iloc[::-1].iterrows():
        won = match["winner"] == team
        if streak == 0:
            streak = 1 if won else -1
        elif (won and streak > 0) or (not won and streak < 0):
            streak += 1 if won else -1
        else:
            break
    return streak


def compute_elo_ratings(matches_df, k=20, initial=1500):
    """Compute Elo ratings for all teams up to each match date.
    Returns a dict mapping match_id -> (team1_elo, team2_elo) before the match."""
    ratings = {}  # team -> current elo
    match_elos = {}  # match_id -> (team1_elo, team2_elo)

    for _, match in matches_df.sort_values("date").iterrows():
        team1, team2 = match["team1"], match["team2"]
        r1 = ratings.get(team1, initial)
        r2 = ratings.get(team2, initial)
        match_elos[match["match_id"]] = (r1, r2)

        if pd.isna(match.get("winner")):
            continue

        # Expected scores
        e1 = 1 / (1 + 10 ** ((r2 - r1) / 400))
        e2 = 1 - e1

        # Actual scores
        s1 = 1 if match["winner"] == team1 else 0
        s2 = 1 - s1

        # Update ratings
        ratings[team1] = r1 + k * (s1 - e1)
        ratings[team2] = r2 + k * (s2 - e2)

    return match_elos, ratings


def build_feature_row(match_row, matches_df, balls_df, elo_lookup=None):
    """Build a single feature dict for a match."""
    team1 = match_row["team1"]
    team2 = match_row["team2"]
    venue = match_row["venue"]
    date = match_row["date"]

    h2h_wr, h2h_n = head_to_head(team1, team2, date, matches_df)
    t1_venue_wr, _ = venue_stats(team1, venue, date, matches_df)
    t2_venue_wr, _ = venue_stats(team2, venue, date, matches_df)
    t1_season_wr, _ = season_win_rate(team1, date, matches_df)
    t2_season_wr, _ = season_win_rate(team2, date, matches_df)

    # Elo ratings
    if elo_lookup and match_row.get("match_id") in elo_lookup:
        t1_elo, t2_elo = elo_lookup[match_row["match_id"]]
    else:
        t1_elo, t2_elo = 1500, 1500

    return {
        "elo_diff": t1_elo - t2_elo,
        "team1_form_5": team_recent_form(team1, date, matches_df),
        "team2_form_5": team_recent_form(team2, date, matches_df),
        "form_diff": team_recent_form(team1, date, matches_df) - team_recent_form(team2, date, matches_df),
        "h2h_win_rate": h2h_wr,
        "h2h_matches": min(h2h_n, 30),  # cap to avoid scale issues
        "team1_venue_wr": t1_venue_wr,
        "team2_venue_wr": t2_venue_wr,
        "venue_bat_first_wr": venue_bat_first_win_rate(venue, date, matches_df),
        "team1_season_wr": t1_season_wr,
        "team2_season_wr": t2_season_wr,
        "season_wr_diff": t1_season_wr - t2_season_wr,
        "team1_avg_bat_sr": team_batting_stats(team1, date, balls_df, matches_df),
        "team2_avg_bat_sr": team_batting_stats(team2, date, balls_df, matches_df),
        "team1_avg_bowl_econ": team_bowling_stats(team1, date, balls_df, matches_df),
        "team2_avg_bowl_econ": team_bowling_stats(team2, date, balls_df, matches_df),
        "bat_sr_diff": team_batting_stats(team1, date, balls_df, matches_df) - team_batting_stats(team2, date, balls_df, matches_df),
        "bowl_econ_diff": team_bowling_stats(team2, date, balls_df, matches_df) - team_bowling_stats(team1, date, balls_df, matches_df),  # reversed: lower econ is better
        "team1_is_home": is_home(team1, venue),
        "team2_is_home": is_home(team2, venue),
        "team1_streak": win_streak(team1, date, matches_df),
        "team2_streak": win_streak(team2, date, matches_df),
    }


def build_feature_matrix(matches_df, balls_df, min_season=config.SEASONS_CUTOFF, max_season=None):
    """Build feature matrix for all matches in the given season range."""
    # Pre-compute Elo ratings for all matches
    elo_lookup, _ = compute_elo_ratings(matches_df)

    mask = matches_df["season"] >= min_season
    if max_season is not None:
        mask = mask & (matches_df["season"] <= max_season)
    subset = matches_df[mask].copy()

    print(f"Building features for {len(subset)} matches (seasons {min_season}-{max_season or 'latest'})...")

    rows = []
    for i, (_, match) in enumerate(subset.iterrows()):
        if pd.isna(match.get("winner")):
            continue
        features = build_feature_row(match, matches_df, balls_df, elo_lookup=elo_lookup)
        features["match_id"] = match["match_id"]
        features["date"] = match["date"]
        features["season"] = match["season"]
        features["team1"] = match["team1"]
        features["team2"] = match["team2"]
        features["team1_won"] = 1 if match["winner"] == match["team1"] else 0
        rows.append(features)

        if (i + 1) % 50 == 0:
            print(f"  Processed {i + 1}/{len(subset)} matches...")

    df = pd.DataFrame(rows)
    print(f"Feature matrix: {df.shape}")
    return df


FEATURE_COLS = [
    "elo_diff",
    "team1_form_5", "team2_form_5", "form_diff",
    "h2h_win_rate", "h2h_matches",
    "team1_venue_wr", "team2_venue_wr",
    "venue_bat_first_wr",
    "team1_season_wr", "team2_season_wr", "season_wr_diff",
    "team1_avg_bat_sr", "team2_avg_bat_sr", "bat_sr_diff",
    "team1_avg_bowl_econ", "team2_avg_bowl_econ", "bowl_econ_diff",
    "team1_is_home", "team2_is_home",
    "team1_streak", "team2_streak",
]


if __name__ == "__main__":
    matches_df = pd.read_parquet(os.path.join(config.DATA_PROCESSED, "matches.parquet"))
    balls_df = pd.read_parquet(os.path.join(config.DATA_PROCESSED, "balls.parquet"))
    feature_df = build_feature_matrix(matches_df, balls_df)
    feature_df.to_csv(os.path.join(config.DATA_PROCESSED, "features.csv"), index=False)
    print("Saved features.csv")
