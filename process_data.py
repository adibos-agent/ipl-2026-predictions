"""Process raw Cricsheet CSVs into consolidated parquet files."""
import os
import glob
import pandas as pd
import config


def parse_info_csv(path):
    """Parse a Cricsheet _info.csv file into a dict."""
    info = {"match_id": os.path.basename(path).replace("_info.csv", "")}
    teams = []
    players = {}  # team -> [player names]

    with open(path, "r") as f:
        for line in f:
            parts = line.strip().split(",")
            if len(parts) < 3 or parts[0] != "info":
                continue
            key = parts[1].strip().strip('"')
            value = parts[2].strip().strip('"')

            if key == "player":
                # format: info,player,TeamName,PlayerName
                if len(parts) >= 4:
                    team_name = parts[2]
                    player_name = parts[3]
                    players.setdefault(team_name, []).append(player_name)
                continue
            if key == "team":
                teams.append(value)
            elif key == "season":
                info["season"] = value
            elif key == "date":
                if "date" not in info:
                    info["date"] = value
            elif key == "venue":
                info["venue"] = value
            elif key == "city":
                info["city"] = value
            elif key == "toss_winner":
                info["toss_winner"] = value
            elif key == "toss_decision":
                info["toss_decision"] = value
            elif key == "winner":
                info["winner"] = value
            elif key == "player_of_match":
                info["player_of_match"] = value
            elif key == "outcome" and value == "no result":
                info["no_result"] = True

    if len(teams) >= 2:
        info["team1"] = teams[0]
        info["team2"] = teams[1]
    if players:
        info["players"] = players

    return info


def build_matches_df():
    """Build consolidated matches DataFrame from all _info.csv files."""
    info_files = glob.glob(os.path.join(config.DATA_RAW, "*_info.csv"))
    print(f"Found {len(info_files)} match info files")

    records = []
    for path in info_files:
        try:
            info = parse_info_csv(path)
            if "team1" in info and "team2" in info:
                records.append(info)
        except Exception as e:
            print(f"Error parsing {path}: {e}")

    df = pd.DataFrame(records)
    df["date"] = pd.to_datetime(df["date"])
    df["season"] = df["season"].apply(lambda x: int(str(x).split("/")[0]))
    df["match_id"] = df["match_id"].astype(str)

    # Clean venue names (some have leading/trailing quotes from CSV parsing)
    if "venue" in df.columns:
        df["venue"] = df["venue"].str.strip().str.strip('"')
    if "city" in df.columns:
        df["city"] = df["city"].str.strip().str.strip('"')

    # Canonicalize team names
    for col in ["team1", "team2", "toss_winner", "winner"]:
        if col in df.columns:
            df[col] = df[col].apply(lambda x: config.TEAM_CANONICAL.get(x, x) if pd.notna(x) else x)

    # Drop no-result matches
    df = df[df.get("no_result", False) != True].copy()
    df.drop(columns=["no_result"], errors="ignore", inplace=True)

    df = df.sort_values("date").reset_index(drop=True)

    # Summary
    print(f"\nMatches per season:")
    print(df.groupby("season").size().to_string())
    print(f"\nTotal matches: {len(df)}")

    return df


def build_balls_df():
    """Build consolidated ball-by-ball DataFrame."""
    ball_files = [
        f for f in glob.glob(os.path.join(config.DATA_RAW, "*.csv"))
        if "_info" not in f and not f.endswith("_info.csv")
    ]
    # Filter out the zip and README
    ball_files = [f for f in ball_files if os.path.basename(f)[0].isdigit()]
    print(f"\nFound {len(ball_files)} ball-by-ball files")

    dfs = []
    for path in ball_files:
        try:
            df = pd.read_csv(path)
            if "match_id" not in df.columns:
                df["match_id"] = os.path.basename(path).replace(".csv", "")
            dfs.append(df)
        except Exception as e:
            print(f"Error reading {path}: {e}")

    balls = pd.concat(dfs, ignore_index=True)

    # Fix season column (some have "2020/21" format)
    if "season" in balls.columns:
        balls["season"] = balls["season"].apply(lambda x: int(str(x).split("/")[0]))

    # Ensure match_id is string for consistency
    if "match_id" in balls.columns:
        balls["match_id"] = balls["match_id"].astype(str)

    # Canonicalize team names
    for col in ["batting_team", "bowling_team"]:
        if col in balls.columns:
            balls[col] = balls[col].apply(lambda x: config.TEAM_CANONICAL.get(x, x) if pd.notna(x) else x)

    print(f"Total ball records: {len(balls)}")
    return balls


def save_processed(matches_df, balls_df):
    """Save to parquet."""
    matches_path = os.path.join(config.DATA_PROCESSED, "matches.parquet")
    balls_path = os.path.join(config.DATA_PROCESSED, "balls.parquet")

    matches_df.to_parquet(matches_path, index=False)
    balls_df.to_parquet(balls_path, index=False)
    print(f"\nSaved {matches_path} ({len(matches_df)} matches)")
    print(f"Saved {balls_path} ({len(balls_df)} balls)")


if __name__ == "__main__":
    matches_df = build_matches_df()
    balls_df = build_balls_df()
    save_processed(matches_df, balls_df)
