"""Send Discord notifications with match predictions."""
import subprocess
import config


def format_prediction(pred):
    """Format a prediction dict into a Discord message."""
    winner = pred["predicted_winner"]
    loser = pred["team1"] if winner == pred["team2"] else pred["team2"]
    confidence = max(pred["team1_prob"], pred["team2_prob"]) * 100

    abbrev = config.TEAM_ABBREV
    winner_abbr = abbrev.get(winner, winner)
    loser_abbr = abbrev.get(loser, loser)

    msg = (
        f"IPL 2026 Prediction | {pred['team1']} vs {pred['team2']}\n"
        f"Predicted Winner: {winner} ({winner_abbr}) - {confidence:.0f}% confidence\n"
        f"Win probability: {winner_abbr} {max(pred['team1_prob'], pred['team2_prob']):.0%} - "
        f"{loser_abbr} {min(pred['team1_prob'], pred['team2_prob']):.0%}"
    )
    return msg


def send_discord(message):
    """Send message via Discord bot script."""
    # Sanitize for shell/JSON safety
    safe_msg = message.replace('"', "'").replace("\\", "").replace("\n", " | ")
    result = subprocess.run(
        [config.DISCORD_SCRIPT, safe_msg],
        capture_output=True, text=True
    )
    if result.returncode != 0:
        print(f"Discord send failed: {result.stderr}")
        return False
    print(f"Discord message sent: {safe_msg[:80]}...")
    return True


if __name__ == "__main__":
    # Test with a sample prediction
    test_pred = {
        "team1": "Royal Challengers Bengaluru",
        "team2": "Sunrisers Hyderabad",
        "team1_prob": 0.62,
        "team2_prob": 0.38,
        "predicted_winner": "Royal Challengers Bengaluru",
    }
    msg = format_prediction(test_pred)
    print(msg)
    print("\nSending to Discord...")
    send_discord(msg)
