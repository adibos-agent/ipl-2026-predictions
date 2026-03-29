"""Kalshi prediction market integration for IPL matches."""
import re
import requests
from datetime import datetime

KALSHI_BASE = "https://api.elections.kalshi.com/trade-api/v2"
SERIES_TICKER = "KXIPLGAME"

# Map Kalshi team abbreviations to Cricsheet full names
KALSHI_TEAM_MAP = {
    "MI": "Mumbai Indians",
    "CSK": "Chennai Super Kings",
    "RCB": "Royal Challengers Bengaluru",
    "KKR": "Kolkata Knight Riders",
    "SRH": "Sunrisers Hyderabad",
    "DC": "Delhi Capitals",
    "RR": "Rajasthan Royals",
    "GT": "Gujarat Titans",
    "LSG": "Lucknow Super Giants",
    "PBKS": "Punjab Kings",
}

# Reverse map
TEAM_TO_KALSHI = {v: k for k, v in KALSHI_TEAM_MAP.items()}


def get_all_ipl_events():
    """Get all IPL match events from Kalshi."""
    resp = requests.get(
        f"{KALSHI_BASE}/events",
        params={"series_ticker": SERIES_TICKER, "limit": 200},
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json().get("events", [])


def get_market_prices(event_ticker):
    """Get market prices for a specific match event."""
    resp = requests.get(
        f"{KALSHI_BASE}/markets",
        params={"event_ticker": event_ticker},
        timeout=30,
    )
    resp.raise_for_status()
    markets = resp.json().get("markets", [])

    result = {}
    for m in markets:
        team_abbr = m["ticker"].split("-")[-1]
        team_name = KALSHI_TEAM_MAP.get(team_abbr, team_abbr)

        result[team_name] = {
            "ticker": m["ticker"],
            "last_price": float(m.get("last_price_dollars", 0)),
            "yes_bid": float(m.get("yes_bid_dollars", 0)),
            "yes_ask": float(m.get("yes_ask_dollars", 0)),
            "previous_price": float(m.get("previous_price_dollars", 0)),
            "volume": float(m.get("volume_fp", 0)),
            "status": m.get("status", ""),
            "result": m.get("result", ""),
        }
    return result


def get_match_kalshi_odds(team1, team2, match_date):
    """Get Kalshi odds for a specific match.
    Returns dict with team probabilities or None if not found."""
    # Build likely event ticker patterns
    date = match_date if isinstance(match_date, datetime) else datetime.strptime(str(match_date)[:10], "%Y-%m-%d")
    month_abbr = date.strftime("%b").upper()[:3]
    day = date.strftime("%d").lstrip("0").zfill(2)
    year_short = date.strftime("%y")

    t1_abbr = TEAM_TO_KALSHI.get(team1, "")
    t2_abbr = TEAM_TO_KALSHI.get(team2, "")

    if not t1_abbr or not t2_abbr:
        return None

    # Kalshi uses various orderings, try both
    candidates = [
        f"KXIPLGAME-{year_short}{month_abbr}{day}{t1_abbr}{t2_abbr}",
        f"KXIPLGAME-{year_short}{month_abbr}{day}{t2_abbr}{t1_abbr}",
    ]

    for event_ticker in candidates:
        try:
            prices = get_market_prices(event_ticker)
            if prices:
                return {
                    "event_ticker": event_ticker,
                    "prices": prices,
                }
        except Exception:
            continue

    return None


def get_all_resolved_matches():
    """Get all resolved IPL match markets with their outcomes and pre-match odds."""
    events = get_all_ipl_events()
    resolved = []

    for event in events:
        event_ticker = event["event_ticker"]
        try:
            prices = get_market_prices(event_ticker)
        except Exception:
            continue

        # Check if finalized
        statuses = [p["status"] for p in prices.values()]
        if "finalized" not in statuses:
            continue

        # Parse teams and date from ticker
        # Format: KXIPLGAME-26MAR28SRHRCB
        match = re.match(r"KXIPLGAME-(\d{2})(\w{3})(\d{2})(\w+)", event_ticker)
        if not match:
            continue

        year, month, day = match.group(1), match.group(2), match.group(3)

        # Find winner and pre-match odds
        winner = None
        team_probs = {}
        for team_name, data in prices.items():
            team_probs[team_name] = data["previous_price"]
            if data["result"] == "yes":
                winner = team_name

        if winner and team_probs:
            resolved.append({
                "event_ticker": event_ticker,
                "title": event.get("title", ""),
                "sub_title": event.get("sub_title", ""),
                "winner": winner,
                "team_probs": team_probs,
            })

    return resolved


if __name__ == "__main__":
    print("=== All IPL Match Events ===")
    events = get_all_ipl_events()
    for e in events:
        print(f"  {e['event_ticker']}: {e.get('title', '')} ({e.get('sub_title', '')})")

    print(f"\n=== Market Prices for Upcoming/Recent Matches ===")
    for e in events:
        prices = get_market_prices(e["event_ticker"])
        status = list(prices.values())[0]["status"] if prices else "unknown"
        print(f"\n{e.get('title', '')} [{status}]")
        for team, data in prices.items():
            marker = " <-- WINNER" if data["result"] == "yes" else ""
            print(f"  {team}: pre-match={data['previous_price']:.0%}, last={data['last_price']:.0%}, vol={data['volume']:,.0f}{marker}")

    print(f"\n=== Cross-Verification: Resolved Matches ===")
    resolved = get_all_resolved_matches()
    kalshi_correct = 0
    for m in resolved:
        probs = m["team_probs"]
        kalshi_pick = max(probs, key=probs.get)
        correct = kalshi_pick == m["winner"]
        kalshi_correct += correct
        mark = "Y" if correct else "N"
        print(f"  [{mark}] {m['title']}: Kalshi favored {kalshi_pick} ({probs[kalshi_pick]:.0%}), winner={m['winner']}")

    if resolved:
        print(f"\nKalshi accuracy: {kalshi_correct}/{len(resolved)} ({kalshi_correct/len(resolved):.0%})")
