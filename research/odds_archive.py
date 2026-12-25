"""Experimental append-only snapshots of successful Odds API responses.
No network calls. Call immediately after each successful API response.
"""
import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

def archive_response(payload, observed_at, region, markets, root="odds_history"):
    if observed_at.tzinfo is None:
        raise ValueError("Timezone required")
    observed_at = observed_at.astimezone(timezone.utc)
    events = payload if isinstance(payload, list) else [payload]
    rows = []
    for event in events:
        start = datetime.fromisoformat(event["commence_time"].replace("Z", "+00:00"))
        if start <= observed_at:
            continue
        for book in event.get("bookmakers", []):
            for market in book.get("markets", []):
                for outcome in market.get("outcomes", []):
                    rows.append(dict(event_id=event["id"], home=event["home_team"],
                        away=event["away_team"], commence_time=start.isoformat(),
                        observed_at=observed_at.isoformat(), region=region,
                        bookmaker=book["key"], market=market["key"],
                        source_updated_at=market.get("last_update") or book.get("last_update"),
                        selection=outcome["name"], player=outcome.get("description"),
                        line=outcome.get("point"), price=outcome["price"],
                        seconds_to_start=(start-observed_at).total_seconds()))
    if not rows:
        return None
    directory = Path(root) / observed_at.strftime("%Y-%m-%d")
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / (observed_at.strftime("%H%M%S%f") + "-" + uuid4().hex + ".jsonl")
    with path.open("x", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    return path
