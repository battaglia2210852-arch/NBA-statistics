"""Append-only pregame odds archive. No network calls, no credentials stored."""
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4


def utc(value):
    dt = datetime.fromisoformat(value.replace("Z", "+00:00")) if isinstance(value, str) else value
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise ValueError("Timezone required")
    return dt.astimezone(timezone.utc)


def archive_response(payload, observed_at, region, markets, root="odds_history"):
    observed_at = utc(observed_at)
    events = payload if isinstance(payload, list) else [payload]
    requested = set(markets.split(","))
    rows = []
    for event in events:
        start = utc(event["commence_time"])
        if start <= observed_at:
            continue
        for book in event.get("bookmakers", []):
            for market in book.get("markets", []):
                if market["key"] not in requested:
                    continue
                for outcome in market.get("outcomes", []):
                    price, line = outcome.get("price"), outcome.get("point")
                    if not isinstance(price, (int, float)) or not math.isfinite(price) or price <= 1:
                        continue
                    if line is not None and (not isinstance(line, (int, float)) or not math.isfinite(line)):
                        continue
                    rows.append(dict(event_id=event["id"], home=event["home_team"],
                        away=event["away_team"], commence_time=start.isoformat(),
                        observed_at=observed_at.isoformat(), region=region,
                        bookmaker=book["key"], market=market["key"],
                        source_updated_at=market.get("last_update") or book.get("last_update"),
                        selection=outcome["name"], player=outcome.get("description"),
                        line=line, price=price,
                        seconds_to_start=(start-observed_at).total_seconds()))
    if not rows:
        return None
    directory = Path(root) / observed_at.strftime("%Y-%m-%d")
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / (observed_at.strftime("%H%M%S%f") + "-" + uuid4().hex + ".jsonl")
    temp = path.with_suffix(".tmp")
    try:
        with temp.open("x", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
    return path
