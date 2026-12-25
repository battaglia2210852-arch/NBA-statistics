"""Descriptive pregame price movement, not a profit or betting-return model."""
import argparse
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from zoneinfo import ZoneInfo
from research.odds_archive import utc

ROME = ZoneInfo("Europe/Rome")
CLOCK = ("00-06", "06-12", "12-18", "18-24")
LEAD = ("0-1h", "1-3h", "3-6h", "6-12h", "12-24h", "24h+")


def contract(row):
    # Event / market / region is the snapshot family. The remainder is the exact bet.
    return (row["event_id"], row["region"], row["market"], row["bookmaker"],
            row.get("player"), row["selection"], row.get("line"))


def clock_bucket(t):
    return CLOCK[t.astimezone(ROME).hour // 6]


def lead_bucket(seconds):
    return LEAD[sum(seconds >= v*3600 for v in (1, 3, 6, 12, 24))]


def report(rows, now=None, close_minutes=60, legacy=False):
    """Use last observation per contract/bucket and the final event-market snapshot.
    Only completed-start events; prospective rows must have consistent start times.
    Missing/changed lines and bookmakers in the final snapshot do not match.
    Legacy mode uses final recorded quote and no claimed proximity to tipoff.
    Each event has equal weight in the reported mean (within each market/bucket).
    """
    now = utc(now or datetime.now(timezone.utc))
    by_family = defaultdict(lambda: defaultdict(dict))
    starts = defaultdict(set)
    for row in rows:
        obs = utc(row["observed_at"])
        key = contract(row)
        family = key[:3]
        if not legacy:
            start = utc(row["commence_time"])
            if not obs < start <= now:
                continue
            starts[family].add(start)
        if obs > now or row["price"] <= 1:
            continue
        by_family[family][obs][key] = row["price"]
    coverage = defaultdict(lambda: {"families": 0, "near_final": 0, "with_pairs": 0})
    totals = defaultdict(list)
    eligible = defaultdict(int)
    for family, snapshots in by_family.items():
        market = family[2]
        cov = coverage[market]
        cov["families"] += 1
        final_time = max(snapshots)
        if legacy:
            start = None
        else:
            if len(starts[family]) != 1:
                continue
            start = next(iter(starts[family]))
            if (start - final_time).total_seconds() > close_minutes*60:
                continue
        cov["near_final"] += 1
        final = snapshots[final_time]
        candidates = {}
        for obs, prices in sorted(snapshots.items()):
            if obs >= final_time:
                continue
            buckets = [("italy_clock", clock_bucket(obs))]
            if start:
                buckets.append(("time_to_start", lead_bucket((start-obs).total_seconds())))
            for key, price in prices.items():
                for kind, bucket in buckets:
                    # Chronologically last observed quote in bucket, not best hindsight price.
                    candidates[(kind, bucket, key)] = (obs, price)
        # Exclude quotes whose bucket contains the final benchmark; otherwise
        # a bucket with last quote equal to benchmark would be mechanically biased.
        pairs = 0
        for (kind, bucket, key), (obs, price) in candidates.items():
            final_bucket = clock_bucket(final_time) if kind == "italy_clock" else lead_bucket((start-final_time).total_seconds())
            # For clock buckets recurring on earlier days, retain prior-day observations.
            if bucket == final_bucket and (kind != "italy_clock" or obs.astimezone(ROME).date() == final_time.astimezone(ROME).date()):
                continue
            eligible[(kind, bucket, market)] += 1
            if key not in final:
                continue
            pairs += 1
            totals[(kind, bucket, market)].append((family[0], price/final[key]-1))
        cov["with_pairs"] += bool(pairs)
    out = []
    for (kind, bucket, market), num_eligible in sorted(eligible.items()):
        pairs = totals[(kind, bucket, market)]
        if not pairs:
            continue
        events = defaultdict(list)
        for event, val in pairs:
            events[event].append(val)
        event_means = [mean(v) for v in events.values()]
        out.append(dict(kind=kind, bucket=bucket, market=market,
                        events=len(events), pairs=len(pairs), eligible_pairs=num_eligible,
                        matched_pct=round(100*len(pairs)/num_eligible, 2),
                        mean_event_price_clv_pct=round(100*mean(event_means), 4),
                        positive_event_pct=round(100*mean(v>0 for v in event_means), 2),
                        status="exploratory" if len(events)<100 else "requires_out_of_sample_validation"))
    return dict(benchmark="last recorded pregame quote; proximity unknown" if legacy else
                f"last observed market snapshot within {close_minutes} min before scheduled start; not official closing",
                date_basis="Europe/Rome", coverage=dict(coverage), results=out)


def load_rows(root):
    for path in sorted(Path(root).glob("*/*.jsonl")):
        with path.open(encoding="utf-8") as f:
            for line in f:
                yield json.loads(line)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="odds_history")
    parser.add_argument("--output", default="odds_history_report.json")
    args = parser.parse_args()
    result = report(load_rows(args.root))
    path = Path(args.output)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(result, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    temp.replace(path)
    print("Odds report:", len(result["results"]), "market/time groups")


if __name__ == "__main__":
    main()
