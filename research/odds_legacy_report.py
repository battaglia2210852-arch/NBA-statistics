"""Reconstruct dated h2h/totals only from archived Git quote.json versions.
Input JSONL: {game,id,t,lib}, exported from historical commits. No fabricated tipoff.
Deduplicates by event/timestamp; the benchmark is NOT a verified closing line.
"""
import argparse
import json
import subprocess
from pathlib import Path
from research.odds_time_report import report


def legacy_rows(snapshots):
    unique = {(s["id"], s["t"]): s for s in snapshots}
    for s in unique.values():
        for book in s["lib"]:
            if not book.get("k"):
                continue
            for market, line, sides in (
                ("h2h", None, (("home", "qh"), ("away", "qa"))),
                ("totals", book.get("l"), (("Over", "qo"), ("Under", "qu"))),
            ):
                if market == "totals" and line is None:
                    continue
                for side, field in sides:
                    price = book.get(field)
                    if isinstance(price, (float, int)) and price > 1:
                        yield dict(event_id=s["id"], observed_at=s["t"], region="eu",
                                   market=market, bookmaker=book["k"], player=None,
                                   selection=side, line=line, price=price)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", help="Exported JSONL or source manifest JSON")
    parser.add_argument("--git-sources", action="store_true", help="Read original quote.json from local Git history")
    parser.add_argument("--output", default="legacy_report.json")
    args = parser.parse_args()
    if args.git_sources:
        manifest = json.loads(Path(args.input).read_text())
        snapshots = []
        for sha in manifest["commits"]:
            raw = subprocess.check_output(["git", "show", f"{sha}:quote.json"], text=True)
            data = json.loads(raw)
            for game, q in data["storico"].items():
                if manifest["date_from"] <= game[:10] <= manifest["date_to"] and q.get("id") and q.get("t"):
                    snapshots.append(dict(game=game, id=q["id"], t=q["t"], lib=q["lib"]))
    else:
        snapshots = [json.loads(line) for line in Path(args.input).read_text().splitlines() if line.strip()]
    result = report(legacy_rows(snapshots), legacy=True)
    result["source"] = dict(game_snapshots=len({(s["id"],s["t"]) for s in snapshots}),
                            events=len({s["id"] for s in snapshots}),
                            nba_dates=sorted({s["game"].split("|")[0] for s in snapshots}))
    Path(args.output).write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
