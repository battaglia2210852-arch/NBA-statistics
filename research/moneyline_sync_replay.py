"""Integration check against archived site, odds and prematch schedule. Never persists live receipts."""
import argparse
import gzip
import json
from pathlib import Path
import subprocess
from research.moneyline_sync import capture, sha, utc, load_odds

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--production",type=Path,required=True)
    parser.add_argument("--prematch",required=True)
    args=parser.parse_args();root=args.production.resolve()
    html=root/"docs/index.html"
    snapshot=json.loads(subprocess.check_output(["node","snapshot.js",str(html)],cwd=root,text=True,timeout=300))
    with gzip.open(root/"prematch_history"/args.prematch,"rt",encoding="utf-8") as f: evidence=json.load(f)
    at=utc(evidence["captured_at"])
    cal=[]
    for g in evidence["games"]:
        a,h=g["game"].split(" @ ")
        if g.get("model") and g["model"].get("site_generated_label")!=snapshot["agg"]:
            raise ValueError("archive/site generation mismatch")
        cal.append(dict(id=g["game_id"],away_abbreviation=a,home_abbreviation=h,date=g["tip"]))
    r=capture(snapshot,cal,list(load_odds(root/"odds_history",at)),json.loads((root/"quote.json").read_text()),at,
              html_hash=sha(html.read_bytes()),source_commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=root,text=True).strip(),run_id="diagnostic",replay=True)
    assert r["summary"]["games"]>0
    assert len({g["espn_game_id"] for g in r["games"]})==r["summary"]["games"]
    print("SYNC_REPLAY",json.dumps({"mode":r["mode"],"captured_at":r["captured_at"],"summary":r["summary"],
          "fixtures":[dict(game=g["market_key"],p=g["baseline_p"],status=g["market"]["status"],offset=g["market"].get("provider_offset_minutes"),age=g["market"].get("observation_age_minutes"),fresh_books=g["market"].get("fresh_books"),gap_pp=g.get("gap_pp")) for g in r["games"]]}),flush=True)
if __name__=="__main__":main()
