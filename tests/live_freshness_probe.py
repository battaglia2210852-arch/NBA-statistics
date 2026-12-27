"""Read-only network smoke test. Never publish or use bookmaker credentials."""
import csv
import json
import tempfile
import urllib.request
from datetime import datetime, timedelta
from pathlib import Path
from data_freshness import ET, ROOT, get_json, recent_finals, reconcile

def main():
    today=datetime.now(ET).date()
    yesterday=today-timedelta(days=1)
    start=yesterday-timedelta(days=6)
    season=today.year+(today.month>=9)
    with tempfile.TemporaryDirectory() as d:
        path=Path(d)/"players.csv"
        url=f"https://github.com/sportsdataverse/sportsdataverse-data/releases/download/espn_nba_player_boxscores/player_box_{season}.csv"
        urllib.request.urlretrieve(url,path)
        q=reconcile(path,season,today.isoformat())
        print(json.dumps(q,indent=2))
        assert q["checked"] and not q["missing"], "Unresolved real-data reconciliation"
        games=recent_finals(get_json(ROOT+"scoreboard?limit=500&dates="+start.strftime("%Y%m%d")+"-"+yesterday.strftime("%Y%m%d")),start,yesterday)
        assert games,"No regular-season finals"
        gid=max(games,key=lambda x:games[x]["date"])
        with path.open(newline="",encoding="utf-8") as f:
            reader=csv.DictReader(f); fields=reader.fieldnames; rows=list(reader)
        assert any(r["game_id"]==gid for r in rows),"Expected final missing from reconciled CSV"
        with path.open("w",newline="",encoding="utf-8") as f:
            writer=csv.DictWriter(f,fieldnames=fields); writer.writeheader()
            writer.writerows(r for r in rows if r["game_id"]!=gid)
        q=reconcile(path,season,today.isoformat())
        print("Forced missing final:",gid,json.dumps(q,indent=2))
        assert q["checked"] and not q["missing"] and gid in [r["id"] for r in q["repaired"]]
        print("LIVE ESPN recovery verified")

if __name__=="__main__":
    main()
