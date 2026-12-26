"""Check public downloadable research datasets; no scrape of NBA Stats."""
import urllib.request, json
from pathlib import Path
import pandas as pd
ROOT=Path("tactical_db/probe");ROOT.mkdir(parents=True,exist_ok=True)
URL="https://github.com/ramirobentes/nba_data/releases/download/possessions/possessions_regular_{season}.parquet"
ARCH="https://basketball-data.billmill.org/nba/{group}/{ds}/season={season}/data.parquet"
for label,url in [(f"poss{s}",URL.format(season=s)) for s in (2023,2026,2027)]+[(ds,ARCH.format(group=group,ds=ds,season=2027)) for group,ds in [("stats","game_events"),("stats","game_rotations"),("stats","player_game_hustle_stats"),("stats","games"),("stats","player_seasons"),("stats","team_seasons"),("espn","team_box"),("espn","player_box"),("stats","player_game_status")]]:
    try:
        path=ROOT/f"{label}.parquet"
        with urllib.request.urlopen(url,timeout=40) as r: path.write_bytes(r.read())
        d=pd.read_parquet(path);meta={"dataset":label,"rows":len(d),"columns":list(d.columns),"sample":json.loads(d.head(3).to_json(orient="records"))}
        if label=="game_events":meta["top_subtypes"]=d.groupby(["action_type","sub_type"],dropna=False).size().sort_values(ascending=False).head(70).reset_index(name="n").to_dict("records")
        print("SOURCE_PROBE",json.dumps(meta,default=str),flush=True)
    except Exception as e: print("SOURCE_ERROR",label,type(e).__name__,str(e)[:200],flush=True)
