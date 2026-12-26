"""Generate reproducible outcome-blind annotation queue for actual set-play study.
No video downloaded. Blank annotation columns are NOT labels.
Only previously validated games; sample across games, no selection by points or terminal action.
"""
import json,urllib.request,collections
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from tactical_db.study import PILOTS,TENURES,SEASONS,POS,team_key,lineup,clock
OUT=Path("execution_impact/annotation");CACHE=Path("execution_impact/annotation_cache")
N=30;CAP=3;SEED=426
def loc(dir,file):return next(Path(dir).rglob(file))
def fetch(s):
    with urllib.request.urlopen(POS.format(season=s),timeout=80) as r:
        CACHE.joinpath(f"{s}.parquet").write_bytes(r.read())
def draw(d,rng,limit=N,cap=CAP):
    groups={g:q.index.to_list() for g,q in d.groupby("game_id",sort=True)}
    for g,i in groups.items():rng.shuffle(i)
    order=list(groups);rng.shuffle(order);selected=[]
    for _ in range(cap):
        for g in order:
            if len(selected)>=limit:return selected
            if groups[g]:selected.append(groups[g].pop())
    return selected
def main():
    OUT.mkdir(parents=True,exist_ok=True);CACHE.mkdir(parents=True,exist_ok=True)
    t=pd.read_parquet(loc("prior_tactical","team_tactical_game.parquet"));t["nba_game"]=t.nba_game.astype(str).str.zfill(10);t["game_id"]=t.game_id.astype(str)
    pr=pd.read_parquet(loc("prior_followup","player_context_game_extended.parquet"));pr["game_id"]=pr.game_id.astype(str);pr["pid"]=pr.pid.astype(str)
    current={x:v[-1]["coach"] for x,v in TENURES.items()}
    pr=pr[pr.apply(lambda x:x.team in PILOTS and x.pid==PILOTS[x.team][0] and x.coach==current[x.team],axis=1)]
    pr=pr.merge(t[["game_id","team","nba_game","opponent"]],on=["game_id","team"],validate="one_to_one")
    with ThreadPoolExecutor(max_workers=5) as pool:list(pool.map(fetch,SEASONS))
    frames=[]
    for s in SEASONS:
        q=pr[pr.season==s]
        if q.empty:continue
        p=pd.read_parquet(CACHE/f"{s}.parquet")
        p["nba_game"]=p.game_id.astype(str).str.zfill(10);p["team"]=p.team_poss.map(team_key)
        p=p.merge(q[["nba_game","team","game_id","date","coach","pid","state","opponent"]].rename(columns={"game_id":"espn_game"}),on=["nba_game","team"],validate="many_to_one")
        p["lineup_ids"]=p.lineup_team.map(lineup)
        p=p[(p.lineup_ids.map(len)==5)&(p.lineup_opp.map(lineup).map(len)==5)&(p.start_time.map(clock)-p.end_time.map(clock)).between(0,720)].copy()
        p["on"]=p.apply(lambda x:x.pid in x.lineup_ids,axis=1)
        p=p[~((p.state!="played")&p.on)]
        p["condition"]=np.where(p.state=="played",np.where(p.on,"on","bench"),"absent")
        p["game_id"]=p.espn_game
        before=len(p)
        # poss_num_team is not unique across periods/segments. Use the actual clock interval too.
        p=p.drop_duplicates(["nba_game","team","period","start_time","end_time","poss_num_team"],keep=False)
        print("QUEUE_INTERVAL_VALIDATION",s,"before",before,"after",len(p),flush=True)
        frames.append(p[["nba_game","game_id","date","team","opponent","coach","pid","condition","period","start_time","end_time","poss_num_team","pts_poss"]])
    d=pd.concat(frames,ignore_index=True);rng=np.random.default_rng(SEED);sample=[];coverage={}
    for (team,cohort),q in d.groupby(["team","condition"]):
        ix=draw(q,rng);sample+=ix
        coverage.setdefault(team,{})[cohort]={"eligible_possessions":len(q),"eligible_games":int(q.game_id.nunique()),"sample":len(ix),"sample_games":int(q.loc[ix,"game_id"].nunique())}
    z=d.loc[sample].sample(frac=1,random_state=SEED).reset_index(drop=True)
    z["annotation_id"]=[f"TACT-{i:04d}" for i in range(1,len(z)+1)]
    # Only location of full possession, no cohort, player identity, outcome, terminal text.
    a=z[["annotation_id","nba_game","date","team","opponent","period","start_time","end_time","poss_num_team"]].copy()
    a["game_page"]="https://www.nba.com/game/"+a.nba_game
    for name in ["reviewer","video_authorized_reference","primary_set","secondary_set","ball_handler","screener_or_cutter","defense_response","execution_quality","scheme_completed","confidence","notes"]:
        a[name]=""
    a.to_csv(OUT/"annotation_queue.csv",index=False)
    z[["annotation_id","game_id","nba_game","team","coach","pid","condition","pts_poss"]].to_parquet(OUT/"evaluation_key.parquet",index=False)
    result={"scope":"No outcomes used in selection. Reproducible sample, at most 3 per game per condition, up to 30. Blank labels; manual review on authorized full possession video needed. Evaluation key separated from queue. No videos accessed or downloaded.","seed":SEED,"selected":len(z),"coverage":coverage}
    (OUT/"report.json").write_text(json.dumps(result,indent=2))
    print("ANNOTATION_QUEUE",json.dumps(result),flush=True)
if __name__=="__main__":main()
