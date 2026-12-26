"""Audit total-MAE and repair long-term injury coverage for six fixed pilot stars.
Not a retraining: descriptive long-term absences restored from pregame official reports.
"""
import json, urllib.request, collections
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from tactical_db.study import SEASONS,POS,ARC,PILOTS,profiles,zeros,vector
from experiments.player_points_return import team_key
OUT=Path("tactical_db/followup");CACHE=Path("tactical_db/followup_cache")

def fetch(task):
    s,ds=task
    url=POS.format(season=s) if ds=="pos" else ("https://github.com/sportsdataverse/sportsdataverse-data/releases/download/espn_nba_schedules/nba_schedule_"+str(s)+".csv" if ds=="schedule" else ARC.format(group="stats",ds=ds,season=s))
    dest=CACHE/f"{s}-{ds}.{'csv' if ds=='schedule' else 'parquet'}"
    with urllib.request.urlopen(url,timeout=60) as r: dest.write_bytes(r.read())
def load(s,ds):
    return pd.read_parquet(CACHE/f"{s}-{ds}.parquet")
def loc(root,file):return next(Path(root).rglob(file))
def v(r):
    n=float(r.n);q=n*r.quick_rate;l=n*r.long_rate;m=n-q-l
    return [n,float(r.pts),q,q*(r.quick_ppp or 0.) if q else 0.,m,m*(r.mid_ppp or 0.) if m else 0.,l,l*(r.long_ppp or 0.) if l else 0.,n*r.three_rate,n*r.tov_rate]
def ci(q,metric):
    g=q.copy();err=(g[metric+"_t"]-g.total).abs()-(g.B_POINTS_t-g.total).abs()
    weeks=g.date.dt.strftime("%G-%V"); vals=[err[weeks==w].to_numpy() for w in weeks.unique()]
    rng=np.random.default_rng(42)
    boot=[np.concatenate([vals[i] for i in rng.integers(0,len(vals),len(vals))]).mean() for _ in range(1500)] if len(vals)>=5 else []
    return {"n":len(q),"delta_total_mae":float(err.mean()),"relative_improvement_pct":float(-100*err.mean()/(g.B_POINTS_t-g.total).abs().mean()),"ci95_week":list(map(float,np.quantile(boot,[.025,.975]))) if boot else None}
def main():
    OUT.mkdir(parents=True,exist_ok=True);CACHE.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(max_workers=8) as pool:list(pool.map(fetch,[(s,ds) for s in SEASONS for ds in ["pos","schedule","injury_report","game_rotations","games","team_seasons"]]))
    team=pd.read_parquet(loc("prior_tactical","team_tactical_game.parquet"));team["nba_game"]=team.nba_game.astype(str).str.zfill(10)
    team["date"]=pd.to_datetime(team.date)
    original=pd.read_parquet(loc("prior_tactical","player_context_game.parquet"))
    pr=original.to_dict("records");existing={(x["game_id"],x["team"],x["pid"]):x["state"] for x in pr}
    d=pd.read_csv(loc("prior_impact","pregame_features.csv"),dtype={"game_id":str},low_memory=False)
    d["date"]=pd.to_datetime(d.date);d=d[d.date<pd.Timestamp("2026-12-25")]
    audit={};mismatch={};total_added=0
    for s in SEASONS:
        t=team[team.season==s];schedule=pd.read_csv(CACHE/f"{s}-schedule.csv",usecols=["id","date"],dtype={"id":str}).rename(columns={"id":"game_id"})
        schedule["tipoff"]=pd.to_datetime(schedule.date,utc=True,errors="coerce")
        schedule=schedule[["game_id","tipoff"]].dropna().drop_duplicates().drop_duplicates("game_id",keep=False)
        mapped=t[["nba_game","game_id"]].drop_duplicates().merge(schedule,on="game_id",validate="one_to_one")
        rr=load(s,"injury_report");rr["nba_game"]=rr.game_id.astype(str).str.zfill(10);rr["report_time"]=pd.to_datetime(rr.report_time,utc=True,errors="coerce")
        rr=rr.merge(mapped,on="nba_game",how="inner",validate="many_to_one")
        rr=rr[rr.report_time.notna()&(rr.report_time<=rr.tipoff-pd.Timedelta(minutes=30))]
        rr=rr[rr.report_time==rr.groupby("nba_game").report_time.transform("max")]
        rr["pid"]=rr.player_id.astype(str);rr["status"]=rr.status.astype(str).str.strip().str.lower()
        tm=load(s,"team_seasons");tm=dict(zip(tm.team_id.astype(str),tm.nba_abbrev.map(team_key)))
        rr["team"]=rr.team_id.astype(str).map(tm)
        rot=load(s,"game_rotations");rot["nba_game"]=rot.game_id.astype(str).str.zfill(10)
        good=set(rot.loc[rot.matches_box_score==True,"nba_game"])
        seen={(r.nba_game,str(r.player_id)) for r in rot.itertuples(index=False) if r.out_time>r.in_time}
        store={(r.nba_game,r.team):r for r in t.itertuples(index=False)}
        nadd=collections.Counter();ncontr=collections.Counter();known=collections.Counter()
        for (gid,teamcode,pid),q in rr.groupby(["nba_game","team","pid"]):
            if teamcode not in PILOTS or pid!=PILOTS[teamcode][0] or set(q.status)!={"out"}:continue
            if (gid,teamcode) not in store or gid not in good:continue
            if (gid,pid) in seen:ncontr[teamcode]+=1;continue
            a=store[(gid,teamcode)];b=store.get((gid,a.opponent))
            if b is None:continue
            key=(a.game_id,teamcode,pid);known[teamcode]+=1
            if key in existing:continue
            pr.append(dict(game_id=a.game_id,date=a.date,season=s,team=teamcode,coach=a.coach,pid=pid,state="confirmed_out_full_report",on=zeros().tolist(),bench=zeros().tolist(),absence=v(a),def_on=zeros().tolist(),def_bench=zeros().tolist(),def_absence=v(b)))
            existing[key]="confirmed_out_full_report";nadd[teamcode]+=1;total_added+=1
        audit[str(s)]={"confirmed_out_verified":dict(known),"new_absence_games":dict(nadd),"out_but_played":dict(ncontr)}
        # Investigate exact-score exclusion; no point imputation.
        g=load(s,"games");g=g[g.game_type=="regular_season"].copy()
        g["nba_game"]=g.game_id.astype(str).str.zfill(10);g["date"]=pd.to_datetime(g.game_date).dt.normalize()
        g["home"]=g.home_team_id.astype(str).map(tm);g["away"]=g.away_team_id.astype(str).map(tm)
        g=g.dropna(subset=["home","away"]).drop_duplicates(["date","home","away"],keep=False)
        m=d[d.season==s].merge(g[["nba_game","date","home","away"]],on=["date","home","away"],validate="one_to_one")
        pos=load(s,"pos");pos["gid"]=pos.game_id.astype(str).str.zfill(10);pos["team"]=pos.team_poss.map(team_key)
        x=pos.groupby(["gid","team"]).pts_poss.sum().to_dict()
        c=collections.Counter()
        for z in m.itertuples(index=False):
            if (z.nba_game,z.home) not in x or (z.nba_game,z.away) not in x:c["missing"]+=1;continue
            diff=abs(x[(z.nba_game,z.home)]-z.home_pts)+abs(x[(z.nba_game,z.away)]-z.away_pts)
            c["exact" if diff==0 else "one_point" if diff==1 else "two_points" if diff==2 else "three_or_more"]+=1
        mismatch[str(s)]=dict(c)
        print("FOLLOWUP_SEASON",s,json.dumps(audit[str(s)]),json.dumps(mismatch[str(s)]),flush=True)
    p=pd.read_csv(loc("prior_tactical","predictions.csv"),dtype={"game_id":str});p["date"]=pd.to_datetime(p.date)
    k=p.h_out_key_count+p.a_out_key_count>0
    ma={label:{m:ci(q,m) for m in ["G_STYLE","H_STYLE_CONTEXT"]} for label,q in [("all",p),("key_out",p[k])]}
    byseason={}
    for teamcode,(pid,_) in PILOTS.items():
        byseason[teamcode]={}
        for s in SEASONS:
            q=[r for r in pr if r["season"]==s and r["team"]==teamcode and r["pid"]==pid and r["coach"]!="unverified"]
            if q:byseason[teamcode][str(s)]={"played":sum(r["state"]=="played" for r in q),"absent":sum(r["state"]!="played" for r in q)}
    result={"scope":"Descriptive repair only: official archived report at least 30 min before scheduled start, exact confirmed Out, validated rotation and no playing stint. Matches by NBA game ID; no retraining of Tactical model. Total MAE paired block bootstrap by week, exploratory holdout.","added":total_added,"coverage":audit,"mismatches":mismatch,"season_counts":byseason,"profiles":profiles(pr),"total_mae_test":ma}
    pd.DataFrame(pr).to_parquet(OUT/"player_context_game_extended.parquet",index=False)
    (OUT/"report.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print("FOLLOWUP_BEGIN",flush=True);print(json.dumps(result,allow_nan=False),flush=True);print("FOLLOWUP_END",flush=True)
if __name__=="__main__":main()
