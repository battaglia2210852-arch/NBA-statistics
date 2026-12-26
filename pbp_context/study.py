"""Descriptive on/off pilot, using actual pre-Dec25 NBA stints and events.
Profiles selected at cutoff; not a pregame predictive backtest or causal effect.
"""
import json, re, unicodedata
from pathlib import Path
import urllib.request
import numpy as np
import pandas as pd

SEASON=2027
CUTOFF=pd.Timestamp("2026-12-25")
BASE="https://basketball-data.billmill.org/nba/stats"
ROOT=Path("pbp_context/results")
PROFILE=Path("docs/research/key-player-impact-2026-12-26.json")
FILES=["games","team_seasons","player_seasons","game_rotations","game_events"]

def name(s):
    return re.sub(r"[^a-z0-9]","",unicodedata.normalize("NFKD",str(s)).encode("ascii","ignore").decode().lower())

def read(ds):
    dest=ROOT/(ds+".parquet")
    urllib.request.urlretrieve(f"{BASE}/{ds}/season={SEASON}/data.parquet",dest)
    x=pd.read_parquet(dest)
    print(ds,len(x),list(x.columns),flush=True)
    return x

def accum():
    return dict(games=0,seconds=0.,margin=0.,shots=0,fgm=0,three=0,three_made=0,near=0,dist_known=0,turnovers=0,boundary_events_excluded=0)

def add(s,x,seconds,margin,boundary=0):
    s["games"]+=1;s["seconds"]+=seconds;s["margin"]+=margin;s["boundary_events_excluded"]+=boundary
    shots=x[x["action_type"].isin(["Made Shot","Missed Shot"])].copy()
    made=shots.action_type=="Made Shot";three=shots.shot_value==3
    dist=pd.to_numeric(shots.shot_distance,errors="coerce")
    s["shots"]+=len(shots);s["fgm"]+=int(made.sum());s["three"]+=int(three.sum());s["three_made"]+=int((three&made).sum())
    s["near"]+=int((dist<=8).sum());s["dist_known"]+=int(dist.notna().sum())
    s["turnovers"]+=int((x.action_type=="Turnover").sum())

def finalize(s):
    d=dict(s)
    d["minutes"]=round(s["seconds"]/60,2)
    d["net_per_48"]=round(s["margin"]*2880/s["seconds"],3) if s["seconds"] else None
    d["efg_pct"]=round(100*(s["fgm"]+.5*s["three_made"])/s["shots"],3) if s["shots"] else None
    d["three_attempt_share_pct"]=round(100*s["three"]/s["shots"],3) if s["shots"] else None
    d["within_8ft_share_pct"]=round(100*s["near"]/s["dist_known"],3) if s["dist_known"] else None
    # Avoid per-minute event metrics (boundary excluded) and causal conclusions.
    return d

def masks(times,start,end):
    t=np.asarray(times); start=np.asarray(start);end=np.asarray(end)
    boundary=np.isin(t,np.r_[start,end])
    on=np.any((t[:,None]>start)&(t[:,None]<end),axis=1)
    return on&~boundary,~on&~boundary,boundary

def main():
    ROOT.mkdir(parents=True,exist_ok=True)
    g,teams,players,rot,events=[read(ds) for ds in FILES]
    g=g[(g.game_type=="regular_season")&(pd.to_datetime(g.game_date)<CUTOFF)].copy()
    for x in [g,rot,events]: x["game_id"]=x.game_id.astype(str)
    valid=set(g.game_id)&set(rot.loc[rot.matches_box_score==True,"game_id"])
    tm={str(a.team_id):str(a.nba_abbrev) for a in teams[teams.is_nba==True].itertuples()}
    pm=players[["player_id","name"]].drop_duplicates().copy()
    pm["namekey"]=pm.name.map(name);pm["player_id"]=pm.player_id.astype(str)
    rot=rot[rot.game_id.isin(valid)].copy();events=events[events.game_id.isin(valid)].copy()
    for x in [rot,events]: x["team_id"]=x.team_id.astype(str)
    rot["player_id"]=rot.player_id.astype(str)
    rot["duration"]=rot.out_time-rot.in_time
    if (rot.duration<0).any(): raise ValueError("negative stint")
    result={"scope":"historical descriptive rotation study, no causal or predictive inference; no appearance is not necessarily injury; team totals reconstructed from audited player-stints; event shares exclude substitution times", "regular_games":int(len(g)),"matched_rotation_games":len(valid),"profiles":{},"skipped":{}}
    # Use the same frozen primary list from the earlier historical report.
    raw=json.loads(PROFILE.read_text()); profiles=raw["primary_profiles"]
    for t,ps in profiles.items():
        p=ps[0]; pids=pm.loc[pm.namekey==name(p["name"]),"player_id"].unique()
        tids=[tid for tid,code in tm.items() if code==t or {"NY":"NYK","GS":"GSW","NO":"NOP","SA":"SAS","UTAH":"UTA","WSH":"WAS"}.get(code)==t]
        if len(pids)!=1 or len(tids)!=1:
            result["skipped"][t]={"name":p["name"],"ids":len(pids),"teams":len(tids)};continue
        pid=pids[0];tid=tids[0]
        rs=rot[rot.team_id==tid];es=events[events.team_id==tid]
        data={k:accum() for k in ["on","bench_same_game","no_appearance"]}
        for gid,r in rs.groupby("game_id"):
            q=r[r.player_id==pid]
            team_secs=float(r.duration.sum()/5);team_margin=float(r.plus_minus.sum()/5)
            if team_secs<2870 or abs(team_margin-round(team_margin))>1e-6: continue
            e=es[es.game_id==gid];e=e[e.time.notna()]
            if q.empty:
                add(data["no_appearance"],e,team_secs,team_margin)
            else:
                seconds=float(q.duration.sum());margin=float(q.plus_minus.sum())
                if seconds>team_secs+1e-6: raise ValueError("overlap player durations")
                on,off,boundary=masks(e.time,q.in_time,q.out_time)
                if seconds>0: add(data["on"],e.iloc[np.flatnonzero(on)],seconds,margin,int(boundary.sum()))
                if team_secs-seconds>0: add(data["bench_same_game"],e.iloc[np.flatnonzero(off)],team_secs-seconds,team_margin-margin)
        result["profiles"][t]={"name":p["name"],**{k:finalize(v) for k,v in data.items()}}
    ROOT.joinpath("report.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print("PBP_REPORT_BEGIN");print(json.dumps(result,allow_nan=False));print("PBP_REPORT_END")

if __name__=="__main__":main()
