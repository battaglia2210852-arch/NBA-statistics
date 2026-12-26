"""Research-only, no publication of raw source data. Actual possession-level style
proxies, not Synergy play-type labels. All predictive features use prior dates.
"""
import json, re, hashlib, urllib.request, collections
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm
from key_impact.study import CORE_M,CORE_T,ABS,EPS,CUTOFF,cols,pred_fit,metrics,paired
from experiments.player_points_return import team_key,name_key

ROOT=Path("tactical_db/results"); CACHE=Path("tactical_db/cache")
SEASONS=range(2023,2028)
PLAN=json.loads(Path("tactical_db/coaches.json").read_text())
PILOTS=PLAN["players"]; TENURES=PLAN["teams"]
POS="https://github.com/ramirobentes/nba_data/releases/download/possessions/possessions_regular_{season}.parquet"
ARC="https://basketball-data.billmill.org/nba/{group}/{ds}/season={season}/data.parquet"
DATA={"pos":None,"games":"stats","team_seasons":"stats","player_seasons":"stats","player_game_status":"stats","player_game_hustle_stats":"stats","team_box":"espn"}
# All values are denominators or numerators; pool by summing first.
VARS=["n","pts","quick","quick_pts","mid","mid_pts","long","long_pts","three","tov"]
STYLE=["quick_rate","long_rate","three_rate","tov_rate","quick_ppp","long_ppp","screen_per100","assisted_rate"]
DEPEND=["onoff_ppp","onoff_quick","onoff_three","absent_ppp","absent_quick","absent_three","coverage_onoff","coverage_absent"]
BASE="B_POINTS"
def get(task):
    s,ds=task
    url=POS.format(season=s) if ds=="pos" else ARC.format(group=DATA[ds],ds=ds,season=s)
    path=CACHE/f"{s}-{ds}.parquet"
    with urllib.request.urlopen(url,timeout=80) as r: payload=r.read()
    path.write_bytes(payload)
    return dict(season=s,dataset=ds,sha256=hashlib.sha256(payload).hexdigest(),bytes=len(payload),url=url)
def load(s,ds):
    return pd.read_parquet(CACHE/f"{s}-{ds}.parquet")
def clock(v):
    m=re.fullmatch(r"(\d+):(\d+(?:\.\d+)?)",str(v))
    if not m:return np.nan
    return 60*int(m.group(1))+float(m.group(2))
def lineup(v):
    if not isinstance(v,str):return ()
    # Names can contain spaces/suffixes, so parse numeric ID at each comma.
    xs=re.findall(r"(?:^|,\s*)(\d+)\s",v)
    return tuple(xs) if len(xs)==5 and len(set(xs))==5 else ()
def coach(t,d):
    for x in TENURES.get(t,[]):
        if pd.Timestamp(x["from"])<=d and ("to" not in x or d<pd.Timestamp(x["to"])):
            return x["coach"]
    return "unverified"
def segment(s,t,d):
    return (s,t,coach(t,d))
def prep(p):
    p=p.copy()
    p["game_id"]=p.game_id.astype(str).str.zfill(10)
    p["team"]=p.team_poss.map(team_key);p["opp"]=p.opp.map(team_key)
    p["duration"]=p.start_time.map(clock)-p.end_time.map(clock)
    p["valid_clock"]=p.duration.between(0,720)
    p["ids"]=p.lineup_team.map(lineup);p["oppids"]=p.lineup_opp.map(lineup)
    p["valid_lineup"]=p.ids.map(len).eq(5)&p.oppids.map(len).eq(5)
    p["n"]=1
    p["pts"]=pd.to_numeric(p.pts_poss,errors="coerce")
    if p.pts.isna().any():raise ValueError("unknown points in possession dataset")
    p["quick"]=p.valid_clock&p.duration.le(7)
    p["mid"]=p.valid_clock&p.duration.gt(7)&p.duration.le(14)
    p["long"]=p.valid_clock&p.duration.gt(14)
    for k in ("quick","mid","long"):p[k+"_pts"]=p[k]*p.pts
    # Match exact event tokens; not "three-point play" or descriptive text.
    seq=p.events_seq.fillna("").astype(str).str.lower()
    p["three"]=seq.str.contains(r"(?:^|,\s*)fg3(?:,|$)",regex=True)
    p["tov"]=seq.str.contains(r"(?:^|,\s*)turnover(?:,|$)",regex=True)
    return p
def agg(g):return g[VARS].sum().to_numpy(float)
def vector(v):
    n,pts,q,qp,m,mp,l,lp,three,tov=v
    return dict(n=int(n),pts=float(pts),ppp=float(pts/n) if n else None,
                quick_rate=float(q/n) if n else None,long_rate=float(l/n) if n else None,
                three_rate=float(three/n) if n else None,tov_rate=float(tov/n) if n else None,
                quick_ppp=float(qp/q) if q else None,mid_ppp=float(mp/m) if m else None,
                long_ppp=float(lp/l) if l else None)
def zeros():return np.zeros(len(VARS))
def groupdiff(on,off,nprior=300):
    # Shrink independently by both possession denominators; 0 == unavailable correction, coverage disclosed.
    a,b=vector(on),vector(off)
    if a["n"]<100 or b["n"]<100:return [0.,0.,0.,0.]
    w=(a["n"]/(a["n"]+nprior))*(b["n"]/(b["n"]+nprior))
    return [(b[k]-a[k])*w for k in ("ppp","quick_rate","three_rate")]+[w]
def frames():
    f=next(Path("prior_impact").rglob("pregame_features.csv"))
    d=pd.read_csv(f,dtype={"game_id":str},low_memory=False)
    d["date"]=pd.to_datetime(d.date).dt.normalize()
    d=d[d.date<CUTOFF].copy()
    d["margin_live"]=d.home_live_pts-d.away_live_pts;d["total_live"]=d.home_live_pts+d.away_live_pts
    d["margin"]=d.home_pts-d.away_pts;d["total"]=d.home_pts+d.away_pts
    d["month"]=d.date.dt.strftime("%Y-%m")
    return d

def build(d):
    audit={}; teamrows=[]; prows=[]; token_counts=collections.Counter()
    # Candidate player IDs are historic official OUT keys + six fixed pilot stars, identity joined by season.
    playerlookup={}
    for s in SEASONS:
        ps=load(s,"player_seasons");ps["nk"]=ps.name.map(name_key);ps["pid"]=ps.player_id.astype(str)
        mp=ps.drop_duplicates(["nk","pid"]).drop_duplicates("nk",keep=False).set_index("nk").pid.to_dict()
        playerlookup[s]=mp
        names=set()
        for side in ("h","a"):
            for raw in d.loc[d.season==s,"key_"+side].dropna():
                names.update(str(raw).split("|"))
        candidates={mp[name_key(n)] for n in names if name_key(n) in mp}|{v[0] for v in PILOTS.values()}
        tm=load(s,"team_seasons");tm=tm[tm.is_nba==True]
        tm=dict(zip(tm.team_id.astype(str),tm.nba_abbrev.map(team_key)))
        games=load(s,"games");games=games[games.game_type=="regular_season"].copy()
        games["nba_game"]=games.game_id.astype(str).str.zfill(10);games["date"]=pd.to_datetime(games.game_date).dt.normalize()
        games["home"]=games.home_team_id.astype(str).map(tm);games["away"]=games.away_team_id.astype(str).map(tm)
        games=games.dropna(subset=["home","away"]).drop_duplicates(["date","home","away"],keep=False)
        mapped=d[d.season==s].merge(games[["nba_game","date","home","away"]],on=["date","home","away"],validate="one_to_one")
        p=prep(load(s,"pos"))
        token_counts.update(t.strip() for v in p.events_seq.dropna().astype(str) for t in v.split(","))
        by=p.groupby(["game_id","team"],sort=False)
        sums=by.agg(score=("pts","sum"),n=("n","sum"),clock=("valid_clock","mean"),lineup=("valid_lineup","mean")).reset_index()
        scores={(r.game_id,r.team):r for r in sums.itertuples(index=False)}
        ok=[]; bad=collections.Counter()
        for r in mapped.itertuples(index=False):
            a=scores.get((r.nba_game,r.home));b=scores.get((r.nba_game,r.away))
            if a is None or b is None:bad["missing_possession_game"]+=1;continue
            if (a.score,b.score)!=(r.home_pts,r.away_pts):bad["score_mismatch"]+=1;continue
            if min(a.n,b.n)<65 or max(a.n,b.n)>170 or abs(a.n-b.n)>6:bad["possession_count"]+=1;continue
            if min(a.clock,b.clock)<.99 or min(a.lineup,b.lineup)<.99:bad["clock_or_lineup"]+=1;continue
            ok.append(r)
        ids={r.nba_game for r in ok}
        p=p[p.game_id.isin(ids)&p.valid_clock&p.valid_lineup].copy()
        # Extra per-game tactical observables from public archive, no inferred named sets.
        hustle=load(s,"player_game_hustle_stats")
        hustle["team"]=hustle.team_id.astype(str).map(tm);hustle["gid"]=hustle.game_id.astype(str).str.zfill(10)
        sc=hustle.groupby(["gid","team"]).screen_assists.sum().to_dict()
        box=load(s,"team_box")
        box["team"]=box.team_id.astype(str).map(tm);box["gid"]=box.game_id.astype(str).str.zfill(10)
        box=box.drop_duplicates(["gid","team"],keep=False)
        ar={(x.gid,x.team):float(x.assisted_fgm/max(1,x.fgm)) for x in box.itertuples(index=False) if pd.notna(x.assisted_fgm) and pd.notna(x.fgm)}
        sta=load(s,"player_game_status");sta["gid"]=sta.game_id.astype(str).str.zfill(10);sta["team"]=sta.team_id.astype(str).map(tm);sta["pid"]=sta.player_id.astype(str)
        sta=sta[sta.pid.isin(candidates)]
        st={(g,t):q for (g,t),q in sta.groupby(["gid","team"],sort=False)}
        # Aggregate possessions once per team+player. Lineup attributed to source possession, not tracking.
        groups={(g,t):q for (g,t),q in p.groupby(["game_id","team"],sort=False)}
        counts=collections.Counter()
        for r in ok:
            for side,t,o in [("h",r.home,r.away),("a",r.away,r.home)]:
                q=groups[(r.nba_game,t)];oppq=groups[(r.nba_game,o)]
                x=agg(q);vx=vector(x); key=segment(s,t,r.date); assist=ar.get((r.nba_game,t));screen=sc.get((r.nba_game,t))
                teamrows.append(dict(game_id=r.game_id,nba_game=r.nba_game,date=r.date,season=s,team=t,opponent=o,side=side,coach=key[2],
                    **vx,screen_per100=100*screen/x[0] if screen is not None else None,assisted_rate=assist))
                # Build known historical participation from on-court lineups or roster/status, do not impute pre-trade absence.
                states=st.get((r.nba_game,t),pd.DataFrame())
                played_ids=set(pid for ids0 in q.ids for pid in ids0)|set(pid for ids0 in oppq.oppids for pid in ids0)
                official_names=getattr(r,"key_"+side)
                official={mp[name_key(n)] for n in str(official_names).split("|") if name_key(n) in mp} if pd.notna(official_names) else set()
                nonplay={}
                if len(states):
                    nonplay={str(z.pid):str(z.reason) for z in states.itertuples(index=False) if not bool(z.played)}
                # Include actual confirmed absence for key flags from prior pregame archive, and roster records.
                for pid in ((played_ids|set(nonplay)|official)&candidates):
                    on=q.ids.map(lambda ids:pid in ids)
                    if pid in played_ids:
                        if not on.any():continue
                        a=agg(q[on]);b=agg(q[~on])
                        # score-equivalent possessions for defense as an independent descriptive check
                        opp_on=oppq.oppids.map(lambda ids:pid in ids)
                        da=agg(oppq[opp_on]);db=agg(oppq[~opp_on])
                        absent=zeros();de_abs=zeros();state="played"
                    elif pid in official or nonplay.get(pid)=="injury":
                        a=b=da=db=zeros();absent=x;de_abs=agg(oppq);state="confirmed_out" if pid in official else "injury_status"
                    else:
                        # Some inactive historical status has no reason. Not equivalent to confirmed injury.
                        continue
                    counts[state]+=1
                    prows.append(dict(game_id=r.game_id,date=r.date,season=s,team=t,coach=key[2],pid=pid,state=state,
                                  on=a.tolist(),bench=b.tolist(),absence=absent.tolist(),def_on=da.tolist(),def_bench=db.tolist(),def_absence=de_abs.tolist()))
        audit[str(s)]={"base_games":int((d.season==s).sum()),"exact_date_team_match":len(mapped),"accepted_games":len(ok),"excluded":dict(bad),"possessions":len(p),"player_game_contexts":dict(counts),"team_box_coverage":len(ar),"screen_coverage":len(sc)}
        print("SEASON_AUDIT",s,json.dumps(audit[str(s)]),flush=True)
    return pd.DataFrame(teamrows),prows,audit,dict(token_counts.most_common(30)),playerlookup

def mean_or_zero(xs):
    a=np.asarray(xs,float)
    return float(np.mean(a[np.isfinite(a)])) if np.isfinite(a).any() else 0.
def history_features(d,t,prows,mp):
    tg={(g,t0):v for (g,t0),v in t.groupby(["game_id","team"],sort=False)}
    pg=collections.defaultdict(list)
    for r in prows:pg[r["game_id"]].append(r)
    hist=collections.defaultdict(lambda:collections.deque(maxlen=15))
    roles=collections.defaultdict(lambda:collections.deque(maxlen=60))
    out=[]
    for date, games in d.groupby("date",sort=True):
        pending=[];players=[]
        for r in games.itertuples(index=False):
            # Paired sample only if both actual outcome-side source rows passed data QC.
            # QC is used to evaluate not to construct current-date predictors.
            if (r.game_id,r.home) not in tg or (r.game_id,r.away) not in tg:continue
            vals={"game_id":r.game_id}
            for side,team in [("h",r.home),("a",r.away)]:
                k=segment(r.season,team,date);q=hist[k]
                row=tg[(r.game_id,team)].iloc[0].to_dict()
                for f in STYLE:vals[side+"_"+f]=mean_or_zero([h[f] if h[f] is not None else np.nan for h in q])
                vals[side+"_style_coverage"]=min(len(q),15)/15
                raw=getattr(r,"key_"+side)
                keys={mp[r.season][name_key(n)] for n in str(raw).split("|") if name_key(n) in mp[r.season]} if pd.notna(raw) else set()
                effects=[]
                for pid in keys:
                    h=roles[k+(pid,)]
                    on=sum((np.array(z["on"]) for z in h),zeros());off=sum((np.array(z["bench"]) for z in h),zeros());a=sum((np.array(z["absence"]) for z in h),zeros())
                    b=groupdiff(on,off);c=groupdiff(on+off,a)
                    effects.append(b[:3]+c[:3]+[b[3],c[3]])
                values=np.sum(effects,axis=0) if effects else np.zeros(len(DEPEND))
                vals.update({side+"_"+f:float(v) for f,v in zip(DEPEND,values)})
                pending.append((k,row))
            players.extend(pg[r.game_id]);out.append(vals)
        # no lookahead (including same-day games): only update after all predictions of the date.
        for k,r in pending:hist[k].append(r)
        for z in players:roles[(z["season"],z["team"],z["coach"],z["pid"])].append(z)
    return d.merge(pd.DataFrame(out),on="game_id",validate="one_to_one")
def walk(d):
    d=d[d.known_report.astype(str).str.lower().isin(["true","1"])].copy()
    style=STYLE+["style_coverage"]
    models={BASE:ABS,"G_STYLE":ABS+style,"H_STYLE_CONTEXT":ABS+style+DEPEND}
    predictions=[]
    for month in sorted(d.loc[d.season>=2026,"month"].unique()):
        test=d[(d.month==month)&(d.season>=2026)]
        if test.empty:continue
        train=d[(d.date<test.date.min())&(d.season>=2024)]
        if len(train)<1000:continue
        z=test[["game_id","date","season","home","away","margin","total","h_out_key_count","a_out_key_count","h_coverage_absent","a_coverage_absent","h_coverage_onoff","a_coverage_onoff"]].copy()
        for name,extra in models.items():
            pm,sd=pred_fit(train,test,cols(CORE_M,extra),"margin_live")
            pt,_=pred_fit(train,test,cols(CORE_T,extra),"total_live")
            z[name+"_m"]=pm;z[name+"_t"]=pt;z[name+"_p"]=np.clip(norm.cdf(pm/sd),EPS,1-EPS)
        z["train_n"]=len(train);predictions.append(z)
    if not predictions:raise RuntimeError("no eligible chronological tests")
    p=pd.concat(predictions,ignore_index=True); out={}
    for season,q in [("pooled",p),*[(str(se),g) for se,g in p.groupby("season")]]:
        key=q.h_out_key_count+q.a_out_key_count>0
        groups={"all":q,"key_out":q[key],"observed_context":q[key&((q.h_coverage_absent+q.a_coverage_absent+q.h_coverage_onoff+q.a_coverage_onoff)>0)]}
        out[season]={a:{"models":{m:metrics(g,m) for m in models},"paired_vs_points":{m:paired(g,m) for m in models if m!=BASE}} for a,g in groups.items() if len(g)}
    return p,out

def profiles(prows):
    out={}
    for t,(pid,n) in PILOTS.items():
        relevant=[z for z in prows if z["pid"]==pid and z["team"]==t and z["coach"]!="unverified"]
        result=[]
        for c in sorted({z["coach"] for z in relevant}):
            q=[z for z in relevant if z["coach"]==c]
            a={k:vector(sum((np.array(z[k]) for z in q),zeros())) for k in ["on","bench","absence","def_on","def_bench","def_absence"]}
            for k,dk in [("on","def_on"),("bench","def_bench"),("absence","def_absence")]:
                a[k]["net_per100"]=100*(a[k]["ppp"]-a[dk]["ppp"]) if a[k]["ppp"] is not None and a[dk]["ppp"] is not None else None
            result.append({"coach":c,"seasons":sorted({z["season"] for z in q}),"played_games":sum(z["state"]=="played" for z in q),"absent_games":sum(z["state"]!="played" for z in q),**a})
        out[t]={"player":n,"coach_profiles":result}
    return out

def main():
    ROOT.mkdir(parents=True,exist_ok=True);CACHE.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        manifest=list(pool.map(get,[(s,ds) for s in SEASONS for ds in DATA]))
    d=frames();t,prows,audit,tokens,mp=build(d)
    f=history_features(d,t,prows,mp);p,results=walk(f)
    # Research output: derived aggregate tables, raw source not republished.
    t.to_parquet(ROOT/"team_tactical_game.parquet",index=False)
    pd.DataFrame(prows).to_parquet(ROOT/"player_context_game.parquet",index=False)
    f.to_csv(ROOT/"pregame_tactical_features.csv",index=False)
    p.to_csv(ROOT/"predictions.csv",index=False)
    report={"scope":"Exploratory repeat use of prior holdout, NOT independent confirmation; actual possessions from public archive; quick <=7 seconds is not verified transition, 3PA possession share is not spot-up, no named scheme inference. Source possession lineup assignment, not tracking. Only score-matching and >=99% clock/lineup games, may select subset. Named coach tenure six pilots only; same-season histories reset on coach change. Historical injury status not used for current game's forecast. No production changes.","coverage":audit,"event_tokens":tokens,"profiles":profiles(prows),"results":results,"source_manifest":manifest}
    (ROOT/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    compact={k:v for k,v in report.items() if k!="source_manifest"}
    print("TACTICAL_REPORT_BEGIN",flush=True);print(json.dumps(compact,allow_nan=False),flush=True);print("TACTICAL_REPORT_END",flush=True)

if __name__=="__main__":main()
