"""Exploratory shot execution study: observed shot mechanics, not named set plays.
Compare teammates' attempted shots, including misses, excluding focal player's own
shots. Explicit whole-game absent contexts from archived report + validated rotation.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json,re,hashlib,urllib.request,collections
import numpy as np
import pandas as pd
from tactical_db.study import PILOTS,SEASONS,ARC
from experiments.player_points_return import team_key

OUT=Path("execution_impact/results")
CACHE=Path("execution_impact/cache")
FAMILIES=["cutting","alley_oop","driving","pullup_stepback","running","putback_tip","turnaround_fade_hook","generic_jump","other_finish","other_unknown"]
NBOOT=600
def classify(x):
    """Only explicit subtype words. Values do not identify upstream tactical sets."""
    s=str(x).lower().replace("-"," ")
    if "cutting" in s:return "cutting"
    if re.search(r"alley\s*oop",s):return "alley_oop"
    if "putback" in s or re.search(r"\btip\b",s):return "putback_tip"
    if "running" in s:return "running"
    if "driving" in s:return "driving"
    if re.search(r"pull\s*up|step\s*back",s):return "pullup_stepback"
    if re.search(r"turnaround|fadeaway|hook",s):return "turnaround_fade_hook"
    if "jump shot" in s:return "generic_jump"
    if re.search(r"layup|dunk|finger roll",s):return "other_finish"
    return "other_unknown"
def distance_bucket(x):
    if pd.isna(x):return "unknown"
    if x<=4:return "0_4"
    if x<=9:return "5_9"
    if x<=15:return "10_15"
    if x<=22:return "16_22"
    return "23_plus"
def presence(times,starts,ends):
    """Exclude exact substitution clock ticks, because action order at ties unknown."""
    t=np.asarray(times);a=np.asarray(starts);b=np.asarray(ends)
    boundary=np.isin(t,np.r_[a,b])
    on=np.any((t[:,None]>a)&(t[:,None]<b),axis=1)
    return on&~boundary,~on&~boundary,boundary
def fetch(task):
    s,ds=task
    url=ARC.format(group="stats",ds=ds,season=s)
    path=CACHE/f"{s}-{ds}.parquet"
    with urllib.request.urlopen(url,timeout=80) as r:payload=r.read()
    path.write_bytes(payload)
    return dict(season=s,dataset=ds,bytes=len(payload),sha256=hashlib.sha256(payload).hexdigest(),url=url)
def load(s,ds):return pd.read_parquet(CACHE/f"{s}-{ds}.parquet")
def loc(root,file):return next(Path(root).rglob(file))
def build():
    t=pd.read_parquet(loc("prior_tactical","team_tactical_game.parquet"))
    t["nba_game"]=t.nba_game.astype(str).str.zfill(10)
    t["game_id"]=t.game_id.astype(str)
    pr=pd.read_parquet(loc("prior_followup","player_context_game_extended.parquet"))
    pr["game_id"]=pr.game_id.astype(str);pr["pid"]=pr.pid.astype(str)
    pr=pr[pr.apply(lambda x:x.team in PILOTS and x.pid==PILOTS[x.team][0] and x.coach!="unverified",axis=1)].copy()
    if pr.duplicated(["game_id","team","pid"]).any():raise ValueError("duplicate pilot game")
    pr=pr.merge(t[["game_id","team","nba_game","opponent"]],on=["game_id","team"],validate="one_to_one")
    output=[];coverage={};raw_subtypes=collections.Counter()
    for s in SEASONS:
        q=pr[pr.season==s]
        g=load(s,"game_events");g["nba_game"]=g.game_id.astype(str).str.zfill(10);g["tid"]=g.team_id.astype(str);g["shooter"]=g.person_id.astype(str)
        r=load(s,"game_rotations");r["nba_game"]=r.game_id.astype(str).str.zfill(10);r["tid"]=r.team_id.astype(str);r["pid"]=r.player_id.astype(str)
        tm=load(s,"team_seasons");tm=tm[tm.is_nba==True]
        ids={team_key(row.nba_abbrev):str(row.team_id) for row in tm.itertuples(index=False)}
        good=set(r.loc[r.matches_box_score==True,"nba_game"])
        g=g[g.nba_game.isin(set(q.nba_game))].copy()
        g=g[(g.is_field_goal==True)&g.action_type.isin(["Made Shot","Missed Shot"])&g.shot_value.isin([2,3])&g.time.notna()]
        # Keep both makes and misses, check recorded points vs shot result.
        g=g[((g.action_type=="Made Shot")&(g.pts==g.shot_value))|((g.action_type=="Missed Shot")&(g.pts==0))].copy()
        g["family"]=g.sub_type.map(classify);g["zone"]=g.shot_distance.map(distance_bucket)
        g["made"]=(g.action_type=="Made Shot").astype(int)
        # An AST annotation is only for a made shot, NOT potential assists or a pass-count.
        g["assisted_made"]=(g.made.eq(1)&g.description.fillna("").str.contains(r"\bAST\b",case=False,regex=True)).astype(int)
        # Remove special team shots (no shooter ID), and only real recorded player IDs.
        g=g[g.shooter.str.fullmatch(r"\d+")].copy()
        ge={(gid,tid):a for (gid,tid),a in g.groupby(["nba_game","tid"],sort=False)}
        rot={(gid,tid,pid):a for (gid,tid,pid),a in r.groupby(["nba_game","tid","pid"],sort=False)}
        counts=collections.Counter()
        for row in q.itertuples(index=False):
            if row.nba_game not in good:counts["rotation_invalid"]+=1;continue
            tid=ids.get(row.team);a=ge.get((row.nba_game,tid))
            if a is None:counts["shot_missing"]+=1;continue
            a=a.copy();rr=rot.get((row.nba_game,tid,row.pid))
            if row.state=="played":
                if rr is None or sum(rr.out_time-rr.in_time)<=0:counts["played_rotation_missing"]+=1;continue
                on,off,boundary=presence(a.time,rr.in_time,rr.out_time)
                counts["boundary_shots_excluded"]+=int(boundary.sum())
                a["condition"]=np.where(on,"on",np.where(off,"bench","boundary"))
                a=a[a.condition!="boundary"]
            else:
                if rr is not None and sum(rr.out_time-rr.in_time)>0:counts["absence_conflict"]+=1;continue
                a["condition"]="absent"
            counts["accepted_games"]+=1
            counts["own_attempts_excluded"]+=int((a.shooter==row.pid).sum())
            a=a[a.shooter!=row.pid].copy()
            counts["teammate_attempts"]+=len(a)
            if a.empty:continue
            raw_subtypes.update(a.sub_type.fillna("unknown").astype(str))
            a["season"]=s;a["game_id"]=row.game_id;a["team"]=row.team;a["coach"]=row.coach;a["opponent"]=row.opponent
            output.append(a[["season","game_id","team","coach","opponent","condition","shooter","family","zone","shot_value","pts","made","assisted_made"]])
        coverage[str(s)]={"pilot_game_contexts":len(q),**dict(counts)}
        print("EXECUTION_COVERAGE",s,json.dumps(coverage[str(s)]),flush=True)
    if not output:raise RuntimeError("no valid shot attempts")
    return pd.concat(output,ignore_index=True),coverage,dict(raw_subtypes.most_common(40))

def raw_stats(d):
    n=len(d)
    return dict(n=n,games=int(d.game_id.nunique()),points_per100=float(100*d.pts.mean()) if n else None,assisted_makes_per100=float(100*d.assisted_made.mean()) if n else None)

def weighted_stat(n0,n1,p0,p1,groups):
    weights=np.minimum(n0,n1)
    valid=weights>0
    delta=np.zeros(len(weights),float)
    delta[valid]=(p1[valid]/n1[valid]-p0[valid]/n0[valid])*100
    out=[]
    for mask in groups:
        w=weights[mask];v=delta[mask];den=float(w.sum())
        out.append(float(np.dot(w,v)/den) if den else np.nan)
    return np.array(out),weights

def matched(d,reference,comparison,keys,within_game):
    """Stratum comparison with weights=min(cell counts). Bootstrap clusters by game.
    Cross-game bootstrap stratifies by played/absent condition; within-game jointly.
    """
    d=d[d.condition.isin([reference,comparison])].copy()
    if d.empty:return {}
    keys=list(dict.fromkeys(keys+["family"]))
    cells=d.groupby(keys+["game_id","condition"],dropna=False).agg(n=("pts","size"),pts=("pts","sum")).reset_index() if "game_id" not in keys else d.groupby(keys+["condition"],dropna=False).agg(n=("pts","size"),pts=("pts","sum")).reset_index()
    index=pd.MultiIndex.from_frame(cells[keys]);si,unique=pd.factorize(index,sort=False)
    gi,games=pd.factorize(cells.game_id,sort=False)
    cats=unique.get_level_values(keys.index("family")).to_numpy()
    labels=["ALL"]+FAMILIES
    groups=[np.ones(len(unique),bool)]+[cats==k for k in FAMILIES]
    cond=cells.condition.to_numpy()==comparison
    ns=cells.n.to_numpy(float);ps=cells.pts.to_numpy(float)
    def compute(mult):
        w=mult[gi]
        n0=np.bincount(si[~cond],weights=ns[~cond]*w[~cond],minlength=len(unique))
        n1=np.bincount(si[cond],weights=ns[cond]*w[cond],minlength=len(unique))
        p0=np.bincount(si[~cond],weights=ps[~cond]*w[~cond],minlength=len(unique))
        p1=np.bincount(si[cond],weights=ps[cond]*w[cond],minlength=len(unique))
        return weighted_stat(n0,n1,p0,p1,groups)
    est,w=compute(np.ones(len(games)))
    # Determine actual overlap game support, rather than relying on raw game counts.
    supported=w[si]>0
    if within_game:
        sample_sets=[np.arange(len(games))]
    else:
        sample_sets=[np.unique(gi[~cond]),np.unique(gi[cond])]
        if np.intersect1d(*sample_sets).size:raise ValueError("overlapping whole-game groups")
    rng=np.random.default_rng(42);boot=[]
    for _ in range(NBOOT):
        mult=np.zeros(len(games),int)
        for jj in sample_sets:
            if len(jj):mult+=np.bincount(rng.choice(jj,size=len(jj),replace=True),minlength=len(games))
        boot.append(compute(mult)[0])
    boot=np.array(boot)
    out={}
    for i,k in enumerate(labels):
        a=d if k=="ALL" else d[d.family==k]
        x=a[a.condition==reference];y=a[a.condition==comparison]
        both=groups[i][si]&supported
        nr=len(np.unique(gi[both&~cond]));nc=len(np.unique(gi[both&cond]))
        v=boot[:,i];v=v[np.isfinite(v)]
        den=float(w[groups[i]].sum())
        # descriptive effect only; suppress interval for underpowered overlap.
        ci=list(map(float,np.quantile(v,[.025,.975]))) if den>=50 and nr>=10 and nc>=10 and len(v)>=NBOOT*.8 else None
        out[k]=dict(reference=raw_stats(x),comparison=raw_stats(y),matched_min_attempts=int(den),matched_reference_games=nr,matched_comparison_games=nc,
                    matched_delta_points_per100=float(est[i]) if den and np.isfinite(est[i]) else None,ci95_game_cluster=ci)
    return out

def summary(d):
    result={}
    for (team,co),q in d.groupby(["team","coach"],sort=True):
        # Same shooter, same game, recorded shot class, value and distance bucket.
        onoff=matched(q,"on","bench",["game_id","shooter","family","shot_value","zone"],True)
        a=q.copy();a["condition"]=a.condition.replace({"on":"played_game","bench":"played_game"})
        # Same shooter, coach, season, shot class, value and distance; different games
        # can still differ by opponent, co-absences and roster/context.
        absent=matched(a,"played_game","absent",["season","shooter","family","shot_value","zone"],False)
        result.setdefault(team,[]).append(dict(coach=co,player=PILOTS[team][1],on_vs_bench=onoff,played_vs_absent=absent))
        print("COACH_EXECUTION",team,co,"attempts",len(q),flush=True)
    return result

def main():
    OUT.mkdir(parents=True,exist_ok=True);CACHE.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        manifest=list(pool.map(fetch,[(s,ds) for s in SEASONS for ds in ["game_events","game_rotations","team_seasons"]]))
    d,coverage,tokens=build();res=summary(d)
    agg=d.groupby(["season","game_id","team","coach","opponent","condition","shooter","family","zone","shot_value"],dropna=False).agg(attempts=("pts","size"),points=("pts","sum"),made=("made","sum"),assisted_made=("assisted_made","sum")).reset_index()
    agg.to_parquet(OUT/"teammate_shot_context.parquet",index=False)
    report={"scope":"Research, six preselected focal stars; teammate makes AND misses, own attempts excluded. Actual recorded shot mechanics, NOT full set plays. Points per 100 FGA exclude foul/turnover/FT-only possessions. On/bench exact same shooter, game, family, shot value, distance bucket. Played/absent same shooter, season, family, value, distance; different opponents and game conditions remain. Min-count matched weights; percentile 95% game-cluster bootstrap, exploratory multiple comparisons unadjusted; not causal. Same historical sample, not new predictive validation. Boundary timestamps excluded.","coverage":coverage,"top_shot_subtypes":tokens,"profiles":res,"source_manifest":manifest}
    (OUT/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    # Compact stdout all profiles; raw aggregate retained in artifact.
    compact={k:v for k,v in report.items() if k!="source_manifest"}
    print("EXECUTION_REPORT_BEGIN",flush=True);print(json.dumps(compact,allow_nan=False),flush=True);print("EXECUTION_REPORT_END",flush=True)
if __name__=="__main__":main()
