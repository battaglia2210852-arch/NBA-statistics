"""Research-only prospective replay. No production changes or named set inference."""
import collections as co
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm
from key_impact import study as base
from tactical_db import study as old
from experiments.player_points_return import name_key

OUT=Path("tactical_lab/results")
CUTOFF=base.CUTOFF
MODELS={
 "A_CORE":[],
 "B_POINTS":base.ABS,
 "C_TACTICAL":base.ABS+["style_quick","style_long","style_three","style_tov","style_assisted","style_screen","style_n","dep_index","dep_coverage","dep_ppp","dep_quick","dep_three","dep_team_shots","dep_shot_coverage","missing_keys"],
}
MODELS["D_REPLACEMENT"]=MODELS["C_TACTICAL"]+["replacement_creation_gap","replacement_efficiency_gap","replacement_history","replacement_support"]
MODELS["E_ADAPTATION"]=MODELS["D_REPLACEMENT"]+["absence_stage","adapt_delta","adapt_support"]
MODELS["F_MATCHUP"]=MODELS["E_ADAPTATION"]+["def_quick_ppp","def_long_ppp","def_tov","match_shift","match_support"]
DEPEND_FIELDS=list(dict.fromkeys(x for f in MODELS.values() for x in f if x not in base.ABS))
def loc(root,file):return next(Path(root).rglob(file))
def avg(xs):
    a=np.asarray(xs,float)
    return float(a[np.isfinite(a)].mean()) if np.isfinite(a).any() else 0.
def clip(x):return float(np.clip(x,0,1))
def pooled(rows,field):
    return sum((np.asarray(z[field],float) for z in rows),old.zeros())
def rate(v):
    x=old.vector(v)
    return x
def differential(a,b):
    # Signed, shrunk b-a; nonzero coverage requires meaningful exposure in both arms.
    return old.groupdiff(a,b,300)
def tdi(creation,loss,replace,teammate,adapt):
    """Fixed provisional rubric. Unobserved components omitted, not assumed zero.
    Index 0..100; coverage fraction must accompany it; not a probability."""
    xs=[(creation,.30),(loss,.25),(replace,.20),(teammate,.15),(adapt,.10)]
    w=sum(w for v,w in xs if v is not None)
    return (100*sum(clip(v)*k for v,k in xs if v is not None)/w if w else 0.,w)
def role_rows(q):
    den=max(1.,q.assists.sum());u=max(1.,(q.fga+.44*q.fta+q.tov).sum())
    return {str(r.athlete_id):dict(name=r.athlete_display_name,minutes=float(r.minutes),points=float(r.points),
          creation=float(r.assists/den),usage=float((r.fga+.44*r.fta+r.tov)/u),
          ast=float(r.assists),tov=float(r.tov),shots=float(r.fga+.44*r.fta))
          for r in q.itertuples(index=False)}
def role_profiles(hist,idx,team,last_team,out_names):
    eligible=[]
    for pid,rows in hist.items():
        if last_team.get(pid)!=team or not rows:continue
        name=rows[-1][1]["name"];out=name_key(name) in out_names
        # A long-term injured player remains eligible when explicitly reported out;
        # use most recent same-team appearances, bounded at 150 team games.
        if idx-rows[-1][0]>150 or (not out and idx-rows[-1][0]>15):continue
        q=[v for i,v in rows if i<idx and idx-i<=(150 if out else 25)][-25:]
        if len(q)<8:continue
        p={k:avg([x[k] for x in q]) for k in ("minutes","points","creation","usage","ast","tov","shots")}
        if p["minutes"]<22:continue
        p.update(pid=pid,name=name,out=out,n=len(q),eff=p["points"]/max(1.,2*p["shots"]),
                 score=base.role_score(p["usage"],p["creation"],p["minutes"]))
        eligible.append(p)
    eligible.sort(key=lambda x:(-x["score"],x["pid"]))
    keys=eligible[:1]
    if len(eligible)>1 and eligible[1]["score"]>=.8*eligible[0]["score"] and eligible[1]["minutes"]>=26:keys.append(eligible[1])
    return eligible,keys
def adapt_summary(rows):
    a=[v for stage,v in rows if stage<=3];b=[v for stage,v in rows if stage>=4]
    if len(a)<3 or len(b)<3:return 0.,0.
    w=len(a)/(len(a)+8)*len(b)/(len(b)+8)
    return (avg(b)-avg(a))*w,w
def shot_summary(q):
    a=np.zeros(2);b=np.zeros(2)
    for x in q:
        for k,arr in [("on",a),("bench",b)]:
            if k in x:arr+=x[k]
    if min(a[0],b[0])<100:return 0.,0.
    w=a[0]/(a[0]+300)*b[0]/(b[0]+300)
    return (b[1]/b[0]-a[1]/a[0])*100*w,w
def style_history(q):
    return {"style_"+out:avg([z[src] for z in q]) for out,src in
        [("quick","quick_rate"),("long","long_rate"),("three","three_rate"),("tov","tov_rate"),("assisted","assisted_rate"),("screen","screen_per100")]}|{"style_n":min(len(q),15)/15}
def def_history(q):
    # Actual shot clock duration is a proxy, not transition/pick-and-roll labels.
    return {"def_quick_ppp":avg([z["quick_ppp"] for z in q]),"def_long_ppp":avg([z["long_ppp"] for z in q]),"def_tov":avg([z["tov_rate"] for z in q])}
def build(d,t,prows,shots,raw,known,out,lookup):
    tg={(str(r.game_id),r.team):r._asdict() for r in t.itertuples(index=False)}
    pg=co.defaultdict(list)
    for r in prows.to_dict("records"):pg[str(r["game_id"])].append(r)
    sg=co.defaultdict(dict)
    for (g,t0,c),q in shots.groupby(["game_id","team","condition"]):
        sg[(str(g),t0)][c]=np.array([q.attempts.sum(),q.points.sum()],float)
    rawg={(str(g),t0):role_rows(q) for (g,t0),q in raw.groupby(["game_id","team"],sort=False)}
    roles=co.defaultdict(lambda:co.defaultdict(lambda:co.deque(maxlen=150)))
    idx=co.Counter();last_team={}
    hist=co.defaultdict(lambda:co.deque(maxlen=15));defense=co.defaultdict(lambda:co.deque(maxlen=15))
    contexts=co.defaultdict(lambda:co.deque(maxlen=60));shot_hist=co.defaultdict(lambda:co.deque(maxlen=60))
    adaptation=co.defaultdict(lambda:co.deque(maxlen=60));streak=co.Counter()
    replacements=co.defaultdict(lambda:co.deque(maxlen=25))
    result=[];profiles={};audit=co.Counter()
    for date,games in d.groupby("date",sort=True):
        if date>CUTOFF:break
        pending=[];players=[]
        for r in games.itertuples(index=False):
            g=str(r.game_id);s=int(r.season);features={"game_id":g}
            keys_by_team={}
            for side,t0,o in [("h",r.home,r.away),("a",r.away,r.home)]:
                key=old.segment(s,t0,date);okey=old.segment(s,o,date)
                q=hist[key];df=defense[okey]
                names=out.get((g,t0),set()) if g in known else set()
                eligible,keys=role_profiles(roles[t0],idx[t0],t0,last_team,names)
                vals={f:0. for f in DEPEND_FIELDS}
                vals.update(style_history(q));vals.update(def_history(df))
                vals["match_support"]=min(len(df),15)/15
                profile=[]
                for p in keys:
                    n=name_key(p["name"]);pid=lookup.get(s,{}).get(n)
                    ctx=contexts[key+(pid,)] if pid else []
                    on,bench,absent=[pooled(ctx,k) for k in ["on","bench","absence"]]
                    b=differential(on,bench);a=differential(on+bench,absent)
                    # Compare whole-game absence if reliable; otherwise on/bench as proxy.
                    e=a if a[3]>0 else b
                    teammate,tc=shot_summary(shot_hist[key+(pid,)]) if pid and old.PILOTS.get(t0,[None])[0]==pid else (0.,0.)
                    # Replacement profiles come from earlier appearances, with all reported Out names excluded.
                    available=[x for x in eligible if x["pid"]!=p["pid"] and not x["out"]]
                    replacement=max(available,key=lambda x:x["creation"],default=None)
                    gap=max(0.,p["creation"]-replacement["creation"]) if replacement else 0.
                    effgap=p["eff"]-replacement["eff"] if replacement else 0.
                    akey=key+(n,);delta,ac=adapt_summary(adaptation[akey])
                    rep_history=replacements[akey]
                    rr=[z[replacement["pid"]]["creation"] for z in rep_history if replacement and replacement["pid"] in z]
                    rh=avg(rr);support=len(rr)/(len(rr)+8)
                    score,cov=tdi(p["creation"]/.40, max(0.,-e[0])/.12 if e[3] else None,
                                 gap/.30 if replacement else None,max(0.,-teammate)/15 if tc else None,
                                 max(0.,-delta)/.10 if ac else None)
                    stage=streak[(t0,n)]+1 if p["out"] else 0
                    profile.append(dict(name=p["name"],coach=key[2],role_score=p["score"],out=p["out"],tdi=score,coverage=cov,
                        creation=p["creation"],usage=p["usage"],effect_ppp=e[0],effect_support=e[3],teammate_shot_delta=teammate,
                        teammate_support=tc,replacement=replacement["name"] if replacement else None,replacement_creation_gap=gap,
                        replacement_out_history_n=len(rr),adapt_delta=delta,adapt_support=ac,absence_stage=stage))
                    if not p["out"]:continue
                    vals["missing_keys"]+=1
                    vals["dep_index"]+=score/100*cov;vals["dep_coverage"]+=cov
                    vals["dep_ppp"]+=e[0];vals["dep_quick"]+=e[1];vals["dep_three"]+=e[2]
                    vals["dep_team_shots"]+=teammate;vals["dep_shot_coverage"]+=tc
                    vals["replacement_creation_gap"]+=gap;vals["replacement_efficiency_gap"]+=effgap
                    vals["replacement_history"]+=rh*support;vals["replacement_support"]+=support
                    vals["absence_stage"]+=min(stage,10)/10
                    vals["adapt_delta"]+=delta if stage>=4 else 0.;vals["adapt_support"]+=ac
                    # Interaction: historical redistribution toward faster/slower possessions
                    # multiplied by opposing defense's observed efficiency difference.
                    vals["match_shift"]+=e[1]*(vals["def_quick_ppp"]-vals["def_long_ppp"])*vals["match_support"]
                    audit["missing_key_contexts"]+=1
                    audit["possession_supported"]+=int(e[3]>0);audit["teammate_supported"]+=int(tc>0)
                    audit["replacement_supported"]+=int(replacement is not None);audit["replacement_absent_history_supported"]+=int(support>0)
                    audit["adaptation_supported"]+=int(ac>0)
                profiles[t0]=profile
                features.update({side+"_"+f:float(v) for f,v in vals.items()})
                keys_by_team[t0]=keys
                row=tg.get((g,t0));opp=tg.get((g,o))
                prior_opp=avg([z["ppp"] for z in df]) if len(df)>=5 else None
                pending.append((g,t0,key,names,g in known,keys,row,opp,prior_opp))
            result.append(features);players.extend(pg[g])
        # Advance all state only after the entire date has been predicted.
        for g,t0,key,names,known_report,keys,row,opp,prior_opp in pending:
            box=rawg.get((g,t0),{})
            # Count consecutive *reported* absences, not arbitrary bench minutes.
            for k in list(streak):
                if k[0]==t0 and (not known_report or k[1] not in names):del streak[k]
            if known_report:
                for n in names:streak[(t0,n)]+=1
            for p in keys:
                if not p["out"] or p["pid"] in box or not box:continue
                n=name_key(p["name"]);akey=key+(n,)
                replacements[akey].append(box)
                if row is not None and prior_opp is not None:
                    adaptation[akey].append((streak[(t0,n)],row["ppp"]-prior_opp))
            if row is not None and opp is not None:
                hist[key].append(row);defense[key].append(opp)
            if (g,t0) in sg:
                pilot=old.PILOTS.get(t0,[None])[0]
                shot_hist[key+(pilot,)].append(sg[(g,t0)])
            for pid,v in box.items():roles[t0][pid].append((idx[t0],v));last_team[pid]=t0
            idx[t0]+=1
        for z in players:
            contexts[(int(z["season"]),z["team"],z["coach"],str(z["pid"]))].append(z)
    return d.merge(pd.DataFrame(result),on="game_id",validate="one_to_one"),profiles,dict(audit)
def paired_total(q,m,reference="B_POINTS"):
    delta=(q[m+"_t"]-q.total).abs()-(q[reference+"_t"]-q.total).abs()
    blocks=[v.to_numpy() for _,v in delta.groupby(q.date.dt.strftime("%G-%V"))]
    rng=np.random.default_rng(42)
    boot=[np.concatenate([blocks[i] for i in rng.integers(len(blocks),size=len(blocks))]).mean() for _ in range(1000)] if len(blocks)>=5 else []
    return {"delta_total_mae":float(delta.mean()),"ci95_week":list(map(float,np.quantile(boot,[.025,.975]))) if boot else None}
def calibration(q,m):
    p=q[m+"_p"];y=(q.margin>0).astype(float);bins=[]
    for lo in np.linspace(0,.8,5):
        hi=lo+.2; mask=(p>=lo)&((p<hi) if hi<.99999 else (p<=1))
        if mask.any():bins.append({"n":int(mask.sum()),"mean_p":float(p[mask].mean()),"win_rate":float(y[mask].mean())})
    return {"ece":sum(b["n"]*abs(b["mean_p"]-b["win_rate"]) for b in bins)/len(q),"bins":bins}
def walk(d,eligible):
    d=d[d.known_report.astype(str).str.lower().isin(["true","1"])].copy()
    p=[];case=[]
    for month in sorted(d.loc[d.season>=2026,"month"].unique()):
        test=d[(d.month==month)&(d.season>=2026)]
        train=d[(d.date<test.date.min())&(d.season>=2024)&d.game_id.isin(eligible)]
        if len(train)<1000:continue
        z=test[["game_id","date","season","home","away","margin","total","h_missing_keys","a_missing_keys","h_out_key_count","a_out_key_count","h_dep_coverage","a_dep_coverage"]].copy()
        for m,e in MODELS.items():
            pm,sd=base.pred_fit(train,test,base.cols(base.CORE_M,e),"margin_live")
            pt,_=base.pred_fit(train,test,base.cols(base.CORE_T,e),"total_live")
            z[m+"_m"]=pm;z[m+"_t"]=pt;z[m+"_p"]=np.clip(norm.cdf(pm/sd),base.EPS,1-base.EPS)
        z["train_n"]=len(train)
        case.append(z[z.date==CUTOFF])
        p.append(z[(z.date<CUTOFF)&z.game_id.isin(eligible)])
    p=pd.concat(p,ignore_index=True);case=pd.concat(case,ignore_index=True)
    if p.empty:raise ValueError("no holdout")
    result={}
    for label,q in [("all",p),("key_out_original",p[(p.h_out_key_count+p.a_out_key_count)>0]),("key_out_expanded",p[(p.h_missing_keys+p.a_missing_keys)>0])]:
        if q.empty:continue
        result[label]={"n":len(q),"models":{m:base.metrics(q,m) for m in MODELS},
          "vs_B":{m:{"logloss":base.paired(q,m),"total":paired_total(q,m)} for m in MODELS if m!="B_POINTS"},
          "incremental":{m:{"logloss":base.paired(q,m,prev),"total":paired_total(q,m,prev)} for prev,m in zip(MODELS,list(MODELS)[1:])},
          "calibration":{m:calibration(q,m) for m in MODELS}}
    return p,case,result
def market(p):
    f=list(Path("prior").rglob("final_market_matched.csv"))
    if not f:return {"status":"unavailable"}
    q=pd.read_csv(f[0],dtype={"game_id":str}).drop_duplicates("game_id",keep=False)
    q=p.merge(q[["game_id","close_home_moneyline","close_away_moneyline"]],on="game_id")
    a,b=q.close_home_moneyline.to_numpy(float),q.close_away_moneyline.to_numpy(float)
    valid=np.isfinite(a)&np.isfinite(b)&(abs(a)>=100)&(abs(b)>=100);q=q[valid].copy();a,b=a[valid],b[valid]
    def imp(x):return np.where(x>0,100/(x+100),abs(x)/(abs(x)+100))
    q["book"]=imp(a)/(imp(a)+imp(b));res={}
    for k,g in [("all",q),("key_out_expanded",q[(q.h_missing_keys+q.a_missing_keys)>0])]:
        if not len(g):continue
        y=(g.margin>0).to_numpy(float);b=g.book.to_numpy()
        res[k]={"n":len(g),"book":{"accuracy":float(np.mean((b>=.5)==y)),"logloss":float(base.losses(y,b).mean()),"brier":float(np.mean((b-y)**2))},"models":{m:base.metrics(g,m) for m in MODELS}}
    return res
def main():
    OUT.mkdir(parents=True,exist_ok=True)
    d=pd.read_csv(loc("prior_impact","pregame_features.csv"),dtype={"game_id":str},low_memory=False)
    d["date"]=pd.to_datetime(d.date);d=d[d.date<=CUTOFF].copy()
    d["margin_live"]=d.home_live_pts-d.away_live_pts;d["total_live"]=d.home_live_pts+d.away_live_pts
    d["margin"]=d.home_pts-d.away_pts;d["total"]=d.home_pts+d.away_pts;d["month"]=d.date.dt.strftime("%Y-%m")
    t=pd.read_parquet(loc("prior_tactical","team_tactical_game.parquet"));p=pd.read_parquet(loc("prior_followup","player_context_game_extended.parquet"))
    shots=pd.read_parquet(loc("prior_execution","teammate_shot_context.parquet"))
    raw=base.read_box();sources=base.src.download_archives(base.REPORTS)
    known,out,coverage=base.reports(d,base.schedule(),sources)
    # Intersect pregame known-report sets; do not silently select contradictory reports.
    known=known&set(d.loc[d.known_report.astype(str).str.lower().isin(["true","1"]),"game_id"])
    d["known_report"]=d.game_id.isin(known)
    lookup={}
    for s in base.SEASONS:
        q=pd.read_parquet(base.REPORTS/f"player_seasons_{s}.parquet")
        q["n"]=q.name.map(name_key);q["pid"]=q.player_id.astype(str)
        lookup[s]=q.drop_duplicates(["n","pid"]).drop_duplicates("n",keep=False).set_index("n").pid.to_dict()
    f,profiles,audit=build(d,t,p,shots,raw,known,out,lookup)
    eligible=set(t.game_id.astype(str));pred,case,res=walk(f,eligible)
    f.to_csv(OUT/"pregame_features.csv",index=False);pred.to_csv(OUT/"predictions.csv",index=False)
    report={"scope":"Exploratory reuse of historical holdout. Fixed A-F ablation; no odds used for fitting; no named play-type labels. Prior dates only, same-season coach-segment tactical contexts; six named coach tenures and six stars with teammate-shot data, other teams use team-season proxy. TDI weights fixed, not a probability. Role histories can carry across seasons for same team, if explicit Out and within 150 observed team games. Replacement candidates not confirmed Out; uncertain statuses not assumed confirmed available. Stage counts consecutive archived report Out, not actual injury duration. Multiple tests, no causal claims. Research only.",
      "coverage":coverage,"audit":audit,"profiles":profiles,"results":res,"market":market(pred),"case_lal":json.loads(case[(case.home=="LAL")&(case.away=="PHI")].to_json(orient="records",date_format="iso"))}
    (OUT/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print("TACTICAL_LAB_BEGIN",flush=True);print(json.dumps(report,allow_nan=False),flush=True);print("TACTICAL_LAB_END",flush=True)
if __name__=="__main__":main()
