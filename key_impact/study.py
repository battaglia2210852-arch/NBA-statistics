"""Pregame dependency audit. Research only; never edits production or odds.
Fixed evaluation: seasons ending 2026 and 2027, before 2026-12-25.
All features for game g are based on earlier games and report <= tipoff-30m.
Dec 25 is a separately reported diagnostic, excluded from fitting and scoring.
"""
import json
from collections import defaultdict, deque
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from experiments import player_points_return as src
from research import live_team_walk_forward as live

SEASONS = tuple(range(2023, 2028))
CUTOFF = pd.Timestamp("2026-12-25")
EPS = 1e-6
ROOT = Path("dati")
REPORTS = ROOT / "official_reports"
OUT = Path("key_impact/results")
METRICS = ("off_adj", "net_adj", "pace", "ast_fg_pct", "efg_pct", "tov_pct", "three_pct")
FIELDS = ("minutes", "points", "assists", "fga", "fgm", "fta", "tpa", "tpm", "oreb", "tov")
CORE_M = ["diff", "elo", "bh", "bw"]
CORE_T = ["somma", "bh", "bw"]
ABS = ["out_points"]
ROLE = ["out_usage", "out_creation", "out_key_score", "out_key_count", "replacement_gap"]
HIST = ["hist_net", "hist_off", "hist_pace", "hist_coverage"]
MODELS = {"A_CORE": [], "B_POINTS": ABS, "C_ROLE": ABS+ROLE, "D_CONTEXT": ABS+ROLE+HIST}


def read_box():
    aliases = dict(fga="field_goals_attempted", fgm="field_goals_made",
                   fta="free_throws_attempted", tpa="three_point_field_goals_attempted",
                   tpm="three_point_field_goals_made", oreb="offensive_rebounds", tov="turnovers")
    keys = ["season_type", "game_id", "game_date", "athlete_id", "athlete_display_name",
            "team_abbreviation", "opponent_team_abbreviation", "home_away", "minutes",
            "points", "assists"]
    parts = []
    for s in SEASONS:
        path = ROOT / f"player_box_{s}.csv"
        d = pd.read_csv(path, usecols=keys+list(aliases.values()), dtype={"game_id":str,"athlete_id":str}, low_memory=False)
        d = d.rename(columns={v:k for k,v in aliases.items()})
        d = d[d.season_type.astype(str).str.strip()=="2"].copy()
        for c in FIELDS:
            d[c] = pd.to_numeric(d[c], errors="coerce")
        d = d[(d.minutes>0)&d.points.notna()].dropna(subset=["athlete_id","game_id","athlete_display_name"])
        if d[list(FIELDS)].isna().any().any():
            raise ValueError(f"{s}: missing box-score stats in appearance rows")
        if d.duplicated(["game_id","athlete_id"]).any():
            raise ValueError(f"{s}: duplicate player appearance")
        d["season"]=s
        d["date"]=pd.to_datetime(d.game_date).dt.normalize()
        d["team"]=d.team_abbreviation.map(src.team_key)
        d["opp"]=d.opponent_team_abbreviation.map(src.team_key)
        d["name"]=d.athlete_display_name.map(src.name_key)
        parts.append(d)
    return pd.concat(parts,ignore_index=True)


def schedule():
    out = []
    for s in SEASONS:
        d=pd.read_csv(ROOT/f"schedule_{s}.csv",usecols=["id","date"],dtype={"id":str})
        d["tipoff"]=pd.to_datetime(d.date,utc=True,errors="coerce")
        d["season"]=s
        out.append(d.rename(columns={"id":"game_id"})[["game_id","season","tipoff"]])
    d=pd.concat(out,ignore_index=True).dropna(subset=["tipoff"]).drop_duplicates()
    if d.duplicated(["season","game_id"]).any(): raise ValueError("ambiguous schedule")
    return d


def select_pregame_reports(reports, mapped, teams, players, minutes=30):
    """Match exact game identity; filter THEN select last entire game report.
    No report timestamp or no complete mapping => no known pregame report.
    """
    r=reports.copy()
    r["nba_game"]=r.game_id.astype(str)
    r["report_time"]=pd.to_datetime(r.report_time,utc=True,errors="coerce")
    r=r.merge(mapped[["nba_game","game_id","tipoff"]].rename(columns={"game_id":"espn_game"}),
              on="nba_game",how="inner",validate="many_to_one")
    r=r[r.report_time.notna()&(r.report_time<=r.tipoff-pd.Timedelta(minutes=minutes))].copy()
    r=r[r.report_time==r.groupby("nba_game").report_time.transform("max")]
    known=set(r.espn_game.astype(str))
    r["team"]=r.team_id.astype(str).map(teams)
    r["name"]=r.player_id.astype(str).map(players)
    r["status"]=r.status.astype(str).str.strip().str.lower()
    out = defaultdict(set)
    ambiguous=set()
    for (gid,team,name), group in r.dropna(subset=["team","name"]).groupby(["espn_game","team","name"]):
        statuses=set(group.status)
        if len(statuses)>1:
            ambiguous.add(str(gid))
        elif "out" in statuses:
            out[(str(gid),team)].add(name)
    # When any conflicting identity/status exists, omit the game from paired evaluation.
    known-=ambiguous
    return known,dict(out),{"report_rows":int(len(r)),"unmatched_out_rows":int(((r.status=="out")&(r["team"].isna()|r["name"].isna())).sum()),"conflicting_games":len(ambiguous)}


def reports(frame, sched, sources):
    known=set(); out={}; coverage={}
    for s in SEASONS:
        g=frame[frame.season==s]
        try:
            if any("error" in sources[f"{s}/{ds}"] for ds in src.DATASETS):
                raise ValueError("historical report source unavailable")
            rr,teams,players,gg=[pd.read_parquet(REPORTS/f"{ds}_{s}.parquet") for ds in src.DATASETS]
            tm=teams[teams.is_nba==True].set_index(teams[teams.is_nba==True].team_id.astype(str)).nba_abbrev.map(src.team_key)
            p=players[["player_id","name"]].dropna().copy()
            p["player_id"]=p.player_id.astype(str);p["name"]=p.name.map(src.name_key)
            p=p.drop_duplicates().drop_duplicates("player_id",keep=False).set_index("player_id")["name"]
            gg=gg[gg.game_type=="regular_season"].copy()
            gg["nba_game"]=gg.game_id.astype(str);gg["date"]=pd.to_datetime(gg.game_date).dt.normalize()
            gg["home"]=gg.home_team_id.astype(str).map(tm);gg["away"]=gg.away_team_id.astype(str).map(tm)
            gg=gg.dropna(subset=["home","away"]).drop_duplicates(["date","home","away"],keep=False)
            mapped=g[["game_id","date","home","away"]].merge(gg[["nba_game","date","home","away"]],on=["date","home","away"],validate="one_to_one")
            mapped=mapped.merge(sched[sched.season==s][["game_id","tipoff"]],on="game_id",validate="one_to_one")
            kk,oo,detail=select_pregame_reports(rr,mapped,tm,p)
            known.update(kk);out.update(oo)
            coverage[str(s)]={"games":len(g),"mapped_tipoff":len(mapped),"known_pregame":len(kk),**detail}
        except Exception as e:
            coverage[str(s)]={"games":len(g),"error":str(e)[:400]}
    return known,out,coverage


def role_score(usage, creation, minutes):
    # Fixed heuristic, not learned from future outcomes; offensive orchestration proxy.
    return .45*usage/.28 + .40*creation/.35 + .15*minutes/36


def rank_players(history, i, last_team, team):
    # History stores per-appearance shares; shares are relative to that team's totals.
    players=[]
    for pid,q in history.items():
        if last_team.get(pid)!=team: continue
        vals=[x for ix,x in q if i-25<=ix<i]
        if len(vals)<8: continue
        ar=np.array([v[1] for v in vals],float)
        mn,pts,usage,creation=ar.mean(axis=0)
        if mn<22: continue
        players.append(dict(id=pid,name=vals[-1][0],minutes=float(mn),points=float(pts),
                            usage=float(usage),creation=float(creation),score=float(role_score(usage,creation,mn)),
                            appearances=len(vals)))
    players.sort(key=lambda x:(-x["score"],x["id"]))
    keys=[]
    if players:
        keys.append(players[0])
        if len(players)>1 and players[1]["score"]>=.80*players[0]["score"] and players[1]["minutes"]>=26:
            keys.append(players[1])
    return players,keys


def effect_summary(items,i):
    v=[(s,x) for ix,s,x in items if i-60<=ix<i]
    a=np.array([x for s,x in v if s=="with"]);b=np.array([x for s,x in v if s=="out"])
    na,nb=len(a),len(b)
    result={"with_n":na,"out_n":nb,"reliable":bool(na>=8 and nb>=3)}
    if na and nb:
        delta=b.mean(0)-a.mean(0)
        result["with"]=dict(zip(METRICS,map(float,a.mean(0))))
        result["without"]=dict(zip(METRICS,map(float,b.mean(0))))
        result["delta"]=dict(zip(METRICS,map(float,delta)))
    if result["reliable"]:
        w=(nb/(nb+12))*(na/(na+12))
        result["shrunken"]=dict(zip(METRICS,map(float,delta*w)))
    else:
        result["shrunken"]={m:0. for m in METRICS}
    return result


def team_box(g):
    sums=g[list(FIELDS)].sum()
    poss=max(1.,sums.fga+.44*sums.fta-sums.oreb+sums.tov)
    duration=sums.minutes/5
    return dict(poss=poss,pace=poss*48/max(1.,duration),points=sums.points,
                ast_fg_pct=100*sums.assists/max(1.,sums.fgm),
                efg_pct=100*(sums.fgm+.5*sums.tpm)/max(1.,sums.fga),
                tov_pct=100*sums.tov/poss,three_pct=100*sums.tpa/max(1.,sums.fga),
                usage_total=max(1.,sums.fga+.44*sums.fta+sums.tov),ast_total=max(1.,sums.assists))


def empty_features():
    return {k:0. for k in ABS+ROLE+HIST}


def pregame_features(history,effects,i,last_team,team,reported_names):
    eligible,keys=rank_players(history,i,last_team,team)
    name_map=defaultdict(list)
    for pid,q in history.items():
        vals=[v for ix,v in q if i-10<=ix<i]
        if vals and last_team.get(pid)==team:
            name_map[src.name_key(vals[-1][0])].append(pid)
    out_ids={pids[0] for n,pids in name_map.items() if n in reported_names and len(pids)==1}
    # The points-only comparator mirrors historical recent rotation rule.
    f=empty_features()
    for pid in out_ids:
        vals=[v[1] for ix,v in history[pid] if i-10<=ix<i]
        if not vals: continue
        mn,pts,usage,creation=np.mean(vals,axis=0)
        if mn>=15:
            f["out_points"]+=pts;f["out_usage"]+=usage;f["out_creation"]+=creation
    # For key players, use the 25-game ranking even if they missed the last 10.
    # This permits a team-specific absence history after extended absence.
    missing=[p for p in keys if src.name_key(p["name"]) in reported_names and
             sum(src.name_key(v["name"])==src.name_key(p["name"]) for v in eligible)==1]
    f["out_key_count"]=len(missing)
    f["out_key_score"]=sum(p["score"] for p in missing)
    available=[p["creation"] for p in eligible if src.name_key(p["name"]) not in reported_names]
    f["replacement_gap"]=max(0.,max([p["creation"] for p in missing],default=0.)-max(available,default=0.)) if missing else 0.
    details=[]
    for p in keys:
        q=effect_summary(effects[p["id"]],i)
        pp={**p,**q,"reported_out":p in missing}
        details.append(pp)
        if p in missing:
            f["hist_net"]+=q["shrunken"]["net_adj"];f["hist_off"]+=q["shrunken"]["off_adj"]
            f["hist_pace"]+=q["shrunken"]["pace"];f["hist_coverage"]+=int(q["reliable"])
    return f,details


def build(frame,raw,known,out):
    groups={(int(s),str(g),t):v for (s,g,t),v in raw.groupby(["season","game_id","team"],sort=False)}
    hist=defaultdict(lambda:defaultdict(deque));effects=defaultdict(lambda:defaultdict(deque))
    # Separate season/team history: a traded player's old role is not assumed on new team.
    idx=defaultdict(int); last_team={}; ratings=defaultdict(lambda:np.array([112.,112.]))
    latest_profiles={}; final_profiles=None; features=[]; out_contradictions=0; missing_box=0
    for date, games in frame.groupby("date",sort=True):
        if date>=CUTOFF and final_profiles is None:
            final_profiles={}
            for (se,t),h in hist.items():
                if se!=2027: continue
                _,detail=pregame_features(h,effects[(se,t)],idx[(se,t)],last_team,t,set())
                final_profiles[t]=detail
        # All games on a date see same preceding-day state; no same-day lookahead.
        pending=[]
        for row in games.itertuples(index=False):
            s,g,h,a=int(row.season),str(row.game_id),row.home,row.away
            if (s,g,h) not in groups or (s,g,a) not in groups:
                missing_box+=1; continue
            gh,ga=groups[s,g,h],groups[s,g,a]
            v={}; keydetails={}
            for side,t in [("h",h),("a",a)]:
                k=s,t;i=idx[k];names=out.get((g,t),set()) if g in known else set()
                f,details=pregame_features(hist[k],effects[k],i,last_team,t,names)
                v.update({side+"_"+c:float(z) for c,z in f.items()})
                keydetails[side]=details
                latest_profiles[t]=details
            v.update(game_id=g,known_report=g in known,
                     key_h="|".join(p["name"] for p in keydetails["h"] if p["reported_out"]),
                     key_a="|".join(p["name"] for p in keydetails["a"] if p["reported_out"]))
            features.append(v)
            bh,ba=team_box(gh),team_box(ga)
            possessions=max(1.,(bh["poss"]+ba["poss"])/2)
            for t,opp,gg,bb,bo in [(h,a,gh,bh,ba),(a,h,ga,ba,bh)]:
                k=s,t
                off=100*bb["points"]/possessions;deff=100*bo["points"]/possessions
                ro=ratings[k];rp=ratings[s,opp]
                off_adj=off-(ro[0]+rp[1])/2
                def_adj=deff-(ro[1]+rp[0])/2
                vec=np.array([off_adj,off_adj-def_adj,bb["pace"],bb["ast_fg_pct"],bb["efg_pct"],bb["tov_pct"],bb["three_pct"]])
                pending.append((k,g,gg,bb,vec,off,deff))
        for k,g,gg,bb,vec,off,deff in pending:
            s,t=k;i=idx[k]
            # Historical played/confirmed-OUT labels are permitted only AFTER the game.
            played=set(gg.athlete_id); names=out.get((g,t),set()) if g in known else set()
            for pid,q in hist[k].items():
                if not q or last_team.get(pid)!=t: continue
                listed=src.name_key(q[-1][1][0]) in names
                if pid in played:
                    out_contradictions+=int(listed)
                    effects[k][pid].append((i,"with",vec))
                elif listed:
                    effects[k][pid].append((i,"out",vec))
            for p in gg.itertuples(index=False):
                x=np.array([p.minutes,p.points,(p.fga+.44*p.fta+p.tov)/bb["usage_total"],p.assists/bb["ast_total"]])
                hist[k][p.athlete_id].append((i,(p.athlete_display_name,x)))
                last_team[p.athlete_id]=t
            ratings[k]=.92*ratings[k]+.08*np.array([off,deff])
            idx[k]+=1
    if final_profiles is None:
        final_profiles={}
        for (se,t),h in hist.items():
            if se!=2027: continue
            _,detail=pregame_features(h,effects[(se,t)],idx[(se,t)],last_team,t,set())
            final_profiles[t]=detail
    return frame.merge(pd.DataFrame(features),on="game_id",validate="one_to_one"),final_profiles,{"missing_box":missing_box,"past_report_out_but_played":out_contradictions}


def cols(core,extra):
    return core+[side+"_"+c for c in extra for side in ["h","a"]]


def pred_fit(train,test,features,target):
    # Same ridge standardization and penalty for all candidates.
    model=make_pipeline(StandardScaler(),Ridge(alpha=20.))
    model.fit(train[features],train[target]);p=model.predict(test[features])
    sd=max(1.,float(np.std(train[target]-model.predict(train[features]),ddof=1)))
    return p,sd


def walk(frame):
    d=frame[frame.known_report].copy()
    d["margin_live"]=d.home_live_pts-d.away_live_pts;d["total_live"]=d.home_live_pts+d.away_live_pts
    d["margin"]=d.home_pts-d.away_pts;d["total"]=d.home_pts+d.away_pts
    d["month"]=d.date.dt.strftime("%Y-%m")
    predictions=[];case=[]
    for month in sorted(d.loc[d.season>=2026,"month"].unique()):
        test=d[(d.month==month)&(d.season>=2026)&(d.date<=CUTOFF)].copy()
        if test.empty: continue
        train=d[(d.date<test.date.min())&(d.date<CUTOFF)&(d.season>=2024)]
        if len(train)<1500: continue
        out=test[["game_id","date","season","home","away","margin","total","home_pts","away_pts","h_out_key_count","a_out_key_count","h_out_key_score","a_out_key_score","h_hist_coverage","a_hist_coverage","key_h","key_a"]].copy()
        for name,extra in MODELS.items():
            pm,sd=pred_fit(train,test,cols(CORE_M,extra),"margin_live")
            pt,_=pred_fit(train,test,cols(CORE_T,extra),"total_live")
            out[name+"_m"]=pm;out[name+"_t"]=pt;out[name+"_p"]=np.clip(norm.cdf(pm/sd),EPS,1-EPS)
        out["train_n"]=len(train)
        predictions.append(out[out.date<CUTOFF])
        case.append(out[(out.date==CUTOFF)&(out.home=="LAL")&(out.away=="PHI")])
    if not predictions or sum(map(len,predictions))==0:
        raise RuntimeError("no pregame-covered holdout games")
    return pd.concat(predictions,ignore_index=True),pd.concat(case,ignore_index=True) if case else pd.DataFrame()


def losses(y,p): return -(y*np.log(p)+(1-y)*np.log(1-p))
def metrics(g,m):
    p=g[m+"_p"].to_numpy();y=(g.margin>0).to_numpy(float)
    return dict(n=len(g),accuracy=float(np.mean((p>=.5)==y)),logloss=float(losses(y,p).mean()),
                brier=float(np.mean((p-y)**2)),margin_mae=float(np.abs(g.margin-g[m+"_m"]).mean()),
                total_mae=float(np.abs(g.total-g[m+"_t"]).mean()))

def paired(g,m,base="B_POINTS"):
    y=(g.margin>0).to_numpy(float)
    delta=losses(y,g[m+"_p"].to_numpy())-losses(y,g[base+"_p"].to_numpy())
    weeks=g.date.dt.strftime("%G-%V").to_numpy()
    blocks=[delta[weeks==w] for w in np.unique(weeks)]
    rng=np.random.default_rng(42)
    boot=[np.concatenate([blocks[i] for i in rng.integers(0,len(blocks),len(blocks))]).mean() for _ in range(1000)] if len(blocks)>=5 else []
    return {"delta_logloss":float(delta.mean()),"ci95_week":list(map(float,np.quantile(boot,[.025,.975]))) if boot else None}


def summarize(p):
    out={}
    for se,g in [("pooled",p),*[(str(se),g) for se,g in p.groupby("season")]]:
        key=(g.h_out_key_count+g.a_out_key_count)>0
        groups={"all":g,"key_out":g[key],"one_side_key_out":g[(g.h_out_key_count>0)^(g.a_out_key_count>0)],
                "no_key_out":g[~key],"historical_effect_known":g[(g.h_hist_coverage+g.a_hist_coverage)>0]}
        out[se]={k:{"models":{m:metrics(z,m) for m in MODELS},
                        "paired_vs_points":{m:paired(z,m) for m in ("C_ROLE","D_CONTEXT")}}
                 for k,z in groups.items() if len(z)}
    return out


def market_compare(p):
    f=Path("prior/final_market_matched.csv")
    if not f.exists():return {"status":"unavailable"}
    q=pd.read_csv(f,dtype={"game_id":str},low_memory=False)
    req=["game_id","close_home_moneyline","close_away_moneyline"]
    q=q.drop_duplicates("game_id",keep=False)
    d=p.merge(q[req],on="game_id",validate="one_to_one")
    a,b=d.close_home_moneyline.to_numpy(float),d.close_away_moneyline.to_numpy(float)
    valid=np.isfinite(a)&np.isfinite(b)&(np.abs(a)>=100)&(np.abs(b)>=100)
    d=d[valid].copy();a,b=a[valid],b[valid]
    prob=lambda x:np.where(x>0,100/(x+100),np.abs(x)/(np.abs(x)+100))
    d["bookp"]=prob(a)/(prob(a)+prob(b))
    result={}
    for label,g in [("all",d),("key_out",d[(d.h_out_key_count+d.a_out_key_count)>0])]:
        if not len(g):continue
        y=(g.margin>0).to_numpy(float)
        result[label]={"n":len(g),"book":{"accuracy":float(np.mean((g.bookp>=.5)==y)),
                        "logloss":float(losses(y,g.bookp).mean()),"brier":float(np.mean((g.bookp-y)**2))},
                       "models":{m:metrics(g,m) for m in MODELS}}
    return result


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    raw=read_box()
    matches,mismatch=live.load_live_style_matches()
    frame=live.build_live_core_features(matches)
    frame["date"]=pd.to_datetime(frame.date)
    frame=frame[frame.date<=CUTOFF].copy()
    frame["home"]=frame.home.map(src.team_key);frame["away"]=frame.away.map(src.team_key)
    sources=src.download_archives(REPORTS)
    known,out,coverage=reports(frame,schedule(),sources)
    print("REPORT COVERAGE",json.dumps(coverage),flush=True)
    frame,profiles,checks=build(frame,raw,known,out)
    p,case=walk(frame)
    result={"scope":"Historical pregame reports at least 30 min before scheduled start; 2025/26 and 2026/27 to Dec 24 OOS, monthly expanding; Dec 25 diagnostic excluded; no market odds used in fit. All candidates use same known-report games. B is a leakage-free points-only replay, not exact live model. Key role is a fixed possession-ending/assist/minute proxy, not measured tracking or playtype. Same-season 25-game role, 60-game prior with-vs-Out opponent/form-adjusted residual with sample shrinkage. Noncausal.",
            "coverage":coverage,"source_checks":checks,"sources":sources,"scoreboard_mismatches":mismatch,
            "results":summarize(p),"market":market_compare(p),
            "primary_profiles":profiles,"case_lal":json.loads(case.to_json(orient="records",date_format="iso"))}
    (OUT/"report.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    p.to_csv(OUT/"predictions.csv",index=False);frame.to_csv(OUT/"pregame_features.csv",index=False)
    compact={k:result[k] for k in ["coverage","source_checks","results","market","case_lal"]}
    compact["primary_profiles"]={t:[{k:p[k] for k in ["name","minutes","usage","creation","score","with_n","out_n","reliable","delta"] if k in p} for p in ps] for t,ps in profiles.items()}
    print("KEY_IMPACT_REPORT_BEGIN",flush=True);print(json.dumps(compact,allow_nan=False),flush=True);print("KEY_IMPACT_REPORT_END",flush=True)


if __name__=="__main__":
    main()
