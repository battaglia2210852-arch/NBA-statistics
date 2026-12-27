"""Research only. Matched teammate shot quality and confirmed-absence replay."""
from collections import defaultdict, Counter, deque
from pathlib import Path
import json, hashlib
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.optimize import minimize
from sklearn.linear_model import Ridge
from tracking_research import study as tr
from tactical_lab import study as lab
from key_impact import study as base
from league_execution import study as league
from experiments.player_points_return import name_key, team_key

OUT=Path('adjusted_tracking/results')
CACHE=Path('adjusted_tracking/cache')
SEASON=2027
MIN_HISTORY_GAMES=3
MIN_ABS_GAMES=3
MIN_MATCH=30
LAG=2
ALPHA=100.
BASE='I_OPPORTUNITY'
MODEL='V_MATCHED_ABSENCE'

def lineups(times, roster):
    """Only exactly five clearly active players. No substitution-tick inference."""
    times=np.asarray(times,float); act=[]; boundary=np.zeros(len(times),bool); ids=[]
    for pid,st in sorted(roster.items()):
        st=np.asarray(st,float)
        if not len(st):continue
        boundary|=np.isin(times,st.ravel())
        act.append(np.any((times[:,None]>st[:,0])&(times[:,None]<st[:,1]),axis=1));ids.append(pid)
    if not act:return [None]*len(times)
    a=np.asarray(act).T
    return [tuple(np.array(ids)[row]) if not b and int(row.sum())==5 else None for row,b in zip(a,boundary)]

def shot_groups(a, fields):
    return {k if isinstance(k,tuple) else (k,):(len(g),float(g.xpts.sum())) for k,g in a.groupby(fields,sort=False)}

def overlap(on,off,fields):
    a=shot_groups(on,fields);b=shot_groups(off,fields)
    n=0;s=0.
    for k in a.keys()&b.keys():
        na,va=a[k];nb,vb=b[k];w=min(na,nb);n+=w;s+=w*(vb/nb-va/na)
    return n,s

def shared_four(on,off,pid):
    """Greedy, non-reused paired attempts: same shooter and opponent five,
    four non-focal teammates must all remain on the court; nearest time."""
    edges=[]
    for i,a in enumerate(on.itertuples(index=False)):
        target=set(a.own_lineup)-{pid}
        for j,b in enumerate(off.itertuples(index=False)):
            if a.shooter==b.shooter and a.opp_lineup==b.opp_lineup and target<=set(b.own_lineup):
                edges.append((abs(a.time-b.time),i,j,b.xpts-a.xpts))
    useda=set();usedb=set();s=0.
    for _,i,j,d in sorted(edges):
        if i not in useda and j not in usedb:
            useda.add(i);usedb.add(j);s+=d
    return len(useda),s

def build_shots(matched,ctx,team,t,rot,teams):
    ids={team_key(z.nba_abbrev):str(z.team_id) for z in teams[teams.is_nba==True].itertuples(index=False)}
    r=rot.copy();r['nba_game']=tr.gid_col(r.game_id);r['tid']=tr.id_col(r.team_id);r['pid']=tr.id_col(r.player_id)
    rosters=defaultdict(dict)
    for (g,tm,p),q in r.groupby(['nba_game','tid','pid'],sort=False):
        v=q[['in_time','out_time']].to_numpy(float)
        v=v[v[:,1]>v[:,0]]
        if len(v):rosters[(g,tm)][p]=v
    tg=t.copy();tg['nba_game']=tr.gid_col(tg.nba_game);tg['game_id']=tg.game_id.astype(str)
    tg=tg.merge(team[['game_id','team']],on=['game_id','team'],validate='one_to_one')
    cg={(str(g),tm):q for (g,tm),q in ctx.groupby(['game_id','team'],sort=False)}
    sg={(g,tm):q for (g,tm),q in matched.groupby(['nba_game','tid'],sort=False)}
    contexts=[];pairs=[];audit=Counter();pilots={list(v)[0] for v in tr.PILOTS.values()}
    # Opponent defensive bucket from earlier matched team games (not present game).
    hist=defaultdict(lambda:deque(maxlen=15));pending=deque();bands={}
    for date,df in team.sort_values('date').groupby('date',sort=True):
        while pending and pending[0][0]<=date-pd.Timedelta(days=LAG):
            _,tm,n,x=pending.popleft();hist[tm].append((n,x))
        for z in df.itertuples(index=False):
            vs=hist[z.team]
            x=100*sum(v[1] for v in vs)/sum(v[0] for v in vs) if len(vs)>=5 else None
            bands[(str(z.game_id),z.team)]=None if x is None else int(np.digitize(x,[110.,117.]))
            pending.append((date,z.team,z.d0,z.d1))
    for z in tg.itertuples(index=False):
        k=(z.nba_game,ids[z.team]);op=(z.nba_game,ids[z.opponent])
        a=sg[k].copy().reset_index(drop=True);a['own_lineup']=lineups(a.time,rosters[k]);a['opp_lineup']=lineups(a.time,rosters[op])
        good=a.own_lineup.notna()&a.opp_lineup.notna()
        good&=pd.Series([p in v if v is not None else False for p,v in zip(a.shooter,a.own_lineup)],index=a.index)
        audit['matched_shots']+=len(a);audit['complete_lineup_shots']+=int(good.sum())
        a=a[good].copy()
        if a.empty:continue
        q=cg.get((str(z.game_id),z.team))
        if q is None:continue
        band=bands.get((str(z.game_id),z.opponent))
        for c in q.itertuples(index=False):
            pid=str(c.pid);v=a[a.shooter!=pid].copy()
            if v.empty:continue
            if c.v12>0: # confirmed game absence from frozen pregame report + no actual stints
                if pid in rosters[k]:audit['absence_rotation_conflict']+=1;continue
                v['state']='absent'
            else:
                if pid not in rosters[k]:continue
                v['state']=['on' if pid in l else 'bench' for l in v.own_lineup]
            on=v[v.state=='on'];off=v[v.state=='bench']
            if pid in pilots and not on.empty and not off.empty:
                for mode,fields in [('same_shooter',['shooter']),('same_shooter_opp5',['shooter','opp_lineup'])]:
                    n,s=overlap(on,off,fields);pairs.append((z.game_id,z.team,z.coach,pid,mode,n,s))
                n,s=shared_four(on,off,pid);pairs.append((z.game_id,z.team,z.coach,pid,'same_shooter_opp5_four_teammates',n,s))
            # compress to a game-specific shooter/state aggregate, then match absent
            # games to earlier played states, keeping opponent tier/site constant.
            g=v.groupby(['state','shooter'],sort=False).xpts.agg(['count','sum']).reset_index()
            for u in g.itertuples(index=False):
                contexts.append(dict(game_id=str(z.game_id),date=z.date,team=z.team,coach=z.coach,pid=pid,
                    opponent=z.opponent,side=z.side,band=band,state=u.state,shooter=u.shooter,n=int(u.count),xpts=float(u.sum)))
            audit['contexts']+=1
    return pd.DataFrame(contexts),pd.DataFrame(pairs,columns=['game_id','team','coach','pid','mode','n','sum_delta']),dict(audit)

def match_absence(current, hist, state, mode):
    """No future games or implicit absence. Match shooter and venue,
    exact opponent OR prior defensive-quality bucket; >=3 reference games."""
    weight=0;total=0.;refgames=set()
    for z in current.itertuples(index=False):
        if mode=='tier' and pd.isna(z.band):continue
        key=(z.team,z.coach,z.pid,z.shooter,z.side,state,mode,z.opponent if mode=='exact' else int(z.band))
        rows=hist.get(key,())
        games={r[0] for r in rows}
        if len(games)<MIN_HISTORY_GAMES:continue
        n=sum(r[1] for r in rows);x=sum(r[2] for r in rows)
        w=min(z.n,n)
        if w<=0:continue
        weight+=w;total+=w*(z.xpts/z.n-x/n);refgames|=games
    return weight,total,len(refgames)

def absence_replay(contexts):
    hist=defaultdict(lambda:deque(maxlen=60));pending=deque();rows=[]
    for date,day in contexts.sort_values('date').groupby('date',sort=True):
        while pending and pending[0][0]<=date-pd.Timedelta(days=LAG):
            _,key,row=pending.popleft();hist[key].append(row)
        for (g,t,c,p),q in day.groupby(['game_id','team','coach','pid'],sort=False):
            absent=q[q.state=='absent']
            if len(absent):
                for mode in ('exact','tier'):
                    for state in ('on','bench'):
                        w,s,n=match_absence(absent,hist,state,mode)
                        rows.append(dict(game_id=g,date=date,team=t,coach=c,pid=p,mode=mode,reference=state,n=w,sum_delta=s,refgames=n,absence_attempts=int(absent.n.sum())))
        for z in day[day.state.isin(['on','bench'])].itertuples(index=False):
            for mode in ('exact','tier'):
                if mode=='tier' and pd.isna(z.band):continue
                key=(z.team,z.coach,z.pid,z.shooter,z.side,z.state,mode,z.opponent if mode=='exact' else int(z.band))
                pending.append((date,key,(z.game_id,z.n,z.xpts)))
    return pd.DataFrame(rows)

def summarize(rows,variant):
    if rows.empty:return {}
    res={}
    for (t,c,p,m),g in rows.groupby(['team','coach','pid',variant],sort=False):
        q=g[g.n>0];n=q.n.sum();games=q.game_id.nunique()
        if not n:continue
        val=float(100*q.sum_delta.sum()/n)
        # Cluster bootstrap resampling complete games, not individual FGA.
        by=q.groupby('game_id')[['n','sum_delta']].sum().to_numpy(float)
        ci=None
        if games>=8:
            rng=np.random.default_rng(42);idx=rng.integers(len(by),size=(1000,len(by)));s=by[idx].sum(axis=1)
            ci=[float(v) for v in np.quantile(100*s[:,1]/s[:,0],[.025,.975])]
        res.setdefault(t,{}).setdefault(f'{c}|{p}',{})[str(m)]=dict(delta_xpts_per100_fga=val,matched_weight=int(n),games=int(games),game_bootstrap_ci95=ci)
    return res

def feature_value(rows):
    if not len(rows):return 0.,0
    n=sum(v[0] for v in rows);s=sum(v[1] for v in rows);games=len(rows)
    if games<MIN_ABS_GAMES or n<MIN_MATCH:return 0.,0
    # Deliberately heavy shrinkage with game-level and attempt-level support.
    return float(100*s/n*(games/(games+10.))*(n/(n+200.))),games

def build_features(d,absences,lookup):
    a=absences[(absences['mode']=='tier')&(absences.reference=='on')&(absences.n>0)].sort_values('date')
    days=list(a.groupby('date',sort=True));i=0;hist=defaultdict(lambda:deque(maxlen=30));ret=[];audit=Counter()
    for date,q in d.groupby('date',sort=True):
        while i<len(days) and days[i][0]<=date-pd.Timedelta(days=LAG):
            for z in days[i][1].itertuples(index=False):hist[(z.team,z.coach,z.pid)].append((z.n,z.sum_delta))
            i+=1
        for z in q.itertuples(index=False):
            row={'game_id':str(z.game_id),'date':date}
            for side,t in [('h',z.home),('a',z.away)]:
                coach=tr.tac.segment(SEASON,t,date)[2];value=0.;supported=0
                raw=getattr(z,'key_'+side)
                names=set(str(raw).split('|')) if pd.notna(raw) and str(raw) and str(z.known_report).lower() in ('true','1') else set()
                for nm in names:
                    audit['reported_key_out']+=1;pid=lookup.get(name_key(nm))
                    v,n=feature_value(hist[(t,coach,pid)])
                    if n:audit['supported_key_out']+=1;supported+=1;value+=v
                row[side+'_matched_abs']=float(value);row[side+'_matched_support']=supported
            ret.append(row)
    return pd.DataFrame(ret),dict(audit)

def design(q):
    h=q.h_matched_abs.to_numpy(float);a=q.a_matched_abs.to_numpy(float)
    return np.column_stack([h-a,h+a])

def correction(train,test):
    x=design(train);z=design(test);sd=np.maximum(1.,np.std(x,axis=0));x=x/sd;z=z/sd
    y=(train.margin>0).astype(float).to_numpy();off=logit(np.clip(train[BASE+'_p'],1e-6,1-1e-6))
    def fun(b):
        v=off+x@b
        return float(np.sum(np.logaddexp(0,v)-y*v)+.5*ALPHA*b@b),x.T@(expit(v)-y)+ALPHA*b
    sol=minimize(fun,np.zeros(x.shape[1]),jac=True,method='L-BFGS-B')
    if not sol.success:raise ValueError('logit did not converge')
    p=expit(logit(np.clip(test[BASE+'_p'],1e-6,1-1e-6))+np.clip(z@sol.x,-.10,.10))
    result=[p]
    for out,suf in [('margin','m'),('total','t')]:
        reg=Ridge(alpha=ALPHA,fit_intercept=False).fit(x,train[out]-train[BASE+'_'+suf])
        result.append(test[BASE+'_'+suf].to_numpy()+np.clip(reg.predict(z),-2,2))
    return result

def walk(pred,features,prev,eligible):
    d=pred.merge(features.drop(columns='date'),on='game_id',validate='one_to_one').merge(eligible[['game_id']],on='game_id')
    d=d.sort_values('date');res=[]
    for date,te in d.groupby('date',sort=True):
        train=d[d.date<date];te=te[te.game_id.isin(prev.game_id)]
        if len(train)<80 or te.empty:continue
        q=te.copy();q[MODEL+'_p'],q[MODEL+'_m'],q[MODEL+'_t']=correction(train,te);res.append(q)
    if not res:return pd.DataFrame(),{}
    q=pd.concat(res,ignore_index=True);out={}
    if set(q.game_id)!=set(prev.game_id):raise ValueError('holdout differs from previous frozen 220 game IDs')
    for label,g in [('all',q),('key_out',q[(q.h_out_key_count+q.a_out_key_count)>0]),('supported',q[(q.h_matched_support+q.a_matched_support)>0])]:
        if not len(g):continue
        out[label]={'n':len(g),'base':base.metrics(g,BASE),'candidate':base.metrics(g,MODEL),'paired_logloss':base.paired(g,MODEL,BASE),'paired_total':lab.paired_total(g,MODEL,BASE)}
    return q,out

def main():
    OUT.mkdir(parents=True,exist_ok=True);CACHE.mkdir(parents=True,exist_ok=True);league.CACHE=CACHE
    # Use the exact snapshot downloaded on 27 December; no refresh of shot data.
    f=lab.loc('prior_snapshot','game_report_shots_2027.parquet');v=hashlib.sha256(f.read_bytes()).hexdigest()
    if v!='5413770eb74a9b8e070f6b92f2b24e5b9b94f665a89097f21b5b306d42956c9e':raise ValueError('snapshot checksum mismatch')
    shot,_=tr.clean(pd.read_parquet(f))
    aux=[league.fetch((SEASON,x)) for x in ('game_events','game_rotations','team_seasons','player_seasons')]
    t=pd.read_parquet(lab.loc('prior_tactical','team_tactical_game.parquet'));t=t[t.season==SEASON].copy();t['date']=pd.to_datetime(t.date).dt.normalize();t=t[t.date<base.CUTOFF]
    oldteam=pd.read_parquet(lab.loc('prior_tracking','team_game_tracking.parquet'))
    t=t[t.game_id.astype(str).isin(oldteam.game_id.astype(str))]
    prior=pd.read_parquet(lab.loc('prior_league','league_shot_contexts.parquet'));prior=prior[prior.season==SEASON].copy()
    rot=league.load(SEASON,'game_rotations');teams=league.load(SEASON,'team_seasons')
    team,ctx,matched,audit=tr.build(t,prior,shot,league.load(SEASON,'game_events'),rot,teams)
    if set(team.game_id.astype(str))!=set(oldteam.game_id.astype(str)):raise ValueError('previous game coverage differs')
    print('MATCH_AUDIT',json.dumps(audit),flush=True)
    contexts,pairs,qa=build_shots(matched,ctx,team,t,rot,teams)
    print('LINEUP_AUDIT',json.dumps(qa),flush=True)
    absence=absence_replay(contexts)
    # Scope: six pilot stars for descriptive summaries; all pregame reported keys for features.
    pilot_ids={v[0] for v in tr.PILOTS.values()}
    desc=summarize(pairs,'mode');abs_p=absence[absence.pid.isin(pilot_ids)].copy();abs_p['variant']=abs_p['mode']+'_'+abs_p.reference
    ads=summarize(abs_p,'variant')
    abs_counts={str(k):int(g.game_id.nunique()) for k,g in abs_p.groupby('pid')}
    d=pd.read_csv(lab.loc('prior_lab','pregame_features.csv'),dtype={'game_id':str},low_memory=False);d=d[d.season==SEASON].copy();d['date']=pd.to_datetime(d.date).dt.normalize();d=d[d.date<base.CUTOFF]
    players=league.load(SEASON,'player_seasons');players['nk']=players.name.map(name_key);players['pid']=tr.id_col(players.player_id)
    lookup=players.drop_duplicates(['nk','pid']).drop_duplicates('nk',keep=False).set_index('nk').pid.to_dict()
    features,fa=build_features(d,absence,lookup)
    pred=pd.read_csv(lab.loc('prior_quality','predictions.csv'),dtype={'game_id':str});pred=pred[pred.season==SEASON].copy();pred['date']=pd.to_datetime(pred.date).dt.normalize()
    prev=pd.read_csv(lab.loc('prior_tracking','predictions.csv'),dtype={'game_id':str})
    elig=pd.read_csv(lab.loc('prior_tracking','pregame_tracking_features.csv'),dtype={'game_id':str});elig=elig[(elig.h_track_team_support>0)&(elig.a_track_team_support>0)]
    p,test=walk(pred,features,prev,elig)
    pairs.to_parquet(OUT/'within_game_pairs.parquet',index=False);absence.to_parquet(OUT/'absence_matches.parquet',index=False);features.to_csv(OUT/'features.csv',index=False);p.to_csv(OUT/'predictions.csv',index=False)
    report={'scope':'Exploratory reuse of prior holdout, NOT independent future validation. Partial tracking sample; association not causation. xPTS/FGA excludes foul and turnover opportunities. Same shooter game + identical opponent lineup and four unchanged offensive players sensitivity. Confirmed absence compared to earlier played-on or bench references with same shooter, location and coach/team, either exact opponent or prior opponent defensive tier; no same-day games, two calendar day publication proxy. Minimum three reference games per matching cell. Candidate V only uses matched absence vs prior on-court, >=3 absence games/30 overlap FGA, strong shrinkage, no automatic production changes. Only six named coach tenures verified; other team-season segment is unverified. Auxiliary source fetched now, shot snapshot frozen.',
        'shot_snapshot_hash':v,'aux_manifest':aux,'match_audit':audit,'lineup_audit':qa,'pilot_pairs':desc,'pilot_absence':ads,'pilot_absence_games':abs_counts,'feature_audit':fa,'test':test}
    (OUT/'report.json').write_text(json.dumps(report,indent=2,default=str,allow_nan=False))
    print('ADJUSTED_REPORT_BEGIN',flush=True);print(json.dumps(report,default=str,allow_nan=False),flush=True);print('ADJUSTED_REPORT_END',flush=True)
if __name__=='__main__':main()
