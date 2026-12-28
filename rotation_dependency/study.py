"""Research only: actual five-player minute mixtures and adjusted shot quality.
No play-type labels, no full possessions, no future roster or outcome features.
"""
from collections import Counter, defaultdict
from pathlib import Path
import hashlib, json
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.optimize import minimize
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import Ridge
from adjusted_tracking import study as adj
from tracking_research import study as tr
from tactical_lab import study as lab
from league_execution import study as league
from key_impact import study as base
from experiments.player_points_return import team_key, name_key

OUT=Path('rotation_dependency/results')
CACHE=Path('rotation_dependency/cache')
SEASON=2027
LAG=2
MIN_GAMES=3
LOOKBACK=60
MIN_SHOT_GAMES=40
MIN_TRAIN=80
MIN_SUPPORTED_TRAIN=10
ALPHA=250. # effective shot-weights of shrinkage for lineup model
CORRECTION_ALPHA=100.
BASE='I_OPPORTUNITY'
MODELS={'W_ROTATION_SAFE':(.10,2.),'X_ROTATION_WIDE':(.35,6.)}
FEATURES=['off','def','shift','support']

def rotation_mix(roster):
    """Integrate valid five-player intervals, with the exact minutes denominator.
    Start/end and (if present) overtime duration are checked; no guessed lineup."""
    if not roster:return None
    r={str(p):np.asarray(s,float).reshape(-1,2) for p,s in roster.items()}
    for a in r.values():
        if not len(a) or not np.isfinite(a).all() or (a[:,1]<=a[:,0]).any() or (a[:,0]<0).any():return None
        a=a[np.argsort(a[:,0])]
        if (a[1:,0]<a[:-1,1]).any():return None
    ticks=np.unique(np.concatenate([a.ravel() for a in r.values()]))
    end=ticks[-1]
    if abs(ticks[0])>1 or end<2879 or abs((end-2880)/300-round((end-2880)/300))>1/300:return None
    delta=np.diff(ticks);lines=adj.lineups((ticks[1:]+ticks[:-1])/2,r)
    mix=defaultdict(float)
    for l,dt in zip(lines,delta):
        if l is not None:mix[tuple(map(str,l))]+=float(dt)
    valid=sum(mix.values())
    if valid/end<.95:return None
    return dict(mix),end

def mix_players(mix):
    n=sum(mix.values());p=Counter()
    for line,secs in mix.items():
        for pid in line:p[pid]+=secs/n
    return p

def roster_map(rot):
    r=rot.copy();r['nba_game']=tr.gid_col(r.game_id);r['tid']=tr.id_col(r.team_id);r['pid']=tr.id_col(r.player_id)
    rs=defaultdict(dict)
    for (g,t,p),q in r.groupby(['nba_game','tid','pid'],sort=False):
        a=q[['in_time','out_time']].to_numpy(float)
        # Rotation rows with zero duration do not imply an appearance.
        a=a[a[:,1]>a[:,0]]
        if len(a):rs[(g,t)][p]=a
    return rs

def build(t,prior,matched,rot,teams):
    rs=roster_map(rot)
    ids={team_key(z.nba_abbrev):str(z.team_id) for z in teams[teams.is_nba==True].itertuples(index=False)}
    t=t.copy();t['nba_game']=tr.gid_col(t.nba_game);t['game_id']=t.game_id.astype(str)
    prior=prior.copy();prior['game_id']=prior.game_id.astype(str);prior['pid']=tr.id_col(prior.pid)
    explicit={(g,tm):set(q.loc[q.v8>0,'pid']) for (g,tm),q in prior.groupby(['game_id','team'],sort=False)}
    sg={(g,tm):q for (g,tm),q in matched.groupby(['nba_game','tid'],sort=False)}
    shots=[];games=[];audit=Counter()
    for g,q in t.groupby('game_id',sort=False):
        local=[];records=[]
        if len(q)!=2:continue
        for z in q.itertuples(index=False):
            k=(z.nba_game,ids[z.team]);op=(z.nba_game,ids[z.opponent])
            m=rotation_mix(rs[k]);a=sg.get(k)
            if m is None or a is None:break
            mix,duration=m;absent=explicit.get((g,z.team),set())-set(rs[k])
            a=a.copy();a['own']=adj.lineups(a.time,rs[k]);a['opp']=adj.lineups(a.time,rs[op])
            a=a[a.own.notna()&a.opp.notna()].copy()
            a=a.loc[pd.Series([p in l for p,l in zip(a.shooter,a.own)],index=a.index,dtype=bool)]
            if len(a)<30:break
            for (own,opp),b in a.groupby(['own','opp'],sort=False):
                records.append(dict(game_id=g,date=z.date,team=z.team,opponent=z.opponent,coach=z.coach,
                    own=own,opp=opp,n=len(b),xpts=float(b.xpts.sum())))
            local.append(dict(game_id=g,date=z.date,team=z.team,coach=z.coach,opponent=z.opponent,
                mix=mix,players=mix_players(mix),appeared=set(rs[k]),absent=absent,duration=duration))
        if len(local)!=2 or local[0]['duration']!=local[1]['duration']:
            audit['game_rotation_or_shot_rejected']+=1;continue
        shots.extend(records);games.extend(local);audit['accepted_games']+=1
        audit['matched_lineup_shots']+=sum(z['n'] for z in records)
    return pd.DataFrame(shots),games,dict(audit)

def row_design(r):
    # Team/coach and opponent intercepts; additive offense/defense player slopes.
    # Defense slopes predict points conceded (positive = worse).
    d={'team:'+r.team+'|'+r.coach:1.,'opponent:'+r.opponent:1.}
    d.update({'off:'+str(p):1. for p in r.own});d.update({'def:'+str(p):1. for p in r.opp})
    return d

def fit_shots(q):
    if q.game_id.nunique()<MIN_SHOT_GAMES:return None
    v=DictVectorizer(sparse=True);x=v.fit_transform([row_design(r) for r in q.itertuples(index=False)])
    r=Ridge(alpha=ALPHA,solver='lsqr',fit_intercept=True,tol=1e-5).fit(x,q.xpts/q.n,sample_weight=q.n)
    return dict(zip(v.get_feature_names_out(),r.coef_))

def select_mix(games,missing,date):
    """Reference: every missing player actually played; alternative: all explicitly
    reported Out and not in any actual stint. Same team/coach, recent prior dates.
    Require whole-game absences, not arbitrary bench minutes."""
    if not missing:return [],[]
    cutoff=date-pd.Timedelta(days=LAG)
    valid=[g for g in games if date-pd.Timedelta(days=LOOKBACK)<=g['date']<=cutoff]
    ref=[g for g in valid if missing<=g['appeared'] and not (missing&g['absent'])]
    alt=[g for g in valid if missing<=g['absent'] and not (missing&g['appeared'])]
    return ref[-12:],alt[-12:]

def mean_players(games):
    p=Counter()
    for g in games:
        for k,w in g['players'].items():p[k]+=w/len(games)
    return p

def rotation_effect(ref,alt,coef):
    """Same-team counterfactual minute mix, using a model fit on earlier shots.
    Abstain if either arm has too few games, or too much unseen player time."""
    if coef is None or min(len(ref),len(alt))<MIN_GAMES:return dict(off=0.,def_=0.,shift=0.,support=0.,ref=len(ref),alt=len(alt))
    a,b=mean_players(ref),mean_players(alt)
    keys=set(a)|set(b);w={p:b[p]-a[p] for p in keys}
    known={p for p in keys if 'off:'+p in coef and 'def:'+p in coef}
    if min(sum(a[p] for p in known),sum(b[p] for p in known))<4.75:return dict(off=0.,def_=0.,shift=0.,support=0.,ref=len(ref),alt=len(alt))
    # Symmetric shrinkage of low sample; shift is share of redistributed player-minutes.
    shrink=len(ref)/(len(ref)+5)*len(alt)/(len(alt)+5)
    off=100*sum(w[p]*coef['off:'+p] for p in known)
    defense=100*sum(w[p]*coef['def:'+p] for p in known)
    return dict(off=off*shrink,def_=defense*shrink,shift=.5*sum(abs(x) for x in w.values())/5,
                support=shrink,ref=len(ref),alt=len(alt),raw_off=off,raw_def=defense,
                minute_changes={p:round(w[p]*48,2) for p in sorted(keys) if abs(w[p])*48>=1})

def replay(d,shots,games,lookup):
    by=defaultdict(list)
    for g in sorted(games,key=lambda x:x['date']):by[(g['team'],g['coach'])].append(g)
    features=[];profiles=[];audit=Counter();cached_week=None;coef=None
    for date,day in d.sort_values('date').groupby('date',sort=True):
        week=date-pd.Timedelta(days=date.weekday())
        if week!=cached_week:
            past=shots[shots.date<=week-pd.Timedelta(days=LAG)]
            coef=fit_shots(past);cached_week=week
        for z in day.itertuples(index=False):
            row={'game_id':str(z.game_id),'date':date}
            for side,team in [('h',z.home),('a',z.away)]:
                raw=getattr(z,'key_'+side)
                names={n for n in str(raw).split('|') if n.strip()} if pd.notna(raw) and str(z.known_report).lower() in ('true','1') else set()
                missing={lookup.get(name_key(n)) for n in names}
                if None in missing:
                    audit['unmapped_key']+=1;missing=set()
                coach=tr.tac.segment(SEASON,team,date)[2]
                ref,alt=select_mix(by[(team,coach)],missing,date)
                r=rotation_effect(ref,alt,coef)
                for k,v in zip(FEATURES,[r['off'],r['def_'],r['shift'],r['support']]):row[side+'_'+k]=v
                if missing:
                    audit['requested_key_out_team_games']+=1;audit['supported_team_games']+=int(r['support']>0)
                    profiles.append(dict(game_id=str(z.game_id),date=str(date.date()),team=team,coach=coach,
                        keys=sorted(missing),names=sorted(names),**r))
            features.append(row)
    return pd.DataFrame(features),profiles,dict(audit)

def design(q):
    h=q.h_off.to_numpy();a=q.a_off.to_numpy();hd=q.h_def.to_numpy();ad=q.a_def.to_numpy()
    return np.column_stack([(h-hd)-(a-ad),h+hd+a+ad])

def correction(train,test):
    x=design(train);z=design(test);sd=np.maximum(1.,x.std(axis=0));x=x/sd;z=z/sd
    y=(train.margin>0).astype(float).to_numpy();off=logit(np.clip(train[BASE+'_p'],1e-6,1-1e-6))
    def fun(b):
        v=off+x@b
        return float(np.sum(np.logaddexp(0,v)-y*v)+.5*CORRECTION_ALPHA*b@b),x.T@(expit(v)-y)+CORRECTION_ALPHA*b
    sol=minimize(fun,np.zeros(x.shape[1]),jac=True,method='L-BFGS-B')
    if not sol.success:raise ValueError('rotation correction did not converge')
    raw=[z@sol.x]
    for out,suf in [('margin','m'),('total','t')]:
        reg=Ridge(alpha=CORRECTION_ALPHA,fit_intercept=False).fit(x,train[out]-train[BASE+'_'+suf])
        raw.append(reg.predict(z))
    return raw

def walk(pred,features,prev,eligible):
    d=pred.merge(features.drop(columns='date'),on='game_id',validate='one_to_one').merge(eligible[['game_id']],on='game_id').sort_values('date')
    rows=[]
    for date,te in d.groupby('date',sort=True):
        train=d[d.date<date];te=te[te.game_id.isin(prev.game_id)]
        if len(train)<MIN_TRAIN or te.empty:continue
        q=te.copy();n=int(((train.h_support+train.a_support)>0).sum())
        raw=correction(train,te) if n>=MIN_SUPPORTED_TRAIN else [np.zeros(len(te))]*3
        for name,(pc,mc) in MODELS.items():
            q[name+'_p']=np.where(raw[0]==0,q[BASE+'_p'],expit(logit(q[BASE+'_p'])+np.clip(raw[0],-pc,pc)))
            q[name+'_m']=q[BASE+'_m']+np.clip(raw[1],-mc,mc)
            q[name+'_t']=q[BASE+'_t']+np.clip(raw[2],-mc,mc)
        q['train_supported']=n;rows.append(q)
    if not rows:raise ValueError('no holdout predictions')
    q=pd.concat(rows,ignore_index=True)
    if set(q.game_id)!=set(prev.game_id):raise ValueError('holdout game identity differs')
    result={}
    for label,g in [('all',q),('key_out',q[(q.h_out_key_count+q.a_out_key_count)>0]),('supported',q[(q.h_support+q.a_support)>0]),('adjustment_eligible',q[((q.h_support+q.a_support)>0)&(q.train_supported>=MIN_SUPPORTED_TRAIN)])]:
        if not len(g):continue
        result[label]={'n':len(g),'base':base.metrics(g,BASE),'candidates':{m:{'metrics':base.metrics(g,m),'paired_logloss':base.paired(g,m,BASE),'paired_total':lab.paired_total(g,m,BASE)} for m in MODELS}}
    return q,result

def main():
    OUT.mkdir(parents=True,exist_ok=True);CACHE.mkdir(parents=True,exist_ok=True);league.CACHE=CACHE
    f=lab.loc('prior_snapshot','game_report_shots_2027.parquet');v=hashlib.sha256(f.read_bytes()).hexdigest()
    if v!='5413770eb74a9b8e070f6b92f2b24e5b9b94f665a89097f21b5b306d42956c9e':raise ValueError('snapshot checksum mismatch')
    shot,_=tr.clean(pd.read_parquet(f))
    aux=[league.fetch((SEASON,x)) for x in ('game_events','game_rotations','team_seasons','player_seasons')]
    t=pd.read_parquet(lab.loc('prior_tactical','team_tactical_game.parquet'));t=t[t.season==SEASON].copy();t['date']=pd.to_datetime(t.date).dt.normalize();t=t[t.date<base.CUTOFF]
    oldteam=pd.read_parquet(lab.loc('prior_tracking','team_game_tracking.parquet'))
    t=t[t.game_id.astype(str).isin(oldteam.game_id.astype(str))]
    prior=pd.read_parquet(lab.loc('prior_league','league_shot_contexts.parquet'));prior=prior[prior.season==SEASON].copy()
    rot=league.load(SEASON,'game_rotations');teams=league.load(SEASON,'team_seasons')
    team,_,matched,audit=tr.build(t,prior,shot,league.load(SEASON,'game_events'),rot,teams)
    if set(team.game_id.astype(str))!=set(oldteam.game_id.astype(str)):raise ValueError('previous game coverage differs')
    shots,games,qa=build(t,prior,matched,rot,teams)
    print('ROTATION_AUDIT',json.dumps(qa),flush=True)
    if not len(shots):raise ValueError('no qualified lineup observations')
    d=pd.read_csv(lab.loc('prior_lab','pregame_features.csv'),dtype={'game_id':str},low_memory=False);d=d[d.season==SEASON].copy();d['date']=pd.to_datetime(d.date).dt.normalize();d=d[d.date<base.CUTOFF]
    players=league.load(SEASON,'player_seasons');players['nk']=players.name.map(name_key);players['pid']=tr.id_col(players.player_id)
    lookup=players.drop_duplicates(['nk','pid']).drop_duplicates('nk',keep=False).set_index('nk').pid.to_dict()
    features,profiles,fa=replay(d,shots,games,lookup)
    pred=pd.read_csv(lab.loc('prior_quality','predictions.csv'),dtype={'game_id':str});pred=pred[pred.season==SEASON].copy();pred['date']=pd.to_datetime(pred.date).dt.normalize()
    prev=pd.read_csv(lab.loc('prior_tracking','predictions.csv'),dtype={'game_id':str})
    elig=pd.read_csv(lab.loc('prior_tracking','pregame_tracking_features.csv'),dtype={'game_id':str});elig=elig[(elig.h_track_team_support>0)&(elig.a_track_team_support>0)]
    p,test=walk(pred,features,prev,elig)
    hold=set(p.game_id);pro=[z for z in profiles if z['game_id'] in hold and z['support']>0]
    features.to_csv(OUT/'features.csv',index=False);p.to_csv(OUT/'predictions.csv',index=False)
    (OUT/'profiles.json').write_text(json.dumps(profiles,indent=2,allow_nan=False))
    report={'scope':'Research-only, reused exploratory 220-game holdout. Shot-quality per FGA, not possession efficiency or identified tactical sets. Five-player actual minute mixtures, prior confirmed full-game absence vs actual appearance, same team/coach, <=60 calendar days, <=12 games per arm, >=3 each. Weekly ridge xPTS per FGA with team/coach, opponent, offensive and defensive player covariates, game-day lag >=2. Additive effects not causal; rotation samples can have contemporaneous roster changes. No future box score in features. Two fixed caps, no tuning, independent prospective test required.',
      'snapshot_sha256':v,'aux_manifest':aux,'match_audit':audit,'rotation_audit':qa,'feature_audit':fa,'test':test,'supported_holdout_team_games':len(pro),'supported_examples':sorted(pro,key=lambda z:abs(z['off']-z['def_']),reverse=True)[:6]}
    (OUT/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    print('ROTATION_REPORT',json.dumps(report,allow_nan=False),flush=True)
if __name__=='__main__':main()
