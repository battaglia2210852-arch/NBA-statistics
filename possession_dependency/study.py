"""Research-only: opponent-adjusted full-possession dependency, 5 seasons.
Pregame features use only earlier games, explicit Out and actual source lineups.
"""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json, re
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.optimize import minimize
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import Ridge
from tactical_db import study as tac
from tactical_lab import study as lab
from tracking_research import study as tr
from league_execution import study as league
from key_impact import study as base
from experiments.player_points_return import team_key,name_key

OUT=Path('possession_dependency/results');CACHE=Path('possession_dependency/cache')
SEASONS=tuple(range(2023,2028))
LAG=2;LOOKBACK=120;MIN_ARM=3;MAX_ARM=20;MIN_OPP=5
MIN_TRAIN=200;MIN_SUPPORT=30;MIN_RATING_GAMES=100
BASE='I_OPPORTUNITY';ALPHA=100.;RATING_ALPHA=500.
FIELDS=['off','def','pace','tov','ft','oreb','multi','no_shot','lineup_off','lineup_def','support','lineup_support','pace_support','oreb_support']
MODELS=['P_POSSESSION_CONTEXT','Q_POSSESSION_LINEUP','R_POSSESSION_COMPONENTS']
# These are event tokens, not actual free throw attempts or named play types.
FG={'fg2','fg3'}
FT={'ft_2','ft_3','ft_1','fta_and1','ft_tech','ft_flag','ft_transit','ft_away','ft_cpath'}

def token_vector(value):
    seq=[x.strip().lower() for x in str(value).split(',') if x.strip()]
    n=sum(x in FG for x in seq);ft=any(x in FT for x in seq)
    return (int('turnover' in seq),int(ft),int(n>=2),int(n==0 and not ft),n,int('last_poss' in seq))

def shares(lines):
    c=Counter(p for line in lines for p in line)
    return {p:n/len(lines) for p,n in c.items()} if len(lines) else {}

def parse_minutes(v):
    """Official team minutes can be 240/265 etc or game duration 48/53 etc."""
    if pd.isna(v):return None
    s=str(v).strip()
    if ':' in s:
        a,b=s.split(':',1)
        try:x=float(a)+float(b)/60
        except ValueError:return None
    else:
        try:x=float(s)
        except ValueError:return None
    if 239.5<=x<=500:x/=5
    return x if 48<=x<=98 and abs((x-48)/5-round((x-48)/5))<.02 else None

def duration(p,official):
    # Period number is preferred only if an actual integer final period exists.
    for col in ('period','quarter','qtr','period_number','period_id'):
        if col not in p:continue
        x=pd.to_numeric(p[col],errors='coerce')
        if x.notna().all() and (x==x.round()).all() and x.between(1,14).all() and x.max()>=4:
            n=int(x.max())
            if set(range(1,n+1))<=set(x.astype(int)):return float(48+5*(n-4))
    values=[v for v in official if v is not None]
    return values[0] if len(values)==2 and abs(values[0]-values[1])<.02 else None

def optional_number(row,names):
    for k in names:
        if k not in row:continue
        try:v=float(row[k])
        except (ValueError,TypeError):continue
        if np.isfinite(v) and v>=0:return v
    return None

def load_box(season,teams):
    logs=league.load(season,'team_game_logs').copy()
    ids={str(z.team_id):team_key(z.nba_abbrev) for z in teams[teams.is_nba==True].itertuples(index=False)}
    logs['gid']=tr.gid_col(logs.game_id);logs['team']=tr.id_col(logs.team_id).map(ids)
    logs=logs.drop_duplicates(['gid','team'],keep=False)
    return {(r['gid'],r['team']):r for r in logs.to_dict('records')}

def build_season(season,t,d):
    players=tac.load(season,'player_seasons');players['nk']=players.name.map(name_key);players['pid']=tr.id_col(players.player_id)
    lookup=players.drop_duplicates(['nk','pid']).drop_duplicates('nk',keep=False).set_index('nk').pid.to_dict()
    teams=tac.load(season,'team_seasons');box=load_box(season,teams)
    p=tac.prep(tac.load(season,'pos'))
    schema=list(p.columns);t=t.copy();t['nba_game']=tr.gid_col(t.nba_game);t['game_id']=t.game_id.astype(str)
    p=p[p.game_id.isin(t.nba_game)].copy()
    # Dataset assigns one offensive/defensive lineup per source possession. No
    # inference of spatial movement or intra-possession substitutions.
    p['valid_lineup'] &= pd.Series([not (set(a)&set(b)) for a,b in zip(p.ids,p.oppids)],index=p.index)
    v=np.asarray([token_vector(s) for s in p.events_seq],dtype=int)
    for i,c in enumerate(('event_tov','event_ft','event_multi','event_no_shot','event_n_fga','event_last')):p[c]=v[:,i]
    pg={g:q for g,q in p.groupby('game_id',sort=False)}
    pre=d.set_index('game_id',verify_integrity=True).to_dict('index')
    accepted=[];audit=Counter();token_counts=Counter()
    for gid,q in t.groupby('game_id',sort=False):
        if len(q)!=2 or gid not in pre: audit['identity_rejected']+=1;continue
        z=pre[gid];nba=q.nba_game.iloc[0];g=pg.get(nba)
        if g is None:audit['source_missing']+=1;continue
        by={tm:x for tm,x in g.groupby('team',sort=False)}
        if set(by)!={z['home'],z['away']}:audit['team_mismatch']+=1;continue
        local={};bad=False
        for r in q.itertuples(index=False):
            raw=by[r.team];s=z['home_pts'] if r.team==z['home'] else z['away_pts']
            if raw.pts.sum()!=s or len(raw)<65 or len(raw)>170 or raw.valid_lineup.mean()<.99 or raw.valid_clock.mean()<.99:
                bad=True;break
            x=raw[raw.valid_lineup&raw.valid_clock]
            # Require exact replay of old per-team denominator and points.
            if len(x)!=r.n or x.pts.sum()!=r.pts:bad=True;break
            local[r.team]=x
        if bad or len(local)!=2 or abs(len(by[z['home']])-len(by[z['away']]))>6:audit['score_or_denominator_rejected']+=1;continue
        logs={tm:box.get((nba,tm),{}) for tm in local}
        official=[]
        for tm in local:
            row=logs[tm];score=optional_number(row,('pts','points'))
            actual=z['home_pts'] if tm==z['home'] else z['away_pts']
            if score!=actual:logs[tm]={};audit['box_unverified_team_games']+=1
            row=logs[tm];official.append(parse_minutes(row.get('min',row.get('minutes'))))
        mins=duration(g,official)
        pace=(len(local[z['home']])+len(local[z['away']]))/2*48/mins if mins else None
        if pace is not None:audit['pace_games']+=1
        for r in q.itertuples(index=False):
            a=local[r.team];b=local[r.opponent];n=len(a);nb=len(b)
            own=shares(a.ids);defense=shares(b.oppids)
            oppdef=shares(a.oppids)
            if not (abs(sum(own.values())-5)<1e-8 and abs(sum(defense.values())-5)<1e-8 and abs(sum(oppdef.values())-5)<1e-8):
                raise ValueError('invalid lineup share denominator')
            played=set(own)|set(defense)
            side='h' if r.team==z['home'] else 'a';raw=z.get('key_'+side)
            names=set(str(raw).split('|')) if pd.notna(raw) and str(z.get('known_report')).lower() in ('true','1') else set()
            absent={lookup[name_key(n)] for n in names if name_key(n) in lookup}-played
            oreb=optional_number(logs[r.team],('oreb','offensive_rebounds','off_reb'))
            oporeb=optional_number(logs[r.opponent],('oreb','offensive_rebounds','off_reb'))
            if oreb is not None and oreb>60:oreb=None
            if oporeb is not None and oporeb>60:oporeb=None
            audit['oreb_team_games']+=int(oreb is not None)
            rec=dict(game_id=gid,nba_game=nba,date=r.date,season=season,team=r.team,opp=r.opponent,
                coach=r.coach,side=side,n=n,off=100*a.pts.sum()/n,def_=100*b.pts.sum()/nb,pace=pace,
                oreb=100*oreb/n if oreb is not None else None,def_oreb=100*oporeb/nb if oporeb is not None else None,
                played=played,absent=absent,offshares=own,defshares=defense,oppdefshares=oppdef)
            for name in ('tov','ft','multi','no_shot','n_fga','last'):
                rec[name]=100*float(a['event_'+name].sum())/n;rec['def_'+name]=100*float(b['event_'+name].sum())/nb
                audit['poss_'+name]+=int(a['event_'+name].sum())
            accepted.append(rec);audit['possessions']+=n
            token_counts.update(x.strip().lower() for seq in a.events_seq.dropna().astype(str) for x in seq.split(','))
        audit['games']+=1
    print('POSSESSION_SEASON',season,json.dumps(dict(audit)),flush=True)
    return accepted,lookup,dict(audit),dict(token_counts),schema

def mean(values):
    a=[float(v) for v in values if v is not None and np.isfinite(v)]
    return float(np.mean(a)) if len(a)>=MIN_ARM else None

def opponent_adjust(games):
    # Pre-game opponent reference from strictly earlier validated games.
    by=defaultdict(list);features=[]
    for date,day in pd.DataFrame({'date':[g['date'] for g in games],'index':range(len(games))}).sort_values('date').groupby('date'):
        for i in day['index']:
            g=games[i];opp=by[(g['season'],g['opp'])]
            hist=[z for z in opp if z['date']<=date-pd.Timedelta(days=LAG)][-15:]
            row=dict(g)
            for k,ref in [('off','def_'),('def_','off'),('pace','pace'),('tov','def_tov'),('ft','def_ft'),('oreb','def_oreb'),('multi','def_multi'),('no_shot','def_no_shot')]:
                vals=[z[ref] for z in hist if z[ref] is not None]
                row['adj_'+k]=float(g[k]-np.mean(vals)) if len(vals)>=MIN_OPP and g[k] is not None else None
            features.append(row)
        for i in day['index']:
            z=games[i];by[(z['season'],z['team'])].append(z)
    return features

def select(games,missing,date):
    if not missing:return [],[]
    lo=date-pd.Timedelta(days=LOOKBACK);hi=date-pd.Timedelta(days=LAG)
    valid=[g for g in games if lo<=g['date']<=hi]
    return ([g for g in valid if missing<=g['played'] and not (missing&g['absent'])][-MAX_ARM:],
            [g for g in valid if missing<=g['absent'] and not (missing&g['played'])][-MAX_ARM:])

def component(ref,alt,k):
    a=mean([g.get('adj_'+k) for g in ref]);b=mean([g.get('adj_'+k) for g in alt])
    if a is None or b is None:return 0.,0.
    na=sum(g.get('adj_'+k) is not None for g in ref);nb=sum(g.get('adj_'+k) is not None for g in alt)
    w=na/(na+5)*nb/(nb+5)
    return (b-a)*w,w

def direct_effect(ref,alt):
    r=dict.fromkeys(FIELDS,0.)
    if min(len(ref),len(alt))<MIN_ARM:return r
    for k,src in [('off','off'),('def','def_'),('pace','pace'),('tov','tov'),('ft','ft'),('oreb','oreb'),('multi','multi'),('no_shot','no_shot')]:
        val,w=component(ref,alt,src);r[k]=val
        if k in ('off','def'):r['support']=w if k=='off' else min(r['support'],w)
        if k in ('pace','oreb'):r[k+'_support']=w
    if not r['support']:return dict.fromkeys(FIELDS,0.)
    return r

def rating_design(g):
    x={f"tm:{g['season']}:{g['team']}:{g['coach']}":1.,f"op:{g['season']}:{g['opp']}":1.,'home':float(g['side']=='h')}
    x.update({'off:'+p:w for p,w in g['offshares'].items()})
    x.update({'def:'+p:w for p,w in g['oppdefshares'].items()})
    return x

def fit_rating(games):
    if len({g['game_id'] for g in games})<MIN_RATING_GAMES:return None
    v=DictVectorizer(sparse=True);x=v.fit_transform([rating_design(g) for g in games])
    # Game-level possession-share regression, not independent shot/possession samples.
    r=Ridge(alpha=RATING_ALPHA,solver='lsqr',fit_intercept=True,tol=1e-6).fit(x,[g['off']/100 for g in games],sample_weight=[g['n'] for g in games])
    return dict(zip(v.get_feature_names_out(),r.coef_))

def pooled_shares(games,column):
    p=Counter()
    for g in games:
        for k,w in g[column].items():p[k]+=w/len(games)
    return p

def lineup_effect(ref,alt,coef):
    if coef is None or min(len(ref),len(alt))<MIN_ARM:return 0.,0.,0.
    values=[]
    for k in ('off','def'):
        a=pooled_shares(ref,k+'shares');b=pooled_shares(alt,k+'shares')
        known={p for p in set(a)|set(b) if k+':'+p in coef}
        if min(sum(a[p] for p in known),sum(b[p] for p in known))<4.75:return 0.,0.,0.
        values.append(100*sum((b[p]-a[p])*coef[k+':'+p] for p in known))
    w=len(ref)/(len(ref)+5)*len(alt)/(len(alt)+5)
    return values[0]*w,values[1]*w,w

def replay(d,games,lookups):
    g=opponent_adjust(games);by=defaultdict(list)
    for z in sorted(g,key=lambda x:x['date']):by[(z['season'],z['team'],z['coach'])].append(z)
    profiles=[];rows=[];audit=Counter();period=None;coef=None
    for date,day in d.sort_values('date').groupby('date',sort=True):
        month=date.replace(day=1)
        if period!=month:
            eligible=[x for x in g if month-pd.Timedelta(days=400)<=x['date']<=month-pd.Timedelta(days=LAG)]
            coef=fit_rating(eligible);period=month
        for r in day.itertuples(index=False):
            row={'game_id':str(r.game_id),'date':date}
            for side,team in [('h',r.home),('a',r.away)]:
                raw=getattr(r,'key_'+side)
                names={n for n in str(raw).split('|') if n.strip()} if pd.notna(raw) and str(r.known_report).lower() in ('true','1') else set()
                missing={lookups[r.season].get(name_key(n)) for n in names}
                if None in missing:audit['unmapped_key']+=1;missing=set()
                coach=tac.segment(r.season,team,date)[2]
                ref,alt=select(by[(r.season,team,coach)],missing,date);v=direct_effect(ref,alt)
                a,b,w=lineup_effect(ref,alt,coef);v.update(lineup_off=a,lineup_def=b,lineup_support=w)
                if missing:
                    audit['key_out_team_games']+=1
                    for k in ('support','lineup_support','pace_support','oreb_support'):audit[k]+=int(v[k]>0)
                    profiles.append(dict(game_id=str(r.game_id),date=str(date.date()),team=team,coach=coach,keys=sorted(missing),n_ref=len(ref),n_absent=len(alt),**v))
                row.update({side+'_'+k:float(v[k]) for k in FIELDS})
            rows.append(row)
    return pd.DataFrame(rows),profiles,dict(audit)

def design(q,mode):
    h=lambda k:q['h_'+k].to_numpy(float)
    a=lambda k:q['a_'+k].to_numpy(float)
    def pair(o,d):
        return [(h(o)-h(d))-(a(o)-a(d)),h(o)+h(d)+a(o)+a(d)]
    pace=[h('pace')+a('pace')]
    direct=pair('off','def');lineup=pair('lineup_off','lineup_def')
    if mode==MODELS[0]:return np.column_stack(direct+pace)
    if mode==MODELS[1]:return np.column_stack(lineup+pace)
    extra=[]
    for k in ('tov','ft','oreb','multi','no_shot'):extra.extend([h(k)-a(k),h(k)+a(k)])
    return np.column_stack(direct+lineup+pace+extra)

def support(q,m):
    if m==MODELS[0]:return (q.h_support+q.a_support)>0
    if m==MODELS[1]:return (q.h_lineup_support+q.a_lineup_support)>0
    return (q.h_support+q.a_support+q.h_lineup_support+q.a_lineup_support)>0

def predict(train,test,mode):
    x=design(train,mode);z=design(test,mode)
    x=np.where(support(train,mode).to_numpy()[:,None],x,0.);z=np.where(support(test,mode).to_numpy()[:,None],z,0.)
    sd=np.maximum(1.,x.std(axis=0));x=x/sd;z=z/sd
    y=(train.margin>0).astype(float).to_numpy();off=logit(np.clip(train[BASE+'_p'],1e-6,1-1e-6))
    def fun(b):
        v=off+x@b
        return float(np.sum(np.logaddexp(0,v)-y*v)+.5*ALPHA*b@b),x.T@(expit(v)-y)+ALPHA*b
    opt=minimize(fun,np.zeros(x.shape[1]),jac=True,method='L-BFGS-B')
    if not opt.success:raise ValueError('residual model failed')
    raw=[z@opt.x]
    for out,suf in [('margin','m'),('total','t')]:
        reg=Ridge(alpha=ALPHA,fit_intercept=False).fit(x,train[out]-train[BASE+'_'+suf])
        raw.append(reg.predict(z))
    return raw

def walk(pred,features,prev):
    d=pred.merge(features.drop(columns='date'),on='game_id',validate='one_to_one',how='left')
    if d[['h_'+k for k in FIELDS]+['a_'+k for k in FIELDS]].isna().any().any():raise ValueError('missing feature game')
    d=d.sort_values('date');rows=[]
    for month,te in d.groupby(d.date.dt.to_period('M'),sort=True):
        train=d[d.date<=month.start_time-pd.Timedelta(days=LAG)]
        q=te.copy()
        for m in MODELS:
            n=int(support(train,m).sum());eligible=len(train)>=MIN_TRAIN and n>=MIN_SUPPORT
            mask=support(te,m).to_numpy()&eligible
            raw=predict(train,te,m) if eligible else [np.zeros(len(te))]*3
            p,marg,t=raw
            q[m+'_p']=np.where(mask,expit(logit(q[BASE+'_p'])+np.clip(p,-.35,.35)),q[BASE+'_p'])
            q[m+'_m']=q[BASE+'_m']+np.where(mask,np.clip(marg,-6,6),0.)
            q[m+'_t']=q[BASE+'_t']+np.where(mask,np.clip(t,-6,6),0.)
            q[m+'_eligible']=mask
        rows.append(q)
    q=pd.concat(rows,ignore_index=True)
    if len(q)!=len(pred) or set(q.game_id)!=set(pred.game_id):raise ValueError('baseline cohort mismatch')
    key=(q.h_out_key_count+q.a_out_key_count)>0
    groups=[('all',q),('key_out',q[key]),('prior_220',q[q.game_id.isin(prev.game_id)])]
    for s,zz in q.groupby('season'):groups.append((str(int(s)),zz))
    for m in MODELS:groups.append((m+'_eligible',q[q[m+'_eligible']]))
    result={}
    for label,z in groups:
        if z.empty:continue
        result[label]={'n':len(z),'base':base.metrics(z,BASE),'candidates':{m:{'metrics':base.metrics(z,m),'adjustment_eligible':int(z[m+'_eligible'].sum()),'paired_logloss':base.paired(z,m,BASE),'paired_total':lab.paired_total(z,m,BASE)} for m in MODELS}}
    return q,result

def main():
    OUT.mkdir(parents=True,exist_ok=True);CACHE.mkdir(parents=True,exist_ok=True);tac.CACHE=CACHE;league.CACHE=CACHE
    t=pd.read_parquet(lab.loc('prior_tactical','team_tactical_game.parquet'));t['date']=pd.to_datetime(t.date).dt.normalize();t['game_id']=t.game_id.astype(str)
    d=pd.read_csv(lab.loc('prior_lab','pregame_features.csv'),dtype={'game_id':str},low_memory=False);d['date']=pd.to_datetime(d.date).dt.normalize();d=d[d.date<base.CUTOFF]
    with ThreadPoolExecutor(max_workers=6) as pool:
        manifest=list(pool.map(tac.get,[(s,k) for s in SEASONS for k in ('pos','player_seasons','team_seasons')]))
        manifest+=list(pool.map(league.fetch,[(s,'team_game_logs') for s in SEASONS]))
    allgames=[];lookups={};audits={};tokens={};schemas={}
    for s in SEASONS:
        rows,lookup,audit,tk,schema=build_season(s,t[t.season==s],d[d.season==s]);allgames.extend(rows);lookups[s]=lookup;audits[str(s)]=audit;tokens[str(s)]=tk;schemas[str(s)]=schema
    if len(allgames)<1000:raise ValueError('insufficient validated possession archive')
    features,profiles,coverage=replay(d,allgames,lookups)
    pred=pd.read_csv(lab.loc('prior_quality','predictions.csv'),dtype={'game_id':str});pred['date']=pd.to_datetime(pred.date).dt.normalize()
    prev=pd.read_csv(lab.loc('prior_tracking','predictions.csv'),dtype={'game_id':str})
    q,res=walk(pred,features,prev)
    q.to_csv(OUT/'predictions.csv',index=False);features.to_csv(OUT/'features.csv',index=False)
    (OUT/'profiles.json').write_text(json.dumps(profiles,indent=2,allow_nan=False))
    report={'scope':'Exploratory existing historical baseline cohort; no new prospective evidence. Whole possession scoring incl FT points/turnovers, source lineup assignments. Multi-FGA token is not verified offensive rebound; separate box OREB only if final score matches. Regulation/OT pace only if verified source periods or official team minutes. Opponent-adjusted by prior 15 games (>=5), same season team/coach <=120 day arms, confirmed Out vs actual appearance, >=3 each, two-day lag. Monthly ridge of team-game possession-share adjustment, not causal player effects, with team/coach and opponent; caps fixed. Baseline I_OPPORTUNITY historical, not published model. Report selection and auxiliary source revisions possible; not a new independent test and no odds API.',
        'manifest':manifest,'coverage':audits,'tokens':tokens,'schemas':schemas,'feature_coverage':coverage,'test':res}
    (OUT/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    print('POSSESSION_REPORT',json.dumps({k:v for k,v in report.items() if k not in ('manifest','schemas','tokens')},allow_nan=False),flush=True)

if __name__=='__main__':main()
