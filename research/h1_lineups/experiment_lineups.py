"""H1 rotation-mixture and adjusted-exposure research (not deployment).
All prospective minutes are projected using completed earlier days and a report
published at least 60 minutes pre-tip. Actual holdout rotations are oracle
diagnostic only. NBA game IDs cross-checked against ESPN period/final scores.
"""
from pathlib import Path
from collections import defaultdict,deque,Counter
from itertools import combinations
from datetime import datetime
import argparse,sys,json,math,numpy as np,pandas as pd
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import Ridge
from scipy.special import ndtr
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'possessions'))
sys.path.insert(0,str(HERE.parent/'h1_possessions'))
from experiment import build,official_data,current_baseline,stats
ALIASES={'NYK':'NY','GSW':'GS','SAS':'SA','NOP':'NO','UTA':'UTAH','BRK':'BKN','WAS':'WSH','PHO':'PHX'}
def code(s):return ALIASES.get(s,s)
STATUSES=('out','doubtful','questionable','probable','available')
BASE=['A_current','B_minutes','C_lineup_mix','D_lineup_pairs']
def lineup_intervals(rows):
    # Rotation periods can cross quarter boundaries; clamp by elapsed game seconds, not period label.
    q=rows[['player_id','in_time','out_time']].dropna()
    intervals=defaultdict(list)
    for r in q.itertuples(index=False):
        a=max(0.,float(r.in_time));b=min(1440.,float(r.out_time))
        if b>a:intervals[str(r.player_id)].append((a,b))
    bounds=np.unique([0.,1440.]+[z for v in intervals.values() for ab in v for z in ab])
    mid=(bounds[1:]+bounds[:-1])/2;dur=np.diff(bounds)
    players=list(intervals)
    active=np.column_stack([np.any([(mid>=a)&(mid<b) for a,b in intervals[p]],axis=0) for p in players]) if players else np.empty((len(mid),0))
    if not len(mid) or not np.all(active.sum(1)==5):return None
    d=defaultdict(float)
    for row,t in zip(active,dur):d[tuple(sorted(np.array(players)[row]))]+=float(t/1440)
    if abs(sum(d.values())-1)>1e-8:return None
    return dict(d)
def mixture(xs):
    d=defaultdict(float)
    for x in xs:
        for k,v in x.items():d[k]+=v/len(xs)
    return dict(d)
def exposure(mix,pairs=False):
    d=defaultdict(float)
    for lineup,w in mix.items():
        for p in lineup:d['p:'+p]+=24*w
        if pairs:
            for a,b in combinations(lineup,2):d['q:'+a+'|'+b]+=24*w
    return dict(d)
def delta(a,b):
    return {k:a.get(k,0)-b.get(k,0) for k in a.keys()|b.keys() if abs(a.get(k,0)-b.get(k,0))>1e-8}
def redistribute(prior,prob):
    # Proportional allocation with cap 24 minutes. No player with zero prior exposure invented.
    w={k:v*prob.get(k[2:],1.) for k,v in prior.items() if v>0}
    w={k:v for k,v in w.items() if v>1e-9}
    if len(w)<5:return None
    remaining=120.;out={}
    while w:
        scale=remaining/sum(w.values()); capped=[k for k,v in w.items() if scale*v>24]
        if not capped:out.update({k:v*scale for k,v in w.items()});break
        for k in capped:out[k]=24.;remaining-=24.;w.pop(k)
    if abs(sum(out.values())-120)>1e-6:return None
    return out
def reweight(prior,prob):
    z={l:w*math.prod(prob.get(pid,1.) for pid in l) for l,w in prior.items()}
    total=sum(z.values())
    if total<.10:return None,total
    return {l:w/total for l,w in z.items() if w>0},total
def load(base,path):
    nba={};quality=Counter()
    official=official_data(base,'2026-12-26')
    esp={}
    for y in (2025,2026,2027):
        es=pd.read_csv(base/f'schedule{y}.csv',usecols=['game_id','game_date','season_type','status_type_completed','away_abbreviation','home_abbreviation','away_score','home_score','away_linescores','home_linescores'])
        from extract_possessions import lines
        for r in es[(es.season_type==2)&(es.status_type_completed==True)&(es.game_date<='2026-12-26')].itertuples(index=False):
            a,h=lines(r.away_linescores),lines(r.home_linescores)
            if len(a)>=4 and len(h)>=4 and sum(a)==r.away_score and sum(h)==r.home_score:
                esp[(r.game_date,code(r.away_abbreviation),code(r.home_abbreviation))]={'id':str(r.game_id),'half':[sum(a[:2]),sum(h[:2])],'full':[r.away_score,r.home_score]}
        s=pd.read_parquet(path/f'schedule_{y}.parquet');s['game_date']=s.game_date.astype(str);ts=pd.read_parquet(path/f'team_seasons_{y}.parquet')
        tm={str(z.team_id):code(z.nba_abbrev) for z in ts[ts.is_nba==True].itertuples(index=False)}
        e=pd.read_parquet(path/f'game_events_{y}.parquet');rot=pd.read_parquet(path/f'game_rotations_{y}.parquet');inj=pd.read_parquet(path/f'injury_report_{y}.parquet')
        egrp={str(g):q for g,q in e.groupby('game_id',sort=False)}
        rgrp={str(g):q for g,q in rot.groupby('game_id',sort=False)}
        ir=inj.merge(s[['game_id','start_time']],on='game_id',validate='many_to_one')
        ir=ir[(ir.report_time<=ir.start_time-pd.Timedelta(hours=1))&(ir.report_time>=ir.start_time-pd.Timedelta(hours=24))]
        ir=ir[ir.report_time==ir.groupby('game_id').report_time.transform('max')]
        igrp={str(g):q for g,q in ir.groupby('game_id',sort=False)}
        for z in s[(s.game_type=='regular_season')&(s.status=='final')&(s.game_date<='2026-12-26')].itertuples(index=False):
            quality['nba_finals']+=1
            g=str(z.game_id);a,h=str(z.away_team_id),str(z.home_team_id)
            ee=egrp.get(g);rr=rgrp.get(g)
            pair=esp.get((z.game_date,tm.get(a),tm.get(h)))
            if pair is None:quality['espn_unmatched']+=1;continue
            if ee is None or rr is None or not ee.matches_box_score.all() or not rr.matches_box_score.all():
                quality['feed_not_verified']+=1;continue
            full=ee.groupby('team_id').pts.sum();half=ee[ee.period<=2].groupby('team_id').pts.sum()
            if [int(full.get(a,-1)),int(full.get(h,-1))]!=pair['full'] or [int(half.get(a,-1)),int(half.get(h,-1))]!=pair['half']:
                quality['score_mismatch']+=1;continue
            mix=[lineup_intervals(rr[rr.team_id==t]) for t in (a,h)]
            if any(m is None for m in mix):quality['invalid_five_player_coverage']+=1;continue
            reports=igrp.get(g);statuses={}
            if reports is not None and set(reports.team_id.astype(str))=={a,h}:
                for t in (a,h):
                    x=reports[reports.team_id.astype(str)==t];d={}
                    for pid,q in x.groupby('player_id'):
                        st=set(q.status.str.lower())
                        if len(st)==1 and next(iter(st)) in STATUSES:d[str(pid)]=next(iter(st))
                    statuses[t]=d
                quality['both_team_report']+=1
            nba[pair['id']]={'nba':g,'date':z.game_date,'season':y,'teams':[a,h],'half':pair['half'],'mix':mix,'status':statuses,'report_time':str(reports.report_time.iloc[0]) if reports is not None else None}
            quality['verified_rotations']+=1
    baseline=current_baseline(official);r=build(json.loads((base/'h1_possessions.json').read_text())['games'])
    idx={x['id']:dict(x,**baseline.get(x['id'],{})) for x in r}
    history=defaultdict(lambda:deque(maxlen=10));pending=[];last=None;records=[];status_entries=[]
    for gid,g in sorted(nba.items(),key=lambda z:(z[1]['date'],z[0])):
        day=g['date']
        if last!=day:
            for old in pending:
                for t,m in zip(old['teams'],old['mix']):history[t].append(m)
            last=day;pending=[]
        pending.append(g)
        x=idx.get(gid)
        if x is None or 'current' not in x or min(len(history[t]) for t in g['teams'])<8:continue
        prior=[mixture(list(history[t])) for t in g['teams']]
        pexp=[exposure(m) for m in prior];actual=[exposure(m) for m in g['mix']]
        # Derive a neutral team split that sums to the unchanged total baseline.
        ef=x['features'][5:7];base_a=x['current']*ef[0]/sum(ef)
        g.update({'id':gid,'current':x['current'],'current_sd':x['current_sd'],'league':x['league'],'actual':sum(g['half']),
                  'base_side':[base_a,x['current']-base_a],'prior':prior,'prior_exposure':pexp,'actual_exposure':actual})
        for i,t in enumerate(g['teams']):
            for pid,st in g['status'].get(t,{}).items():
                key='p:'+pid;minute=pexp[i].get(key,0.)
                if minute>=5:status_entries.append({'season':g['season'],'status':st,'played':actual[i].get(key,0)>0,'date':day})
        records.append(g)
    return records,dict(quality),status_entries
def rates(entries,years):
    return {s:(1+sum(x['played'] for x in entries if x['season'] in years and x['status']==s))/(2+sum(1 for x in entries if x['season'] in years and x['status']==s)) for s in STATUSES}
def model_rows(g,mode,which,rate):
    prior=g['prior'];prior_exp=[exposure(m,mode=='pairs') for m in prior]
    if which=='oracle':actual=[exposure(m,mode=='pairs') for m in g['mix']]
    else:
        probs=[{p:rate[s] for p,s in g['status'].get(t,{}).items()} for t in g['teams']]
        actual=[]
        for i in range(2):
            if which=='minutes':
                q=redistribute(g['prior_exposure'][i],probs[i])
            else:
                mix,retained=reweight(prior[i],probs[i]);q=exposure(mix,mode=='pairs') if mix is not None else None
            if q is None:return None
            actual.append(q)
    dx=[delta(a,b) for a,b in zip(actual,prior_exp)]
    rows=[]
    for i in range(2):
        # Minutes scaled by 12. Pair coefficients use extra shrinkage by scale.
        def fac(k):return 12. if k.startswith('p:') else 36.
        rows.append({**{'off:'+k:v/fac(k) for k,v in dx[i].items()},**{'def:'+k:v/fac(k) for k,v in dx[1-i].items()}})
    return rows
def fit(train,mode,alpha):
    d=[];y=[]
    for g in train:
        d.extend(model_rows(g,mode,'oracle',{}));y.extend([g['half'][i]-g['base_side'][i] for i in range(2)])
    v=DictVectorizer();X=v.fit_transform(d)
    m=Ridge(alpha=alpha,fit_intercept=False,solver='lsqr',tol=1e-6).fit(X,np.asarray(y))
    return v,m
def apply(model,rows,mode,which,rate):
    v,m=model
    for g in rows:
        d=model_rows(g,mode,which,rate)
        yield float(sum(m.predict(v.transform(d)))) if d is not None else 0.,d is not None
def evaluate(rows,key):
    r=stats(rows,key);p=[];obs=[]
    for g in rows:
        l=math.floor(g['league'])+.5
        for k in [-10,-5,0,5,10]:
            p.append(float(np.clip(ndtr((g[key]-l-k)/g['current_sd']),.001,.999)));obs.append(int(g['actual']>l+k))
    p=np.asarray(p);obs=np.asarray(obs);r['brier']=float(np.mean((p-obs)**2));r['logloss']=float(-np.mean(obs*np.log(p)+(1-obs)*np.log(1-p)))
    return r
def boot(rows,k,ref='A_current'):
    by=defaultdict(list)
    for r in rows:by[r['date']].append(abs(r[k]-r['actual'])-abs(r[ref]-r['actual']))
    s=np.array([sum(v) for v in by.values()]);c=np.array([len(v) for v in by.values()]);ix=np.random.default_rng(42).integers(0,len(s),(4000,len(s)))
    return [float(x) for x in np.quantile(s[ix].sum(1)/c[ix].sum(1),[.025,.975])]
def run_models(train,test,rate):
    support={}
    for r in test:r['A_current']=r['current']
    for alpha in (20,100):
        for mode,labels in [('players',[('B_minutes','minutes'),('C_lineup_mix','mix')]),('pairs',[('D_lineup_pairs','mix')])]:
            model=fit(train,mode,alpha)
            for name,which in labels:
                key=f'{name}_{alpha}';n=0
                for r,(adjust,ok) in zip(test,apply(model,test,mode,which,rate)):
                    r[key]=r['current']+adjust;n+=int(ok)
                support[key]=n
            # Actual first-half rotations, explicitly impossible at prediction time.
            if mode=='players':
                key=f'oracle_{alpha}'
                for r,(adj,_) in zip(test,apply(model,test,mode,'oracle',rate)):r[key]=r['current']+adj
    return support
def projection_diagnostic(rows,rate):
    vals=[]
    for g in rows:
        for i,t in enumerate(g['teams']):
            p={pid:rate[s] for pid,s in g['status'][t].items()};base=g['prior_exposure'][i];actual=g['actual_exposure'][i]
            b=redistribute(base,p);m,retained=reweight(g['prior'][i],p)
            if b is None or m is None:continue
            c=exposure(m);keys=base.keys()|actual.keys()|b.keys()|c.keys()
            vals.append([sum(abs(x.get(k,0)-actual.get(k,0)) for k in keys)/2 for x in (base,b,c)])
    return {'team_games':len(vals),'mean_minutes_reallocated_error':dict(zip(['prior','minutes','lineup_mix'],np.mean(vals,axis=0).tolist())) if vals else {}}
def main(base,path):
    rows,quality,status=load(base,path)
    train=[r for r in rows if r['season']==2025];dev=[r for r in rows if r['season']==2026 and len(r['status'])==2];hold=[r for r in rows if r['season']==2027 and len(r['status'])==2]
    all_dev=[r for r in rows if r['season']==2026]
    if min(map(len,(train,dev,hold)))<30:raise ValueError((len(train),len(dev),len(hold),quality))
    rate1=rates(status,[2025]);rate2=rates(status,[2025,2026])
    s1=run_models(train,dev,rate1);s2=run_models(train+all_dev,hold,rate2)
    keys=['A_current']+[f'{k}_{a}' for k in BASE[1:] for a in (20,100)]
    d={k:evaluate(dev,k) for k in keys};h={k:evaluate(hold,k) for k in keys}
    winner=min(keys,key=lambda k:d[k]['mae'])
    for k in keys[1:]:h[k]['paired_mae_ci95']=boot(hold,k)
    oracle={k:evaluate(hold,k) for k in ['oracle_20','oracle_100']}
    out={'note':'Research only. 2027 already inspected in prior work. Actual training exposures potentially endogenous; oracle is hindsight diagnostic only, never a forecast. Report published >=60min pretip and <=24h old, both teams listed, no historical receipt timestamps. Historical team rotation estimates prior 10 completed game days, no same-day outcomes. NBA and ESPN H1 and full scores agree. Pair effects are interactions of observed lineup minutes, not causal impact. No market input.','quality':quality,'counts':{'train':len(train),'dev':len(dev),'dev_all':len(all_dev),'replay':len(hold)},'rates_training_2025':rate1,'rates_training_2025_26':rate2,'dev_support':s1,'replay_support':s2,'selected_dev_mae':winner,'development':d,'replay':h,'oracle_only':oracle,'rotation_projection':{'dev':projection_diagnostic(dev,rate1),'replay':projection_diagnostic(hold,rate2)},'orlando_toronto':[{'actual':g['actual'],**{k:g[k] for k in keys+['oracle_20','oracle_100']}} for g in hold if g['date']=='2026-12-26' and set(g['teams'])=={'1610612753','1610612761'}]}
    (path/'report_lineups.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--base',default='../possessions');p.add_argument('--path',default='.');args=p.parse_args();main(Path(args.base),Path(args.path))
