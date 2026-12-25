#!/usr/bin/env python3
"""Frozen temporal audit for NBA rebounds/assists, plus points absence check.
Use archived pre-game Out reports for teammate availability, never infer
same-game absences from who actually played. Conditional on playing.
"""
from collections import defaultdict, deque
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import nbinom
from sklearn.linear_model import LinearRegression, Ridge, PoissonRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from experiments import player_points_return as prev

STATS={'rebounds':np.array([4,6,8,10]),'assists':np.array([2,4,6,8]),'points':prev.PTS_K}
FILTER={'rebounds':6,'assists':5,'points':14}
EPS=1e-6


def load_raw():
    raw=prev.read_box(); extra=[]
    for s in prev.SEASONS:
        d=pd.read_csv(f'dati/player_box_{s}.csv',usecols=['game_id','athlete_id','rebounds','assists'],low_memory=False)
        d=d.dropna(subset=['game_id','athlete_id']).copy();d['athlete_id']=d.athlete_id.astype(str);d['game_id']=d.game_id.astype(str);d['season']=s
        if d.duplicated(['season','game_id','athlete_id']).any():
            # Some non-appearance rows may be duplicated; do not silently resolve different stats.
            d=d.drop_duplicates()
            if d.duplicated(['season','game_id','athlete_id']).any():raise ValueError('conflicting duplicate stat rows')
        extra.append(d)
    raw=raw.merge(pd.concat(extra,ignore_index=True),on=['season','game_id','athlete_id'],how='left',validate='one_to_one')
    for s in ('rebounds','assists'):
        raw[s]=pd.to_numeric(raw[s],errors='coerce')
        if raw[s].isna().any():raise ValueError(f'{s} has {raw[s].isna().sum()} missing appearance outcomes')
        if (raw[s]<0).any():raise ValueError(f'negative {s}')
    return raw


def lag_stats(raw):
    d=raw.sort_values(['athlete_id','season','date','game_id']).copy();g=d.groupby(['athlete_id','season'],sort=False)
    def lag(s,w,agg='sum'):return g[s].transform(lambda x:getattr(x.shift(1).rolling(w,min_periods=1),agg)())
    for s in ('rebounds','assists'):
        d[f'{s}_m10']=lag(s,10,'mean');d[f'{s}_rate']=lag(s,30)/lag('minutes',30).clip(lower=1)
    av=d.groupby(['season','opp','game_id','date'],as_index=False)[['rebounds','assists']].sum().sort_values(['season','opp','date','game_id']);ag=av.groupby(['season','opp'],sort=False)
    for s in ('rebounds','assists'):av[f'{s}_opp']=ag[s].transform(lambda x:x.shift(1).rolling(15,min_periods=1).mean())
    cols=['season','game_id','athlete_id']+[f'{s}_{v}' for s in ('rebounds','assists') for v in ('m10','rate')]
    return d[cols+['opp']].merge(av[['season','opp','game_id','rebounds_opp','assists_opp']],on=['season','opp','game_id'],validate='many_to_one').drop(columns='opp')


def absence_features(raw,cal,official):
    # Historical contribution of Out teammates uses ONLY appearances in the previous
    # 10 team games. Current game is appended AFTER calculating every player's features.
    # A missing report is explicitly an unknown/no-matched-report indicator, not healthy.
    cols=['season','team','team_index','athlete_id','status']
    reports={}
    for key,grp in official[cols].groupby(['season','team','team_index'],sort=False):
        reports[key]=set(grp.loc[grp.status.str.lower()=='out','athlete_id'].astype(str))
    cols=['season','team','game_id','athlete_id','minutes','points','rebounds','assists']
    by_game={k:g for k,g in raw[cols].groupby(['season','team','game_id'],sort=False)}
    out=[];stats=['minutes','points','rebounds','assists']
    for key,sched in cal.groupby(['season','team'],sort=False):
        history=defaultdict(deque)
        for row in sched.sort_values('team_index').itertuples(index=False):
            i=int(row.team_index);cur=by_game[(row.season,row.team,row.game_id)];rkey=(row.season,row.team,i)
            # Purge appearances outside team games i-10 ... i-1.
            for queue in history.values():
                while queue and queue[0][0]<i-10:queue.popleft()
            contributions={}
            for player in reports.get(rkey,set()):
                q=history.get(player,[])
                if q:
                    avg=np.mean([v[1] for v in q],axis=0)
                    if avg[0]>=15:contributions[player]=avg
            total=sum(contributions.values(),np.zeros(4))
            for player in cur.athlete_id:
                # A row assumes the target plays, even if the last report said Out.
                adj=total-contributions.get(player,np.zeros(4))
                out.append((row.season,row.game_id,player,int(rkey in reports),len(contributions)-int(player in contributions),*adj))
            for rr in cur[['athlete_id']+stats].itertuples(index=False,name=None):history[rr[0]].append((i,np.asarray(rr[1:],float)))
    z=pd.DataFrame(out,columns=['season','game_id','athlete_id','report_known','out_rotation_count','out_minutes','out_points','out_rebounds','out_assists'])
    return z


def fit_official_minutes(d,cut):
    tr=d.season<=cut;cols=prev.MIN_BASE+['out_minutes','report_known']
    model=LinearRegression().fit(d.loc[tr,cols],d.loc[tr,'minutes'])
    x=d[cols].copy();x['b2b']=0;mu=np.clip(model.predict(x),3,42)
    ret=d.stage>0;sel=tr&ret
    corr=make_pipeline(StandardScaler(),Ridge(alpha=10)).fit(d.loc[sel,prev.CORR],d.loc[sel,'minutes']-mu[sel])
    adj=mu.copy();adj[ret]=np.clip(mu[ret]+corr.predict(d.loc[ret,prev.CORR]),3,42)
    return mu,adj


def ratio(d,y,mu,theta):
    q=((y-mu)**2-mu)/(np.maximum(mu,EPS)**2/theta);x=pd.DataFrame({'athlete_id':d.athlete_id,'q':q});g=x.groupby('athlete_id',sort=False).q
    return ((g.cumsum()-x.q+30)/(g.cumcount()+30)).clip(.4,2.5).to_numpy()


def predict(d,mins,s):
    tr=d.season<=2025;y=d[s].to_numpy();ks=STATS[s];means={};probs={}
    m10=d['m10' if s=='points' else f'{s}_m10'].to_numpy();rate=d['ppm30' if s=='points' else f'{s}_rate'].to_numpy()
    opp='opp_points' if s=='points' else f'{s}_opp';core=['log_est','log_recent','min5',opp,'home','log_mins']
    if s=='points':core+=['log_tiri','fta_rate']
    X=d.copy();X['log_est']=np.log1p(rate*d.min5);X['log_recent']=np.log1p(m10)
    def nb(mu,size):
        mu=np.maximum(np.asarray(mu)[:,None],EPS);size=np.broadcast_to(np.asarray(size),(len(mu),))[:,None]
        return np.clip(nbinom.sf(ks-1,size,size/(size+mu)),EPS,1-EPS)
    def fit(cols,m):
        X['log_mins']=np.log(m)
        mod=make_pipeline(StandardScaler(),PoissonRegressor(alpha=0,solver='newton-cholesky',max_iter=200,tol=1e-9))
        mod.fit(X.loc[tr,cols],y[tr]);mu=mod.predict(X[cols]);th=prev.theta(y[tr],mu[tr]);rat=ratio(d,y,mu,th)
        return mu,th,rat
    def add(name,mu,th,rat=1):means[name]=mu;probs[name]=nb(mu,th/rat)
    st=d.stage.to_numpy();gap=d.return_gap.to_numpy();fac=np.ones(len(d))
    for stage in (2,3,4):
        ix=(st==stage)&(gap>=7);f=np.where(gap>=20,[.78,.84,.84][stage-2],[.93,.96,.96][stage-2]);fac[ix]=1+(f[ix]-1)/2
    mu,th,r=fit(core,mins['site_minutes']);add('site_no_absences',mu,th,r);add('site_fixed_NB',mu,th);add('site_heuristic',mu*fac,th,r)
    mu,th,r=fit(core,mins['return_minutes']);add('return_minutes',mu,th,r)
    # Official Out features replace retrospective same-game absence proxies.
    cols=core+['out_minutes',f'out_{s}','report_known']
    mu,th,r=fit(cols,mins['official_minutes']);add('official_absences',mu,th,r);add('official_absences_heuristic',mu*fac,th,r)
    mu,th,r=fit(cols,mins['official_return']);add('official_absences_return',mu,th,r)
    for name,mu in [('last10',m10),('rate_x_minutes',rate*mins['official_return'])]:add(name,mu,prev.theta(y[tr],mu[tr]))
    return means,probs


def main():
    raw=load_raw();cal=prev.calendar(raw);lookup,cov,sources,official=prev.official_lookup(raw,cal)
    if not official.shape[0]:raise ValueError('No matched official reports; absence comparison cannot be verified')
    d,_,_=prev.features(raw,cal,lookup)
    d=d.merge(lag_stats(raw),on=['season','game_id','athlete_id'],validate='one_to_one')
    d=d.merge(absence_features(raw,cal,official),on=['season','game_id','athlete_id'],validate='one_to_one').sort_values(['date','game_id','athlete_id']).reset_index(drop=True)
    # Same held-out rows as points audit. No test cases silently removed.
    earlier=pd.read_csv('research/points_return_predictions.csv',usecols=['season','game_id','athlete_id'],dtype={'game_id':str,'athlete_id':str})
    held=d.loc[d.season>=2026,['season','game_id','athlete_id']]
    if len(earlier)!=len(held) or len(earlier.merge(held,on=['season','game_id','athlete_id'],validate='one_to_one'))!=len(held):raise ValueError('Player-game holdout differs from prior audit')
    mins=prev.fit_minutes(d,2025);mins['official_minutes'],mins['official_return']=fit_official_minutes(d,2025)
    results={'scope':'Train 2023-25, held-out 2026 and partial 2027. All identical to points audit rows, forecast before own game conditional on playing. Official reports represent last archived report before tip-off. Unknown reports are not healthy; indicator used. Out contributions from prior 10 team games only, target player excluded. No team blowout correction, cross-season rehab, or odds.','official_coverage':cov,'sources':sources,'minutes':{},'by_stat':{}}
    out=d[['season','game_id','date','athlete_id','team','stage','return_gap','evidence','minutes','points','rebounds','assists','report_known','out_rotation_count','out_minutes','out_points','out_rebounds','out_assists']].copy()
    groups={}
    for season in (2026,2027):
        se=d.season==season;groups[season]={'all':se,'known_report':se&(d.report_known==1),'out_rotation_teammate':se&(d.out_rotation_count>0),'return_first':se&(d.stage==1),'return_first_five':se&(d.stage>0),'documented_injury_first':se&(d.stage==1)&(d.evidence=='documented_injury')}
        results['minutes'][str(season)]={k:{'n':int(m.sum()),'MAE':{name:float(np.mean(np.abs(d.loc[m,'minutes'].to_numpy()-v[m]))) for name,v in mins.items()}} for k,m in groups[season].items() if m.any()}
    for name,v in mins.items():out['min_'+name]=v
    for s in STATS:
        means,probs=predict(d,mins,s);results['by_stat'][s]={}
        for season in (2026,2027):
            gs=groups[season].copy();m10=d['m10' if s=='points' else f'{s}_m10'];gs['market_regular']=(d.season==season)&(m10>=FILTER[s])
            gs['market_regular_out']=(d.season==season)&(m10>=FILTER[s])&(d.out_rotation_count>0)
            results['by_stat'][s][str(season)]={k:prev.evaluate(d,means,probs,s,STATS[s],m,'site_heuristic') for k,m in gs.items() if m.any()}
        for k,v in means.items():out[f'{s}_{k}']=v
        for k,v in probs.items():
            for j,thr in enumerate(STATS[s]):out[f'{s}_{k}_p{thr}']=v[:,j]
    folder=Path('research');folder.mkdir(exist_ok=True)
    (folder/'rebounds_assists_audit.json').write_text(json.dumps(results,indent=2,allow_nan=False));out[d.season>=2026].to_csv(folder/'rebounds_assists_predictions.csv',index=False)
    compact={'scope':results['scope'],'official_coverage':cov,'minutes':results['minutes'],'by_stat':{s:{season:{group:{**{k:v for k,v in r.items() if k!='models'},'models':{n:{k:v for k,v in m.items() if k!='thresholds'} for n,m in r['models'].items()}} for group,r in gs.items()} for season,gs in ss.items()} for s,ss in results['by_stat'].items()}}
    print(json.dumps(compact,indent=2,allow_nan=False))

if __name__=='__main__':main()
