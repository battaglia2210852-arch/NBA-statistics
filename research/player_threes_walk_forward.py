#!/usr/bin/env python3
"""Frozen temporal audit of three-point probabilities; no same-game absences.

Re-estimate production-like coefficients using seasons 2023-25, hold out
2026 and 2027 separately. Conditional on playing and >=10 prior appearances.
Compare the site's fixed negative binomial and its hard-coded shrinkage with
simple lagged baselines and an exploratory dispersion variant. No odds/ROI.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import nbinom, poisson
from sklearn.linear_model import LinearRegression, PoissonRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEASONS = range(2023, 2028)
CUT = 2025
KS = np.arange(1, 6)
EPS = 1e-6
MIN_FEATURES = ['min5', 'min1', 'min20', 'tit', 'b2b']
PROP_FEATURES = ['log_tpa', 'log_m10', 'log_pct', 'min5', 'home', 'log_mins', 'threes_avv', 'tpa_avv']


def load_data(root=Path('dati')):
    cols = ['season', 'season_type', 'game_id', 'game_date', 'athlete_id',
            'team_abbreviation', 'opponent_team_abbreviation', 'home_away',
            'minutes', 'points', 'starter', 'three_point_field_goals_made',
            'three_point_field_goals_attempted']
    frames = []
    for season in SEASONS:
        d = pd.read_csv(root / f'player_box_{season}.csv', usecols=cols, low_memory=False)
        d['season'] = pd.to_numeric(d.season, errors='coerce')
        d['game_date'] = pd.to_datetime(d.game_date, errors='coerce', utc=True)
        for c in ('minutes','points','three_point_field_goals_made','three_point_field_goals_attempted'):
            d[c] = pd.to_numeric(d[c], errors='coerce')
        d = d[(d.season_type.astype(str).str.strip() == '2') & (d.season == season)
              & (d.minutes > 0) & d.points.notna()].copy()
        d = d.dropna(subset=['athlete_id','game_id','game_date','three_point_field_goals_made','three_point_field_goals_attempted'])
        d['threes'] = d.three_point_field_goals_made
        d['tpa'] = d.three_point_field_goals_attempted
        if ((d.threes < 0) | (d.tpa < d.threes) | (d.threes % 1 != 0) | (d.tpa % 1 != 0)).any():
            raise ValueError('Invalid three-point counts')
        d['starter_num'] = d.starter.astype(str).str.lower().isin(['true','1','yes']).astype(float)
        frames.append(d)
    d = pd.concat(frames, ignore_index=True)
    counts = d.loc[d.season <= CUT, 'opponent_team_abbreviation'].value_counts()
    valid = set(counts[counts > 1000].index)
    d = d[d.team_abbreviation.isin(valid) & d.opponent_team_abbreviation.isin(valid)].copy()
    if d.duplicated(['game_id','athlete_id']).any():
        raise ValueError('Duplicate player-game IDs')
    if d.duplicated(['athlete_id','season','game_date']).any():
        raise ValueError('Ambiguous same-date player ordering')
    return d


def features(d):
    d = d.sort_values(['athlete_id','season','game_date','game_id']).copy()
    g = d.groupby(['athlete_id','season'], sort=False)
    n = g.cumcount()
    d['num'] = n
    def lag(c,w,agg='sum'):
        return g[c].transform(lambda x: getattr(x.shift(1).rolling(w,min_periods=1),agg)())
    d['min1'] = g.minutes.shift(1)
    d['min5'] = lag('minutes',5,'mean')
    d['min20'] = lag('minutes',20,'mean')
    d['tit'] = lag('starter_num',5,'mean')
    d['b2b'] = (g.game_date.diff().dt.days == 1).astype(float)
    d['m10'] = lag('threes',10,'mean')
    d['tpa_est'] = d.min5 * lag('tpa',30) / lag('minutes',30).clip(lower=1)
    d['pct'] = (lag('threes',80)+.36*60)/(lag('tpa',80)+60)
    for k in KS:
        d[f'hit{k}'] = (d.threes >= k).astype(float)
        for w in (10,30):
            d[f'hits{k}_{w}'] = lag(f'hit{k}',w)
    av = d.groupby(['season','opponent_team_abbreviation','game_id','game_date'],as_index=False)[['threes','tpa']].sum()
    av = av.sort_values(['opponent_team_abbreviation','season','game_date','game_id'])
    if av.duplicated(['opponent_team_abbreviation','season','game_date']).any():
        raise ValueError('Ambiguous same-date opponent ordering')
    ag = av.groupby(['opponent_team_abbreviation','season'],sort=False)
    for c in ('threes','tpa'):
        av[c+'_avv'] = ag[c].transform(lambda x:x.shift(1).rolling(15,min_periods=1).mean())
    d = d.merge(av[['season','opponent_team_abbreviation','game_id','threes_avv','tpa_avv']],
        on=['season','opponent_team_abbreviation','game_id'],how='left',validate='many_to_one')
    d = d[(d.num>=10) & d.threes_avv.notna() & d.tpa_avv.notna()].copy()
    d['home'] = (d.home_away.astype(str).str.lower()=='home').astype(float)
    d['log_tpa'] = np.log1p(d.tpa_est)
    d['log_m10'] = np.log1p(d.m10)
    d['log_pct'] = np.log(d.pct)
    return d.sort_values(['game_date','game_id','athlete_id']).reset_index(drop=True)


def theta(y,mu):
    den = np.sum((y-mu)**2-mu)
    return float(np.sum(mu**2)/den) if den>0 else 50.


def nb(mu,size):
    mu = np.maximum(np.asarray(mu)[:,None], EPS)
    size = np.broadcast_to(np.asarray(size), (len(mu),))[:,None]
    return nbinom.sf(KS-1,size,size/(size+mu))


def rolling_ratio(d,mu,th):
    q = ((d.threes.to_numpy()-mu)**2-mu)/(np.maximum(mu,EPS)**2/th)
    tmp = d[['athlete_id']].copy()
    tmp['q'] = q
    g = tmp.groupby('athlete_id',sort=False).q
    prior = g.cumsum()-tmp.q
    return ((prior+30)/(g.cumcount()+30)).clip(.4,2.5).to_numpy()


def fit_predict(d):
    train = d.season <= CUT
    if not train.any(): raise ValueError('Empty training sample')
    # R fits the minutes coefficient with b2b, but browser inference omits b2b.
    # Preserve this distinction; absences excluded on both sides.
    m = LinearRegression().fit(d.loc[train,MIN_FEATURES],d.loc[train,'minutes'])
    fit_mins = np.clip(m.predict(d[MIN_FEATURES]),3,42)
    browser = d[MIN_FEATURES].copy(); browser['b2b']=0
    live_mins = np.clip(m.predict(browser),3,42)
    d = d.copy(); d['log_mins'] = np.log(fit_mins)
    p = make_pipeline(StandardScaler(),PoissonRegressor(alpha=0,solver='newton-cholesky',max_iter=200,tol=1e-9))
    p.fit(d.loc[train,PROP_FEATURES],d.loc[train,'threes'])
    y = d.threes.to_numpy()
    fit_mu = p.predict(d[PROP_FEATURES])
    th = theta(y[train],fit_mu[train])
    d['log_mins'] = np.log(live_mins)
    mu = p.predict(d[PROP_FEATURES])
    raw = nb(mu,th)
    base_mu = d.m10.to_numpy()
    base_th = theta(y[train],base_mu[train])
    probs = {'site_corrected': np.minimum(.97,.04+.87*raw),
             'site_raw_NB': raw,
             'last10_NB': nb(base_mu,base_th),
             'last10_Poisson': poisson.sf(KS-1,np.maximum(base_mu[:,None],EPS)),
             'attempts_x_pct_Poisson': poisson.sf(KS-1,np.maximum((d.tpa_est*d.pct).to_numpy()[:,None],EPS)),
             'player_dispersion_NB': nb(mu,th/rolling_ratio(d,mu,th))}
    target = y[:,None]>=KS
    prior = target[train].mean(axis=0)
    for w in (10,30):
        hits = d[[f'hits{k}_{w}' for k in KS]].to_numpy()
        probs[f'last{w}_empirical'] = (hits+2*prior)/(np.minimum(d.num.to_numpy(),w)[:,None]+2)
    probs = {name:np.clip(v,EPS,1-EPS) for name,v in probs.items()}
    means = {'site_core': mu,'last10_mean':base_mu,'attempts_x_pct':(d.tpa_est*d.pct).to_numpy()}
    return d, probs, means, target, {'theta_site':th,'theta_last10':base_th,
        'train_rows':int(train.sum()),'train_players':int(d.loc[train,'athlete_id'].nunique()),
        'minute_mae_by_season':{str(s):{'last5':float(np.mean(np.abs(d.loc[d.season==s,'minutes']-d.loc[d.season==s,'min5']))),
           'site_no_absence':float(np.mean(np.abs(d.loc[d.season==s,'minutes']-live_mins[d.season==s])))} for s in (2026,2027) if (d.season==s).any()}}


def bootstrap_delta(delta,dates):
    # One row contribution averages across 5 thresholds; resample paired weeks.
    week = pd.to_datetime(dates,utc=True).dt.strftime('%G-%V').to_numpy()
    x = pd.DataFrame({'week':week,'delta':delta}).groupby('week').delta.agg(['sum','size'])
    if len(x)<2:return None
    rng=np.random.default_rng(42); ix=rng.integers(0,len(x),(2000,len(x)))
    draw=x['sum'].to_numpy()[ix].sum(axis=1)/x['size'].to_numpy()[ix].sum(axis=1)
    return [float(v) for v in np.quantile(draw,[.025,.975])]


def evaluate(d,probs,means,target,mask):
    y=target[mask].astype(float); dates=d.loc[mask,'game_date']
    actual=d.loc[mask,'threes'].to_numpy(); result={'rows':int(mask.sum()),'games':int(d.loc[mask,'game_id'].nunique()),
       'weeks':int(dates.dt.strftime('%G-%V').nunique()),'date_from':str(dates.min()),'date_to':str(dates.max()),'MAE':{},'models':{}}
    for name,p in means.items(): result['MAE'][name]=float(np.mean(np.abs(actual-p[mask])))
    def loss(p):return -(y*np.log(p)+(1-y)*np.log1p(-p))
    base=loss(probs['site_corrected'][mask]).mean(axis=1)
    for name,p in probs.items():
        p=p[mask]; ll=loss(p); bs=(p-y)**2; bins=[]
        # Calibration over all five thresholds, retaining counts and mean probability.
        for lo in np.arange(0,1,.1):
            sel=(p>=lo)&(p<lo+.1)
            if sel.any():bins.append({'lower':round(float(lo),1),'n':int(sel.sum()),'p':float(p[sel].mean()),'obs':float(y[sel].mean())})
        delta=ll.mean(axis=1)-base
        result['models'][name]={'brier':float(bs.mean()),'logloss':float(ll.mean()),
           'delta_logloss_vs_site_corrected':float(delta.mean()),'weekly_paired_95_ci':bootstrap_delta(delta,dates),
           'by_threshold':{str(k):{'brier':float(bs[:,i].mean()),'logloss':float(ll[:,i].mean()),
              'p':float(p[:,i].mean()),'obs':float(y[:,i].mean())} for i,k in enumerate(KS)},'calibration':bins}
    return result


def main():
    d,probs,means,target,info=fit_predict(features(load_data()))
    report={'status':'completed','method':'frozen 2023-25 training; 2026/27 separate, same eligible player-games; no absence data',
        'scope':'conditional on actual appearance; approximation of live core, not full production; 2027 partial; no tuning on holdouts',
        'notes':['Site correction is .04 + .87 * NB upper tail capped at .97; site selected shooter proxy tpa_est>=5.5.',
                 'All five thresholds equally weighted; intervals use paired week-block resampling, descriptive and not multiple-testing adjusted.',
                 'Week blocks do not eliminate cross-week player dependence; no odds or profitability inference.'],**info,'by_season':{}}
    for s in (2026,2027):
        masks={'all':d.season==s,'shooters_tpa_ge_5_5':(d.season==s)&(d.tpa_est>=5.5)}
        report['by_season'][str(s)]={name:evaluate(d,probs,means,target,mask) for name,mask in masks.items() if mask.any()}
    out=Path('research'); out.mkdir(exist_ok=True)
    (out/'player_threes_walk_forward.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    pred=d[['season','game_id','game_date','athlete_id','threes','tpa_est']].copy()
    for name,p in means.items():pred[name]=p
    for name,p in probs.items():
        for i,k in enumerate(KS):pred[f'{name}_p{k}']=p[:,i]
    pred.loc[d.season>CUT].to_csv(out/'player_threes_walk_forward_predictions.csv',index=False)
    # Logs retain compact headline metrics; detailed calibration is in JSON artifact.
    compact={**report,'by_season':{s:{g:{**{k:v for k,v in r.items() if k!='models'},'models':{m:{k:v for k,v in z.items() if k!='calibration'} for m,z in r['models'].items()}} for g,r in groups.items()} for s,groups in report['by_season'].items()}}
    print(json.dumps(compact,indent=2,allow_nan=False))


if __name__=='__main__':main()
