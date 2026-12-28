"""Research-only closing-market probability calibration for possession model P.
Uses archived artifacts only; no quote API and no scenario is a live recommendation.
"""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
from scipy.special import expit,logit
from scipy.optimize import minimize
from experiments.player_points_return import team_key

OUT=Path('market_calibration/results')
BASE='I_OPPORTUNITY_p';P='P_POSSESSION_CONTEXT_p';ELIG='P_POSSESSION_CONTEXT_eligible'
RAW=['I_RAW','P_RAW','MARKET_RAW']
CAL=['I_CAL','P_CAL','MARKET_CAL','MARKET_I','MARKET_P','MARKET_I_PLUS_PDELTA']
MODELS=RAW+CAL
MIN_TRAIN=200;MIN_LAG=2
EPS=1e-6
PROVIDERS={'100','58','odds_api_consensus'}
BIG=.10;VERY_BIG=.15

def american(x):
    x=np.asarray(x,float)
    r=np.empty_like(x);positive=x>0;r[positive]=100/(100+x[positive]);r[~positive]=np.abs(x[~positive])/(100+np.abs(x[~positive]));return r

def bool_col(v):
    return v.astype(str).str.strip().str.lower().isin(['true','1','1.0'])

def normalize(d):
    z=d.copy();z['game_id']=z.game_id.astype(str).str.strip().str.replace(r'\.0$','',regex=True)
    z['date']=pd.to_datetime(z.date,errors='coerce').dt.normalize()
    z['season']=pd.to_numeric(z.season,errors='coerce')
    z['home']=z.home.map(team_key);z['away']=z.away.map(team_key)
    return z

def join(pred,market):
    """Exact ESPN game IDs plus normalized date, oriented teams, season and
    identical actual final results. Reject ambiguous source rows; paired prices
    must come from the same archived provider row."""
    p=normalize(pred);m=normalize(market)
    if p.game_id.duplicated().any():raise ValueError('duplicate forecast game')
    duplicates=m.game_id.duplicated(keep=False)
    m=m[~duplicates].copy()
    a={'prediction_games':len(p),'archive_rows':len(market),'archive_duplicate_rows_excluded':int(duplicates.sum())}
    cols=['game_id','date','home','away','season','home_pts','away_pts','provider_id','close_home_moneyline','close_away_moneyline']
    z=p.merge(m[cols].rename(columns={k:k+'_archive' for k in cols if k!='game_id'}),on='game_id',how='left',validate='one_to_one',indicator=True)
    a['matched_ids']=int((z._merge=='both').sum())
    identity=(z._merge=='both')&(z.date==z.date_archive)&(z.home==z.home_archive)&(z.away==z.away_archive)&(z.season==z.season_archive)
    a['identity_mismatches']=int(((z._merge=='both')&~identity).sum())
    hp=pd.to_numeric(z.home_pts_archive,errors='coerce');ap=pd.to_numeric(z.away_pts_archive,errors='coerce')
    score=hp.notna()&ap.notna()&np.isfinite(hp)&np.isfinite(ap)&(hp>0)&(ap>0)&(hp!=ap)&(hp-ap==z.margin)&(hp+ap==z.total)
    a['score_mismatches']=int((identity&~score).sum())
    provider=z.provider_id_archive.astype(str).str.replace(r'\.0$','',regex=True)
    mh=pd.to_numeric(z.close_home_moneyline_archive,errors='coerce');ma=pd.to_numeric(z.close_away_moneyline_archive,errors='coerce')
    valid=provider.isin(PROVIDERS)&np.isfinite(mh)&np.isfinite(ma)&(mh.abs()>=100)&(ma.abs()>=100)
    ih=np.full(len(z),np.nan);ia=ih.copy()
    ih[valid]=american(mh[valid]);ia[valid]=american(ma[valid])
    ov=ih+ia;valid&=(ov>=.90)&(ov<=1.30)
    a['invalid_or_missing_price']=int((identity&score&~valid).sum())
    prob_valid=np.isfinite(z[BASE])&np.isfinite(z[P])&z[BASE].between(EPS,1-EPS)&z[P].between(EPS,1-EPS)
    a['invalid_model_probability']=int((identity&score&valid&~prob_valid).sum())
    keep=identity&score&valid&prob_valid
    q=z[keep].copy()
    q['provider']=provider[keep];q['MARKET_RAW']=ih[keep]/ov[keep]
    q['overround']=ov[keep]-1
    q['I_RAW']=q[BASE];q['P_RAW']=q[P]
    q['p_eligible']=bool_col(q[ELIG]);q['key_out']=(q.h_out_key_count+q.a_out_key_count)>0
    q['y']=(q.margin>0).astype(int)
    q['gap']=q.I_RAW-q.MARKET_RAW
    q['big_gap']=q.gap.abs()>=BIG-1e-12;q['very_big_gap']=q.gap.abs()>=VERY_BIG-1e-12
    a['paired_games']=len(q);a['providers']={str(k):int(v) for k,v in q.provider.value_counts().items()}
    a['season_coverage']={str(int(s)):{'prediction_games':int((p.season==s).sum()),'valid_market_games':int((q.season==s).sum())} for s in sorted(p.season.unique())}
    if not len(q):raise ValueError('no valid paired market rows')
    return q.sort_values(['date','game_id']).reset_index(drop=True),a

def loss(y,p):
    p=np.clip(np.asarray(p,float),EPS,1-EPS);y=np.asarray(y,float)
    return -(y*np.log(p)+(1-y)*np.log1p(-p))

def metrics(q,col):
    p=q[col].to_numpy(float);y=q.y.to_numpy(float);bins=[]
    for i in range(10):
        lo=i/10;hi=(i+1)/10
        x=(p>=lo)&((p<hi) if i<9 else (p<=hi))
        if x.any():bins.append({'lo':lo,'hi':hi,'n':int(x.sum()),'mean_p':float(p[x].mean()),'win_rate':float(y[x].mean())})
    return dict(n=len(q),accuracy=float(np.mean((p>=.5)==y)),logloss=float(loss(y,p).mean()),brier=float(np.mean((p-y)**2)),
        bias=float(p.mean()-y.mean()),ece=float(sum(b['n']*abs(b['mean_p']-b['win_rate']) for b in bins)/len(q)),bins=bins)

def matrix(q,m):
    i=logit(np.clip(q.I_RAW.to_numpy(float),EPS,1-EPS));p=logit(np.clip(q.P_RAW.to_numpy(float),EPS,1-EPS));b=logit(np.clip(q.MARKET_RAW.to_numpy(float),EPS,1-EPS))
    one=np.ones(len(q))
    if m=='I_CAL':return np.column_stack([one,i])
    if m=='P_CAL':return np.column_stack([one,p])
    if m=='MARKET_CAL':return np.column_stack([one,b])
    if m=='MARKET_I':return np.column_stack([one,b,i-b])
    if m=='MARKET_P':return np.column_stack([one,b,p-b])
    if m=='MARKET_I_PLUS_PDELTA':return np.column_stack([one,b,i-b,p-i])
    raise ValueError(m)

def fit(train,m):
    x=matrix(train,m);y=train.y.to_numpy(float);n=x.shape[1]
    # Pre-registered shrinkage towards an unmodified calibrated reference.
    # No hyperparameter search on the future evaluation fold.
    prior=np.array([0.,1.]+[0.]*(n-2));penalty=np.array([5.,20.]+[20.]*(n-2))
    bounds=[(-1.,1.),(.25,2.5)]+([(0.,1.)] if n>=3 else [])+([(-2.,2.)] if n==4 else [])
    def fn(b):
        v=x@b;d=b-prior
        return float(np.sum(np.logaddexp(0,v)-y*v)+.5*np.sum(penalty*d*d)),x.T@(expit(v)-y)+penalty*d
    r=minimize(fn,prior,jac=True,bounds=bounds,method='L-BFGS-B')
    if not r.success:raise RuntimeError('calibration did not converge: '+m)
    return r.x

def apply(train,test):
    if len(train)<MIN_TRAIN:raise ValueError('calibration training sample too small')
    if train.date.max()>test.date.min()-pd.Timedelta(days=MIN_LAG):raise ValueError('training date overlaps evaluation')
    q=test.copy();coef={}
    for m in CAL:
        b=fit(train,m)
        q[m]=expit(matrix(test,m)@b)
        coef[m]=[float(x) for x in b]
    q['train_n']=len(train);q['train_end']=train.date.max()
    return q,coef

def walk(q):
    # This season's test is frozen from prior-season known outcomes. No tuning
    # or refit based on any 2026/27 result. Earlier season expanding diagnostic
    # only; report primary season separately from those reused dates.
    d=q[q.season==2026].copy();t=q[q.season==2027].copy()
    if not len(t):raise ValueError('no 2026/27 evaluation games')
    train=d[d.date<=t.date.min()-pd.Timedelta(days=MIN_LAG)]
    test,coef=apply(train,t);test['fold']='frozen_2027'
    rows=[]
    for month,g in d.groupby(d.date.dt.to_period('M'),sort=True):
        tr=d[d.date<=month.start_time-pd.Timedelta(days=MIN_LAG)]
        if len(tr)<MIN_TRAIN:continue
        r,_=apply(tr,g);r['fold']='rolling_2026';rows.append(r)
    earlier=pd.concat(rows,ignore_index=True) if rows else pd.DataFrame()
    return test,earlier,coef

def paired(q,a,b):
    delta=loss(q.y,q[a])-loss(q.y,q[b])
    weeks=q.date.dt.strftime('%G-%V').to_numpy()
    blocks=[delta[weeks==w] for w in np.unique(weeks)]
    ci=None
    if len(blocks)>=5:
        rng=np.random.default_rng(42);boot=[]
        for _ in range(1200):
            ids=rng.integers(len(blocks),size=len(blocks))
            boot.append(np.concatenate([blocks[i] for i in ids]).mean())
        ci=list(map(float,np.quantile(boot,[.025,.975])))
    return {'delta_logloss':float(delta.mean()),'ci95_week':ci,'weeks':len(blocks)}

def diag(q):
    # Selection is on the raw I-market gap, not outcome or candidate result.
    before=np.abs(q.I_RAW-q.MARKET_RAW);after=np.abs(q.P_RAW-q.MARKET_RAW)
    change=(q.I_RAW>=.5)!=(q.P_RAW>=.5)
    y=q.y.astype(bool);i=(q.I_RAW>=.5)==y;p=(q.P_RAW>=.5)==y
    return {'n':len(q),'p_eligible':int(q.p_eligible.sum()),'mean_abs_gap_I':float(before.mean()),'mean_abs_gap_P':float(after.mean()),
        'P_closer_to_market':int((after<before-1e-12).sum()),'P_further_from_market':int((after>before+1e-12).sum()),
        'favorite_flips':int(change.sum()),'flips_wrong_to_correct':int((change&~i&p).sum()),'flips_correct_to_wrong':int((change&i&~p).sum())}

def subgroups(q):
    abs_=q.gap.abs()
    return [('all',q),('big_gap_10pp',q[q.big_gap]),('very_big_gap_15pp',q[q.very_big_gap]),('key_out',q[q.key_out]),
        ('key_out_big_gap',q[q.key_out&q.big_gap]),('P_eligible',q[q.p_eligible]),('P_eligible_big_gap',q[q.p_eligible&q.big_gap]),
        ('favorite_disagreement',q[(q.I_RAW>=.5)!=(q.MARKET_RAW>=.5)]),
        ('gap_0_5',q[abs_<.05]),('gap_5_10',q[(abs_>=.05)&~q.big_gap]),('gap_10_15',q[q.big_gap&~q.very_big_gap])]

def summarize(q,models):
    res={}
    for name,g in subgroups(q):
        if g.empty:res[name]={'n':0};continue
        res[name]={'n':len(g),'diagnostic':diag(g),'models':{m:metrics(g,m) for m in models},
            'P_vs_I':paired(g,'P_RAW','I_RAW')}
        if 'MARKET_I_PLUS_PDELTA' in models:
            res[name]['incremental_P_vs_MARKET_I']=paired(g,'MARKET_I_PLUS_PDELTA','MARKET_I')
            res[name]['P_CAL_vs_I_CAL']=paired(g,'P_CAL','I_CAL')
            res[name]['MARKET_P_vs_MARKET_I']=paired(g,'MARKET_P','MARKET_I')
            res[name]['vs_market']={m:paired(g,m,'MARKET_RAW') for m in models if m!='MARKET_RAW'}
    return res

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    p=next(Path('prior_possession').rglob('predictions.csv'))
    m=next(Path('prior_market').rglob('final_market_matched.csv'))
    pred=pd.read_csv(p,dtype={'game_id':str});market=pd.read_csv(m,dtype={'game_id':str,'provider_id':str},low_memory=False)
    q,a=join(pred,market)
    test,earlier,coef=walk(q)
    result={'scope':'Historical paired closing-market benchmark (archived closing label, original quote timestamp not independently verified). No intra-day conclusion, CLV or live prospective result. Historical I and P predictions are not the published production model. Identical game ID, date, orientation, season, final scores and paired American moneyline price from one preselected archive provider; no new API calls. Models minimize observed outcome logloss, not imitation of bookmaker. 2026/27 frozen coefficients fit only 2025/26 with >=2-day lag; 2025/26 expanding-month diagnostic from >=200 prior games. Gap cohorts fixed by raw I vs no-vig archived close. Both seasons already used in underlying exploration; not independent prospective confirmation. Weekly block-bootstrap exploratory intervals, not multiplicity-corrected. No stake, return or odds recommendations.',
        'source_sha256':{'possession_predictions':sha(p),'final_market_matched':sha(m)},'audit':a,
        'frozen_training':{'n':int(test.train_n.iloc[0]),'last_date':str(test.train_end.iloc[0].date()),'coefficients':coef},
        'frozen_2027':summarize(test,MODELS),'rolling_2026':summarize(earlier,MODELS) if len(earlier) else {},
        'raw_all_matched':summarize(q,RAW)}
    # Derived forecast receipts only, not raw third-party archive prices.
    cols=['game_id','date','season','home','away','y','p_eligible','key_out','gap','provider','fold','train_n','train_end']+MODELS
    pd.concat([test,earlier],ignore_index=True)[cols].to_csv(OUT/'calibrated_predictions.csv',index=False)
    (OUT/'report.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    # Compact log includes every pre-registered group and metric except bin arrays.
    def compact(z):
        out={}
        for k,r in z.items():
            w=dict(r)
            if 'models' in w:w['models']={m:{i:v for i,v in x.items() if i!='bins'} for m,x in w['models'].items()}
            out[k]=w
        return out
    log={**result,'frozen_2027':compact(result['frozen_2027']),'rolling_2026':compact(result['rolling_2026']),'raw_all_matched':compact(result['raw_all_matched'])}
    print('MARKET_CALIBRATION_META',json.dumps({k:v for k,v in log.items() if k not in ('frozen_2027','rolling_2026','raw_all_matched')},allow_nan=False),flush=True)
    for scope in ('frozen_2027','rolling_2026','raw_all_matched'):
        for k,r in log[scope].items():print('MARKET_CALIBRATION_GROUP',json.dumps({'scope':scope,'group':k,'result':r},allow_nan=False),flush=True)

if __name__=='__main__':main()
