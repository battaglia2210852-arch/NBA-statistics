#!/usr/bin/env python3
"""Final frozen role and closing-market audit. Research only; no live changes."""
from collections import defaultdict, deque
from pathlib import Path
import hashlib, json, urllib.request
import numpy as np
import pandas as pd
from scipy.stats import norm, nbinom
from sklearn.linear_model import PoissonRegressor,Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from experiments import player_points_return as prev
from model_audits import rebounds_assists as ra

EPS=1e-6
ROLE_THRESH=np.array([18.,8.,5.]) # points, rebounds, assists per 36, fixed before testing
STATS=['points','rebounds','assists']; ROLES=['scorer','rebounder','creator']
SRC='https://basketball-data.billmill.org/nba/espn/betting_lines'


def role_vector(queue):
    if not queue:return -1,np.zeros(3)
    q=np.array([r[1] for r in queue]);m=q[:,0].sum()
    if m<30:return -1,np.zeros(3)
    v=q[:,1:].sum(0)*36/m/ROLE_THRESH;normv=np.linalg.norm(v)
    if normv<=0:return -1,np.zeros(3)
    return int(np.argmax(v)),v/normv


def role_features(raw,cal,official):
    rep={k:set(v.loc[v.status.str.lower()=='out','athlete_id'].astype(str)) for k,v in official.groupby(['season','team','team_index'],sort=False)}
    by_game={k:g for k,g in raw.groupby(['season','team','game_id'],sort=False)};rows=[]
    for (season,team),sched in cal.groupby(['season','team'],sort=False):
        hist=defaultdict(deque)
        for row in sched.sort_values('team_index').itertuples(index=False):
            i=int(row.team_index);cur=by_game[(season,team,row.game_id)];rkey=(season,team,i)
            for q in hist.values():
                while q and q[0][0]<i-10:q.popleft()
            out={}
            for p in rep.get(rkey,set()):
                q=hist.get(p,[])
                if q:
                    avg=np.mean([v[1] for v in q],axis=0)
                    if avg[0]>=15:
                        role,vec=role_vector(q);out[p]=(avg,role,vec)
            for p in cur.athlete_id:
                role,vec=role_vector(hist.get(p,[]));byrole=np.zeros((4,4));same=np.zeros(4);similar=np.zeros(4);total=np.zeros(4);count=0
                for other,(avg,rr,v) in out.items():
                    if other==p:continue
                    count+=1;total+=avg;byrole[rr if rr>=0 else 3]+=avg
                    if role>=0 and role==rr:same+=avg
                    if role>=0 and rr>=0:similar+=avg*float(np.clip(vec@v,0,1))
                rows.append([season,row.game_id,p,int(rkey in rep),count,*total,*[int(role==j) for j in (0,1,2,-1)],*same,*similar,*byrole.flatten()])
            for rr in cur[['athlete_id','minutes']+STATS].itertuples(index=False,name=None):hist[rr[0]].append((i,np.asarray(rr[1:],float)))
    fields=['minutes']+STATS
    cols=['season','game_id','athlete_id','report_known','out_rotation_count']+['out_'+s for s in fields]+['role_'+s for s in ROLES+['unknown']]+['same_'+s for s in fields]+['similar_'+s for s in fields]+[f'out_{r}_{s}' for r in ROLES+['unknown'] for s in fields]
    return pd.DataFrame(rows,columns=cols)


def apply_role_minutes(d,cut):
    tr=d.season<=cut;cols=prev.MIN_BASE+['out_minutes','report_known','same_minutes','similar_minutes']+['role_'+r for r in ROLES]+['out_'+r+'_minutes' for r in ROLES]
    model=make_pipeline(StandardScaler(),Ridge(alpha=15)).fit(d.loc[tr,cols],d.loc[tr,'minutes']);X=d[cols].copy();X['b2b']=0
    mu=np.clip(model.predict(X),3,42);ret=d.stage>0;sel=tr&ret
    corr=make_pipeline(StandardScaler(),Ridge(alpha=10)).fit(d.loc[sel,prev.CORR],d.loc[sel,'minutes']-mu[sel]);mu[ret]=np.clip(mu[ret]+corr.predict(d.loc[ret,prev.CORR]),3,42)
    return mu


def role_predict(d,mins,s):
    tr=d.season<=2025;y=d[s].to_numpy();ks=ra.STATS[s]
    m10=d['m10' if s=='points' else f'{s}_m10'].to_numpy();rate=d['ppm30' if s=='points' else f'{s}_rate'].to_numpy();opp='opp_points' if s=='points' else f'{s}_opp'
    X=d.copy();X['log_est']=np.log1p(rate*d.min5);X['log_recent']=np.log1p(m10)
    core=['log_est','log_recent','min5',opp,'home','log_mins','out_minutes',f'out_{s}','report_known']
    if s=='points':core+=['log_tiri','fta_rate']
    # Roles are behavioral proxies, not official roster positions; no same-game inputs.
    extra=['role_'+r for r in ROLES]+['same_minutes','similar_minutes',f'same_{s}',f'similar_{s}']+[f'out_{r}_{s}' for r in ROLES]+['out_'+r+'_minutes' for r in ROLES]
    # Explicit interactions distinguish the target's role when exposure is the same.
    for r in ROLES:
        k=f'interaction_{r}';X[k]=d['role_'+r]*d[f'out_{s}'];extra.append(k)
    means={};probs={}
    for name,cols,minutes,alpha in [('official_ref',core,mins['official_return'],0),('official_ridge',core,mins['official_return'],.002),('role_context',core+extra,mins['official_return'],.002),('role_context_minutes',core+extra,mins['role_return'],.002)]:
        X['log_mins']=np.log(minutes);model=make_pipeline(StandardScaler(),PoissonRegressor(alpha=alpha,solver='newton-cholesky',max_iter=200,tol=1e-8));model.fit(X.loc[tr,cols],y[tr]);mu=model.predict(X[cols]);th=prev.theta(y[tr],mu[tr]);size=th/ra.ratio(d,y,mu,th);means[name]=mu
        u=np.maximum(mu[:,None],EPS);size=size[:,None];probs[name]=np.clip(nbinom.sf(ks-1,size,size/(size+u)),EPS,1-EPS)
    return means,probs


def roles():
    raw=ra.load_raw();cal=prev.calendar(raw);lookup,cov,sources,official=prev.official_lookup(raw,cal)
    if official.empty:raise ValueError('no official pregame matched report data')
    d,_,_=prev.features(raw,cal,lookup);d=d.merge(ra.lag_stats(raw),on=['season','game_id','athlete_id'],validate='one_to_one').merge(role_features(raw,cal,official),on=['season','game_id','athlete_id'],validate='one_to_one').sort_values(['date','game_id','athlete_id']).reset_index(drop=True)
    prior=pd.read_csv('prior/rebounds_assists_predictions.csv',dtype={'game_id':str,'athlete_id':str},usecols=['season','game_id','athlete_id','out_minutes','out_points','out_rebounds','out_assists'])
    check=d[d.season>=2026][list(prior.columns)].merge(prior,on=['season','game_id','athlete_id'],suffixes=('_now','_prior'),validate='one_to_one');assert len(check)==len(prior)==int((d.season>=2026).sum())
    for k in ['out_minutes','out_points','out_rebounds','out_assists']:np.testing.assert_allclose(check[k+'_now'],check[k+'_prior'],atol=1e-8)
    print('Role audit: identical player-game holdout and absent contributions',len(check),flush=True)
    mins=prev.fit_minutes(d,2025);mins['official_minutes'],mins['official_return']=ra.fit_official_minutes(d,2025);mins['role_return']=apply_role_minutes(d,2025)
    result={'scope':'Train 2023-25, held-out 2026 and partial 2027 (previously used for research; not a new untouched external test). Roles per 36 from up to 10 earlier team games, based on fixed points/rebounds/assists thresholds. Conditional on playing. Outcome not used to derive pregame absences. Same heldout player-game keys and total absence stats as prior audit.','source_coverage':cov,'minutes':{},'by_stat':{}}
    out=d[['season','game_id','athlete_id','date','team','minutes','points','rebounds','assists','out_rotation_count','role_scorer','role_rebounder','role_creator','role_unknown']].copy()
    for name,p in mins.items():out['min_'+name]=p
    for se in [2026,2027]:
        g=(d.season==se);sel={'all':g,'out_rotation_teammate':g&(d.out_rotation_count>0),'return_first':g&(d.stage==1),'documented_injury_first':g&(d.stage==1)&(d.evidence=='documented_injury')}
        result['minutes'][str(se)]={k:{'n':int(m.sum()),'MAE':{n:float(np.mean(np.abs(d.loc[m,'minutes'].to_numpy()-v[m]))) for n,v in mins.items()}} for k,m in sel.items() if m.any()}
    for s in STATS:
        means,probs=role_predict(d,mins,s);result['by_stat'][s]={};m10=d['m10' if s=='points' else f'{s}_m10']
        for name,v in means.items():out[s+'_'+name]=v
        for name,v in probs.items():
            for j,k in enumerate(ra.STATS[s]):out[f'{s}_{name}_p{k}']=v[:,j]
        for se in [2026,2027]:
            g=d.season==se;reg=m10>=ra.FILTER[s];miss=d.out_rotation_count>0
            sel={'all':g,'market_regular':g&reg,'out_rotation_teammate':g&miss,'market_regular_out':g&reg&miss,'return_first':g&(d.stage==1)}
            result['by_stat'][s][str(se)]={k:prev.evaluate(d,means,probs,s,ra.STATS[s],m,'official_ref') for k,m in sel.items() if m.any()}
    out[d.season>=2026].to_csv('research/final_role_predictions.csv',index=False)
    return result


def fetch_odds(se):
    p=Path(f'dati/official_reports/betting_lines_{se}.parquet');p.parent.mkdir(parents=True,exist_ok=True);url=f'{SRC}/season={se}/data.parquet'
    if not p.exists():
        req=urllib.request.Request(url,headers={'User-Agent':'NBA-statistics research audit'})
        with urllib.request.urlopen(req,timeout=35) as f:data=f.read()
        if data[:4]!=b'PAR1' or data[-4:]!=b'PAR1':raise ValueError('not parquet')
        p.write_bytes(data)
    return pd.read_parquet(p),{'url':url,'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}


def american(x):
    x=np.asarray(x,float);return np.where(x>0,100/(x+100),np.abs(x)/(np.abs(x)+100))


def decimal(x):
    x=np.asarray(x,float);return np.where(x>0,1+x/100,1+100/np.maximum(np.abs(x),EPS))


def binary_metrics(y,p):
    p=np.clip(np.asarray(p),EPS,1-EPS);y=np.asarray(y,float)
    return {'brier':float(np.mean((p-y)**2)),'logloss':float(np.mean(-(y*np.log(p)+(1-y)*np.log1p(-p)))),'accuracy':float(np.mean((p>=.5)==y))}


def loss(y,p):
    p=np.clip(np.asarray(p),EPS,1-EPS);return -(y*np.log(p)+(1-y)*np.log1p(-p))


def market_join(pred,archive,teams,games):
    # Use exact official game date and oriented teams; validate odds provider team's orientation too.
    pre=pred.copy();pre['date']=pd.to_datetime(pre.date).dt.normalize();pre['home']=pre.home.map(prev.team_key);pre['away']=pre.away.map(prev.team_key)
    teams=teams[teams.is_nba==True].copy();tm=teams.set_index(teams.team_id.astype(str)).nba_abbrev.map(prev.team_key)
    games=games[games.game_type=='regular_season'].copy();games['nba_game']=games.game_id.astype(str);games['date']=pd.to_datetime(games.game_date).dt.normalize();games['home']=games.home_team_id.astype(str).map(tm);games['away']=games.away_team_id.astype(str).map(tm)
    games=games.dropna(subset=['home','away']).drop_duplicates(['date','home','away'],keep=False)
    m=pre.merge(games[['nba_game','date','home','away']],on=['date','home','away'],validate='one_to_one')
    ar=archive.copy();ar['nba_game']=ar.game_id.astype(str);ar['provider_id']=ar.provider_id.astype(str);ar['home']=ar.home_team_id.astype(str).map(tm);ar['away']=ar.away_team_id.astype(str).map(tm)
    ar=ar.drop(columns=['game_id','season'],errors='ignore');m=m.merge(ar,on=['nba_game','home','away'],validate='one_to_many')
    if 'espn_event_id' in m:
        ok=m.espn_event_id.isna()|(m.espn_event_id.astype(str).str.replace(r'\.0$','',regex=True)==m.game_id.astype(str));m=m[ok].copy()
    # fixed priority, not best hindsight odds; one book per game, prices from the same row.
    m=m[m.provider_id.isin(['100','58','odds_api_consensus'])].copy();m['priority']=m.provider_id.map({'100':0,'58':1,'odds_api_consensus':2});m=m.sort_values(['game_id','priority'])
    return m


def market_metrics(m):
    r={};margin=m.home_pts-m.away_pts;total=m.home_pts+m.away_pts;weeks=m.date.dt.strftime('%G-%V')
    for label,actual,pred,line in [('margin',margin,m.pred_margin,-m.close_spread),('total',total,m.pred_total,m.close_total)]:
        ok=line.notna();a=np.abs(actual[ok]-pred[ok]);b=np.abs(actual[ok]-line[ok]);r[label]={'n':int(ok.sum()),'model_MAE':float(a.mean()),'closing_line_MAE':float(b.mean()),'delta_MAE':float((a-b).mean()),'weekly_paired_ci':prev.boot((a-b).to_numpy(),weeks[ok])} if ok.any() else {'n':0}
    settings=[('moneyline',margin>0,norm.cdf(m.pred_margin/m.margin_sd),'close_home_moneyline','close_away_moneyline',np.ones(len(m),bool)),('spread',margin+m.close_spread>0,norm.cdf((m.pred_margin+m.close_spread)/m.margin_sd),'close_home_spread_odds','close_away_spread_odds',m.close_spread.notna()&(np.abs(m.close_spread%1-.5)<1e-7)),('total',total>m.close_total,norm.cdf((m.pred_total-m.close_total)/m.total_sd),'close_over_odds','close_under_odds',m.close_total.notna()&(np.abs(m.close_total%1-.5)<1e-7))]
    for name,y,p,c1,c2,mask in settings:
        # Both quoted sides must be valid; use only half-point spread/total lines to exclude pushes.
        valid=np.asarray(mask)&m[c1].notna().to_numpy()&m[c2].notna().to_numpy()&(m[c1].abs().to_numpy()>=100)&(m[c2].abs().to_numpy()>=100)
        if not valid.any():r[name+'_probability']={'n':0};continue
        y=np.asarray(y[valid],float);p=np.clip(np.asarray(p)[valid],EPS,1-EPS);a=m.loc[valid,c1].to_numpy(float);b=m.loc[valid,c2].to_numpy(float);im1=american(a);im2=american(b);book=im1/(im1+im2);delta=loss(y,p)-loss(y,book)
        info={'n':len(y),'model':binary_metrics(y,p),'market_no_vig':binary_metrics(y,book),'delta_ll':float(delta.mean()),'weekly_paired_ci':prev.boot(delta,weeks[valid])}
        # Fixed, descriptive hypothetical unit-at-close test, NOT a pre-close CLV or future profit assertion.
        d1=decimal(a);d2=decimal(b);value1=p*d1-1;value2=(1-p)*d2-1;side=value1>=value2;ev=np.maximum(value1,value2);select=ev>=.05
        if select.any():
            win=np.where(side,y,1-y);price=np.where(side,d1,d2);ret=win*price-1
            info['hypothetical_fixed_rule']={'n':int(select.sum()),'mean_realized_return':float(ret[select].mean()),'mean_model_EV':float(ev[select].mean()),'weekly_ci':prev.boot(ret[select],weeks[valid][select])}
        r[name+'_probability']=info
    return r


def market():
    pred=pd.read_csv('prior/live_team_walk_forward_predictions.csv',dtype={'game_id':str});pred=pred[pred.season.isin([2026,2027])].copy();out=[];source={};cover={}
    for se in [2026,2027]:
        try:
            archive,src=fetch_odds(se);source[str(se)]=src;root=Path('dati/official_reports');teams=pd.read_parquet(root/f'team_seasons_{se}.parquet');games=pd.read_parquet(root/f'games_{se}.parquet');m=market_join(pred[pred.season==se],archive,teams,games);cover[str(se)]={'prediction_rows':int((pred.season==se).sum()),'any_provider_games':int(m.game_id.nunique()),'providers':m.provider_id.value_counts().to_dict()};out.append(m)
        except Exception as e:cover[str(se)]={'error':str(e)[:400]}
    if not out: return {'status':'unavailable','coverage':cover,'sources':source}
    a=pd.concat(out,ignore_index=True);result={'status':'completed' if all('error' not in v for v in cover.values()) else 'partial','scope':'Historical market benchmark on prior live-core walk-forward forecasts (no contemporaneous injuries), exact date and home/away identities, fixed provider priority. Closing lines archived by source; original timestamp not independently verified. Hypothetical unit return at close, 5% model-EV threshold fixed for audit; no selection on later results. No player prop archive available; no closing-line value from earlier price without recorded execution.','coverage':cover,'sources':source,'by_season':{},'pooled':{}}
    def selected(z,prices=False):
        if prices:z=z[z.provider_id.isin(['100','58'])]
        return z.sort_values(['game_id','priority']).drop_duplicates('game_id').copy()
    for se in [2026,2027]:
        z=a[a.season==se];line=selected(z);price=selected(z,True);r=market_metrics(line) if not line.empty else {};r['priced_book_only']=market_metrics(price) if not price.empty else {};result['by_season'][str(se)]=r
    line=selected(a);price=selected(a,True);result['pooled']=market_metrics(line);result['pooled']['priced_book_only']=market_metrics(price) if not price.empty else {}
    line.to_csv('research/final_market_matched.csv',index=False)
    return result


def main():
    Path('research').mkdir(exist_ok=True)
    role=roles();Path('research/final_role_audit.json').write_text(json.dumps(role,indent=2,allow_nan=False));print('ROLE_SUMMARY_BEGIN',flush=True)
    compact={'scope':role['scope'],'minutes':role['minutes'],'by_stat':{s:{se:{g:{**{k:v for k,v in r.items() if k!='models'},'models':{n:{k:v for k,v in m.items() if k!='thresholds'} for n,m in r['models'].items()}} for g,r in gs.items()} for se,gs in ss.items()} for s,ss in role['by_stat'].items()}}
    print(json.dumps(compact,indent=2,allow_nan=False),flush=True);print('ROLE_SUMMARY_END',flush=True)
    result=market();Path('research/final_market_audit.json').write_text(json.dumps(result,indent=2,allow_nan=False));print('MARKET_SUMMARY_BEGIN',flush=True);print(json.dumps(result,indent=2,allow_nan=False),flush=True);print('MARKET_SUMMARY_END',flush=True)
    if result['status']=='unavailable':raise RuntimeError('No market archive matched; role audit retained')

if __name__=='__main__':main()
