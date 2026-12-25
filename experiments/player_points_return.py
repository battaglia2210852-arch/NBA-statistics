#!/usr/bin/env python3
"""Research-only NBA points and return-minutes audit, frozen seasons 2023-25.
Official injury-report enrichment is optional; missing evidence is UNKNOWN.
All forecasts conditional on playing. No live changes, no game-day boxscore leakage.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib, json, re, unicodedata, urllib.request
import numpy as np
import pandas as pd
from scipy.stats import nbinom
from sklearn.linear_model import LinearRegression, Ridge, PoissonRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEASONS=range(2023,2028); EPS=1e-6
MIN_K=np.array([15,20,25,30,35]); PTS_K=np.array([10,15,20,25,30,35])
MIN_BASE=['min5','min1','min20','tit','b2b']
CORR=['loggap','prem','prem_minus_recent','stage1','stage2','stage3','stage45','long_first','long_later']
PTS_BASE=['log_stima','log_m10','min5','opp_points','home','log_mins','log_tiri','fta_rate']
DATASETS=['injury_report','team_seasons','player_seasons','games']
HOST='https://basketball-data.billmill.org/nba/stats'
TEAM_ALIASES={'GS':'GSW','NO':'NOP','NY':'NYK','SA':'SAS','UTAH':'UTA','WSH':'WAS','PHO':'PHX','BKN':'BKN','BRK':'BKN'}


def name_key(s):
    s=unicodedata.normalize('NFKD',str(s)).encode('ascii','ignore').decode().lower()
    s=re.sub(r'[^a-z0-9 ]','',s); s=re.sub(r'\b(jr|sr|ii|iii|iv|v)$','',s.strip())
    return re.sub(r'\s+','',s)


def team_key(s):
    s=str(s).upper().strip();return TEAM_ALIASES.get(s,s)


def read_box(root=Path('dati')):
    cols=['season','season_type','game_id','game_date','athlete_id','athlete_display_name','team_abbreviation','opponent_team_abbreviation','home_away','minutes','points','starter','field_goals_attempted','free_throws_attempted']
    out=[]
    for season in SEASONS:
        d=pd.read_csv(root/f'player_box_{season}.csv',usecols=cols,low_memory=False)
        d=d[(d.season_type.astype(str).str.strip()=='2')&(pd.to_numeric(d.season,errors='coerce')==season)].copy()
        for c in ['minutes','points','field_goals_attempted','free_throws_attempted']:d[c]=pd.to_numeric(d[c],errors='coerce')
        d=d[(d.minutes>0)&d.points.notna()].dropna(subset=['athlete_id','athlete_display_name','game_id','game_date']).copy()
        d['season']=season;d['date']=pd.to_datetime(d.game_date.astype(str).str[:10],errors='coerce').dt.normalize()
        d=d.dropna(subset=['date']);d['team']=d.team_abbreviation.map(team_key);d['opp']=d.opponent_team_abbreviation.map(team_key)
        d['name']=d.athlete_display_name.map(name_key);d['athlete_id']=d.athlete_id.astype(str);d['game_id']=d.game_id.astype(str)
        d['fga']=d.field_goals_attempted.fillna(0);d['fta']=d.free_throws_attempted.fillna(0)
        d['starter_num']=d.starter.astype(str).str.lower().isin(['true','1','yes']).astype(float)
        out.append(d)
    d=pd.concat(out,ignore_index=True);counts=d.loc[d.season<=2025,'opp'].value_counts();valid=set(counts[counts>1000].index)
    d=d[d.team.isin(valid)&d.opp.isin(valid)].copy()
    if d.duplicated(['game_id','athlete_id']).any():raise ValueError('duplicate appearance')
    if d.duplicated(['athlete_id','season','date']).any():raise ValueError('ambiguous player ordering')
    return d


def calendar(raw):
    c=raw[['season','team','opp','game_id','date']].drop_duplicates().sort_values(['season','team','date','game_id'])
    if c.duplicated(['season','team','date']).any():raise ValueError('ambiguous team ordering')
    c['team_index']=c.groupby(['season','team']).cumcount();return c


def download_archives(root=Path('dati/official_reports')):
    root.mkdir(parents=True,exist_ok=True)
    def fetch(pair):
        s,ds=pair; p=root/f'{ds}_{s}.parquet';url=f'{HOST}/{ds}/season={s}/data.parquet'
        try:
            if not p.exists():
                req=urllib.request.Request(url,headers={'User-Agent':'NBA-statistics research audit'})
                with urllib.request.urlopen(req,timeout=25) as f: content=f.read()
                if content[:4]!=b'PAR1' or content[-4:]!=b'PAR1':raise ValueError('not parquet')
                p.write_bytes(content)
            b=p.read_bytes();return (s,ds,{'url':url,'bytes':len(b),'sha256':hashlib.sha256(b).hexdigest()})
        except Exception as e:return (s,ds,{'url':url,'error':str(e)[:200]})
    with ThreadPoolExecutor(max_workers=8) as pool: results=list(pool.map(fetch,[(s,ds) for s in SEASONS for ds in DATASETS]))
    return {f'{s}/{ds}':v for s,ds,v in results}


def official_lookup(raw,cal,root=Path('dati/official_reports')):
    # Match exact regular-season date AND both team codes; never match merely by name/date.
    source=download_archives(root); records=[]; coverage={}
    for s in SEASONS:
        try:
            if any('error' in source[f'{s}/{ds}'] for ds in DATASETS):raise ValueError('one or more source files unavailable')
            reports,teams,players,games=[pd.read_parquet(root/f'{ds}_{s}.parquet') for ds in DATASETS]
            for df in [reports,teams,games]:
                for col in ['game_id','team_id','home_team_id','away_team_id']:
                    if col in df:df[col]=df[col].astype(str)
            for df in [reports,players]:df['player_id']=df.player_id.astype(str)
            teams=teams[teams.is_nba==True].copy();teams['code']=teams.nba_abbrev.map(team_key)
            tm=teams.set_index('team_id').code;games=games[games.game_type=='regular_season'].copy();games['date']=pd.to_datetime(games.game_date).dt.normalize()
            games['a']=games.away_team_id.map(tm);games['h']=games.home_team_id.map(tm)
            mapping=pd.concat([games[['game_id','date','h','a']].rename(columns={'game_id':'nba_game','h':'team','a':'opp'}),games[['game_id','date','a','h']].rename(columns={'game_id':'nba_game','a':'team','h':'opp'})],ignore_index=True)
            mapping=mapping.dropna().drop_duplicates(subset=['date','team','opp'],keep=False)
            c=cal[cal.season==s]; m=c.merge(mapping,on=['date','team','opp'],how='inner',validate='one_to_one')
            # use the last published report for the GAME, not a stale player row from earlier reports
            reports['report_time']=pd.to_datetime(reports.report_time,utc=True,errors='coerce')
            reports=reports[reports.report_time.notna()];reports=reports[reports.report_time==reports.groupby('game_id').report_time.transform('max')].copy()
            reports['team']=reports.team_id.map(tm);reports=reports.merge(m[['game_id','nba_game','team','team_index']],left_on=['game_id','team'],right_on=['nba_game','team'],how='inner',suffixes=('_nba','_espn'),validate='many_to_one')
            players=players[['player_id','name']].dropna().copy();players['name']=players.name.map(name_key)
            reports=reports.merge(players,on='player_id',how='inner',validate='many_to_one')
            names=raw.loc[raw.season==s,['athlete_id','team','name']].drop_duplicates();names=names[~names.duplicated(['team','name'],keep=False)]
            reports=reports.merge(names,on=['team','name'],how='inner',validate='many_to_one')
            reports['season']=s;reports['status']=reports.status.astype(str);reports['reason']=reports.reason.fillna('').astype(str)
            reports['injury_out']=(reports.status.str.lower()=='out') & reports.reason.str.lower().str.startswith('injury/illness')
            reports['other_out']=(reports.status.str.lower()=='out') & (~reports.reason.str.lower().str.startswith('injury/illness')) & (reports.reason!='')
            key=['season','team','athlete_id','team_index'];reports=reports.drop_duplicates(key,keep=False)
            reports['detail']=reports.detail.fillna('').astype(str)
            records.append(reports[key+['status','reason','detail','report_time','injury_out','other_out','nba_game']])
            coverage[str(s)]={'team_games':len(c),'matched_team_games':len(m),'matched_share':len(m)/len(c) if len(c) else 0,'player_report_rows':len(reports)}
        except Exception as e:coverage[str(s)]={'error':str(e)[:300]}
    r=pd.concat(records,ignore_index=True) if records else pd.DataFrame(columns=['season','team','athlete_id','team_index','status','reason','detail','report_time','injury_out','other_out','nba_game'])
    lookup={tuple(x[:4]):(bool(x[4]),bool(x[5]),x[6],x[7],x[8],str(x[9]),x[10]) for x in r[['season','team','athlete_id','team_index','injury_out','other_out','status','reason','detail','report_time','nba_game']].itertuples(index=False,name=None)}
    return lookup,coverage,source,r


def features(raw,cal,lookup):
    d=raw.merge(cal[['season','team','game_id','team_index']],on=['season','team','game_id'],validate='many_to_one').sort_values(['athlete_id','season','date','game_id']).reset_index(drop=True)
    g=d.groupby(['athlete_id','season'],sort=False);d['num']=g.cumcount()
    def lag(c,w,agg='sum'):return g[c].transform(lambda x:getattr(x.shift(1).rolling(w,min_periods=1),agg)())
    d['min1']=g.minutes.shift(1);d['min5']=lag('minutes',5,'mean');d['min20']=lag('minutes',20,'mean');d['tit']=lag('starter_num',5,'mean')
    d['b2b']=(g.date.diff().dt.days==1).astype(float);d['m10']=lag('points',10,'mean');d['ppm30']=lag('points',30)/lag('minutes',30).clip(lower=1)
    d['stima']=d.min5*d.ppm30;d['fga_rate']=lag('fga',15)/lag('minutes',15).clip(lower=1);d['fta_rate']=lag('fta',15)/lag('minutes',15).clip(lower=1)
    d['log_stima']=np.log1p(d.stima);d['log_m10']=np.log1p(d.m10);d['log_tiri']=np.log1p(d.min5*d.fga_rate);d['home']=(d.home_away.astype(str).str.lower()=='home').astype(float)
    prevteam=g.team.shift(1);previdx=g.team_index.shift(1);d['gap']=np.where(d.team==prevteam,d.team_index-previdx-1,0)
    # Current team is known at forecast time; never infer a gap across team/season change.
    d['gap']=d.gap.fillna(0).clip(lower=0).astype(int)
    stages=np.zeros(len(d),int);gaps=np.zeros(len(d),int);pre=np.zeros(len(d));evid=np.full(len(d),'none',object);episode=np.full(len(d),'',object);inj_count=np.zeros(len(d),int);report_count=np.zeros(len(d),int)
    episodes=[];absences=[]
    for _,ix in d.groupby(['athlete_id','season'],sort=False).indices.items():
        active=None
        for i in ix:
            row=d.iloc[i]
            if active is not None and row.team!=active['team']:active=None
            if row.gap>=3:
                active=None
                # Condition on at least 10 prior appearances before the FIRST return.
                if row.num>=10:
                    first=int(row.team_index-row.gap);last=int(row.team_index); hits=[];ninj=0;nother=0
                    eid=f'{row.season}:{row.athlete_id}:{row.game_id}'
                    for gi in range(first,last):
                        key=(row.season,row.team,row.athlete_id,gi); hit=lookup.get(key);hits.append(hit)
                        if hit is not None:ninj+=int(hit[0]);nother+=int(hit[1])
                        absences.append({'episode_id':eid,'season':int(row.season),'athlete_id':row.athlete_id,'team':row.team,'team_index':gi,'status':hit[2] if hit else 'UNKNOWN','reason':hit[3] if hit else '', 'detail':hit[4] if hit else '', 'report_time':hit[5] if hit else '', 'nba_game':hit[6] if hit else ''})
                    nreports=sum(h is not None for h in hits)
                    late_injury=any(h is not None and h[0] for h in hits[-2:]);late_other=any(h is not None and h[1] for h in hits[-2:])
                    label='documented_injury' if ninj>=2 and late_injury and not late_other else ('documented_other' if not ninj and not late_injury and nother>=2 and late_other else 'unknown_or_mixed')
                    active={'episode_id':eid,'season':int(row.season),'athlete_id':row.athlete_id,'player':row.athlete_display_name,'team':row.team,'first_game':row.game_id,'return_date':str(row.date.date()),'gap':int(row.gap),'pre_min5':float(row.min5),'documented_injury_games':ninj,'documented_other_games':nother,'report_games':nreports,'evidence':label,'stage':0}
                    episodes.append({k:v for k,v in active.items() if k!='stage'})
            if active is not None:
                active['stage']+=1
                if active['stage']>5:active=None
                else:
                    stages[i]=active['stage'];gaps[i]=active['gap'];pre[i]=active['pre_min5'];evid[i]=active['evidence'];episode[i]=active['episode_id'];inj_count[i]=active['documented_injury_games'];report_count[i]=active['report_games']
    d['stage']=stages;d['return_gap']=gaps;d['pre_min5']=np.where(stages>0,pre,d.min5);d['evidence']=evid;d['episode_id']=episode;d['injury_games']=inj_count;d['report_games']=report_count
    d['loggap']=np.log1p(d.return_gap);d['prem']=d.pre_min5;d['prem_minus_recent']=d.prem-d.min5
    for k in (1,2,3):d[f'stage{k}']=(d.stage==k).astype(float)
    d['stage45']=(d.stage>=4).astype(float);d['long_first']=d.loggap*d.stage1;d['long_later']=d.loggap*(d.stage>1)
    # Opponent's conceded points from prior games only.
    av=d.groupby(['season','opp','game_id','date'],as_index=False).points.sum().sort_values(['season','opp','date','game_id'])
    av['opp_points']=av.groupby(['season','opp']).points.transform(lambda x:x.shift(1).rolling(15,min_periods=1).mean())
    d=d.merge(av[['season','opp','game_id','opp_points']],on=['season','opp','game_id'],validate='many_to_one')
    d=d[(d.num>=10)&d.opp_points.notna()].sort_values(['date','game_id','athlete_id']).reset_index(drop=True)
    return d,pd.DataFrame(episodes),pd.DataFrame(absences)


def fit_minutes(d,cut):
    tr=d.season<=cut;mod=LinearRegression().fit(d.loc[tr,MIN_BASE],d.loc[tr,'minutes'])
    # R uses b2b in training, browser omits it; preserve actual browser convention.
    x=d[MIN_BASE].copy();x['b2b']=0;base=np.clip(mod.predict(x),3,42)
    ret=d.stage>0; sel=tr&ret
    corr=make_pipeline(StandardScaler(),Ridge(alpha=10)).fit(d.loc[sel,CORR],d.loc[sel,'minutes']-base[sel])
    adj=base.copy();adj[ret]=np.clip(base[ret]+corr.predict(d.loc[ret,CORR]),3,42)
    return {'last5':d.min5.to_numpy(),'site_minutes':base,'return_minutes':adj}


def minute_probs(d,cal_mu,live_mu):
    # Out-of-time errors for 2025: fit through 2024, calibrate 2025, refit through 2025.
    sel=(d.season==2025).to_numpy();role=np.digitize(d.pre_min5,[20,30]);stage=np.where(d.stage==0,0,np.where(d.stage==1,1,np.where(d.stage<=3,2,3)))
    out={};y=d.minutes.to_numpy()
    for name,p in live_mu.items():
        err=y-cal_mu[name];res=np.sort(err[sel]); thresh=MIN_K[None,:]-p[:,None]
        def tail(pool,t):return (len(pool)-np.searchsorted(pool,t,side='left')+.5)/(len(pool)+1)
        pr=tail(res,thresh)
        for r in range(3):
            idx=role==r;pool=np.sort(err[sel&idx]);w=len(pool)/(len(pool)+50)
            if len(pool):pr[idx]=w*tail(pool,thresh[idx])+(1-w)*pr[idx]
            for s in range(4):
                sub=idx&(stage==s);pool=np.sort(err[sel&sub]);w=len(pool)/(len(pool)+50)
                if len(pool):pr[sub]=w*tail(pool,thresh[sub])+(1-w)*pr[sub]
        out[name]=np.clip(pr,EPS,1-EPS)
    return out


def theta(y,mu):
    den=np.sum((y-mu)**2-mu);return float(np.sum(mu**2)/den) if den>0 else 50.


def nb(mu,size):
    mu=np.maximum(np.asarray(mu)[:,None],EPS);size=np.broadcast_to(np.asarray(size),(len(mu),))[:,None]
    return np.clip(nbinom.sf(PTS_K-1,size,size/(size+mu)),EPS,1-EPS)


def player_ratio(d,mu,th):
    q=((d.points.to_numpy()-mu)**2-mu)/(np.maximum(mu,EPS)**2/th);tmp=pd.DataFrame({'athlete_id':d.athlete_id,'q':q})
    g=tmp.groupby('athlete_id',sort=False).q
    return ((g.cumsum()-tmp.q+30)/(g.cumcount()+30)).clip(.4,2.5).to_numpy()


def points_predict(d,mins):
    tr=d.season<=2025;y=d.points.to_numpy();means={};probs={}
    for name,m in [('site_core',mins['site_minutes']),('return_minutes',mins['return_minutes'])]:
        X=d.copy();X['log_mins']=np.log(m)
        mod=make_pipeline(StandardScaler(),PoissonRegressor(alpha=0,solver='newton-cholesky',max_iter=200,tol=1e-9))
        mod.fit(X.loc[tr,PTS_BASE],y[tr]);mu=mod.predict(X[PTS_BASE]);th=theta(y[tr],mu[tr]);ratio=player_ratio(d,mu,th)
        means[name]=mu;probs[name]=nb(mu,th/ratio)
        if name=='site_core':
            # Existing site code applies half the measured effect only after a prior return appearance;
            # stage 1 gets no return correction. Team blowout and all injury features omitted.
            fac=np.ones(len(d));st=d.stage.to_numpy();gap=d.return_gap.to_numpy()
            for stage in (2,3,4):
                ix=(st==stage)&(gap>=7);f=np.where(gap>=20,[.78,.84,.84][stage-2],[.93,.96,.96][stage-2]);fac[ix]=1+(f[ix]-1)/2
            means['site_existing_return']=mu*fac;probs['site_existing_return']=nb(mu*fac,th/ratio)
            probs['site_fixed_NB']=nb(mu,th);means['site_fixed_NB']=mu
    for name,mu in [('last10',d.m10.to_numpy()),('ppm_x_pred_minutes',d.ppm30.to_numpy()*mins['return_minutes'])]:
        means[name]=mu;probs[name]=nb(mu,theta(y[tr],mu[tr]))
    return means,probs


def boot(delta,block):
    g=pd.DataFrame({'b':np.asarray(block),'v':delta}).groupby('b').v.agg(['sum','size'])
    if len(g)<5:return None
    rng=np.random.default_rng(42);ix=rng.integers(0,len(g),(1500,len(g)));q=g['sum'].to_numpy()[ix].sum(1)/g['size'].to_numpy()[ix].sum(1)
    return [float(i) for i in np.quantile(q,[.025,.975])]


def evaluate(d,means,probs,actual,ks,mask,base):
    mask=np.asarray(mask);y=d[actual].to_numpy()[mask];t=(y[:,None]>=ks).astype(float)
    if not len(y):return None
    def loss(p):return -(t*np.log(p)+(1-t)*np.log1p(-p))
    ref=loss(probs[base][mask]).mean(1);r={'rows':int(mask.sum()),'players':int(d.loc[mask,'athlete_id'].nunique()),'episodes':int(d.loc[mask&(d.stage>0),'episode_id'].nunique()),'observed_mean':float(y.mean()),'models':{}}
    block=d.loc[mask,'date'].dt.strftime('%G-%V')
    for k,p in probs.items():
        p=p[mask];ll=loss(p);delta=ll.mean(1)-ref
        r['models'][k]={'MAE':float(np.mean(np.abs(y-means[k][mask]))),'mean':float(means[k][mask].mean()),'brier':float(((p-t)**2).mean()),'logloss':float(ll.mean()),'delta_logloss':float(delta.mean()),'paired_week_ci':boot(delta,block),'thresholds':{str(v):{'p':float(p[:,i].mean()),'observed':float(t[:,i].mean())} for i,v in enumerate(ks)}}
    return r


def profiles(d,mu,p):
    rows=[];test=d.season>=2026
    for label,flt in [('all_gaps',d.return_gap>=3),('gap_3_6',d.return_gap.between(3,6)),('gap_7_19',d.return_gap.between(7,19)),('gap_20plus',d.return_gap>=20),('documented_injury',d.evidence=='documented_injury')]:
        for role,rf in [('all_roles',d.pre_min5>=0),('rotation_20_30',d.pre_min5.between(20,30,inclusive='left')),('starter_30plus',d.pre_min5>=30)]:
            for i in range(1,6):
                mask=test&flt&rf&(d.stage==i);n=int(mask.sum())
                if n<5:continue
                y=d.loc[mask,'minutes'].to_numpy();pr=p['return_minutes'][mask];rows.append({'gap':label,'role':role,'appearance':i,'n':n,'pre_min5':float(d.loc[mask,'pre_min5'].mean()),'observed_minutes':float(y.mean()),'site_minutes':float(mu['site_minutes'][mask].mean()),'forecast_minutes':float(mu['return_minutes'][mask].mean()),'probabilities':{str(k):float(pr[:,j].mean()) for j,k in enumerate(MIN_K)},'observed':{str(k):float((y>=k).mean()) for k in MIN_K}})
    return rows


def main():
    raw=read_box();cal=calendar(raw);lookup,cov,src,official=official_lookup(raw,cal)
    d,episodes,absences=features(raw,cal,lookup);mins=fit_minutes(d,2025);mp=minute_probs(d,fit_minutes(d,2024),mins);points,pp=points_predict(d,mins)
    report={'scope':'temporal holdout, training 2023-25; minute residual calibration on 2025 using fit through 2024; conditional on appearance, >=10 prior same-season games','limitations':['An observed gap is not proof of injury; documented_injury means >=2 missed games with last pregame report Out/Injury/Illness and at least one of last two, without another documented Out reason in last two.','Official archive is third-party structured data from published NBA reports. Unknown data are not interpreted as healthy. Name/game matching exact after normalization; unresolved identities excluded.','No teammate absences, team-margin points correction or cross-season rehab. Return cohort excludes transfers across gap, and status before return is not participation probability. Bootstrap by week is descriptive, not multiplicity adjusted.'], 'official_coverage':cov,'sources':src,'episode_counts':episodes.groupby(['season','evidence']).size().unstack(fill_value=0).to_dict(orient='index'),'by_season':{},'profiles':profiles(d,mins,mp)}
    for s in (2026,2027):
        masks={'all':d.season==s,'active_scorers_m10_ge_14':(d.season==s)&(d.m10>=14),'return_first':(d.season==s)&(d.stage==1),'return_first_five':(d.season==s)&(d.stage>0),'documented_injury_first':(d.season==s)&(d.stage==1)&(d.evidence=='documented_injury')}
        report['by_season'][str(s)]={k:{'minutes':evaluate(d,mins,mp,'minutes',MIN_K,m,'site_minutes'),'points':evaluate(d,points,pp,'points',PTS_K,m,'site_existing_return')} for k,m in masks.items() if m.any()}
    out=Path('research');out.mkdir(exist_ok=True)
    (out/'points_return_audit.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    episodes.to_csv(out/'return_episodes.csv',index=False);absences.to_csv(out/'return_absence_evidence.csv',index=False);official.to_csv(out/'official_injury_matched_reports.csv',index=False)
    p=d[['season','game_id','date','athlete_id','athlete_display_name','team','minutes','points','stage','return_gap','pre_min5','evidence','episode_id']].copy()
    for label,means,pr,ks in [('min',mins,mp,MIN_K),('pts',points,pp,PTS_K)]:
        for n,v in means.items():p[f'{label}_{n}']=v
        for n,v in pr.items():
            for i,k in enumerate(ks):p[f'{label}_{n}_p{k}']=v[:,i]
    p.loc[d.season>=2026].to_csv(out/'points_return_predictions.csv',index=False)
    # Compact but complete enough for decisions in workflow logs.
    compact={'official_coverage':cov,'episode_counts':report['episode_counts'],'by_season':{s:{g:{typ:{**{k:v for k,v in r.items() if k!='models'},'models':{n:{k:v for k,v in m.items() if k!='thresholds'} for n,m in r['models'].items()}} for typ,r in v.items()} for g,v in groups.items()} for s,groups in report['by_season'].items()},'profiles':[x for x in report['profiles'] if x['role']=='starter_30plus' and x['appearance']<=3]}
    print(json.dumps(compact,indent=2,allow_nan=False))


if __name__=='__main__':main()
