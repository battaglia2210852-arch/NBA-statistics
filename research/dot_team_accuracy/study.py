"""Research-only NBA team-game four-factor model. No live odds/API calls.
Read the public archived ESPN schedule/box CSVs and closing-market parquet files.
All features are computed by day before outcomes; monthly expanding-window fits.
"""
from pathlib import Path
import hashlib,json
import numpy as np,pandas as pd
from scipy.stats import norm
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from collections import defaultdict
ROOT=Path(__file__).parent
TEAMS={'ATL','BOS','BKN','CHA','CHI','CLE','DAL','DEN','DET','GSW','HOU','IND','LAC','LAL','MEM','MIA','MIL','MIN','NOP','NYK','OKC','ORL','PHI','PHX','POR','SAC','SAS','TOR','UTA','WAS'}
ALIASES={'GS':'GSW','NO':'NOP','NY':'NYK','SA':'SAS','UTAH':'UTA','WSH':'WAS','BK':'BKN','PHO':'PHX'}
def team(x): return ALIASES.get(str(x),str(x))
SEASONS=range(2023,2028)
# Expected metric order: pace48, offensive efficiency, eFG, TO/poss, OREB rate, FTA/FGA.
PRIOR=np.array([100.,1.12,.54,.13,.25,.25])
ALPHA=.075
MIN_TRAIN=1800
BASE_M=['diff','elo','bh','bw'];BASE_T=['sum','bh','bw']
PACE_M=BASE_M+['pace','ppp_edge'];PACE_T=BASE_T+['pace','ppp_sum','pace_x_eff']
FACT_M=PACE_M+[f'd{k}' for k in range(2,6)]
FACT_T=PACE_T+[f's{k}' for k in range(2,6)]
SPECS={'CORE':(BASE_M,BASE_T),'POS_EFF':(PACE_M,PACE_T),'FOUR_FACTORS':(FACT_M,FACT_T)}

def load():
 rows=[]; excluded=defaultdict(int)
 for season in SEASONS:
  sc=pd.read_csv(ROOT/f'schedule_{season}.csv',low_memory=False,dtype={'game_id':str});box=pd.read_csv(ROOT/f'team_box_{season}.csv',dtype={'game_id':str},low_memory=False)
  sc=sc[(sc.season_type==2)&(sc.status_type_completed==True)&(sc.neutral_site==False)&(sc.game_date<'2026-12-29')].copy()
  box=box[box.season_type==2]; by={g:df for g,df in box.groupby('game_id')}
  for g,s in sc.groupby('game_id'):
   if len(s)!=1:excluded['duplicate_schedule']+=1;continue
   s=s.iloc[0]; h,a=team(s.home_abbreviation),team(s.away_abbreviation)
   if h not in TEAMS or a not in TEAMS or h==a:excluded['other_team']+=1;continue
   b=by.get(g)
   if b is None or len(b)!=2:excluded['missing_or_duplicate_box']+=1;continue
   hh=b[b.team_home_away=='home'];aa=b[b.team_home_away=='away']
   if len(hh)!=1 or len(aa)!=1:excluded['orientation']+=1;continue
   hh=hh.iloc[0];aa=aa.iloc[0]; hp,ap=float(s.home_score),float(s.away_score)
   if team(hh.team_abbreviation)!=h or team(aa.team_abbreviation)!=a or hh.team_score!=hp or aa.team_score!=ap or hh.opponent_team_score!=ap or aa.opponent_team_score!=hp or hp==ap or hp<=0 or ap<=0:excluded['identity_or_score']+=1;continue
   if str(hh.game_date)!=str(s.game_date) or str(aa.game_date)!=str(s.game_date):excluded['date']+=1;continue
   def poss(x):return x.field_goals_attempted+.44*x.free_throws_attempted-x.offensive_rebounds+x.total_turnovers
   p=(poss(hh)+poss(aa))/2; minutes=48+max(0,s.status_period-4)*5
   def factors(x,opp):
    return np.array([p*48/minutes,x.team_score/p,(x.field_goals_made+.5*x.three_point_field_goals_made)/x.field_goals_attempted,x.total_turnovers/p,x.offensive_rebounds/(x.offensive_rebounds+opp.defensive_rebounds),x.free_throws_attempted/x.field_goals_attempted])
   hv,av=factors(hh,aa),factors(aa,hh)
   if not np.isfinite(np.r_[hv,av]).all() or not (65<p<180) or not (4<=s.status_period<=8):excluded['bad_box']+=1;continue
   rows.append(dict(game_id=g,season=season,date=pd.Timestamp(s.game_date),home=h,away=a,home_pts=hp,away_pts=ap,hv=hv,av=av,margin=hp-ap,total=hp+ap))
 return pd.DataFrame(rows).sort_values(['date','game_id']).reset_index(drop=True),dict(excluded)

def features(d):
 # Team rating state and league average. Offense and defense are additive deviations from past league mean;
 # historical matchup prediction error updates both, so team quality accounts for opponent strength.
 state={t:dict(off=112.,defn=112.,elo=1500.,last=None,season=None,atk=np.zeros(6),con=np.zeros(6),pace=100.) for t in TEAMS}
 league=PRIOR.copy(); out=[]
 for day,group in d.groupby('date',sort=True):
  updates=[]
  for r in group.itertuples(index=False):
   h,a=state[r.home],state[r.away]
   for s in (h,a):
    if s['season']!=r.season:
     if s['season'] is not None:
      s['off']=.7*s['off']+.3*112.;s['defn']=.7*s['defn']+.3*112.;s['elo']=.75*s['elo']+.25*1500
      s['atk']*=.65;s['con']*=.65;s['pace']=.65*s['pace']+.35*league[0]
     s['season']=r.season
   bh=int(h['last'] is not None and (day-h['last']).days==1);bw=int(a['last'] is not None and (day-a['last']).days==1)
   e=h['elo']-a['elo']+60; diff=(h['off']-h['defn'])-(a['off']-a['defn']);sm=h['off']+h['defn']+a['off']+a['defn']
   hp=league+h['atk']+a['con'];ap=league+a['atk']+h['con'];pace=(h['pace']+a['pace'])/2
   row={k:getattr(r,k) for k in ['game_id','season','date','home','away','home_pts','away_pts','margin','total']}
   row.update(diff=diff,elo=e,sum=sm,bh=bh,bw=bw,pace=pace,ppp_edge=pace*(hp[1]-ap[1]),ppp_sum=hp[1]+ap[1],pace_x_eff=pace*(hp[1]+ap[1]))
   for k in range(2,6):row[f'd{k}']=hp[k]-ap[k];row[f's{k}']=hp[k]+ap[k]
   out.append(row);updates.append((r,h,a,e,hp,ap))
  # The entire day's features predate every result of that day.
  for r,h,a,e,hp,ap in updates:
   delta=20*((abs(r.margin)+3)**.8)/(7.5+.006*abs(e))*((r.margin>0)-1/(1+10**(-e/400)))
   h['elo']+=delta;a['elo']-=delta
   h['off']+=.08*(r.home_pts-h['off']);h['defn']+=.08*(r.away_pts-h['defn']);a['off']+=.08*(r.away_pts-a['off']);a['defn']+=.08*(r.home_pts-a['defn'])
   for s,opp,v,exp in [(h,a,r.hv,hp),(a,h,r.av,ap)]:
    err=v-exp; s['atk'][1:]+=ALPHA*err[1:]/2;opp['con'][1:]+=ALPHA*err[1:]/2
    s['pace']+=ALPHA*(v[0]-s['pace']);s['last']=day
  league+=.015*(np.mean(np.stack([v for r,*_ in updates for v in (r.hv,r.av)]),axis=0)-league)
 return pd.DataFrame(out)

def evaluate(f):
 out=[]
 for period,g in f.groupby(f.date.dt.to_period('M'),sort=True):
  train=f[(f.date<g.date.min()) & (f.season>=2024)]
  if len(train)<MIN_TRAIN or g.season.min()<2026:continue
  q=g.copy()
  for name,(m,t) in SPECS.items():
   for target,cols in [('margin',m),('total',t)]:
    model=make_pipeline(StandardScaler(),Ridge(alpha=15. if name!='CORE' else 0.))
    model.fit(train[cols],train[target]);p=model.predict(g[cols]);sd=np.std(train[target]-model.predict(train[cols]),ddof=1)
    q[f'{name}_{target}']=p
    if target=='margin':q[f'{name}_p']=np.clip(norm.cdf(p/sd),1e-6,1-1e-6)
  q['train_end']=train.date.max();q['train_n']=len(train);out.append(q)
 return pd.concat(out,ignore_index=True)

def loss(y,p):
 p=np.clip(np.asarray(p),1e-6,1-1e-6); return -(y*np.log(p)+(1-y)*np.log1p(-p))
def stats(q,name):
 p=q[f'{name}_p'];y=q.margin>0
 return dict(n=len(q),accuracy=float(np.mean((p>=.5)==y)),logloss=float(loss(y,p).mean()),brier=float(((p-y)**2).mean()),margin_mae=float(np.abs(q[f'{name}_margin']-q.margin).mean()),total_mae=float(np.abs(q[f'{name}_total']-q.total).mean()))
def block_ci(q,delta):
 weeks=q.date.dt.strftime('%G-%V').to_numpy();blocks=[np.asarray(delta)[weeks==w] for w in np.unique(weeks)]
 if len(blocks)<5:return None
 rng=np.random.default_rng(42);boot=[np.concatenate([blocks[i] for i in rng.integers(len(blocks),size=len(blocks))]).mean() for _ in range(2000)]
 return [float(v) for v in np.quantile(boot,[.025,.975])]

def prob_american(p):return np.where(p>0,100/(p+100),np.abs(p)/(np.abs(p)+100))
def market_join(q):
 out=[]
 for se,g in q.groupby('season'):
  if se not in (2026,2027):continue
  ar=pd.read_parquet(ROOT/f'market_{se}.parquet');tm=pd.read_parquet(ROOT/f'team_seasons_{se}.parquet');gm=pd.read_parquet(ROOT/f'games_{se}.parquet')
  m=tm[tm.is_nba==True].set_index('team_id').nba_abbrev.map(team)
  ar['home']=ar.home_team_id.map(m);ar['away']=ar.away_team_id.map(m);gm=gm[(gm.game_type=='regular_season')&(gm.neutral_site==False)].copy();gm['home']=gm.home_team_id.map(m);gm['away']=gm.away_team_id.map(m);gm['date']=pd.to_datetime(gm.game_date)
  ar=ar[ar.provider_id.isin(['100','58','odds_api_consensus'])].copy();ar['priority']=ar.provider_id.map({'100':0,'58':1,'odds_api_consensus':2});ar['espn_event_id']=ar.espn_event_id.astype(str).str.replace(r'\.0$','',regex=True)
  ar=ar.merge(gm[['game_id','date','home','away']],on=['game_id','home','away'],validate='many_to_one').rename(columns={'game_id':'nba_id','espn_event_id':'game_id'})
  a=g.merge(ar,on=['game_id','date','home','away'],validate='one_to_many',suffixes=('','_archive'))
  h=a.close_home_moneyline.astype(float);w=a.close_away_moneyline.astype(float);ov=prob_american(h)+prob_american(w)
  a=a[(h.abs()>=100)&(w.abs()>=100)&(ov>=.9)&(ov<=1.3)&a.close_total.notna()&a.close_spread.notna()].copy();a=a.sort_values(['game_id','priority']).drop_duplicates('game_id')
  ih=prob_american(a.close_home_moneyline.to_numpy(float));ia=prob_american(a.close_away_moneyline.to_numpy(float));a['MARKET_p']=ih/(ih+ia);a['MARKET_margin']=-a.close_spread;a['MARKET_total']=a.close_total
  out.append(a)
 return pd.concat(out,ignore_index=True)

def main():
 d,excluded=load();f=features(d);q=evaluate(f);a=market_join(q)
 assert q.train_end.lt(q.date).all() and not q.game_id.duplicated().any()
 result={'scope':'Research only; past-day features, expanding monthly fits; 2026/27 already used in other research, not a pristine holdout. Core reconstruction excludes historical absences inferred from played roster. Archive closing timestamp unverified, not simultaneous comparison. Fixed specs, no optimization on test.','games_total':len(d),'excluded':excluded,'dates':{'from':str(d.date.min().date()),'to':str(d.date.max().date())},'metrics':{},'market':{},'input_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in ROOT.glob('*') if p.suffix in ('.csv','.parquet') and p.name!='predictions.csv'}}
 for se,g in q.groupby('season'):
  result['metrics'][str(se)]={n:stats(g,n) for n in SPECS}
  for n in list(SPECS)[1:]:
   y=g.margin>0;result['metrics'][str(se)][n]['delta_logloss_ci95']=block_ci(g,loss(y,g[f'{n}_p'])-loss(y,g.CORE_p));result['metrics'][str(se)][n]['delta_total_mae_ci95']=block_ci(g,abs(g[f'{n}_total']-g.total)-abs(g.CORE_total-g.total))
 for se,g in a.groupby('season'):
  result['market'][str(se)]={n:stats(g,n) for n in list(SPECS)+['MARKET']}
  for n in SPECS:
   y=g.margin>0;result['market'][str(se)][n]['delta_logloss_market_ci95']=block_ci(g,loss(y,g[f'{n}_p'])-loss(y,g.MARKET_p))
 (ROOT/'report.json').write_text(json.dumps(result,indent=2,allow_nan=False));q.to_csv(ROOT/'predictions.csv',index=False)
 print(json.dumps({k:v for k,v in result.items() if k!='input_sha256'},indent=2,allow_nan=False))
if __name__=='__main__':main()
