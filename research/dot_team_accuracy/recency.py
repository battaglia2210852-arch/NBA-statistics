"""Predeclared recency tests: 180/365 calendar-day half-life, no tune on test."""
import numpy as np,pandas as pd,json
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from scipy.stats import norm
from study import ROOT,load,features,BASE_M,BASE_T,MIN_TRAIN,stats,block_ci,loss,market_join
D,_=load();f=features(D);q=pd.read_csv(ROOT/'predictions.csv',parse_dates=['date','train_end'],dtype={'game_id':str});frames=[]
for m,g in f.groupby(f.date.dt.to_period('M'),sort=True):
 train=f[(f.date<g.date.min())&(f.season>=2024)]
 if len(train)<MIN_TRAIN or g.season.min()<2026:continue
 o=g[['game_id']].copy()
 for hl in (180,365):
  name=f'RECENT{hl}'; w=2**(-(g.date.min()-train.date).dt.days.to_numpy()/hl);w=w/w.mean()
  for target,cols in [('margin',BASE_M),('total',BASE_T)]:
   model=make_pipeline(StandardScaler(),Ridge(alpha=15.));model.fit(train[cols],train[target],ridge__sample_weight=w)
   res=train[target]-model.predict(train[cols]);sd=np.sqrt(np.average(res**2,weights=w));p=model.predict(g[cols]);o[f'{name}_{target}']=p
   if target=='margin':o[f'{name}_p']=np.clip(norm.cdf(p/sd),1e-6,1-1e-6)
 frames.append(o)
a=q.merge(pd.concat(frames,ignore_index=True),on='game_id',validate='one_to_one');assert len(a)==len(q)
result={}
for se,g in a.groupby('season'):
 result[str(se)]={n:stats(g,n) for n in ['CORE','RECENT180','RECENT365']}
 for n in ['RECENT180','RECENT365']:
  y=g.margin>0;result[str(se)][n]['delta_logloss_ci95']=block_ci(g,loss(y,g[f'{n}_p'])-loss(y,g.CORE_p));result[str(se)][n]['delta_total_mae_ci95']=block_ci(g,abs(g[f'{n}_total']-g.total)-abs(g.CORE_total-g.total))
(ROOT/'recency.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
