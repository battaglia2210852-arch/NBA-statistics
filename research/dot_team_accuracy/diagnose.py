import json,numpy as np,pandas as pd
from scipy.special import expit,logit
from scipy.optimize import minimize
from study import ROOT,market_join,stats,block_ci,loss,prob_american
q=pd.read_csv(ROOT/'predictions.csv',parse_dates=['date','train_end'],dtype={'game_id':str});a=market_join(q)
train=q[q.season==2026];test=q[q.season==2027].copy()
# One predeclared two-parameter calibration of baseline from prior-season OOS probabilities only.
x=np.column_stack([np.ones(len(train)),logit(train.CORE_p)]);y=(train.margin>0).astype(float).to_numpy();prior=np.array([0.,1.]);penalty=np.array([5.,20.])
def fn(b):
 z=x@b;v=b-prior;return float(np.sum(np.logaddexp(0,z)-y*z)+.5*np.sum(penalty*v*v)), x.T@(expit(z)-y)+penalty*v
opt=minimize(fn,prior,jac=True,method='L-BFGS-B',bounds=[(-1,1),(.25,2.5)]);assert opt.success
p=expit(opt.x[0]+opt.x[1]*logit(test.CORE_p));test['CAL_p']=p;test['CAL_margin']=test.CORE_margin;test['CAL_total']=test.CORE_total
result={'calibration':{'fit_on':2026,'coef':opt.x.tolist(),'raw':stats(test,'CORE'),'calibrated':stats(test,'CAL'),'delta_logloss_ci':block_ci(test,loss(test.margin>0,test.CAL_p)-loss(test.margin>0,test.CORE_p))}, 'market_open_close':{}}
for se,g in a.groupby('season'):
 h=g.open_home_moneyline.astype(float);w=g.open_away_moneyline.astype(float);ov=prob_american(h)+prob_american(w);g=g[(h.abs()>=100)&(w.abs()>=100)&(ov>=.90)&(ov<=1.30)&g.open_total.notna()&g.open_spread.notna()].copy();ih=prob_american(g.open_home_moneyline.to_numpy(float));ia=prob_american(g.open_away_moneyline.to_numpy(float));g['OPEN_p']=ih/(ih+ia);g['OPEN_margin']=-g.open_spread;g['OPEN_total']=g.open_total
 result['market_open_close'][str(se)]={n:stats(g,n) for n in ['CORE','OPEN','MARKET']};result['market_open_close'][str(se)]['delta_core_vs_open_ci95']=block_ci(g,loss(g.margin>0,g.CORE_p)-loss(g.margin>0,g.OPEN_p))
# Report probability calibration from winner's selected side (favorite), not symmetric duplicated rows.
for tag,p in [('raw',test.CORE_p),('calibrated',test.CAL_p)]:
 pred=np.maximum(p,1-p);win=(p>=.5)==(test.margin>0);bins=[]
 for lo,hi in [(0.5,.6),(.6,.7),(.7,.8),(.8,.9),(.9,1.00001)]:
  sel=(pred>=lo)&(pred<hi)
  if sel.any():bins.append({'bounds':[lo,hi],'n':int(sel.sum()),'mean_confidence':float(pred[sel].mean()),'actual_accuracy':float(win[sel].mean())})
 result['calibration'][tag]['bins']=bins
(ROOT/'diagnostics.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
