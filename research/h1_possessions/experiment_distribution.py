"""Exploratory probability models; 2027 was inspected in earlier research.
No market in features, no same-date outcomes in features or calibration.
2025 training, first half of 2026 OOS calibration, second half selection,
2027 replay with frozen model specification. Real odds only retrospective.
"""
import json, math, sys
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.special import ndtr, ndtri
from sklearn.ensemble import HistGradientBoostingRegressor
from experiment import build,official_data,current_baseline,stats

LEVELS=np.array([.025,.05,.1,.2,.3,.4,.5,.6,.7,.8,.9,.95,.975])
NAMES=['A_current','B_empirical','C_quantile','D_boosting']
EPS=.001

def fit_predict(train,test):
    X=np.array([r['features'] for r in train]); y=np.array([r['actual'] for r in train])
    Xt=np.array([r['features'] for r in test])
    params=dict(max_iter=100,max_leaf_nodes=7,min_samples_leaf=55,l2_regularization=8,learning_rate=.045,random_state=17)
    qs=np.column_stack([HistGradientBoostingRegressor(loss='quantile',quantile=float(q),**params).fit(X,y).predict(Xt) for q in LEVELS])
    try:
        from xgboost import XGBRegressor
        m=XGBRegressor(n_estimators=120,max_depth=2,learning_rate=.04,min_child_weight=15,reg_alpha=2,reg_lambda=15,subsample=.9,colsample_bytree=.85,n_jobs=2,random_state=17,objective='reg:squarederror')
        engine='XGBoost'
    except ImportError:
        m=HistGradientBoostingRegressor(**params);engine='scikit-learn HistGradientBoosting (XGBoost unavailable)'
    pred=m.fit(X,y).predict(Xt)
    for r,q,p in zip(test,qs,pred):
        r['quantiles']=np.sort(q);r['boost']=float(p)
    return engine

def empirical(values):
    a=np.sort(np.asarray(values,float))
    # Smooth interpolation between sample quantiles; repeat points handled by inverse empirical CDF.
    ps=np.linspace(.005,.995,199)
    return np.quantile(a,ps),ps

def calibrators(rows):
    # B recalibrates the current forecast, preserving its conditional scale; D fits point model then residual distribution.
    good=[r for r in rows if 'current' in r]
    return {
        'B_empirical':empirical([(r['actual']-r['current'])/r['current_sd'] for r in good]),
        'D_boosting':empirical([r['actual']-r['boost'] for r in rows])
    }

def knots(r,name,cal):
    if name=='A_current':return None
    if name=='C_quantile':q,p=r['quantiles'],LEVELS
    else:
        q,p=cal[name]
        q=r['current']+r['current_sd']*q if name=='B_empirical' else r['boost']+q
    # Stable strictly-increasing support. Linear continuation anchors tails and counts crossing prevention.
    q=np.asarray(q,float);p=np.asarray(p,float)
    q=np.maximum.accumulate(q)
    q=q+np.arange(len(q))*1e-7
    left=max(1.,q[min(2,len(q)-1)]-q[0])
    right=max(1.,q[-1]-q[max(0,len(q)-3)])
    return np.r_[q[0]-left,q,q[-1]+right],np.r_[0.,p,1.]

def cdf(r,name,cal,t):
    if name=='A_current':return ndtr((np.asarray(t)-r['current'])/r['current_sd'])
    q,p=knots(r,name,cal)
    return np.interp(t,q,p)

def quantile(r,name,cal,p):
    if name=='A_current':return r['current']+r['current_sd']*ndtri(p)
    q,ps=knots(r,name,cal);return np.interp(p,ps,q)

def over(r,name,cal,line):
    if float(line).is_integer():
        u=cdf(r,name,cal,line-.5);o=1-cdf(r,name,cal,line+.5)
        return float(np.clip(o/max(o+u,1e-12),EPS,1-EPS))
    return float(np.clip(1-cdf(r,name,cal,line),EPS,1-EPS))

def events_metrics(p,y):
    p=np.asarray(p);y=np.asarray(y);p=np.clip(p,EPS,1-EPS);n=len(y)
    if not n:return {'n':0}
    return {'n':n,'brier':float(np.mean((p-y)**2)),'logloss':float(-np.mean(y*np.log(p)+(1-y)*np.log(1-p)))}

def evaluate(rows,cal):
    output={}; details={}
    for name in NAMES:
        es=[]; per_game=[];covers=[];widths=[];crps=[];spread=[]
        for r in rows:
            y=r['actual'];line=math.floor(r['league'])+.5
            m=float(quantile(r,name,cal,.5));lo,hi=quantile(r,name,cal,[.1,.9])
            r[name]=m
            covers.append(lo-.5<=y<=hi+.5);widths.append(hi-lo);spread.append((hi-lo)/2.5631)
            grid=np.arange(40.5,200,1);pr=cdf(r,name,cal,grid)
            crps.append(float(np.sum((pr-(y<=grid))**2)))
            probs=[over(r,name,cal,line+k) for k in (-10,-5,0,5,10)];ys=[int(y>line+k) for k in (-10,-5,0,5,10)]
            per_game.append((r['date'],float(np.mean((np.array(probs)-ys)**2))))
            es.extend(zip(probs,ys,[r['id']]*len(ys)))
        p=np.array([e[0] for e in es]);y=np.array([e[1] for e in es])
        confidence=np.maximum(p,1-p);correct=np.where(p>=.5,y,1-y)
        bins=[]
        for low,high in ((.5,.6),(.6,.7),(.7,.75),(.75,.8),(.8,.9),(.9,1.01)):
            ix=(confidence>=low)&(confidence<high)
            if ix.any():bins.append({'band':[low,min(1,high)],'n':int(ix.sum()),'games':len({e[2] for e,b in zip(es,ix) if b}),'mean_probability':float(confidence[ix].mean()),'observed':float(correct[ix].mean())})
        ix=confidence>=.75
        hi_conf={'n':int(ix.sum()),'games':len({e[2] for e,b in zip(es,ix) if b}),'mean_probability':float(confidence[ix].mean()) if ix.any() else None,'observed':float(correct[ix].mean()) if ix.any() else None}
        output[name]={**stats(rows,name),**{'probability':events_metrics(p,y),'crps':float(np.mean(crps)),'coverage80':float(np.mean(covers)),'width80':float(np.mean(widths)),'sd_equiv':float(np.mean(spread)),'high_confidence':hi_conf,'reliability':bins}}
        details[name]=per_game
    # Paired clustered bootstrap: each game averages the five correlated threshold outcomes, then resample whole dates.
    for name in NAMES[1:]:
        g=defaultdict(list)
        for (day,a),(_,b) in zip(details[name],details[NAMES[0]]):g[day].append(a-b)
        sums=np.array([sum(v) for v in g.values()]);counts=np.array([len(v) for v in g.values()])
        idx=np.random.default_rng(42).integers(0,len(g),(4000,len(g)))
        d=sums[idx].sum(1)/counts[idx].sum(1)
        output[name]['paired_brier_diff_ci95']=[float(x) for x in np.quantile(d,[.025,.975])]
    return output

def market_eval(rows,cal,base):
    lookup={(r['date'],r['away'],r['home']):r for r in rows}
    archive=json.loads((base/'market_sample.json').read_text());q=json.loads((base/'quote_sample.json').read_text())
    events=[]
    for a in archive:
        key=(a['giorno'],a['a'],a['h']);r=lookup.get(key)
        if r is None or a.get('t1') is None:continue
        lines=defaultdict(lambda:defaultdict(list))
        for item in q.get(key[0]+'|'+key[1]+' @ '+key[2],{}).get('h1',[]):
            l,o,u=item.get('l'),item.get('o'),item.get('u')
            if not all(isinstance(v,(float,int)) and math.isfinite(v) for v in (l,o,u)) or min(o,u)<=1 or not item.get('b'):continue
            lines[l][item['b'].lower()].append((1/o)/(1/o+1/u))
        if not lines:continue
        line=min(lines,key=lambda l:(abs(l-a['t1']),l))
        y=r['actual']
        if y==line:continue
        p=float(np.median([np.median(v) for v in lines[line].values()]))
        events.append((int(y>line),{'market':p,**{n:over(r,n,cal,line) for n in NAMES}}))
    result={}
    for n in ['market']+NAMES:
        if not events:continue
        large=[(y,p) for y,p in events if abs(p[n]-p['market'])>=.1]
        confident=[(y,p) for y,p in events if max(p[n],1-p[n])>=.75]
        def directional(sub,choose):
            if not sub:return {'n':0}
            vals=[(p[n],p['market'],y) if choose(p) else (1-p[n],1-p['market'],1-y) for y,p in sub]
            return {'n':len(vals),'mean_model':float(np.mean([x[0] for x in vals])),'mean_market':float(np.mean([x[1] for x in vals])),'observed':float(np.mean([x[2] for x in vals]))}
        result[n]={**events_metrics([p[n] for y,p in events],[y for y,p in events]),'mean_abs_market_gap_pp':float(100*np.mean([abs(p[n]-p['market']) for y,p in events])),'gap_ge_10pp':len(large),'large_gap_direction':directional(large,lambda p:p[n]>p['market']),'high_confidence':directional(confident,lambda p:p[n]>=.5)}
    return result

def main(base):
    data=json.loads((base/'h1_possessions.json').read_text());rows=build(data['games']);baseline=current_baseline(official_data(base,'2026-12-26'))
    for r in rows:r.update(baseline.get(r['id'],{}))
    train=[r for r in rows if r['season']==2025];dev=[r for r in rows if r['season']==2026];hold=[r for r in rows if r['season']==2027]
    split=dev[len(dev)//2]['date'];early=[r for r in dev if r['date']<split];late=[r for r in dev if r['date']>=split]
    engine=fit_predict(train,early)
    fit_predict(train+early,late)
    fit_predict(train+dev,hold)
    ca=calibrators(early);cb=calibrators(dev)
    d=[r for r in late if 'current' in r];h=[r for r in hold if 'current' in r]
    de=evaluate(d,ca);he=evaluate(h,cb)
    select=min(NAMES,key=lambda n:de[n]['probability']['brier'])
    orl=[{'actual':r['actual'],'models':{n:{'median':r[n],'over100_5':over(r,n,cb,100.5),'q10':float(quantile(r,n,cb,.1)),'q90':float(quantile(r,n,cb,.9))} for n in NAMES}} for r in h if r['date']=='2026-12-26' and {r['away'],r['home']}=={'ORL','TOR'}]
    out={'note':'Exploratory replay: the 2027 sample has been inspected previously; no genuinely new prospective data. Five synthetic half-point thresholds anchored to pregame league average, not market lines. Each game is equally weighted; bins include correlated thresholds. Quantile 80% interval coverage uses integer-score adjustment. Model point forecast is the predictive median.','engine':engine,'counts':{'train':len(train),'dev_calibration':len(early),'dev_selection':len(late),'dev_paired':len(d),'replay_all':len(hold),'replay_paired':len(h)},'split':split,'selected_on_dev_brier':select,'development':de,'replay':he,'archived_market':market_eval(h,cb,base),'orlando_toronto':orl}
    (base/'report_distribution.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
if __name__=='__main__':main(Path(sys.argv[1] if len(sys.argv)>1 else '.'))
