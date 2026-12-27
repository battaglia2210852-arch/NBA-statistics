"""Exploratory follow-up: separate pace and efficiency heads and rolling residual correction.
Choice uses 2026 only; 2027 was already inspected in phase one and is not fresh validation.
"""
import json,numpy as np
from pathlib import Path
from statistics import mean
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from experiment import build,official_data,current_baseline,stats,fit_models,market_eval
from probability_report import day_bootstrap

def correction(rows,key,out):
    pending=[];past=[];last=None
    for r in rows:
        day=r['date']
        if day!=last:past.extend(pending);pending=[];last=day
        w=len(past[-150:])/(len(past[-150:])+60)
        bias=w*mean(past[-150:]) if len(past)>=40 else 0
        r[out]=r[key]-bias
        pending.append(r[key]-r['actual'])

def run(base):
    data=json.loads((base/'h1_possessions.json').read_text())
    r=build(data['games']);baseline=current_baseline(official_data(base,'2026-12-26'))
    for x in r:x.update(baseline.get(x['id'],{}))
    train,dev,hold,choice,_=fit_models(r)
    def fit_predict(tr,te,name,alpha):
        X=np.array([x['features'] for x in tr]); Xt=np.array([x['features'] for x in te])
        p=make_pipeline(StandardScaler(),Ridge(alpha=alpha)).fit(X,[x['pace_actual'] for x in tr]).predict(Xt)
        e=make_pipeline(StandardScaler(),Ridge(alpha=alpha)).fit(X,[x['eff_actual'] for x in tr]).predict(Xt)
        for x,a,b in zip(te,p,e):x[name]=float(a*b);x[name+'_pace']=float(a);x[name+'_eff']=float(b)
    names=['poss_model','context']
    for alpha in (10,100,500):
        k='heads_'+str(alpha);names.append(k)
        fit_predict(train,dev,k,alpha);fit_predict(train+dev,hold,k,alpha)
    for k in names:
        correction(dev,k,k+'_adaptive');correction(hold,k,k+'_adaptive')
    keys=names+[k+'_adaptive' for k in names]
    # Only choice based on 2026; no tuning on the 2027 outcome.
    selected=min(keys,key=lambda k:stats(dev,k)['mae'])
    common=[x for x in hold if 'current' in x]
    report={'note':'Exploratory follow-up; 2027 was already examined in phase 1','selected_2026':selected,
            'dev':{k:stats(dev,k) for k in keys},
            'holdout_common':{k:stats(common,k) for k in ['current']+keys},
            'bootstrap':{k:day_bootstrap(common,k) for k in (selected,'context_adaptive')},
            'orlando':[{k:x[k] for k in ['date','actual','current']+keys} for x in common if x['date']=='2026-12-26' and {x['away'],x['home']}=={'TOR','ORL'}]}
    for x in hold:x['context']=x[selected]
    if (base/'market.json').exists():report['market_subset']=market_eval(hold,json.loads((base/'market.json').read_text()))
    (base/'report_heads.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=='__main__':run(Path('.'))
