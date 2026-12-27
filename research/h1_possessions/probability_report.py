"""Archived same-line probability comparison; timestamps may be missing in legacy cache."""
import json,math
from statistics import median,mean
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.special import ndtr

def over(line,mu,sd):
    if float(line).is_integer():
        u=ndtr((line-.5-mu)/sd);o=1-ndtr((line+.5-mu)/sd)
        return float(o/(o+u))
    return float(1-ndtr((line-mu)/sd))

def evaluate(predictions,archive,markets):
    idx={(p['date'],p['away'],p['home']):p for p in predictions}
    events=[]
    for r in archive:
        x=idx.get((r['giorno'],r['a'],r['h']))
        if not x or 'current' not in x or r.get('t1') is None or not r.get('q'):continue
        lines=defaultdict(lambda:defaultdict(list))
        for q in markets.get(r['giorno']+'|'+r['a']+' @ '+r['h'],{}).get('h1',[]):
            l,o,u=q.get('l'),q.get('o'),q.get('u')
            if not all(isinstance(v,(int,float)) and math.isfinite(v) for v in (l,o,u)) or min(o,u)<=1 or not q.get('b'):continue
            lines[l][q['b'].strip().lower()].append((1/o)/(1/o+1/u))
        if not lines:continue
        central=min(lines,key=lambda l:(abs(l-r['t1']),l))
        y=x['actual']
        if y==central:continue
        m=median(median(v) for v in lines[central].values())
        p={'market':m,'current':over(central,x['current'],x['current_sd']),
           'poss_model':over(central,x['poss_model'],12.486),
           'context':over(central,x['context'],12.547)}
        events.append((x['date'],p,int(y>central)))
    result={}
    for k in ('market','current','poss_model','context'):
        vals=[(max(1e-6,min(1-1e-6,p[k])),y) for _,p,y in events]
        result[k]={'n':len(vals),'brier':mean((p-y)**2 for p,y in vals),'logloss':-mean(y*math.log(p)+(1-y)*math.log(1-p) for p,y in vals)}
    return result

def day_bootstrap(rows,k,rep=5000):
    # paired absolute-error difference; resample days, not correlated games within a day.
    groups=defaultdict(list)
    for r in rows:
        if 'current' in r:groups[r['date']].append(abs(r[k]-r['actual'])-abs(r['current']-r['actual']))
    day=list(groups);sums=np.array([sum(groups[d]) for d in day]);counts=np.array([len(groups[d]) for d in day])
    rng=np.random.default_rng(42);indices=rng.integers(0,len(day),(rep,len(day)))
    d=sums[indices].sum(axis=1)/counts[indices].sum(axis=1)
    return {'difference':float(sums.sum()/counts.sum()),'ci95':[float(q) for q in np.quantile(d,[.025,.975])],'days':len(day)}

if __name__=='__main__':
    pred=json.loads(Path('predictions.json').read_text());archive=json.loads(Path('market.json').read_text());markets=json.loads(Path('quote_periods.json').read_text())
    out={'same_line':evaluate(pred,archive,markets),'bootstrap':{k:day_bootstrap(pred,k) for k in ('poss_model','context')},'note':'Legacy prices have no acquisition timestamps; comparison is retrospective, not independent evidence of betting edge.'}
    Path('report_probability.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
