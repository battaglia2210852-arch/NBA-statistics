"""Frozen inference functions from H1 rotation research."""
from collections import defaultdict
from itertools import combinations
import math
import numpy as np
ALIASES={'NYK':'NY','GSW':'GS','SAS':'SA','NOP':'NO','UTA':'UTAH','BRK':'BKN','WAS':'WSH','PHO':'PHX'}
def code(s):return ALIASES.get(s,s)
STATUSES=('out','doubtful','questionable','probable','available')
BASE=['A_current','B_minutes','C_lineup_mix','D_lineup_pairs']
def lineup_intervals(rows):
    # Rotation periods can cross quarter boundaries; clamp by elapsed game seconds, not period label.
    q=rows[['player_id','in_time','out_time']].dropna()
    intervals=defaultdict(list)
    for r in q.itertuples(index=False):
        a=max(0.,float(r.in_time));b=min(1440.,float(r.out_time))
        if b>a:intervals[str(r.player_id)].append((a,b))
    bounds=np.unique([0.,1440.]+[z for v in intervals.values() for ab in v for z in ab])
    mid=(bounds[1:]+bounds[:-1])/2;dur=np.diff(bounds)
    players=list(intervals)
    active=np.column_stack([np.any([(mid>=a)&(mid<b) for a,b in intervals[p]],axis=0) for p in players]) if players else np.empty((len(mid),0))
    if not len(mid) or not np.all(active.sum(1)==5):return None
    d=defaultdict(float)
    for row,t in zip(active,dur):d[tuple(sorted(np.array(players)[row]))]+=float(t/1440)
    if abs(sum(d.values())-1)>1e-8:return None
    return dict(d)
def mixture(xs):
    d=defaultdict(float)
    for x in xs:
        for k,v in x.items():d[k]+=v/len(xs)
    return dict(d)
def exposure(mix,pairs=False):
    d=defaultdict(float)
    for lineup,w in mix.items():
        for p in lineup:d['p:'+p]+=24*w
        if pairs:
            for a,b in combinations(lineup,2):d['q:'+a+'|'+b]+=24*w
    return dict(d)
def delta(a,b):
    return {k:a.get(k,0)-b.get(k,0) for k in a.keys()|b.keys() if abs(a.get(k,0)-b.get(k,0))>1e-8}
def redistribute(prior,prob):
    # Proportional allocation with cap 24 minutes. No player with zero prior exposure invented.
    w={k:v*prob.get(k[2:],1.) for k,v in prior.items() if v>0}
    w={k:v for k,v in w.items() if v>1e-9}
    if len(w)<5:return None
    remaining=120.;out={}
    while w:
        scale=remaining/sum(w.values()); capped=[k for k,v in w.items() if scale*v>24]
        if not capped:out.update({k:v*scale for k,v in w.items()});break
        for k in capped:out[k]=24.;remaining-=24.;w.pop(k)
    if abs(sum(out.values())-120)>1e-6:return None
    return out
def reweight(prior,prob):
    z={l:w*math.prod(prob.get(pid,1.) for pid in l) for l,w in prior.items()}
    total=sum(z.values())
    if total<.10:return None,total
    return {l:w/total for l,w in z.items() if w>0},total
def model_rows(g,mode,which,rate):
    prior=g['prior'];prior_exp=[exposure(m,mode=='pairs') for m in prior]
    if which=='oracle':actual=[exposure(m,mode=='pairs') for m in g['mix']]
    else:
        probs=[{p:rate[s] for p,s in g['status'].get(t,{}).items()} for t in g['teams']]
        actual=[]
        for i in range(2):
            if which=='minutes':
                q=redistribute(g['prior_exposure'][i],probs[i])
            else:
                mix,retained=reweight(prior[i],probs[i]);q=exposure(mix,mode=='pairs') if mix is not None else None
            if q is None:return None
            actual.append(q)
    dx=[delta(a,b) for a,b in zip(actual,prior_exp)]
    rows=[]
    for i in range(2):
        # Minutes scaled by 12. Pair coefficients use extra shrinkage by scale.
        def fac(k):return 12. if k.startswith('p:') else 36.
        rows.append({**{'off:'+k:v/fac(k) for k,v in dx[i].items()},**{'def:'+k:v/fac(k) for k,v in dx[1-i].items()}})
    return rows
