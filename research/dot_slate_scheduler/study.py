"""Timing-capacity replay. No protected odds APIs; no predicted accuracy.
Evaluation of a fixed policy on archived schedules & receipt opportunities,
with separate shifted timing scenarios (not real quote observations).
"""
import argparse,gzip,json
from collections import defaultdict
from datetime import datetime,timedelta
from pathlib import Path
from statistics import median
from scheduler import replay,cells,HORIZONS

def dt(x): return datetime.fromisoformat(x.replace('Z','+00:00'))
def iso(xs):return [x.isoformat() for x in xs]
def quality(tips,calls):
    cov=set().union(*(cells(tips,t) for t in calls))
    return {'calls':len(calls),'credits':2*len(calls),'cells':len(cov),'possible':4*len(tips),
            'by_horizon':{h:sum(hh==h for _,hh in cov) for h in HORIZONS}}

def simulate(tips,opps,cap,cadence=45):
    old=replay(tips,opps,cap,policy='3h')
    new=replay(tips,opps,cap,cadence=cadence)
    return {'old':quality(tips,old),'new':quality(tips,new),
            'old_times':iso(old),'new_times':iso(new)}
def opportunities(tips,gaps,phase=0):
    t=min(tips.values())-timedelta(hours=14)
    out=[]; i=phase
    while t<max(tips.values()):
        out.append(t)
        t+=timedelta(minutes=gaps[i%len(gaps)])
        i+=1
    return out

def run(root):
    rec=defaultdict(list)
    for p in sorted((root/'prematch_history/moneyline_sync').glob('*.json')):
        x=json.loads(p.read_text())
        if x.get('mode')=='live_capture': rec[x['nba_day']].append(x)
    real={}
    for day,rs in sorted(rec.items()):
        tips={g['espn_game_id']:dt(g['tipoff']) for r in rs for g in r['games']}
        if not tips: continue
        stamps=sorted({dt(r['captured_at']) for r in rs})
        raw=sorted({dt(g['market']['observed_at']) for r in rs for g in r['games']
                    if g['market'].get('observed_at') and
                    min(tips.values())-timedelta(hours=14)<=dt(g['market']['observed_at'])<max(tips.values())})
        cap=len(raw)
        full=stamps[0]<=min(tips.values())-timedelta(hours=13) and stamps[-1]>=max(tips.values())
        real[day]={'complete_receipt_span':full,'actual_raw_times':iso(raw),'actual_timing_capacity':quality(tips,raw),
                   'replay':simulate(tips,stamps,cap),'cap_reconstructed_from_actual_calls':cap,
                   'games':len(tips),'first_receipt':stamps[0].isoformat(),'last_receipt':stamps[-1].isoformat()}
    # Observed receipt spacing on Dec 29, independent of hypothetical earlier schedules.
    # Exclude no intervals from pre-tip first-14h window; these are synthetic
    # shifted opportunities, not a reconstruction of actual workflow schedules.
    sample=rec['2026-12-29']
    st=sorted({dt(r['captured_at']) for r in sample})
    tips=[dt(g['tipoff']) for r in sample for g in r['games']]
    st=[t for t in st if min(tips)-timedelta(hours=14)<=t<max(tips)]
    gaps=[(b-a).total_seconds()/60 for a,b in zip(st,st[1:])]
    slates=[]
    for f in sorted((root/'previsioni').glob('2026-12-*.json.gz')):
        x=json.load(gzip.open(f)); tips={g['a']+'@'+g['h']:dt(g['t']) for g in x['games']}
        if tips: slates.append((x['giorno'],tips))
    sims={}
    for label,gs in [('regular30',[30]),('observed_gaps_shifted',gaps),('regular60',[60])]:
        sims[label]={}
        for cap in (2,3,5):
            details={}
            for i,(day,tips) in enumerate(slates):
                ops=opportunities(tips,gs,i)
                r=simulate(tips,ops,cap)
                details[day]={k:r[k] for k in ('old','new')}
            agg={}
            for pol in ('old','new'):
                agg[pol]={k:sum(d[pol][k] for d in details.values()) for k in ('calls','credits','cells','possible')}
                agg[pol]['by_horizon']={h:sum(d[pol]['by_horizon'][h] for d in details.values()) for h in HORIZONS}
            sims[label][cap]={'aggregate':agg,'details':details}
    return {'method':'Timing capacity only; hypothetical fresh complete batch responses and exact execution at receipt proxy. Policy fixed 45-min nominal grid; never sees subsequent actual opportunities. Archived tip times treated as known calendar at start. Real caps inferred retrospectively for equal-budget comparison, not live credit plan. Shifted simulations use 2/3/5 call envelopes, no H1 credit use, no accuracy or actual prices claimed.',
            'actual_receipts':real,'synthetic_slates':len(slates),'synthetic_games':sum(len(t) for _,t in slates),
            'observed_gap_minutes':gaps,'median_gap':median(gaps),'timing_scenarios':sims}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('repo',type=Path);p.add_argument('--out',type=Path)
    a=p.parse_args(); r=run(a.repo); s=json.dumps(r,separators=(',',':')); a.out.write_text(s+'\n') if a.out else print(s)
