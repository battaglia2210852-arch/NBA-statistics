"""Read-only actual receipts + counterfactual timing capacity, no API calls.
One game/horizon with latest valid pair BEFORE target. Multiple snapshots not independent.
Counterfactual assumes fresh complete market at chosen existing job receipt, not observed odds.
"""
import argparse,glob,json,math,statistics,itertools
from datetime import datetime,timedelta,timezone
from pathlib import Path
from collections import Counter,defaultdict
H=(360,180,60,30)
def t(s):return datetime.fromisoformat(s.replace('Z','+00:00'))
def minute(a,b):return (a-b).total_seconds()/60
def loss(p,y): p=max(1e-6,min(1-1e-6,p));return -math.log(p if y else 1-p)
def coverage(tip,stamp):
 return [(h) for h in H if 0<=minute(tip-timedelta(minutes=h),stamp)<= (60 if h>=180 else 30)]
def inspect(root,day):
 d=[json.loads(p.read_text()) for p in sorted((root/'prematch_history/moneyline_sync').glob('*.json'))];d=[v for v in d if v['nba_day']==day and v['mode']=='live_capture'];actual=json.loads((root/'risultati.json').read_text()); rows=[g for v in d for g in v['games']]; tips={}; pairs=[]; offsets=Counter(); rejections=Counter();capture_times=set(); raw_times=set()
 for g in rows:
  k=g['espn_game_id'];tip=t(g['tipoff']);assert k not in tips or tips[k]==tip;tips[k]=tip
  m=g['market'];rejections[g.get('comparison_status',m['status'])]+=1
  if 'provider_offset_minutes' in m:offsets[m['provider_offset_minutes']]+=1
  if 'observed_at' in m and t(m['observed_at'])<tip:
   ob=t(m['observed_at']);raw_times.add(ob)
  if g.get('comparison_status')!='fresh' or 'market_p' not in m:continue
  cap=t(g['observed_at']);fo=t(g['forecast_at']);ob=t(m['observed_at']);assert ob<=cap<tip and fo<=cap and t(m['provider_tip'])>cap
  capture_times.add(ob);r=actual.get(k,{}).get('sq',{});alias={'SA':'SAS','NO':'NOP','GS':'GSW','NY':'NYK','UTAH':'UTA','WSH':'WAS','BK':'BKN','PHO':'PHX'};norm=lambda a:alias.get(a,a);home=[x for k,x in r.items() if x['casa'] and norm(k)==norm(g['home'])];away=[x for k,x in r.items() if not x['casa'] and norm(k)==norm(g['away'])];y=int(home[0]['pts']>away[0]['pts']) if len(home)==len(away)==1 and home[0]['pts']!=away[0]['pts'] else None
  pairs.append((k,cap,fo,ob,g['baseline_p'],m['market_p'],y,tip))
 def score(items):
  q=[v for v in items if v[6] is not None];n=len(q)
  if not n:return {'n':0}
  return {'n':n,**{name:{'accuracy':sum((v[i]>=.5)==v[6] for v in q)/n,'brier':statistics.mean((v[i]-v[6])**2 for v in q),'logloss':statistics.mean(loss(v[i],v[6]) for v in q)} for name,i in [('model',4),('market',5)]}}
 def fixed(pairs):
  out={}
  for h in H:
   cand={}
   for v in pairs:
    if h in coverage(v[7],v[1]) and (v[0] not in cand or v[1]>cand[v[0]][1]):cand[v[0]]=v
   s=score(cand.values());out[h]={'unique_games':len(cand),'unique_quote_captures':len({v[3] for v in cand.values()}),**s}
  return out
 tight=[v for v in pairs if abs(minute(v[2],v[3]))<=10 and minute(v[1],v[3])<=10]
 earliest={}
 for v in tight:
  if v[0] not in earliest or v[1]>earliest[v[0]][1]:earliest[v[0]]=v
 # All actual job opportunities within 14h of some game, before last game begins; do not infer availability of hypothetical prices.
 times=sorted({t(v['captured_at']) for v in d if v['games'] and any(0<minute(tip,t(v['captured_at']))<=840 for tip in tips.values())})
 # Count actual raw h2h responses during same slate, not fresh or repeated pairs.
 first,last=min(tips.values()),max(tips.values());actual_times=sorted({ob for ob in raw_times if first-timedelta(hours=14)<=ob<last})
 budget=len(actual_times)
 def cells(stamp):return {(k,h) for k,tip in tips.items() for h in coverage(tip,stamp)}
 cell_cache={s:cells(s) for s in set(times)|set(actual_times)}
 def count(times):return set().union(*(cell_cache[s] for s in times)) if times else set()
 real=count(actual_times)
 # Deterministic greedy, times already observed: retrospective upper-bound diagnostic, not prospective policy or odds accuracy.
 chosen=[];seen=set()
 for _ in range(budget):
  remaining=[x for x in times if x not in chosen]
  if not remaining:break
  picked=max(remaining,key=lambda stamp:(len(cells(stamp)-seen),-stamp.timestamp()))
  if not cells(picked)-seen:break
  chosen.append(picked);seen|=cells(picked)
 # Balanced offline capacity: maximize worst horizon coverage, then total cells.
 def balance(c):return (min(sum(h==hh for _,h in c) for hh in H),len(c))
 # Enumerate only this small one-day replay; do not treat as future expected coverage.
 combos=itertools.combinations(times,min(budget,len(times)))
 balanced=max(combos,key=lambda slots:balance(count(slots)),default=());bc=count(balanced)
 return dict(day=day,receipts=len(d),games=len(tips),records=len(rows),statuses=rejections,offsets=offsets,fresh_rows=len(pairs),unique_fresh_games=len({v[0] for v in pairs}),distinct_game_capture_pairs=len({(v[0],v[3]) for v in pairs}),near_simultaneous_rows=len(tight),near_simultaneous_unique_games=len({v[0] for v in tight}),latest_tight=score(earliest.values()),fixed_fresh=fixed(pairs),fixed_tight=fixed(tight),timing_capacity={'observed_h2h_capture_times':[x.isoformat() for x in actual_times],'number_of_calls':budget,'actual_ideal_cells':len(real),'actual_ideal_per_horizon':{h:sum(x[1]==h for x in real) for h in H},'greedy_replay_times':[x.isoformat() for x in sorted(chosen)],'greedy_ideal_cells':len(seen),'greedy_ideal_per_horizon':{h:sum(x[1]==h for x in seen) for h in H},'balanced_replay_times':[x.isoformat() for x in balanced],'balanced_ideal_cells':len(bc),'balanced_ideal_per_horizon':{h:sum(x[1]==h for x in bc) for h in H},'possible_cells':len(tips)*len(H),'note':'Retrospective timing capacity only; uses actual job completion times, assumes new fresh prices if captured; no hypothetical model or odds accuracy, no credits spent.'})
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('repo',type=Path);p.add_argument('day');p.add_argument('--out',type=Path);a=p.parse_args();r=inspect(a.repo,a.day);s=json.dumps(r,indent=2);print(s);a.out and a.out.write_text(s+'\n')
