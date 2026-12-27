"""Live shadow adapter; does not touch production predictions, site or odds.
New protocol uses actual published baseline, not historical research I."""
from pathlib import Path
from datetime import datetime, timezone, timedelta
from zoneinfo import ZoneInfo
from collections import Counter, defaultdict
import argparse, gzip, hashlib, json, math, os, re, urllib.request, subprocess
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.optimize import minimize
from prospective_tracking import ledger
from prospective_tracking import live_history as lh
from adjusted_tracking import study as adj
from tracking_research import snapshot
from tracking_research import study as tr
from experiments.player_points_return import team_key

LIVE_PROTOCOL='production-matched-absence-v1'
MIN_TRAIN=80; MIN_TRAIN_SUPPORTED=10; ALPHA=100.
ROME=ZoneInfo('Europe/Rome')
SRC='https://basketball-data.billmill.org/nba/stats/{name}/season=2027/data.parquet'
ledger.PROTOCOL=LIVE_PROTOCOL
def now_utc():return datetime.now(timezone.utc)
def read_json(p):return json.loads(Path(p).read_text())
def write_json(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x') as out:json.dump(x,out,sort_keys=True,allow_nan=False,indent=2)
def fetch(name,cache):
    uri=SRC.format(name=name);at=now_utc()
    with urllib.request.urlopen(uri,timeout=100) as r:b=r.read()
    if not b.startswith(b'PAR1') or not b.endswith(b'PAR1'):raise ValueError(f'not parquet: {name}')
    cache.mkdir(parents=True,exist_ok=True);p=cache/f'{name}.parquet';p.write_bytes(b);q=pd.read_parquet(p)
    if q.empty:raise ValueError(f'empty source: {name}')
    return q,dict(dataset=name,url=uri,retrieved_at=at.isoformat(),completed_at=now_utc().isoformat(),sha256=hashlib.sha256(b).hexdigest(),rows=len(q))
def latest_paths(root,name):
    return sorted(root.glob(f'runs/*/{name}'))
def load_history(root,out,cache,sources,manifests,now,tracking_dir):
    # Reuse a completed historic-feature build for <=20h; preserve every distinct version.
    for p in reversed(latest_paths(root,'history_manifest.json')):
        m=read_json(p)
        if now-ledger.utc(m['completed_at'])>timedelta(hours=20):break
        f=p.parent/'absence_matches.csv.gz'
        if f.is_file() and ledger.digest(f.read_bytes())==m['absence_sha256']:
            return pd.read_csv(f,dtype={'pid':str,'game_id':str}),m
    aux={}
    for name in ['game_events','game_rotations']:
        q,m=fetch(name,cache);aux[name]=q;manifests.append(m)
    sm=read_json(tracking_dir/'manifest.json')
    for m in sm:
        f=tracking_dir/m['file']
        if not f.is_file() or ledger.digest(f.read_bytes())!=m['sha256']:raise ValueError('daily tracking artifact checksum mismatch')
        if ledger.utc(m['completed_at'])>now or now-ledger.utc(m['completed_at'])>timedelta(hours=36):raise ValueError('daily tracking artifact stale or future')
    manifests.extend(sm)
    raw=pd.read_parquet(tracking_dir/snapshot.ASSETS['shots'][1])
    a,t,audit=lh.history(sources['schedule'],sources['team_seasons'],raw,aux['game_events'],aux['game_rotations'],sources['team_game_logs'],sources['injury_report'],pd.Timestamp(now))
    if a.empty:raise ValueError('no absence history')
    # Deterministic gzip so unchanged content does not create fictitious versions.
    f=out/'absence_matches.csv.gz';a.to_csv(f,index=False,compression={'method':'gzip','mtime':0})
    t.to_csv(out/'team_game_tracking.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    m=dict(completed_at=now_utc().isoformat(),absence_sha256=ledger.digest(f.read_bytes()),sources=manifests.copy(),audit=audit,rows=len(a))
    write_json(out/'history_manifest.json',m)
    # Persist per-game observation receipts for the underlying tracking snapshots.
    (out/'game_receipts.json').write_bytes((tracking_dir/'game_receipts.json').read_bytes())
    print('HISTORY',json.dumps({'rows':len(a),'audit':audit},default=str),flush=True)
    return a,m
def read_forecasts(production,now):
    rows=[];skips=Counter()
    for delta in [-1,0,1]:
        day=(now.astimezone(ROME).date()+timedelta(days=delta)).isoformat()
        f=production/'previsioni'/f'{day}.json.gz'
        if not f.exists():continue
        x=json.load(gzip.open(f));stamp=re.fullmatch(r'(\d{2})/(\d{2}) alle (\d{2}):(\d{2})',str(x.get('agg','')))
        if not stamp or x.get('giorno')!=day:skips['bad_file_timestamp']+=1;continue
        try:
            d,m,h,mi=map(int,stamp.groups());y=int(day[:4]);dt=datetime(y,m,d,h,mi,tzinfo=ROME).astimezone(timezone.utc)
            if dt>now or now-dt>timedelta(hours=24):skips['forecast_stale_or_future']+=1;continue
        except ValueError:skips['bad_file_timestamp']+=1;continue
        for g in x.get('games',[]):
            try:
                tip=ledger.utc(g['t']);p=ledger.prob(g['ph'])
                if tip<now+timedelta(minutes=30) or tip>now+timedelta(hours=30):continue
                rows.append(dict(home=team_key(g['h']),away=team_key(g['a']),tipoff=tip,baseline_p=p,forecast_at=dt.isoformat(),
                    market_key=f'{day}|{g["a"]} @ {g["h"]}',forecast_file=str(f.relative_to(production)),forecast_sha256=ledger.digest(f.read_bytes())))
            except (KeyError,ValueError,TypeError):skips['bad_prediction']+=1
    return rows,dict(skips)
def match_game(row,sched):
    q=sched[(sched.home==row['home'])&(sched.away==row['away'])&(sched.tipoff==pd.Timestamp(row['tipoff']))&(sched.status=='scheduled')]
    return q.iloc[0] if len(q)==1 else None
def latest_receipts(root):
    records={}
    for p in latest_paths(root,'receipts.json'):
        for r in read_json(p):
            z=ledger.validate(r);g=str(z['game_id'])
            old=records.get(g)
            if old is None or ledger.utc(r['frozen_at'])>ledger.utc(old['frozen_at']):records[g]=r
    return records
def saved_outcomes(root):
    ans={}
    for p in latest_paths(root,'outcomes.json'):
        for r in read_json(p):ans[str(r['game_id'])]=r
    return ans
def closing_market(quote,production,r,tip):
    """Match exact event and start time, use last paired pre-tip price per book,
    then median no-vig market. Never infer a closing quote from stale data."""
    key=r['live']['market_key'];book=quote.get('storico',{}).get(key,{})
    event=book.get('id');pairs=defaultdict(dict)
    if event:
        for day in {tip.date(),(tip-timedelta(days=1)).date()}:
            for f in (production/'odds_history'/day.isoformat()).glob('*.jsonl'):
                try:
                    for line in f.read_text().splitlines():
                        z=json.loads(line)
                        if z.get('event_id')!=event or z.get('market')!='h2h':continue
                        at=ledger.utc(z['observed_at']);start=ledger.utc(z['commence_time'])
                        if start!=tip or not tip-timedelta(minutes=15)<=at<=tip:continue
                        price=float(z['price'])
                        if not math.isfinite(price) or price<=1:continue
                        if z.get('source_updated_at') and ledger.utc(z['source_updated_at'])>at:continue
                        selection=z['selection'];side='h' if selection==z['home'] else ('a' if selection==z['away'] else None)
                        if side:pairs[(str(z['bookmaker']),at)][side]=price
                except (OSError,ValueError,TypeError,KeyError):continue
    perbook={}
    for (name,at),v in pairs.items():
        if set(v)!= {'h','a'}:continue
        if name not in perbook or at>perbook[name][0]:
            perbook[name]=(at,(1/v['h'])/(1/v['h']+1/v['a']))
    if perbook:
        return dict(market_p=float(np.median([v[1] for v in perbook.values()])),market_at=max(v[0] for v in perbook.values()).isoformat(),
                    market_book_count=len(perbook),market_source='timestamped odds history')
    try:
        at=ledger.utc(book['t']);qh=float(book['qh']);qa=float(book['qa'])
        if tip-timedelta(minutes=15)<=at<=tip and qh>1 and qa>1 and math.isfinite(qh+qa):
            return dict(market_p=(1/qh)/(1/qh+1/qa),market_at=at.isoformat(),book=book.get('b'),market_book_count=1,market_source='timestamped quote summary')
    except (KeyError,ValueError,TypeError):pass
    return {}

def collect_outcomes(receipts,old,sched,logs,quote,observed,production):
    l=logs.copy();l['game_id']=tr.gid_col(l.game_id);l['tid']=tr.id_col(l.team_id)
    by={g:q for g,q in l.groupby('game_id')}
    sch=sched.set_index('game_id');new=[]
    for g,r in receipts.items():
        if g in old or g not in sch.index or g not in by:continue
        z=r['forecast'];s=sch.loc[g];q=by[g];tip=ledger.utc(z['tipoff'])
        if s.status!='final' or s.tipoff!=pd.Timestamp(tip) or observed<=tip:continue
        h=q[q.tid==str(s.home_team_id)];a=q[q.tid==str(s.away_team_id)]
        if len(h)!=1 or len(a)!=1:continue
        hp=float(h.pts.iloc[0]);ap=float(a.pts.iloc[0])
        if not np.isfinite([hp,ap]).all() or hp==ap or min(hp,ap)<=0:continue
        res=dict(game_id=g,observed_at=observed.isoformat(),home_win=int(hp>ap),home_pts=hp,away_pts=ap,receipt_sha256=r['receipt_sha256'])
        res.update(closing_market(quote,production,r,tip))
        new.append(res)
    return new
def fit_shadow(receipts,outcomes,now):
    x=[];y=[];off=[];supported=0
    for g,r in receipts.items():
        z=r['forecast'];o=outcomes.get(g)
        if o is None or ledger.utc(o['observed_at'])>now or ledger.utc(z['tipoff'])>=now:continue
        if o.get('receipt_sha256')!=r['receipt_sha256']:continue
        v=r['live'];x.append([v['h_feature']-v['a_feature'],v['h_feature']+v['a_feature']]);y.append(o['home_win']);off.append(logit(z['baseline_p']));supported+=int(v['feature_supported'])
    if len(x)<MIN_TRAIN or supported<MIN_TRAIN_SUPPORTED:return None,{'n':len(x),'feature_supported':supported}
    x=np.array(x,float);y=np.array(y,float);off=np.array(off,float);sd=np.maximum(1.,x.std(axis=0));x=x/sd
    def fun(b):
        v=off+x@b
        return float(np.sum(np.logaddexp(0,v)-y*v)+.5*ALPHA*b@b),x.T@(expit(v)-y)+ALPHA*b
    sol=minimize(fun,np.zeros(2),jac=True,method='L-BFGS-B')
    if not sol.success:raise ValueError('shadow fit did not converge')
    return (sol.x,sd),{'n':len(x),'feature_supported':supported}
def feature(history,team,pid,coach,at):
    q=history[(history.team==team)&(history.pid.astype(str)==str(pid))&(history.coach==coach)&(history['mode']=='tier')&(history.reference=='on')&(history.n>0)].copy()
    q['date']=pd.to_datetime(q.date).dt.normalize()
    # Only observations from earlier days with known availability at freeze time.
    q=q[q.date<=pd.Timestamp(at.astimezone(ZoneInfo('America/New_York')).date())-pd.Timedelta(days=2)].sort_values('date').tail(30)
    return adj.feature_value(list(zip(q.n,q.sum_delta)))
def candidate_probability(p,model,h,a,support):
    if model is None or not support:return p,False
    coef,sd=model;change=float(np.clip(np.array([h-a,h+a])@ (coef/sd),-.10,.10))
    return float(expit(logit(p)+change)),True
def run(production,root,out,cache,tracking_dir):
    out.mkdir(parents=True,exist_ok=False);now=now_utc();sources={};manifests=[]
    for name in ['schedule','team_seasons','injury_report','team_game_logs','player_game_logs']:
        sources[name],m=fetch(name,cache);manifests.append(m)
    sched,tm=lh.schedule_table(sources['schedule'],sources['team_seasons'])
    hist,hm=load_history(root,out,cache,sources,manifests,now,tracking_dir)
    # Retain exact history provenance even when reusing an earlier archived version.
    manifests.append({'dataset':'derived_absence_history','completed_at':hm['completed_at'],'sha256':hm['absence_sha256']})
    observed=now_utc();reports=lh.report_map(sources['injury_report'],sched,pd.Timestamp(observed))
    roles=lh.key_roles(sched,sources['player_game_logs'],pd.Timestamp(observed))
    quote=read_json(production/'quote.json') if (production/'quote.json').exists() else {}
    receipts=latest_receipts(root);outcomes=saved_outcomes(root)
    newout=collect_outcomes(receipts,outcomes,sched,sources['team_game_logs'],quote,observed,production)
    for o in newout:outcomes[o['game_id']]=o
    model,fit=fit_shadow(receipts,outcomes,observed)
    rows,skips=read_forecasts(production,observed);audit=Counter(skips);fresh=[];obs=[];seen=set()
    prod_sha=subprocess.check_output(['git','-C',str(production),'rev-parse','HEAD'],text=True).strip()
    for row in rows:
        s=match_game(row,sched)
        if s is None:audit['schedule_unmatched']+=1;continue
        gid=str(s.game_id)
        if gid in seen:audit['duplicate_live_game']+=1;continue
        seen.add(gid);a=reports.get(gid)
        m={'game_id':gid,**{k:v.isoformat() if isinstance(v,datetime) else v for k,v in row.items()},'observed_at':observed.isoformat()}
        if a is None:
            audit['report_missing']+=1;m['skip']='official report missing';obs.append(m);continue
        report_at=a.report_time.max().to_pydatetime()
        if observed-report_at>timedelta(hours=24):
            audit['report_stale']+=1;m['skip']='official report stale';obs.append(m);continue
        values=[];total_supported=0;key_out=False;key_info=[];coverage=[]
        for side,team,tid in [('h',s.home,str(s.home_team_id)),('a',s.away,str(s.away_team_id))]:
            coach=tr.tac.segment(2027,team,pd.Timestamp(s.date))[2]
            ar=a[a.tid==tid];coverage.append(bool(len(ar)))
            keys=set(roles.get(tid,[]))
            # Fixed pilot list from prior study; official player/team row proves roster identity.
            if team in tr.PILOTS:keys.add(tr.PILOTS[team][0])
            abs_ids=set(ar.loc[ar.status.str.lower().eq('out'),'pid'])&keys
            if abs_ids:key_out=True
            value=0.
            for pid in sorted(abs_ids):
                f,n=feature(hist,team,pid,coach,observed);value+=f;total_supported+=int(n>0)
                key_info.append({'team':team,'player_id':pid,'coach':coach,'matched_absence_games':int(n),'feature':f})
            values.append(value)
        # A team absent from the source report may not have submitted yet.
        # Keep the observation, but no adjustment or training signal until complete.
        raw_values=list(values);fs=bool(total_supported>0 and all(coverage))
        if not fs:values=[0.,0.]
        candidate,supported=candidate_probability(row['baseline_p'],model,*values,fs)
        meta={'production_commit':prod_sha,'forecast_file':row['forecast_file'],'forecast_sha256':row['forecast_sha256'],'forecast_at':row['forecast_at'],
              'home':row['home'],'away':row['away'],'market_key':row['market_key'],'report_team_coverage':coverage,'key_players_out':key_info,
              'h_feature':values[0],'a_feature':values[1],'raw_features':raw_values,'feature_supported':fs,'fit':fit}
        fr={'game_id':gid,'tipoff':row['tipoff'].isoformat(),'injury_report_at':report_at.isoformat(),
            'baseline_p':row['baseline_p'],'candidate_p':candidate,'key_out':bool(key_out),'supported':supported}
        try:r=ledger.receipt(fr,manifests,observed)
        except ValueError as ex:audit['receipt_rejected']+=1;m['skip']=str(ex);obs.append(m);continue
        r.pop('receipt_sha256');r['live']=meta;r['receipt_sha256']=ledger.digest(ledger.canonical(r))
        fresh.append(r);audit['frozen']+=1;audit['key_out']+=int(key_out);audit['feature_supported']+=int(fs);audit['adjusted']+=int(supported);audit['partial_report']+=int(not all(coverage))
        obs.append({**m,'receipt_sha256':r['receipt_sha256']})
    # Deterministic latest snapshot per game as fixed before seeing result.
    for r in fresh:receipts[r['forecast']['game_id']]=r
    # Results refer only to the same frozen receipt; exclude any rescheduled games.
    final_receipts=[r for g,r in receipts.items() if g not in outcomes or outcomes[g].get('receipt_sha256')==r['receipt_sha256']]
    score=ledger.score(final_receipts,list(outcomes.values()))
    write_json(out/'receipts.json',fresh);write_json(out/'observations.json',obs);write_json(out/'outcomes.json',newout)
    write_json(out/'sources.json',manifests);write_json(out/'report.json',dict(protocol=LIVE_PROTOCOL,observed_at=observed.isoformat(),production_commit=prod_sha,
        audit=dict(audit),train=fit,total_receipts=len(receipts),new_outcomes=len(newout),score=score,history_audit=hm['audit']))
    print('LIVE_REPORT',json.dumps(read_json(out/'report.json')),flush=True)
def main():
    p=argparse.ArgumentParser();p.add_argument('--production',type=Path,required=True);p.add_argument('--archive',type=Path,required=True);p.add_argument('--run-id',required=True);p.add_argument('--cache',type=Path,required=True);p.add_argument('--tracking',type=Path,required=True);a=p.parse_args()
    if not re.fullmatch(r'[0-9]+-[0-9]+',a.run_id):raise ValueError('invalid run id')
    # Date+run id immutable; each receipt is actually observed before the game.
    out=a.archive/'runs'/f'{now_utc().strftime("%Y%m%dT%H%M%SZ")}-{a.run_id}'
    run(a.production,a.archive,out,a.cache,a.tracking)
if __name__=='__main__':main()
