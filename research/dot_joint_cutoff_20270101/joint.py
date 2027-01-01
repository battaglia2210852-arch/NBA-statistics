"""Read-only paired coverage audit. Forecast label is a conservative proxy,
not a verified feature cutoff or proof the predictor consumed a report."""
import argparse,gzip,json,sys,statistics,subprocess
from collections import defaultdict,Counter
from datetime import datetime
from pathlib import Path
H=(360,180,60,30)
def dt(s):return datetime.fromisoformat(s.replace('Z','+00:00'))
def mins(a,b):return (a-b).total_seconds()/60
def norm(a):return {'SA':'SAS','NO':'NOP','GS':'GSW','NY':'NYK','UTAH':'UTA','WSH':'WAS','BK':'BKN','PHO':'PHX'}.get(a,a)
def inwindow(tip,stamp,h):return h<=mins(tip,stamp)<=h+(60 if h>=180 else 30)
def tight(g):
    m=g['market']
    if g.get('comparison_status')!='fresh' or 'market_p' not in m:return False
    tip,cap,fo,ob=map(dt,(g['tipoff'],g['observed_at'],g['forecast_at'],m['observed_at']))
    return ob<=cap<tip and fo<=cap and abs(mins(fo,ob))<=10 and mins(cap,ob)<=10
def classify(rs,cutoff):
    # Latest available archived snapshot, not latest complete report selected with hindsight.
    known=[(g,o) for g,o in rs if dt(g['captured_at'])<=cutoff]
    if not known:return {'state':'no_prior_snapshot'}
    g,o=max(known,key=lambda x:dt(x[0]['captured_at']))
    t=dt(g['captured_at'])
    row={'snapshot_at':t.isoformat(),'snapshot_age_m':mins(cutoff,t)}
    if not all(o.get(k) for k in ('published_at','fetched_at')):return dict(row,state='missing_provenance')
    pub,fetched=dt(o['published_at']),dt(o['fetched_at'])
    if not pub<=fetched<=t<=cutoff:return dict(row,state='invalid_provenance')
    row.update(published_at=pub.isoformat(),report_age_m=mins(cutoff,pub),fetched_at=fetched.isoformat())
    states=[z['official_submission'] for z in g['teams']]
    if len(states)!=2 or states!=['submitted','submitted']:return dict(row,state='not_both_submitted',team_states=states)
    # Ten-minute capture threshold predeclared to mirror tight market tolerance.
    # Older observations may still be useful, but cannot be assumed current.
    return dict(row,state='fresh_prior_both' if row['snapshot_age_m']<=10 else 'older_prior_both')
def late_diagnostic(rs,cutoff,cap):
    # Compare explicitly listed official statuses only, no imputation of unlisted players.
    before=[(j,o) for j,o in rs if dt(j['captured_at'])<=cutoff]
    after=[(j,o) for j,o in rs if cutoff<dt(j['captured_at']) and 0<=mins(dt(j['captured_at']),cap)<=2]
    if not before or not after:return {}
    b,bo=max(before,key=lambda z:dt(z[0]['captured_at']))
    a,ao=min(after,key=lambda z:dt(z[0]['captured_at']))
    def statuses(g):
        return {(norm(t['team']),p['id']):p['official_status'] for t in g['teams'] for p in t['players'] if p.get('official_status') is not None}
    def valid(j,o):
        return all(o.get(k) for k in ('published_at','fetched_at')) and dt(o['published_at'])<=dt(o['fetched_at'])<=dt(j['captured_at']) and all(t['official_submission']=='submitted' for t in j['teams'])
    if not valid(b,bo) or not valid(a,ao):return {}
    old,new=statuses(b),statuses(a)
    changes=[{'team':k[0],'player_id':k[1],'before':old[k],'after':new[k]} for k in sorted(old.keys()&new.keys()) if old[k]!=new[k]]
    return {'post_report_published_at':ao['published_at'],'post_report_fetched_at':ao['fetched_at'],
        'different_report':bool(bo.get('sha256') and ao.get('sha256') and bo['sha256']!=ao['sha256']),
        'published_after_cutoff':dt(ao['published_at'])>cutoff,'explicit_status_changes':changes}

def examine(root,days):
    receipts=defaultdict(list); inj=defaultdict(list)
    for p in (root/'prematch_history/moneyline_sync').glob('*.json'):
        r=json.loads(p.read_text())
        if r['mode']=='live_capture' and r['nba_day'] in days:receipts[r['nba_day']].extend(r['games'])
    for p in (root/'prematch_history').glob('*.json.gz'):
        r=json.load(gzip.open(p)); o=r['sources'].get('official',{})
        for g in r['games']:
            if g.get('nba_day') in days and dt(g['captured_at'])<dt(g['tip']):inj[g['game_id']].append((g,o))
    out={}
    for day in days:
        games=defaultdict(list)
        for g in receipts[day]:games[g['espn_game_id']].append(g)
        scheduled=json.load(gzip.open(root/'previsioni'/f'{day}.json.gz'))['games']
        expected={(norm(g['h']),norm(g['a']),dt(g['t'])) for g in scheduled}
        seen={(norm(g['home']),norm(g['away']),dt(g['tipoff'])) for gs in games.values() for g in gs}
        assert seen==expected and len(games)==len(expected)
        result={}
        for h in H:
            n=0; n_tight=0; states=Counter(); details=[]
            for gid,gs in sorted(games.items()):
                eligible=[g for g in gs if inwindow(dt(g['tipoff']),dt(g['observed_at']),h)]
                if not eligible:continue
                n+=1; q=[g for g in eligible if tight(g)]
                if not q:continue
                n_tight+=1
                g=max(q,key=lambda g:dt(g['observed_at']))
                cutoff,tip,cap=map(dt,(g['forecast_at'],g['tipoff'],g['observed_at']))
                rs=[(j,o) for j,o in inj[gid] if dt(j['tip'])==tip and {norm(z['team']) for z in j['teams']}=={norm(g['home']),norm(g['away'])}]
                v=classify(rs,cutoff);states[v['state']]+=1
                # Audit near-in-time injury archive AFTER cutoff separately; never use as a feature.
                post=[j for j,o in rs if cutoff<dt(j['captured_at']) and 0<=mins(dt(j['captured_at']),cap)<=2]
                details.append(dict(game_id=gid,match=g['away']+' @ '+g['home'],forecast_label=cutoff.isoformat(),market_receipt=cap.isoformat(),
                    quote_observed=g['market']['observed_at'],nearby_post_cutoff_snapshot=bool(post),late_diagnostic=late_diagnostic(rs,cutoff,cap),**v))
            result[h]=dict(scheduled=len(expected),receipt_games=n,tight_games=n_tight,
                strict_fresh_injury=states['fresh_prior_both'],older_injury=states['older_prior_both'],states=dict(states),details=details)
        out[day]=result
    return out
def run(root,prior):
    sys.path.insert(0,str(prior));import audit,study
    days=['2026-12-29','2026-12-30','2026-12-31']
    scores={d:audit.inspect(root,d) for d in days}
    n=sum(v['latest_tight']['n'] for v in scores.values())
    combined={k:{m:sum(v['latest_tight'][k][m]*v['latest_tight']['n'] for v in scores.values())/n for m in ['accuracy','brier','logloss']} for k in ['model','market']}
    replays=study.run(root)['actual_receipts']
    return {'input_commit':subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True).strip(),
      'audit_commit':'7e8e3331e4de0f9fca817cbf8c31cf15c35907e2','scheduler_commit':'82b1f5079fd4da12d82b73fa56e3be23e81067a9',
      'audit':scores,'combined_latest_tight':dict(n=n,**combined),'replay':{d:replays[d] for d in days},'joint_coverage':examine(root,days)}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('repo',type=Path);p.add_argument('prior',type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args()
    a.out.write_text(json.dumps(run(a.repo,a.prior),indent=2)+'\n')
