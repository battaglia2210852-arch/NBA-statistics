"""Reproduce Dec30 frozen-policy replay and timestamped injury coverage.
Pass main snapshot directory and directory containing pinned prior research scripts.
No network, no calls, no score or injury imputation.
"""
import argparse,gzip,json,sys
from collections import Counter,defaultdict
from datetime import datetime
from pathlib import Path
def dt(s):return datetime.fromisoformat(s.replace('Z','+00:00'))

def injury_coverage(root,day):
    games=defaultdict(list);states=Counter()
    for f in sorted((root/'prematch_history').glob('*.json.gz')):
        x=json.load(gzip.open(f)); off=x['sources'].get('official',{})
        for g in x['games']:
            if g.get('nba_day')!=day or dt(g['captured_at'])>=dt(g['tip']):continue
            games[g['game_id']].append((g,off))
            states.update(z['official_submission'] for z in g['teams'])
    res={}
    for h in (360,180,60,30):
        counts=Counter(); eligible=0
        for gid,rs in games.items():
            rs=[(g,o) for g,o in rs if h<=(dt(g['tip'])-dt(g['captured_at'])).total_seconds()/60<=h+(60 if h>=180 else 30)]
            if not rs:continue
            g,o=max(rs,key=lambda z:dt(z[0]['captured_at']));eligible+=1
            counts.update(z['official_submission'] for z in g['teams'])
            timing=o.get('published_at') and o.get('fetched_at') and dt(o['published_at'])<=dt(o['fetched_at'])<=dt(g['captured_at'])
            if timing and len(g['teams'])==2 and all(z['official_submission']=='submitted' for z in g['teams']):
                counts['verified_both']+=1
        res[h]={'eligible_games':eligible,'both_submitted_with_provenance':counts.pop('verified_both',0),'team_states':dict(counts)}
    return {'game_count':len(games),'pregame_snapshot_rows':sum(map(len,games.values())),
            'team_states_repeated_rows':dict(states),'fixed_horizons':res,
            'note':'Availability only; not a same-time injury/market join or a test of predictive gains.'}

def run(root,prior):
    sys.path.insert(0,str(prior))
    import audit,study
    day29=audit.inspect(root,'2026-12-29');day30=audit.inspect(root,'2026-12-30')
    scores=[x['latest_tight'] for x in (day29,day30)]
    n=sum(x['n'] for x in scores)
    combined={k:{m:sum(x[k][m]*x['n'] for x in scores)/n for m in ('accuracy','brier','logloss')} for k in ('model','market')}
    replay=study.run(root)['actual_receipts']
    return {'input_commit':'09fa0a8c3b8a6b36ddf371f2298ebf2290590085',
            'frozen_policy_commit':'82b1f5079fd4da12d82b73fa56e3be23e81067a9',
            'audit_commit':'7e8e3331e4de0f9fca817cbf8c31cf15c35907e2',
            'latest_tight_29':scores[0], 'audit30':day30,
            'combined_latest_tight':{'n':n,**combined},
            'replay29':replay['2026-12-29'],'replay30':replay['2026-12-30'],
            'injury_availability30':injury_coverage(root,'2026-12-30')}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('repo',type=Path);p.add_argument('prior',type=Path);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();a.out.write_text(json.dumps(run(a.repo,a.prior),indent=2)+'\n')
