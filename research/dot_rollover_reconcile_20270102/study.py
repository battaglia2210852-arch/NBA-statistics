"""Reproduce the observed recovery; no network. Prior audit/joint pinned in README."""
import argparse,json,sys,subprocess
from pathlib import Path
from collections import Counter
import math
def run(root,prior):
    sys.path.insert(0,str(prior))
    import audit,study as prior_study,joint
    days=['2026-12-29','2026-12-30','2026-12-31','2027-01-01']
    audits={d:audit.inspect(root,d) for d in days}
    n=sum(v['latest_tight']['n'] for v in audits.values())
    combined={k:{m:sum(v['latest_tight'][k][m]*v['latest_tight']['n'] for v in audits.values())/n for m in ['accuracy','brier','logloss']} for k in ('model','market')}
    quotes=json.loads((root/'quote.json').read_text())
    fix_cache={k:quotes[k] for k in ('t','rimasti','inizio','credit_month','month_probe_day')}
    fix_cache['slate_event_counts']=dict(Counter(k.split('|')[0] for k in quotes['storico'] if k.startswith('2027-01-')))
    replay=prior_study.run(root)['actual_receipts']['2027-01-01']
    return {'input_commit':subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True).strip(),
      'existing_fix_commit':'73efbf4e187222af8f2a76008d46985fa505db3c',
      'pre_fix_cache':{'remaining':7,'days':31,'daily_credits':7/31,'first_possible_date_without_new_balance':'2027-01-29'},
      'post_fix_cache':fix_cache,'audit_jan1':audits['2027-01-01'],'combined_latest_tight':dict(n=n,**combined),
      'joint_jan1':joint.examine(root,['2027-01-01'])['2027-01-01'],
      'rollover_day_replay':replay,'replay_note':'January 1 is disrupted by a budget lock and fix mid-slate; one-call frozen policies take earliest H1 seeding call, yielding 0 target cells. Do not mix it into prior scheduler validation as ordinary coverage.'}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('repo',type=Path);p.add_argument('prior',type=Path);p.add_argument('--out',required=True,type=Path)
    a=p.parse_args();a.out.write_text(json.dumps(run(a.repo,a.prior),indent=2)+'\n')
