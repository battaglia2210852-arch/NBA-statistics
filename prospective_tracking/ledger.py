"""Immutable forecast receipts and prospective evaluation guard, research only.
Input forecasts must come from an external live pregame pipeline; do not score
historically reconstructed predictions as prospectively frozen.
"""
import argparse, hashlib, json, math
from datetime import datetime, timezone, timedelta
from pathlib import Path
import numpy as np
import pandas as pd

PROTOCOL='matched-absence-v1'
FREEZE=datetime(2026,12,27,tzinfo=timezone.utc)
MIN_ALL=300; MIN_SUPPORTED=100; MIN_WEEKS=8
def utc(v):
    d=datetime.fromisoformat(str(v).replace('Z','+00:00'))
    if d.tzinfo is None:raise ValueError('timezone required')
    return d.astimezone(timezone.utc)
def digest(b):return hashlib.sha256(b).hexdigest()
def canonical(x):return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def prob(p):
    p=float(p)
    if not math.isfinite(p) or not 0<p<1:raise ValueError('probability must be inside (0,1)')
    return p
def receipt(row,manifest,now):
    now=utc(now);tip=utc(row['tipoff']);report=utc(row['injury_report_at'])
    if now<FREEZE or tip<now+timedelta(minutes=30):raise ValueError('not prospective / too close to tipoff')
    if report>now or report<now-timedelta(hours=24):raise ValueError('future or stale injury report')
    if not manifest:raise ValueError('snapshot manifest missing')
    for m in manifest:
        # Use the actual observed completion time (not release metadata).
        if utc(m['completed_at'])>now:raise ValueError('future source snapshot')
        if not isinstance(m.get('sha256'),str) or len(m['sha256'])!=64:raise ValueError('snapshot hash missing')
    clean={k:row[k] for k in ['game_id','tipoff','injury_report_at','baseline_p','candidate_p','key_out','supported']}
    clean['baseline_p']=prob(row['baseline_p']);clean['candidate_p']=prob(row['candidate_p'])
    if not isinstance(clean['key_out'],bool) or not isinstance(clean['supported'],bool):raise ValueError('boolean statuses required')
    if clean['supported'] and not clean['key_out']:raise ValueError('support without reported key out')
    if not clean['supported'] and abs(clean['baseline_p']-clean['candidate_p'])>1e-10:raise ValueError('unsupported forecast must equal baseline')
    result={'protocol':PROTOCOL,'frozen_at':now.isoformat(),'source_manifest_sha256':digest(canonical(manifest)),'forecast':clean}
    result['receipt_sha256']=digest(canonical(result));return result
def validate(receipt_):
    r=dict(receipt_);h=r.pop('receipt_sha256')
    if digest(canonical(r))!=h:raise ValueError('receipt altered')
    if r['protocol']!=PROTOCOL:raise ValueError('protocol mismatch')
    z=r['forecast'];now=utc(r['frozen_at'])
    if now<FREEZE or now+timedelta(minutes=30)>utc(z['tipoff']) or utc(z['injury_report_at'])>now:raise ValueError('bad timing')
    return z
def loss(p,y):return -(y*np.log(p)+(1-y)*np.log1p(-p))
def summarize(q):
    if not len(q):return {'n':0}
    p=q.baseline_p.to_numpy();r=q.candidate_p.to_numpy();y=q.win.to_numpy();delta=loss(r,y)-loss(p,y)
    weeks=q.tipoff.dt.strftime('%G-%V').to_numpy()
    blocks=[delta[weeks==w] for w in np.unique(weeks)]
    rng=np.random.default_rng(42);ci=None
    if len(blocks)>=MIN_WEEKS:
        boot=[np.concatenate([blocks[i] for i in rng.integers(len(blocks),size=len(blocks))]).mean() for _ in range(1000)]
        ci=list(map(float,np.quantile(boot,[.025,.975])))
    result={'n':len(q),'weeks':len(blocks),'baseline_accuracy':float(np.mean((p>=.5)==y)),
        'candidate_accuracy':float(np.mean((r>=.5)==y)),
        'baseline_logloss':float(loss(p,y).mean()),'candidate_logloss':float(loss(r,y).mean()),
        'delta_logloss':float(delta.mean()),'ci95_week':ci}
    if q.market_p.notna().any():
        g=q[q.market_p.notna()];yy=g.win.to_numpy();bb=g.market_p.to_numpy();pp=g.candidate_p.to_numpy()
        result['market']={'n':len(g),'logloss':float(loss(bb,yy).mean()),'candidate_logloss':float(loss(pp,yy).mean())}
    return result
def score(receipts,outcomes):
    seen=set();rows=[];out={str(x['game_id']):x for x in outcomes}
    if len(out)!=len(outcomes):raise ValueError('duplicate results')
    for r in receipts:
        z=validate(r);g=str(z['game_id'])
        if g in seen:raise ValueError('duplicate forecast game; no cherry-picking')
        seen.add(g);res=out.get(g)
        if res is None:continue
        tip=utc(z['tipoff'])
        if utc(res['observed_at'])<=tip:raise ValueError('result precedes tipoff')
        if res.get('home_win') not in [0,1]:raise ValueError('invalid result')
        market=None
        if res.get('market_p') is not None:
            price_at=utc(res['market_at'])
            if tip-timedelta(minutes=15)<=price_at<=tip:market=prob(res['market_p'])
        rows.append(dict(tipoff=pd.Timestamp(tip),baseline_p=prob(z['baseline_p']),candidate_p=prob(z['candidate_p']),win=int(res['home_win']),key_out=z['key_out'],supported=z['supported'],market_p=market))
    q=pd.DataFrame(rows)
    if q.empty:return {'status':'no completed prospective receipts','n':0}
    a=summarize(q);b=summarize(q[q.supported]);k=summarize(q[q.key_out])
    # Deliberately strict: no deployment unless independent support is adequate,
    # supported improvement is statistically reliable and overall doesn't degrade.
    ready=(a['n']>=MIN_ALL and b['n']>=MIN_SUPPORTED and b.get('ci95_week') is not None and b['ci95_week'][1]<0 and a['delta_logloss']<=0 and b['candidate_accuracy']>=b['baseline_accuracy']-.02)
    return {'status':'candidate eligible for independent review' if ready else 'hold research only','all':a,'key_out':k,'supported':b,'unresolved':len(receipts)-len(q)}
def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='cmd',required=True)
    f=sub.add_parser('freeze');f.add_argument('--forecasts',type=Path,required=True);f.add_argument('--manifest',type=Path,required=True);f.add_argument('--out',type=Path,required=True)
    s=sub.add_parser('score');s.add_argument('--receipts',type=Path,required=True);s.add_argument('--outcomes',type=Path,required=True);s.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if a.cmd=='freeze':
        rows=json.loads(a.forecasts.read_text());manifest=json.loads(a.manifest.read_text())
        now=datetime.now(timezone.utc)
        if len(set(str(row['game_id']) for row in rows))!=len(rows):raise ValueError('duplicate forecast game')
        result=[receipt(row,manifest,now) for row in rows]
    else:result=score(json.loads(a.receipts.read_text()),json.loads(a.outcomes.read_text()))
    a.out.parent.mkdir(parents=True,exist_ok=True)
    # refuse overwriting an archived record; GitHub workflow artifact/actual UTC
    # supplies independent timestamp, local files alone are not proof.
    with a.out.open('x') as out:json.dump(result,out,indent=2,allow_nan=False)
    print(json.dumps(result,allow_nan=False))
if __name__=='__main__':main()
