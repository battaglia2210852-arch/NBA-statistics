"""Score immutable H1 receipt only after exact game ID final and verified boxscore."""
from pathlib import Path
import argparse,json,math
from datetime import datetime,timezone
import pandas as pd
def evaluate(receipt,schedule,events,logs):
    results=[];pending=[];invalid=[]
    for r in receipt['games']:
        gid=str(r['game_id']);s=schedule[schedule.game_id.astype(str)==gid]
        if len(s)!=1:invalid.append({'game_id':gid,'error':'schedule identity'});continue
        s=s.iloc[0]
        if s.status!='final':pending.append(gid);continue
        if pd.Timestamp(s.start_time)!=pd.Timestamp(r['tip']):invalid.append({'game_id':gid,'error':'changed tip'});continue
        e=events[events.game_id.astype(str)==gid];l=logs[logs.game_id.astype(str)==gid]
        ids={str(s.home_team_id),str(s.away_team_id)}
        if e.empty or not e.matches_box_score.all() or len(l)!=2 or set(l.team_id.astype(str))!=ids or not {1,2}<=set(e.period):
            invalid.append({'game_id':gid,'error':'unverified or missing final source'});continue
        totals=e.groupby(e.team_id.astype(str)).pts.sum();scores={str(x.team_id):int(x.pts) for x in l.itertuples(index=False)}
        if any(int(totals.get(t,-1))!=scores[t] for t in ids):
            invalid.append({'game_id':gid,'error':'final score mismatch'});continue
        half=e[e.period<=2];actual=int(half.pts.sum())
        results.append({'game_id':gid,'game':r['game'],'actual':actual,'baseline':r['baseline_mu'],'candidate':r['candidate_mu'],'supported':r['supported']})
    def score(a):
        if not a:return {'n':0}
        x=[abs(r['baseline']-r['actual']) for r in a];y=[abs(r['candidate']-r['actual']) for r in a]
        return {'n':len(a),'baseline_mae':sum(x)/len(x),'candidate_mae':sum(y)/len(y),'difference':(sum(y)-sum(x))/len(x)}
    return {'receipt_created_at':receipt['created_at'],'scored_at':datetime.now(timezone.utc).isoformat(),'results':results,'pending':pending,'invalid':invalid,'all':score(results),'supported':score([r for r in results if r['supported']])}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--receipt',default='live_receipt.json');p.add_argument('--path',default='.');args=p.parse_args();d=Path(args.path)
    r=evaluate(json.loads(Path(args.receipt).read_text()),pd.read_parquet(d/'schedule_2027.parquet'),pd.read_parquet(d/'game_events_2027.parquet'),pd.read_parquet(d/'team_game_logs_2027.parquet'))
    print(json.dumps(r,indent=2))
