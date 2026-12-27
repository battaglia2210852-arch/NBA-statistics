"""Research extraction: use the feed's reconstructed possession IDs, not shot counts.
Confirm final and half scores against official schedule line scores, exclude conflicts.
"""
import argparse,json,re
from pathlib import Path
import numpy as np
import pandas as pd

COLS=['game_id','game_date','season_type','period_number','possession_number','offense_team_id','team_id','home_team_id','away_team_id','home_team_abbrev','away_team_abbrev','home_score','away_score','game_play_number','type_text','is_field_goal','is_made_shot','is_free_throw','is_turnover','is_offensive_rebound','is_deadball_rebound','is_technical','score_value','points_attempted','clock_display_value','order_index']

def lines(value):
    out=[float(x) for x in re.findall(r"['\"]value['\"]\s*:\s*(\d+(?:\.\d+)?)",str(value))]
    return [int(x) for x in out] if len(out)>=4 and all(x.is_integer() for x in out) else []

def truth(x):
    return str(x).lower()=='true'

def extract(pbp,schedule,season,through):
    sched=pd.read_csv(schedule,low_memory=False)
    sched=sched[(sched.season_type==2)&(sched.status_type_completed.map(truth))&(sched.game_date<=through)].drop_duplicates('game_id').set_index('game_id')
    df=pd.read_csv(pbp,usecols=COLS,low_memory=False)
    df=df[(df.season_type==2)&(df.game_date<=through)&(df.game_id.isin(sched.index))]
    out=[]; errors={}; quality=[]
    for gid,g in df.groupby('game_id',sort=False):
        sc=sched.loc[gid]
        def fail(reason):
            errors[reason]=errors.get(reason,0)+1
        g=g.sort_values(['period_number','order_index','game_play_number'],kind='stable')
        teams=[int(sc.away_id),int(sc.home_id)]
        if len(set(teams))!=2 or set(g.home_team_id.dropna().unique())!={teams[1]} or set(g.away_team_id.dropna().unique())!={teams[0]}:
            fail('team_mismatch');continue
        qq=[lines(sc.away_linescores),lines(sc.home_linescores)]
        if any(len(q)<4 for q in qq) or sum(qq[0])!=int(sc.away_score) or sum(qq[1])!=int(sc.home_score):
            fail('bad_schedule_scores');continue
        last=g.iloc[-1]
        if (last.away_score,last.home_score)!=(sc.away_score,sc.home_score):
            fail('final_score_mismatch');continue
        q=g[g.period_number.isin([1,2])]
        ends=q[q.type_text.eq('End Period')]
        if set(ends.period_number)!= {1,2}:
            fail('missing_period_end');continue
        last2=ends[ends.period_number==2].iloc[-1]
        if (last2.away_score,last2.home_score)!=(sum(qq[0][:2]),sum(qq[1][:2])):
            fail('half_score_mismatch');continue
        x=q.dropna(subset=['possession_number','offense_team_id'])
        if x.empty or not x.offense_team_id.isin(teams).all():
            fail('missing_or_invalid_possession');continue
        if x.groupby(['period_number','possession_number']).offense_team_id.nunique().max()!=1:
            fail('conflicting_possession_owner');continue
        # A possession key is per game, period and feed ID; the owner is explicit.
        # Count also final possessions closed at the horn, not just scoring actions.
        counts=x.groupby(['period_number','offense_team_id']).possession_number.nunique().unstack(fill_value=0).reindex(index=[1,2],columns=teams,fill_value=0)
        poss=counts.sum().tolist()
        if not (all(35<=p<=65 for p in poss) and abs(poss[0]-poss[1])<=4 and all(abs(a-b)<=3 for a,b in counts.values)):
            fail('implausible_possession_balance');continue
        feats=[]
        for i,t in enumerate(teams):
            y=q[q.team_id==t]
            fg=y.is_field_goal.map(truth); made=y.is_made_shot.map(truth); ft=y.is_free_throw.map(truth)
            tov=y.is_turnover.map(truth); orb=y.is_offensive_rebound.map(truth)&~y.is_deadball_rebound.map(truth)
            fga=int(fg.sum()); fta=int(ft.sum()); to=int(tov.sum()); ore=int(orb.sum())
            proxy=fga+.44*fta+to-ore
            # The standard box-score approximation differs from the event count,
            # particularly around technical FTs, deadballs and end periods.
            if abs(proxy-poss[i])>12:
                break
            feats.append({'team':str(sc.away_abbreviation if i==0 else sc.home_abbreviation),'pts':sum(qq[i][:2]),'q1':qq[i][0],'q2':qq[i][1],'poss':int(poss[i]),'fga':fga,'fta':fta,'to':to,'oreb':ore,'three':int((fg&(y.points_attempted==3)).sum()),'made':int((fg&made).sum()),'made3':int((fg&made&(y.points_attempted==3)).sum()),'proxy':round(proxy,2)})
        if len(feats)!=2:
            fail('proxy_large_discrepancy');continue
        quality.append(abs(poss[0]-poss[1]))
        out.append({'id':str(gid),'date':str(sc.game_date),'season':int(season),'away':feats[0],'home':feats[1]})
    rep={'season':season,'schedule_final':len(sched),'pbp_games':int(df.game_id.nunique()),'accepted':len(out),'rejected':errors,'possession_gap_mean':float(np.mean(quality)) if quality else None}
    return sorted(out,key=lambda r:(r['date'],r['id'])),rep

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seasons',type=int,nargs='+',default=[2025,2026,2027]);p.add_argument('--through',default='2026-12-26');p.add_argument('--dir',default='.');p.add_argument('--out',default='h1_possessions.json');a=p.parse_args()
    result=[];reports=[]
    for y in a.seasons:
        d=Path(a.dir);games,rep=extract(d/f'pbp{y}.csv',d/f'schedule{y}.csv',y,a.through)
        print(json.dumps(rep),flush=True);result+=games;reports.append(rep)
    Path(a.out).write_text(json.dumps({'games':result,'quality':reports},separators=(',',':')))
