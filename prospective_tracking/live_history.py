"""Recompute confirmed-absence history from current public numerical tracking."""
from collections import defaultdict, Counter
from datetime import timedelta
from pathlib import Path
import numpy as np
import pandas as pd
from adjusted_tracking import study as adj
from tracking_research import study as tr
from execution_impact.study import presence
from experiments.player_points_return import team_key
from key_impact.study import role_score

def schedule_table(s, teams):
    m={str(z.team_id):team_key(z.nba_abbrev) for z in teams[teams.is_nba==True].itertuples(index=False)}
    q=s.copy();q['game_id']=tr.gid_col(q.game_id);q['tipoff']=pd.to_datetime(q.start_time,utc=True,errors='coerce')
    q['home']=tr.id_col(q.home_team_id).map(m);q['away']=tr.id_col(q.away_team_id).map(m)
    q['date']=pd.to_datetime(q.game_date).dt.normalize()
    q=q[(q.game_type=='regular_season')&q.home.notna()&q.away.notna()&q.tipoff.notna()&~q.neutral_site.fillna(True)]
    if q.game_id.duplicated().any():raise ValueError('duplicate NBA schedule ID')
    return q,m

def report_map(injury,sched,now,pre_minutes=30):
    """Publication and retrieval must both precede forecast. Use latest full report per game."""
    r=injury.copy();r['game_id']=tr.gid_col(r.game_id);r['pid']=tr.id_col(r.player_id);r['tid']=tr.id_col(r.team_id)
    r['report_time']=pd.to_datetime(r.report_time,utc=True,errors='coerce')
    r=r.merge(sched[['game_id','tipoff']],on='game_id',validate='many_to_one')
    r=r[r.report_time.notna()&(r.report_time<=now)&(r.report_time<=r.tipoff-pd.Timedelta(minutes=pre_minutes))]
    r=r[r.report_time==r.groupby('game_id').report_time.transform('max')]
    return {str(g):q for g,q in r.groupby('game_id',sort=False)}

def make_prior(sched,pbp,rot,logs,reports,tm):
    """Require verified rotations and PBP FGA count vs official team logs."""
    p=pbp.copy();p['game_id']=tr.gid_col(p.game_id);p['tid']=tr.id_col(p.team_id);p['shooter']=tr.id_col(p.person_id)
    p=p[(p.is_field_goal==True)&p.action_type.isin(['Made Shot','Missed Shot'])&p.shot_value.isin([2,3])&p.time.notna()&p.shooter.str.fullmatch(r'\d+')]
    p=p[((p.action_type=='Made Shot')&(p.pts==p.shot_value))|((p.action_type=='Missed Shot')&(p.pts==0))]
    ge={(g,t):q for (g,t),q in p.groupby(['game_id','tid'],sort=False)}
    r=rot.copy();r['game_id']=tr.gid_col(r.game_id);r['tid']=tr.id_col(r.team_id);r['pid']=tr.id_col(r.player_id)
    valid=r.groupby('game_id').matches_box_score.agg(lambda x:bool(len(x) and x.notna().all() and (x==True).all()))
    rs=defaultdict(dict)
    for (g,t,pid),q in r.groupby(['game_id','tid','pid'],sort=False):
        v=q[['in_time','out_time']].to_numpy(float);v=v[v[:,1]>v[:,0]]
        if len(v):rs[(g,t)][pid]=v
    l=logs.copy();l['game_id']=tr.gid_col(l.game_id);l['tid']=tr.id_col(l.team_id)
    f={(g,t):float(q.fga.iloc[0]) for (g,t),q in l.groupby(['game_id','tid']) if len(q)==1}
    trows=[];prior=[];audit=Counter()
    for z in sched.itertuples(index=False):
        game=z.game_id
        if not valid.get(game,False):audit['rotation_invalid']+=1;continue
        side_list=[('h',z.home,z.away,str(z.home_team_id)),('a',z.away,z.home,str(z.away_team_id))]
        if any((game,tid) not in ge or len(ge[(game,tid)])!=f.get((game,tid),-1) or not set(ge[(game,tid)].shooter)<=set(rs[(game,tid)]) for _,_,_,tid in side_list):
            audit['fga_or_roster_mismatch']+=1;continue
        for side,team,opp,tid in side_list:
            k=(game,tid);a=ge[k];roster=rs[k];q=reports.get(game)
            explicit=set(q.loc[(q.tid==tid)&q.status.str.lower().eq('out'),'pid']) if q is not None else set()
            trows.append(dict(game_id=game,nba_game=game,date=z.date,season=2027,team=team,opponent=opp,side=side,coach=tr.tac.segment(2027,team,z.date)[2]))
            for pid in set(roster)|explicit:
                own=a.shooter.eq(pid).to_numpy();keep=~own
                if pid in roster:
                    st=roster[pid];on,off,_=presence(a.time.to_numpy(),st[:,0],st[:,1])
                    if (own&off).any():continue
                    counts=[int((keep&on).sum()),int((keep&off).sum()),0]
                elif pid in explicit and not own.any():counts=[0,0,int(keep.sum())]
                else:continue
                if sum(counts):prior.append(dict(game_id=game,team=team,pid=pid,v0=counts[0],v4=counts[1],v8=counts[2]))
        audit['games_qualified']+=1
    return pd.DataFrame(trows),pd.DataFrame(prior),dict(audit)

def history(sched,teams,shots,pbp,rot,logs,injury,now):
    s,tm=schedule_table(sched,teams);s=s[(s.status=='final')&(s.tipoff<now-pd.Timedelta(days=2))]
    r=report_map(injury,s,now)
    shot,_=tr.clean(shots)
    s=s[s.game_id.isin(shot.nba_game)]
    t,prior,audit=make_prior(s,pbp,rot,logs,r,tm)
    team,ctx,matched,match_audit=tr.build(t,prior,shot,pbp,rot,teams)
    contexts,_,lineup=adj.build_shots(matched,ctx,team,t,rot,teams)
    absences=adj.absence_replay(contexts)
    # Store only numerical derived aggregates, not full raw report prose.
    return absences,team,{'quality':audit,'match':match_audit,'lineups':lineup}

def key_roles(sched,player_logs,now,roster=None):
    """Recent 25 completed team-games: min 8 appearances, average >=22 minutes.
    Role ranking uses prior team usage and creation shares. Pilot stars only
    supplemented when present in latest roster (or explicit team report)."""
    l=player_logs.copy();l['game_id']=tr.gid_col(l.game_id);l['pid']=tr.id_col(l.player_id);l['tid']=tr.id_col(l.team_id)
    b=sched[(sched.status=='final')&(sched.tipoff<now-pd.Timedelta(days=2))][['game_id','tipoff']]
    l=l.merge(b,on='game_id',validate='many_to_one')
    for col in ['min','fga','fta','tov','ast','pts']:l[col]=pd.to_numeric(l[col],errors='coerce')
    l=l.dropna(subset=['min','fga','fta','tov','ast','pts'])
    l['usage0']=l.fga+.44*l.fta+l.tov
    l['usage']=l.usage0/l.groupby(['game_id','tid']).usage0.transform('sum').clip(lower=1)
    l['creation']=l.ast/l.groupby(['game_id','tid']).ast.transform('sum').clip(lower=1)
    result={}
    for tid,q in l.groupby('tid'):
        ids=q[['game_id','tipoff']].drop_duplicates().sort_values('tipoff').tail(25).game_id
        q=q[q.game_id.isin(ids)];p=q.groupby('pid').agg(n=('game_id','nunique'),minutes=('min','mean'),usage=('usage','mean'),creation=('creation','mean'))
        p=p[(p.n>=8)&(p.minutes>=22)].copy()
        p['score']=role_score(p.usage,p.creation,p.minutes);p=p.sort_values('score',ascending=False)
        names=[]
        if len(p):
            names.append(str(p.index[0]))
            if len(p)>1 and p.iloc[1].score>=.8*p.iloc[0].score and p.iloc[1].minutes>=26:names.append(str(p.index[1]))
        result[tid]=names
    return result
