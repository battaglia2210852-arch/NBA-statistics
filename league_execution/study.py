"""Expand teammate shot efficiency to every franchise, with rotation/FGA QC.
Historical replay only. No play-type labeling, no change to deployed predictions.
"""
from collections import defaultdict, Counter, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json, hashlib, urllib.request
import numpy as np
import pandas as pd
from tactical_lab import study as lab
from tactical_db import study as tac
from execution_impact.study import classify, distance_bucket, presence
from key_impact import study as base
from experiments.player_points_return import team_key, name_key
ROOT=Path('league_execution/results'); CACHE=Path('league_execution/cache')
FIELDS=['teamshot_onoff','teamshot_onoff_support','teamshot_absence','teamshot_absence_support','teamshot_matched','teamshot_matched_support','teamshot_assisted','teamshot_mix']
# Preserve E exactly. G removes the six-star-only shot variables and replaces them with league-wide features.
# G keeps baseline TDI as published research; H adds matched and mix signals.
G_FIELDS=FIELDS[:4]
H_FIELDS=FIELDS[4:]
def fetch(task):
    s,ds=task;url=tac.ARC.format(group='stats',ds=ds,season=s);p=CACHE/f'{s}-{ds}.parquet'
    with urllib.request.urlopen(url,timeout=90) as r:b=r.read()
    p.write_bytes(b);return {'season':s,'dataset':ds,'sha256':hashlib.sha256(b).hexdigest(),'bytes':len(b)}
def load(s,ds):return pd.read_parquet(CACHE/f'{s}-{ds}.parquet')
def shot_vector(mask,points,assisted,complex_shots):
    return np.array([int(mask.sum()),points[mask].sum(),assisted[mask].sum(),complex_shots[mask].sum()],float)
def matched_stats(keep,on,off,group,points):
    """Same shooter, game, terminal shot category, distance and value. Min-count overlap."""
    k=int(group.max())+1 if len(group) else 0
    a=np.bincount(group[keep&on],minlength=k);b=np.bincount(group[keep&off],minlength=k)
    pa=np.bincount(group[keep&on],weights=points[keep&on],minlength=k);pb=np.bincount(group[keep&off],weights=points[keep&off],minlength=k)
    w=np.minimum(a,b);m=w>0
    return float(w.sum()),float(np.sum(w[m]*(pb[m]/b[m]-pa[m]/a[m])))
def gaps(a,b):
    if min(a[0],b[0])<100:return (0.,0.,0.,0.)
    w=a[0]/(a[0]+300)*b[0]/(b[0]+300)
    diff=(b[1:]/b[0]-a[1:]/a[0])*100*w
    return float(diff[0]),float(w),float(diff[1]),float(diff[2])
def history(rows):
    v=np.sum(rows,axis=0) if len(rows) else np.zeros(14)
    a,b,c=v[:4],v[4:8],v[8:12];delta,w,assist,mix=gaps(a,b);ab,aw,_,_=gaps(a+b,c)
    mw=v[12]/(v[12]+150) if v[12]>=50 else 0.
    return [delta,w,ab,aw,float(100*v[13]/v[12]*mw) if mw else 0.,float(mw),assist,mix]
def context_row(shooter,points,assist,complex_shots,group,times,pid,stints,confirmed):
    own=shooter==pid;keep=~own;zeros=np.zeros(4)
    if stints is None or len(stints)==0:
        if not confirmed or own.any():return None,0
        return np.r_[zeros,zeros,shot_vector(keep,points,assist,complex_shots),0.,0.],0
    start,end=stints[:,0],stints[:,1]
    if not np.isfinite(stints).all() or np.any(end<=start):return None,0
    on,off,boundary=presence(times,start,end)
    # Own attempts must never occur in an unambiguous off-court interval. If so, reject context.
    if np.any(own&off):return None,int(boundary.sum())
    a=shot_vector(keep&on,points,assist,complex_shots);b=shot_vector(keep&off,points,assist,complex_shots)
    wm,dm=matched_stats(keep,on,off,group,points)
    return np.r_[a,b,zeros,wm,dm],int(boundary.sum())
def build_contexts(t,raw,known,out,lookup):
    t=t.copy();t['nba_game']=t.nba_game.astype(str).str.zfill(10);t['game_id']=t.game_id.astype(str)
    if t.duplicated(['game_id','team']).any():raise ValueError('duplicate mapped team game')
    fgas=raw.groupby(['game_id','team']).fga.sum().to_dict();records=[];coverage={};profile_teams=set();unique_ids=set()
    for s in tac.SEASONS:
        q=t[t.season==s];g=load(s,'game_events');r=load(s,'game_rotations');tm=load(s,'team_seasons')
        ids={team_key(z.nba_abbrev):str(z.team_id) for z in tm[tm.is_nba==True].itertuples(index=False)}
        g['nba_game']=g.game_id.astype(str).str.zfill(10);g['tid']=g.team_id.astype(str);g['shooter']=g.person_id.astype(str)
        r['nba_game']=r.game_id.astype(str).str.zfill(10);r['tid']=r.team_id.astype(str);r['pid']=r.player_id.astype(str)
        gids=set(q.nba_game);g=g[g.nba_game.isin(gids)&(g.is_field_goal==True)&g.action_type.isin(['Made Shot','Missed Shot'])&g.shot_value.isin([2,3])&g.time.notna()].copy()
        g=g[((g.action_type=='Made Shot')&(g.pts==g.shot_value))|((g.action_type=='Missed Shot')&(g.pts==0))]
        g=g[g.shooter.str.fullmatch(r'\d+')].copy();g['family']=g.sub_type.map(classify);g['zone']=g.shot_distance.map(distance_bucket)
        g['assist']=(g.action_type.eq('Made Shot')&g.description.fillna('').str.contains(r'\bAST\b',regex=True,case=False)).astype(int)
        r=r[r.nba_game.isin(gids)].copy();valid=r.groupby('nba_game').matches_box_score.agg(lambda x:bool(len(x) and x.notna().all() and (x==True).all()))
        ge={(gid,tid):a for (gid,tid),a in g.groupby(['nba_game','tid'],sort=False)}
        rot=defaultdict(dict)
        for (gid,tid,pid),a in r.groupby(['nba_game','tid','pid'],sort=False):
            v=a[['in_time','out_time']].to_numpy(float);v=v[v[:,1]>v[:,0]]
            if len(v):rot[(gid,tid)][pid]=v
        counts=Counter()
        for z in q.itertuples(index=False):
            counts['team_games_seen']+=1;gid=z.nba_game;tid=ids.get(z.team);k=(gid,tid);game=str(z.game_id)
            if not valid.get(gid,False):counts['rotation_invalid']+=1;continue
            a=ge.get(k);fga=fgas.get((game,z.team));rs=rot.get(k,{})
            if a is None or fga is None or not rs:counts['missing_source']+=1;continue
            if len(a)!=fga:counts['fga_mismatch']+=1;continue
            if not set(a.shooter)<=set(rs):counts['shooter_without_rotation']+=1;continue
            counts['team_games_accepted']+=1;counts['unique_team_game_fga']+=len(a);profile_teams.add(z.team)
            pids=set(rs);explicit=set()
            if game in known:explicit={lookup[s][n] for n in out.get((game,z.team),set()) if n in lookup[s]}
            counts['out_but_played']+=len(explicit&pids)
            sh=a.shooter.to_numpy();ps=a.pts.to_numpy(float);ast=a.assist.to_numpy(float);ct=a.family.isin(['cutting','alley_oop']).to_numpy(float)
            groups=pd.factorize(pd.MultiIndex.from_frame(a[['shooter','family','zone','shot_value']]))[0];times=a.time.to_numpy(float)
            for pid in pids|explicit:
                v,boundary=context_row(sh,ps,ast,ct,groups,times,pid,rs.get(pid),pid in explicit)
                if v is None:counts['context_rejected']+=1;continue
                if v[:12:4].sum()==0:continue
                counts['contexts']+=1;counts['boundary_excluded']+=boundary;counts['teammate_attempt_observations']+=int(v[:12:4].sum());counts['confirmed_absent']+=int(v[8]>0)
                unique_ids.add(pid);records.append((game,int(s),z.team,z.coach,pid,*v))
        coverage[str(s)]=dict(counts);print('LEAGUE_SEASON',s,json.dumps(dict(counts)),flush=True)
    cols=['game_id','season','team','coach','pid']+[f'v{i}' for i in range(14)]
    return pd.DataFrame(records,columns=cols),coverage,sorted(profile_teams),len(unique_ids)
def feature_replay(d,contexts,raw,known,out,lookup):
    sg=defaultdict(list)
    for r in contexts.itertuples(index=False,name=None):
        g,s,t,c,pid,*v=r;sg[g].append(((s,t,c,pid),np.array(v,float)))
    rawg={(str(g),t):lab.role_rows(q) for (g,t),q in raw.groupby(['game_id','team'],sort=False)}
    roles=defaultdict(lambda:defaultdict(lambda:deque(maxlen=150)));idx=Counter();last={};hist=defaultdict(lambda:deque(maxlen=60))
    features=[];audit=Counter();team_audit=defaultdict(Counter);profiles={}
    for date,games in d.groupby('date',sort=True):
        pending=[];post=[]
        for r in games.itertuples(index=False):
            g=str(r.game_id);s=int(r.season);row={'game_id':g}
            for side,t in [('h',r.home),('a',r.away)]:
                k=tac.segment(s,t,date);names=out.get((g,t),set()) if g in known else set();_,keys=lab.role_profiles(roles[t],idx[t],t,last,names)
                values=np.zeros(len(FIELDS));prof=[]
                for p in keys:
                    pid=lookup[s].get(name_key(p['name']));v=history(hist[k+(pid,)]) if pid else [0.]*len(FIELDS)
                    prof.append(dict(name=p['name'],pid=pid,coach=k[2],history_games=len(hist[k+(pid,)]),**dict(zip(FIELDS,v))))
                    if not p['out']:continue
                    values+=np.asarray(v);audit['key_out_contexts']+=1;team_audit[t]['key_out']+=1
                    for nm,j in [('onoff',1),('absence',3),('matched',5)]:
                        audit[nm+'_supported']+=int(v[j]>0);team_audit[t][nm+'_supported']+=int(v[j]>0)
                profiles[t]={'as_of':str(date.date()),'players':prof}
                row.update({side+'_'+f:float(v) for f,v in zip(FIELDS,values)})
                # Identical role classification to prior study; assert no sample drift.
                expected=getattr(r,side+'_missing_keys')
                if abs(sum(p['out'] for p in keys)-expected)>1e-8:raise ValueError(f'key count drift {g} {t}')
                pending.append((g,t));post.extend(sg.get(g,[]) if side=='h' else [])
            features.append(row)
        for g,t in pending:
            for pid,v in rawg.get((g,t),{}).items():roles[t][pid].append((idx[t],v));last[pid]=t
            idx[t]+=1
        for k,v in post:hist[k].append(v)
    return d.merge(pd.DataFrame(features),on='game_id',validate='one_to_one'),dict(audit),{k:dict(v) for k,v in team_audit.items()},profiles

def main():
    ROOT.mkdir(parents=True,exist_ok=True);CACHE.mkdir(parents=True,exist_ok=True)
    d=pd.read_csv(lab.loc('prior_lab','pregame_features.csv'),dtype={'game_id':str},low_memory=False);d['date']=pd.to_datetime(d.date)
    t=pd.read_parquet(lab.loc('prior_tactical','team_tactical_game.parquet'));raw=base.read_box()
    sources=base.src.download_archives(base.REPORTS);known,out,report_cov=base.reports(d,base.schedule(),sources)
    known=known&set(d.loc[d.known_report.astype(str).str.lower().isin(['true','1']),'game_id'])
    lookup={}
    for s in base.SEASONS:
        q=pd.read_parquet(base.REPORTS/f'player_seasons_{s}.parquet');q['n']=q.name.map(name_key);q['pid']=q.player_id.astype(str)
        lookup[s]=q.drop_duplicates(['n','pid']).drop_duplicates('n',keep=False).set_index('n').pid.to_dict()
    with ThreadPoolExecutor(max_workers=6) as pool:manifest=list(pool.map(fetch,[(s,ds) for s in tac.SEASONS for ds in ['game_events','game_rotations','team_seasons']]))
    c,cov,teams,nplayers=build_contexts(t,raw,known,out,lookup);c.to_parquet(ROOT/'league_shot_contexts.parquet',index=False)
    f,audit,team_audit,profiles=feature_replay(d,c,raw,known,out,lookup)
    original=lab.MODELS['E_ADAPTATION'];g=[x for x in original if x not in ('dep_team_shots','dep_shot_coverage')]+G_FIELDS
    lab.MODELS={'B_POINTS':base.ABS,'E_ADAPTATION':original,'G_LEAGUE_SHOTS':g,'H_MATCHED_MIX':g+H_FIELDS}
    pred,_,result=lab.walk(f,set(t.game_id.astype(str)))
    prev=pd.read_csv(lab.loc('prior_lab','predictions.csv'),dtype={'game_id':str});check=pred.merge(prev[['game_id','E_ADAPTATION_p','E_ADAPTATION_t','B_POINTS_p','B_POINTS_t']],on='game_id',suffixes=('','_prior'),validate='one_to_one')
    delta=max(float((check[c]-check[c+'_prior']).abs().max()) for c in ['E_ADAPTATION_p','E_ADAPTATION_t','B_POINTS_p','B_POINTS_t'])
    if len(check)!=len(prev) or len(check)!=len(pred) or delta>1e-6:raise ValueError(f'baseline reproduction failed {len(check)} {len(prev)} {len(pred)} {delta}')
    pred.to_csv(ROOT/'predictions.csv',index=False);f[['game_id','date']+base.cols([],FIELDS)].to_csv(ROOT/'pregame_shot_features.csv',index=False)
    report={'scope':'Research-only repeat holdout. All 30 teams, all players with positive historical stints on rotation/FGA-matched team games, plus explicitly Out per archived pregame report. No same-day data in features. Own FGA excluded; substitution clock ties removed; observations repeat across focal players, not independent shots. Same-game matched terminal shot category/shooter/distance/value, not causal nor real set labels. G replaces pilot shot features in E; H adds matched and shot-category mix/assisted makes; provisional TDI from E unchanged. All models evaluated on same holdout; no odds in fit. Other than six pilot team tenures, coach proxy remains team-season.','coverage':cov,'teams':teams,'unique_player_ids':nplayers,'pregame_audit':audit,'by_team':team_audit,'latest_historical_profiles':profiles,'baseline_max_abs_diff':delta,'results':result,'market':lab.market(pred),'manifest':manifest}
    (ROOT/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False));print('LEAGUE_REPORT_BEGIN',flush=True);print(json.dumps(report,allow_nan=False),flush=True);print('LEAGUE_REPORT_END',flush=True)
if __name__=='__main__':main()
