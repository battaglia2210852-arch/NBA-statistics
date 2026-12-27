"""Research-only retrospective official tracking audit. Never production features."""
from collections import Counter, defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path
import json,re
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.linear_model import Ridge
from key_impact import study as base
from tactical_db import study as tac
from tactical_lab import study as lab
from league_execution import study as league
from execution_impact.study import presence
from experiments.player_points_return import team_key,name_key
from tracking_research.snapshot import fetch, ASSETS

ROOT=Path('tracking_research/results'); CACHE=Path('tracking_research/cache')
SEASON=2027; LAG=2; MIN_TRAIN=80; ALPHA=30.
PILOTS=tac.PILOTS
# Vector: n, expected FG points, realized FG points, xFG probability, early-clock attempts, valid clock n.
DIM=6; MIN_COVERAGE=.80
TEAM_FIELDS=['track_off','track_def','track_early','track_team_support']
KEY_FIELDS=['track_key_bench','track_key_absent','track_key_bench_support','track_key_abs_support']
ALL_FIELDS=TEAM_FIELDS+KEY_FIELDS

def gid_col(v):
    return v.astype(str).str.strip().str.replace(r'\.0$','',regex=True).str.zfill(10)
def id_col(v):
    return v.astype(str).str.strip().str.replace(r'\.0$','',regex=True)
def elapsed(period,clock):
    m=re.fullmatch(r'(\d+):(\d{2}(?:\.\d+)?)',str(clock))
    if m is None:return np.nan
    p=int(period);left=int(m[1])*60+float(m[2]);duration=720 if p<=4 else 300
    if p<1 or left<0 or left>duration:return np.nan
    return (p-1)*720+duration-left if p<=4 else 2880+(p-5)*300+duration-left
def clean(shots):
    s=shots.copy();s['nba_game']=gid_col(s.game_id)
    s=s[s.nba_game.str.startswith('00226')].copy()
    aud=Counter(raw_regular_rows=len(s));n=len(s);s=s.drop_duplicates();aud['exact_duplicate_rows']=n-len(s)
    badid=s.ngss_event_id.isna()|s.duplicated(['nba_game','ngss_event_id'],keep=False)
    badgames=set(s.loc[badid,'nba_game']);aud['conflicting_id_games']=len(badgames)
    s['tid']=id_col(s.shooter_team_id);s['shooter']=id_col(s.shooter_player_id)
    s['value']=s.shot_type.map({'2pt':2,'3pt':3});s['made']=s.shot_made.map({True:1,False:0})
    s['track_time']=[elapsed(p,c) if pd.notna(p) else np.nan for p,c in zip(s.period,s.game_clock)]
    required=s['value'].notna()&s.made.notna()&s.exp_fg_pct.between(0,1)&s.track_time.notna()&s.tid.str.fullmatch(r'\d+')&s.shooter.str.fullmatch(r'\d+')
    if 'shot_result' in s: required &= s.shot_result.eq(s.made.map({1:'MADE',0:'MISS'}))
    bad2=set(s.loc[~required,'nba_game']);aud['invalid_metric_games']=len(bad2)
    s=s[~s.nba_game.isin(badgames|bad2)].copy()
    s['xpts']=s.value*s.exp_fg_pct;s['pts']=s.value*s.made
    s['clock_valid']=s.shot_clock.between(0,24);s['early']=s.clock_valid&s.shot_clock.ge(18)
    aud['clean_rows']=len(s);aud['clean_games']=s.nba_game.nunique()
    return s,dict(aud)

# Match complete team-game multiset by shooter, period, value, make/miss; then time within one second.
MATCH=['shooter','period','value','made']
def align(a,b):
    if len(a)!=len(b) or not len(a):return None,'count_mismatch'
    a=a.sort_values(MATCH+['track_time','ngss_event_id']).reset_index(drop=True)
    b=b.sort_values(MATCH+['time','action_id']).reset_index(drop=True)
    if not np.array_equal(a[MATCH].to_numpy(),b[MATCH].to_numpy()):return None,'identity_mismatch'
    if np.max(np.abs(a.track_time.to_numpy()-b.time.to_numpy()))>1.01:return None,'clock_mismatch'
    # Ties do not assert event order from tracking; PBP clock is checked and exact
    # substitution timestamps are excluded in context.
    a['time']=b.time.to_numpy()
    a['zone']=pd.cut(pd.to_numeric(b.shot_distance,errors='coerce'),[-np.inf,4,9,15,22,np.inf],labels=False).fillna(-1)
    return a,'ok'
def align_partial(a,b):
    """Match only unambiguous shooter/period/value/result/time pairs.
    The two feeds can omit different attempts. Never fill gaps or force a match.
    """
    if not len(a) or not len(b):return None,'count_mismatch',0
    a=a.reset_index(drop=True);b=b.reset_index(drop=True)
    by={k:q for k,q in b.groupby(MATCH,sort=False)}
    edges=defaultdict(list);reverse=defaultdict(list)
    for k,g in a.groupby(MATCH,sort=False):
        h=by.get(k)
        if h is None:continue
        for i,z in g.iterrows():
            for j in h.index[np.abs(h.time-z.track_time)<=1.01]:
                edges[i].append(j);reverse[j].append(i)
    pairs=[(i,js[0]) for i,js in edges.items() if len(js)==1 and len(reverse[js[0]])==1]
    n=len(pairs)
    if n/min(len(a),len(b))<MIN_COVERAGE or n/max(len(a),len(b))<MIN_COVERAGE:
        return None,'partial_coverage_low',n
    ia,ib=zip(*pairs);x=a.loc[list(ia)].reset_index(drop=True).copy();y=b.loc[list(ib)].reset_index(drop=True)
    x['time']=y.time.to_numpy()
    x['zone']=pd.cut(pd.to_numeric(y.shot_distance,errors='coerce'),[-np.inf,4,9,15,22,np.inf],labels=False).fillna(-1)
    return x,'partial_ok',n

def vector(a,mask=None):
    if mask is not None:a=a.loc[mask]
    return np.array([len(a),a.xpts.sum(),a.pts.sum(),a.exp_fg_pct.sum(),a.early.sum(),a.clock_valid.sum()],float)
def context(a,pid,stints,confirmed):
    own=a.shooter.eq(pid).to_numpy();keep=~own;z=np.zeros(DIM)
    if stints is None or not len(stints):
        return np.r_[z,z,vector(a,keep)] if confirmed and not own.any() else None
    if not np.isfinite(stints).all() or np.any(stints[:,1]<=stints[:,0]):return None
    on,off,bound=presence(a.time.to_numpy(),stints[:,0],stints[:,1])
    if (own&off).any():return None
    return np.r_[vector(a,keep&on),vector(a,keep&off),z]
def gap(a,b):
    if min(a[0],b[0])<100:return (0.,0.)
    w=(a[0]/(a[0]+300))*(b[0]/(b[0]+300))
    return float(100*w*(b[1]/b[0]-a[1]/a[0])),float(w)
def key_values(hist):
    v=np.sum(hist,axis=0) if len(hist) else np.zeros(3*DIM)
    a,b,c=np.split(v,3);q,w=gap(a,b);qa,wa=gap(a+b,c)
    return [q,qa,w,wa]

def build(t,prior,shots,pbp,rot,teams):
    t=t.copy();t['nba_game']=gid_col(t.nba_game);t['game_id']=t.game_id.astype(str)
    prior=prior.copy();prior['game_id']=prior.game_id.astype(str);prior['pid']=id_col(prior.pid)
    pmap={(g,tm):q for (g,tm),q in prior.groupby(['game_id','team'],sort=False)}
    ids={team_key(z.nba_abbrev):str(z.team_id) for z in teams[teams.is_nba==True].itertuples(index=False)}
    g=pbp.copy();g['nba_game']=gid_col(g.game_id);g['tid']=id_col(g.team_id);g['shooter']=id_col(g.person_id);g['value']=g.shot_value;g['made']=g.action_type.eq('Made Shot').astype(int)
    g=g[(g.is_field_goal==True)&g.action_type.isin(['Made Shot','Missed Shot'])&g.value.isin([2,3])&g.time.notna()&g.shooter.str.fullmatch(r'\d+')]
    g=g[((g.made==1)&(g.pts==g.value))|((g.made==0)&(g.pts==0))]
    ge={(g,t):q for (g,t),q in g.groupby(['nba_game','tid'],sort=False)}
    st={(g,t):q for (g,t),q in shots.groupby(['nba_game','tid'],sort=False)}
    r=rot.copy();r['nba_game']=gid_col(r.game_id);r['tid']=id_col(r.team_id);r['pid']=id_col(r.player_id)
    valid=r.groupby('nba_game').matches_box_score.agg(lambda x:bool(len(x) and x.notna().all() and (x==True).all()))
    rmap=defaultdict(dict)
    for (g0,t0,p),q in r.groupby(['nba_game','tid','pid'],sort=False):
        v=q[['in_time','out_time']].to_numpy(float);v=v[v[:,1]>v[:,0]]
        if len(v):rmap[(g0,t0)][p]=v
    counts=Counter();contexts=[];teamrows=[];accepted=[]
    for game,q in t.groupby('game_id',sort=False):
        if len(q)!=2 or q.nba_game.nunique()!=1:counts['team_mapping_invalid']+=1;continue
        aligned=[];reason=None
        for z in q.itertuples(index=False):
            k=(z.nba_game,ids.get(z.team));p=pmap.get((game,z.team))
            if p is None or not valid.get(z.nba_game,False):reason='prior_or_rotation_missing';break
            if k not in st or k not in ge:reason='tracking_or_pbp_missing';break
            a,reason0=align(st[k],ge[k])
            if a is None:
                counts['strict_'+reason0]+=1
                a,reason0,n=align_partial(st[k],ge[k])
                counts['candidate_partial_matches']+=n
                counts['candidate_partial_pbp_fga']+=len(ge[k])
                counts['candidate_partial_track_fga']+=len(st[k])
                if a is None:reason=reason0;break
                counts['partial_team_matches']+=1
            else:counts['exact_team_matches']+=1
            if not set(a.shooter)<=set(rmap[k]):reason='shooter_no_rotation';break
            aligned.append((z,k,p,a))
        if reason:counts[reason]+=1;continue
        counts['accepted_games']+=1
        for i,(z,k,p,a) in enumerate(aligned):
            b=aligned[1-i][3];v=vector(a);dv=vector(b)
            teamrows.append(dict(game_id=game,team=z.team,coach=z.coach,nba_game=z.nba_game,date=z.date,
                                 **{f'v{j}':x for j,x in enumerate(v)},**{f'd{j}':x for j,x in enumerate(dv)}))
            aa=a[['nba_game','shooter','tid','value','made','exp_fg_pct','xpts','pts','zone','time','early','clock_valid','contest_distance']].copy();aa['date']=z.date;accepted.append(aa)
            counts['matched_shots']+=len(a);counts['team_games']+=1
            counts['accepted_pbp_fga']+=len(ge[k]);counts['accepted_tracking_fga']+=len(st[k])
            counts['accepted_pbp_made']+=int(ge[k].made.sum());counts['matched_made']+=int(a.made.sum())
            counts['accepted_pbp_3pa']+=int((ge[k].value==3).sum());counts['matched_3pa']+=int((a.value==3).sum())
            for z0 in p.itertuples(index=False):
                vv=context(a,z0.pid,rmap[k].get(z0.pid),z0.v8>0)
                den=np.array([z0.v0,z0.v4,z0.v8])
                if vv is None or np.any(vv[::DIM]>den) or np.any(vv[::DIM]<MIN_COVERAGE*den):
                    counts['context_denominator_drift']+=1;continue
                if np.array_equal(vv[::DIM],den):counts['context_exact']+=1
                else:counts['context_partial']+=1
                counts['context_pbp_fga']+=int(den.sum());counts['context_matched_fga']+=int(vv[::DIM].sum())
                contexts.append(dict(game_id=game,team=z.team,coach=z.coach,date=z.date,pid=z0.pid,**{f'v{j}':x for j,x in enumerate(vv)}))
                counts['contexts']+=1; counts['explicit_absent']+=int(vv[2*DIM]>0)
    if not accepted:raise ValueError(f'no tracking overlap: {dict(counts)}; team IDs {list(ids.items())[:3]}, tracking teams {shots.tid.unique()[:3]}')
    return pd.DataFrame(teamrows),pd.DataFrame(contexts),pd.concat(accepted,ignore_index=True),dict(counts)

def team_values(rows):
    if len(rows)<3:return [0.]*4
    a=np.sum([r[0] for r in rows],axis=0);b=np.sum([r[1] for r in rows],axis=0)
    w=len(rows)/(len(rows)+5.)
    return [float(w*(100*a[1]/a[0]-110)),float(w*(100*b[1]/b[0]-110)),float(w*(a[4]/max(a[5],1)-.10)),min(len(rows),15)/15]
def replay(d,team,contexts,lookup):
    # Replayed prior-game history never same-day. Two calendar days buffer;
    # actual historical vendor publication timestamp is not present.
    tg=defaultdict(list);cg=defaultdict(list)
    for z in team.itertuples(index=False):
        tg[pd.Timestamp(z.date).normalize()].append(((z.team,z.coach),(np.array([getattr(z,f'v{i}') for i in range(DIM)]),np.array([getattr(z,f'd{i}') for i in range(DIM)]))))
    for z in contexts.itertuples(index=False):
        cg[pd.Timestamp(z.date).normalize()].append(((z.team,z.coach,z.pid),np.array([getattr(z,f'v{i}') for i in range(DIM*3)])))
    hist=defaultdict(lambda:deque(maxlen=15));ch=defaultdict(lambda:deque(maxlen=60));dates=sorted(set(tg)|set(cg));i=0;rows=[];audit=Counter()
    for date,df in d.groupby('date',sort=True):
        while i<len(dates) and dates[i]<=date-pd.Timedelta(days=LAG):
            for k,v in tg[dates[i]]:hist[k].append(v)
            for k,v in cg[dates[i]]:ch[k].append(v)
            i+=1
        for z in df.itertuples(index=False):
            row={'game_id':str(z.game_id),'date':date}
            for side,t in [('h',z.home),('a',z.away)]:
                coach=tac.segment(SEASON,t,date)[2];k=(t,coach);teamv=team_values(hist[k])
                # Original named pregame key status (not inferred from same-game minutes).
                raw=getattr(z,'key_'+side);names=set(str(raw).split('|')) if pd.notna(raw) and str(raw) else set()
                if not str(z.known_report).lower() in ('true','1'):names=set()
                kv=np.zeros(len(KEY_FIELDS))
                for n in names:
                    audit['original_key_out']+=1;pid=lookup.get(name_key(n))
                    if not pid:audit['key_identity_missing']+=1;continue
                    v=key_values(ch[k+(pid,)]);kv+=v
                    audit['bench_supported']+=int(v[2]>0);audit['absent_supported']+=int(v[3]>0)
                row.update({side+'_'+f:float(v) for f,v in zip(ALL_FIELDS,teamv+list(kv))})
            rows.append(row)
    return pd.DataFrame(rows),dict(audit)
def descriptives(q):
    def stats(x):
        if not len(x):return None
        a=np.sum(x,axis=0);return {'attempts':int(a[0]),'games_with_attempts':int(sum(z[0]>0 for z in x)),
          'xpts_per100_fga':float(100*a[1]/a[0]),'actual_pts_per100_fga':float(100*a[2]/a[0]),
          'xfg_pct':float(100*a[3]/a[0]),'early_clock_share':float(a[4]/a[5]) if a[5] else None} if a[0] else None
    out={}
    for team,(pid,name) in PILOTS.items():
        g=q[(q.team==team)&(q.pid==pid)]
        if len(g):
            v=g[[f'v{i}' for i in range(3*DIM)]].to_numpy()
            out[team]={'player':name,'contexts':len(g),'on':stats(v[:,:DIM]),'bench':stats(v[:,DIM:2*DIM]),'confirmed_absent':stats(v[:,2*DIM:])}
    return out

def matched_onoff(q):
    # Team-specific, within same team-game for focal pilot; min FGA weight.
    out={}
    for t,(pid,name) in PILOTS.items():
        g=q[(q.team==t)&(q.pid==pid)].copy()
        z=g[(g.v0>=5)&(g[f'v{DIM}']>=5)].copy()
        if z.empty:continue
        w=np.minimum(z.v0,z[f'v{DIM}'])
        diff=100*(z[f'v{DIM+1}']/z[f'v{DIM}']-z.v1/z.v0)
        out[t]={'player':name,'games':len(z),'overlap_weight':int(w.sum()),'bench_minus_on_xpts_per100_fga':float(np.average(diff,weights=w))}
    return out

def get_features(d,keys=False):
    # Both net/matchup and total shot-quality signal, support and early proxy.
    h=lambda x:d['h_'+x].to_numpy();a=lambda x:d['a_'+x].to_numpy()
    cols=[(h('track_off')-h('track_def'))-(a('track_off')-a('track_def')),
          h('track_off')+a('track_off')+h('track_def')+a('track_def'),
          h('track_early')-a('track_early'),h('track_early')+a('track_early'),
          h('track_team_support')-a('track_team_support')]
    if keys:
        for x in KEY_FIELDS[:2]:cols.extend([h(x)-a(x),h(x)+a(x)])
        for x in KEY_FIELDS[2:]:cols.append(h(x)+a(x))
    return np.column_stack(cols)
def corrections(tr,te,keys=False):
    x=get_features(tr,keys);z=get_features(te,keys);sd=np.std(x,axis=0);sd=np.where(sd>1e-8,sd,1.)
    # Scale only, no intercept; a zero tracking signal gives zero adjustment.
    x=x/sd;z=z/sd
    pre='I_OPPORTUNITY';y=(tr.margin>0).astype(float).to_numpy();off=logit(np.clip(tr[pre+'_p'].to_numpy(),1e-6,1-1e-6))
    def fun(b):
        v=off+x@b
        return float(np.sum(np.logaddexp(0,v)-y*v)+.5*ALPHA*b@b),x.T@(expit(v)-y)+ALPHA*b
    sol=minimize(fun,np.zeros(x.shape[1]),jac=True,method='L-BFGS-B')
    if not sol.success:raise ValueError('logit correction did not converge')
    p=expit(logit(np.clip(te[pre+'_p'].to_numpy(),1e-6,1-1e-6))+z@sol.x)
    vals={}
    for label,outcome in [('m','margin'),('t','total')]:
        model=Ridge(alpha=ALPHA,fit_intercept=False).fit(x,tr[outcome]-tr[pre+'_'+label])
        vals[label]=te[pre+'_'+label].to_numpy()+model.predict(z)
    return p,vals['m'],vals['t']
def walk(pred,features):
    d=pred.merge(features.drop(columns='date'),on='game_id',validate='one_to_one')
    d=d[(d.h_track_team_support>0)&(d.a_track_team_support>0)].sort_values('date')
    rows=[]
    for date,te in d.groupby('date',sort=True):
        tr=d[d.date<date]
        if len(tr)<MIN_TRAIN:continue
        z=te.copy()
        for name,keys in [('T_TEAM_TRACKING',False),('U_KEY_TRACKING',True)]:
            p,m,t=corrections(tr,te,keys);z[name+'_p']=np.clip(p,base.EPS,1-base.EPS);z[name+'_m']=m;z[name+'_t']=t
        z['track_train_n']=len(tr);rows.append(z)
    if not rows:return pd.DataFrame(),{'status':'insufficient chronological games','eligible':len(d)}
    p=pd.concat(rows,ignore_index=True);models=['E_ADAPTATION','I_OPPORTUNITY','T_TEAM_TRACKING','U_KEY_TRACKING']
    result={}
    for name,q in [('all',p),('original_key_out',p[(p.h_out_key_count+p.a_out_key_count)>0]),('supported_key_out',p[(p.h_track_key_bench_support+p.a_track_key_bench_support+p.h_track_key_abs_support+p.a_track_key_abs_support)>0])]:
        if not len(q):continue
        result[name]={'n':len(q),'models':{m:base.metrics(q,m) for m in models},'paired_vs_I':{m:{'logloss':base.paired(q,m,'I_OPPORTUNITY'),'total':lab.paired_total(q,m,'I_OPPORTUNITY')} for m in models[2:]}}
    return p,result

def shot_quality(q):
    # Retrospective calibration of published shot probabilities; not pregame forecasts.
    y=q.made.to_numpy(float);p=np.clip(q.exp_fg_pct.to_numpy(float),1e-6,1-1e-6)
    return {'n':len(q),'games':int(q.nba_game.nunique()),'xfg_pct':float(p.mean()*100),'fg_pct':float(y.mean()*100),
      'logloss':float(base.losses(y,p).mean()),'brier':float(np.mean((p-y)**2))}

def main():
    ROOT.mkdir(parents=True,exist_ok=True);CACHE.mkdir(parents=True,exist_ok=True);league.CACHE=CACHE
    manifest=fetch(CACHE,('shots',))
    other=[league.fetch((SEASON,x)) for x in ('game_events','game_rotations','team_seasons','player_seasons')]
    shots,clean_audit=clean(pd.read_parquet(CACHE/ASSETS['shots'][1]))
    t=pd.read_parquet(lab.loc('prior_tactical','team_tactical_game.parquet'));t=t[t.season==SEASON].copy();t['date']=pd.to_datetime(t.date).dt.normalize();t=t[t.date<base.CUTOFF]
    prior=pd.read_parquet(lab.loc('prior_league','league_shot_contexts.parquet'));prior=prior[prior.season==SEASON].copy()
    team,ctx,matched,audit=build(t,prior,shots,league.load(SEASON,'game_events'),league.load(SEASON,'game_rotations'),league.load(SEASON,'team_seasons'))
    print('MATCH_AUDIT',json.dumps(audit),flush=True)
    d=pd.read_csv(lab.loc('prior_lab','pregame_features.csv'),dtype={'game_id':str},low_memory=False);d=d[d.season==SEASON].copy();d['date']=pd.to_datetime(d.date).dt.normalize();d=d[d.date<base.CUTOFF]
    players=league.load(SEASON,'player_seasons');players['nk']=players.name.map(name_key);players['pid']=id_col(players.player_id)
    lookup=players.drop_duplicates(['nk','pid']).drop_duplicates('nk',keep=False).set_index('nk').pid.to_dict()
    features,fa=replay(d,team,ctx,lookup)
    pred=pd.read_csv(lab.loc('prior_quality','predictions.csv'),dtype={'game_id':str});pred=pred[pred.season==SEASON].copy();pred['date']=pd.to_datetime(pred.date).dt.normalize()
    p,results=walk(pred,features)
    team.to_parquet(ROOT/'team_game_tracking.parquet',index=False);ctx.to_parquet(ROOT/'player_game_tracking.parquet',index=False);features.to_csv(ROOT/'pregame_tracking_features.csv',index=False);p.to_csv(ROOT/'predictions.csv',index=False)
    # Benchmark matched market only when historical market archive is available.
    market={'status':'no test rows'}
    if len(p):
        old=lab.MODELS;lab.MODELS={m:[] for m in ['E_ADAPTATION','I_OPPORTUNITY','T_TEAM_TRACKING','U_KEY_TRACKING']}
        market=lab.market(p);lab.MODELS=old
    report={'scope':'Retrospective replay only; NBA shot difficulty tracking reports 2026-27, archived now; 2-day lag is a conservative proxy, not verified historical publication timestamps. Prior frozen E/I predictions; fixed residual correction with minimum 80 prior games, all games with both sides prior team support. Original reported key names only, not expanded list. Strict shot identity and clock matching; partial one-to-one matches allowed only at >=80% coverage of BOTH sources for each team and >=80% of each prior player context. Coverage bias remains possible. Not causal; xPTS per FGA excludes FT/turnovers, shot clock >=18 proxy is not transition. No production changes.',
      'snapshot_manifest':manifest,'auxiliary_manifest':other,'clean_audit':clean_audit,'match_audit':audit,'candidate_games':int(t.game_id.nunique()),
      'matched_date_range':[str(team.date.min()),str(team.date.max())],'teams':int(team.team.nunique()),'shot_validation':shot_quality(matched),
      'pilot_descriptives':descriptives(ctx),'pilot_within_game':matched_onoff(ctx),'pregame_audit':fa,'results':results,'market':market}
    (ROOT/'report.json').write_text(json.dumps(report,indent=2,default=str,allow_nan=False));print('TRACKING_REPORT_BEGIN',flush=True);print(json.dumps(report,default=str,allow_nan=False),flush=True);print('TRACKING_REPORT_END',flush=True)
if __name__=='__main__':main()
