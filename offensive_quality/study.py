"""Chronological shot opportunity estimator and pregame injury features.
Uses terminal shot descriptors, not defender proximity or live EPV.
"""
from collections import defaultdict, Counter, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import numpy as np
import pandas as pd
from tactical_lab import study as lab
from tactical_db import study as tac
from key_impact import study as base
from league_execution import study as league
from execution_impact.study import classify,distance_bucket,presence
from experiments.player_points_return import team_key,name_key

ROOT=Path("offensive_quality/results");CACHE=Path("offensive_quality/cache")
TEAM_FIELDS=["oq_team_opportunity","oq_team_residual","oq_team_support"]
KEY_FIELDS=["oq_bench_quality","oq_absence_quality","oq_quality_support","oq_bench_residual","oq_absence_residual"]
ALL_FIELDS=TEAM_FIELDS+KEY_FIELDS

class ShotModel:
    """Fixed empirical Bayes: league per-value -> family/value -> value/family/distance;
    shooter residual conditional on value, updated only after the whole date."""
    def __init__(self):
        self.value=defaultdict(lambda:np.zeros(2));self.family=defaultdict(lambda:np.zeros(2));self.cell=defaultdict(lambda:np.zeros(2))
        self.skill=defaultdict(lambda:np.zeros(2));self.ft=np.array([0.,0.])
    def probabilities(self,value,family,zone,pid):
        v=self.value[value];p=(v[1]+100*(.50 if value==2 else .35))/(v[0]+100)
        f=self.family[(value,family)];q=(f[1]+150*p)/(f[0]+150)
        c=self.cell[(value,family,zone)];x=(c[1]+80*q)/(c[0]+80)
        s=self.skill[(pid,value)];adj=np.clip(x+s[1]/(s[0]+150),.03,.97)
        return float(p),float(x),float(adj)
    def predict(self,q):
        return np.array([self.probabilities(int(v),f,z,pid) for v,f,z,pid in zip(q.shot_value,q.family,q.zone,q.shooter)])
    def update(self,q,p):
        for v,f,z,pid,y,px in zip(q.shot_value,q.family,q.zone,q.shooter,q.made,p[:,1]):
            v=int(v);self.value[v]+=np.array([1,y]);self.family[(v,f)]+=np.array([1,y]);self.cell[(v,f,z)]+=np.array([1,y])
            self.skill[(pid,v)]+=np.array([1,y-px])
    def ft_rate(self):return float((self.ft[1]+75.)/(self.ft[0]+100.))
def shotvec(mask,actual,expected,skill):
    return np.array([mask.sum(),actual[mask].sum(),expected[mask].sum(),skill[mask].sum()],float)
def context(shooter,actual,expected,skill,times,pid,stints,confirmed):
    own=shooter==pid;keep=~own;z=np.zeros(4)
    if stints is None or not len(stints):
        return np.r_[z,z,shotvec(keep,actual,expected,skill)] if confirmed and not own.any() else None
    if not np.isfinite(stints).all() or np.any(stints[:,1]<=stints[:,0]):return None
    on,off,bound=presence(times,stints[:,0],stints[:,1])
    if (own&off).any():return None
    return np.r_[shotvec(keep&on,actual,expected,skill),shotvec(keep&off,actual,expected,skill),z]
def gap(a,b):
    if min(a[0],b[0])<100:return (0.,0.,0.)
    w=(a[0]/(a[0]+300))*(b[0]/(b[0]+300))
    quality=100*w*(b[2]/b[0]-a[2]/a[0])
    residual=100*w*((b[1]-b[3])/b[0]-(a[1]-a[3])/a[0])
    return float(quality),float(residual),float(w)
def injury_history(rows):
    v=np.sum(rows,axis=0) if len(rows) else np.zeros(12)
    a,b,c=v[:4],v[4:8],v[8:12];q,r,w=gap(a,b);qa,ra,wa=gap(a+b,c)
    return [q,qa,max(w,wa),r,ra]
def build(t,prior,raw):
    """Preserve exactly the preceding accepted team-game universe; no outcome-based new selection."""
    t=t.copy();t['nba_game']=t.nba_game.astype(str).str.zfill(10);t['game_id']=t.game_id.astype(str);t['date']=pd.to_datetime(t.date)
    prior=prior.copy();prior['game_id']=prior.game_id.astype(str);prior['pid']=prior.pid.astype(str)
    team_sel=set(zip(prior.game_id,prior.team));t=t[[x in team_sel for x in zip(t.game_id,t.team)]].copy()
    fgt=raw.groupby(['game_id','team'])[['fga','fgm','tpm','fta','points']].sum()
    model=ShotModel();cs=[];ts=[];coverage={};metrics=defaultdict(lambda:np.zeros(7))
    for s in tac.SEASONS:
        q=t[t.season==s];pr=prior[prior.season==s];g=league.load(s,'game_events');r=league.load(s,'game_rotations');tm=league.load(s,'team_seasons')
        ids={team_key(z.nba_abbrev):str(z.team_id) for z in tm[tm.is_nba==True].itertuples(index=False)}
        g['nba_game']=g.game_id.astype(str).str.zfill(10);g['tid']=g.team_id.astype(str);g['shooter']=g.person_id.astype(str)
        r['nba_game']=r.game_id.astype(str).str.zfill(10);r['tid']=r.team_id.astype(str);r['pid']=r.player_id.astype(str)
        gids=set(q.nba_game);g=g[g.nba_game.isin(gids)&(g.is_field_goal==True)&g.action_type.isin(['Made Shot','Missed Shot'])&g.shot_value.isin([2,3])&g.time.notna()].copy()
        g=g[((g.action_type=='Made Shot')&(g.pts==g.shot_value))|((g.action_type=='Missed Shot')&(g.pts==0))]
        g=g[g.shooter.str.fullmatch(r'\d+')].copy();g['family']=g.sub_type.map(classify);g['zone']=g.shot_distance.map(distance_bucket)
        g['made']=g.action_type.eq('Made Shot').astype(int)
        ge={(gid,tid):a for (gid,tid),a in g.groupby(['nba_game','tid'],sort=False)}
        rot=defaultdict(dict)
        for (gid,tid,pid),a in r[r.nba_game.isin(gids)].groupby(['nba_game','tid','pid'],sort=False):
            v=a[['in_time','out_time']].to_numpy(float);v=v[v[:,1]>v[:,0]]
            if len(v):rot[(gid,tid)][pid]=v
        pmap={(a,b):z for (a,b),z in pr.groupby(['game_id','team'],sort=False)}
        counts=Counter()
        for date,d in q.groupby('date',sort=True):
            pending=[];ft_update=np.zeros(2)
            for z in d.itertuples(index=False):
                game=str(z.game_id);k=(z.nba_game,ids[z.team]);a=ge.get(k);rs=rot.get(k,{})
                if a is None or (game,z.team) not in fgt.index:raise ValueError('prior accepted source missing')
                box=fgt.loc[(game,z.team)]
                if len(a)!=box.fga:raise ValueError(f'prior accepted FGA drift {game} {z.team}')
                if not set(a.shooter)<=set(rs):raise ValueError('prior accepted rotation drift')
                p=model.predict(a);y=a.made.to_numpy(float);v=a.shot_value.to_numpy(float);actual=a.pts.to_numpy(float);expected=v*p[:,1];skill=v*p[:,2]
                # Score folds with all unique FGA, not repeatedly for each focal player.
                for name,j in [('value_only',0),('shot_mix',1),('shooter_adjusted',2)]:
                    pp=np.clip(p[:,j],1e-6,1-1e-6);e=metrics[(int(s),name)]
                    e+=np.array([len(y),np.sum(-(y*np.log(pp)+(1-y)*np.log(1-pp))),np.sum((y-pp)**2),np.sum(pp),y.sum(),np.sum(v*pp),actual.sum()])
                ftmade=box.points-2*box.fgm-box.tpm
                if not 0<=ftmade<=box.fta:raise ValueError('invalid FT accounting')
                n=float(z.n);ftx=box.fta*model.ft_rate();ft_update+=np.array([box.fta,ftmade])
                # Opportunity yield per observed possession counts FT attempts and all FGA,
                # including zero-attempt/turnover possessions. Not pre-action EPV.
                ts.append((game,int(s),z.team,z.coach,n,100*(expected.sum()+ftx)/n,100*(box.points-skill.sum()-ftx)/n))
                sh=a.shooter.to_numpy();times=a.time.to_numpy(float)
                for p0 in pmap[(game,z.team)].itertuples(index=False):
                    vec=context(sh,actual,expected,skill,times,p0.pid,rs.get(p0.pid),p0.v8>0)
                    if vec is None:raise ValueError(f'prior context drift {game} {p0.pid}')
                    # Validate same denominator as previous accepted context.
                    if not np.array_equal(vec[::4],np.array([p0.v0,p0.v4,p0.v8])):raise ValueError('context attempt denominator drift')
                    cs.append((game,int(s),z.team,z.coach,p0.pid,*vec))
                counts['team_games']+=1;counts['attempts']+=len(a);counts['contexts']+=len(pmap[(game,z.team)])
                pending.append((a,p))
            for a,p in pending:model.update(a,p)
            model.ft+=ft_update
        coverage[str(s)]=dict(counts);print('QUALITY_SEASON',s,json.dumps(dict(counts)),flush=True)
    sm={}
    for (s,name),v in metrics.items():
        n,ll,br,mp,win,ep,pts=v;sm.setdefault(str(s),{})[name]={'n':int(n),'logloss':float(ll/n),'brier':float(br/n),'mean_prob':float(mp/n),'make_rate':float(win/n),'expected_pts_per100_fga':float(ep/n*100),'actual_pts_per100_fga':float(pts/n*100)}
    return pd.DataFrame(cs,columns=['game_id','season','team','coach','pid']+[f'v{i}' for i in range(12)]),pd.DataFrame(ts,columns=['game_id','season','team','coach','poss','opportunity','residual']),coverage,sm

def replay(d,ctx,teams,raw,known,out,lookup):
    sg=defaultdict(list);tg={}
    for r in ctx.itertuples(index=False,name=None):
        g,s,t,c,pid,*v=r;sg[g].append(((s,t,c,pid),np.array(v,float)))
    for r in teams.itertuples(index=False):tg[(r.game_id,r.team)]=(r.poss,r.opportunity,r.residual)
    rawg={(str(g),t):lab.role_rows(q) for (g,t),q in raw.groupby(['game_id','team'],sort=False)}
    roles=defaultdict(lambda:defaultdict(lambda:deque(maxlen=150)));idx=Counter();last={};hist=defaultdict(lambda:deque(maxlen=60));th=defaultdict(lambda:deque(maxlen=15))
    result=[];audit=Counter();profiles={}
    for date,games in d.groupby('date',sort=True):
        pending=[];post=[]
        for r in games.itertuples(index=False):
            g=str(r.game_id);s=int(r.season);row={'game_id':g}
            for side,t in [('h',r.home),('a',r.away)]:
                k=tac.segment(s,t,date);names=out.get((g,t),set()) if g in known else set();_,keys=lab.role_profiles(roles[t],idx[t],t,last,names)
                h=th[k];n=sum(v[0] for v in h);tv=[sum(v[0]*v[i] for v in h)/n if n else 0. for i in [1,2]]+[min(len(h),15)/15]
                kv=np.zeros(len(KEY_FIELDS));prof=[]
                for p in keys:
                    pid=lookup[s].get(name_key(p['name']));v=injury_history(hist[k+(pid,)]) if pid else [0.]*len(KEY_FIELDS)
                    prof.append(dict(name=p['name'],**dict(zip(KEY_FIELDS,v))))
                    if not p['out']:continue
                    kv+=v;audit['key_out_contexts']+=1;audit['supported']+=int(v[2]>0)
                profiles[t]={'as_of':str(date.date()),'players':prof}
                if abs(sum(p['out'] for p in keys)-getattr(r,side+'_missing_keys'))>1e-8:raise ValueError(f'key count drift {g} {t}')
                row.update({side+'_'+f:float(v) for f,v in zip(ALL_FIELDS,tv+list(kv))})
                pending.append((g,t,k))
            result.append(row);post.extend(sg.get(g,[]))
        for g,t,k in pending:
            if (g,t) in tg:th[k].append(tg[(g,t)])
            for pid,v in rawg.get((g,t),{}).items():roles[t][pid].append((idx[t],v));last[pid]=t
            idx[t]+=1
        for k,v in post:hist[k].append(v)
    return d.merge(pd.DataFrame(result),on='game_id',validate='one_to_one'),dict(audit),profiles

def main():
    ROOT.mkdir(parents=True,exist_ok=True);CACHE.mkdir(parents=True,exist_ok=True);league.CACHE=CACHE
    d=pd.read_csv(lab.loc('prior_lab','pregame_features.csv'),dtype={'game_id':str},low_memory=False);d['date']=pd.to_datetime(d.date)
    t=pd.read_parquet(lab.loc('prior_tactical','team_tactical_game.parquet'));prior=pd.read_parquet(lab.loc('prior_league','league_shot_contexts.parquet'));raw=base.read_box()
    sources=base.src.download_archives(base.REPORTS);known,out,_=base.reports(d,base.schedule(),sources)
    known=known&set(d.loc[d.known_report.astype(str).str.lower().isin(['true','1']),'game_id'])
    lookup={}
    for s in base.SEASONS:
        q=pd.read_parquet(base.REPORTS/f'player_seasons_{s}.parquet');q['n']=q.name.map(name_key);q['pid']=q.player_id.astype(str)
        lookup[s]=q.drop_duplicates(['n','pid']).drop_duplicates('n',keep=False).set_index('n').pid.to_dict()
    with ThreadPoolExecutor(max_workers=6) as pool:manifest=list(pool.map(league.fetch,[(s,ds) for s in tac.SEASONS for ds in ['game_events','game_rotations','team_seasons']]))
    c,teams,cov,shot=build(t,prior,raw)
    if len(c)!=len(prior):raise ValueError(f'prior context count mismatch {len(c)} {len(prior)}')
    c.to_parquet(ROOT/'quality_contexts.parquet',index=False);teams.to_parquet(ROOT/'team_opportunity.parquet',index=False)
    f,audit,profiles=replay(d,c,teams,raw,known,out,lookup)
    original=lab.MODELS['E_ADAPTATION'];i=original+[TEAM_FIELDS[0],TEAM_FIELDS[2]];j=i+KEY_FIELDS[:3]
    lab.MODELS={'B_POINTS':base.ABS,'E_ADAPTATION':original,'I_OPPORTUNITY':i,'J_KEY_QUALITY':j,'K_CONVERSION':j+[TEAM_FIELDS[1]]+KEY_FIELDS[3:]}
    pred,_,result=lab.walk(f,set(t.game_id.astype(str)));prev=pd.read_csv(lab.loc('prior_lab','predictions.csv'),dtype={'game_id':str})
    check=pred.merge(prev[['game_id','E_ADAPTATION_p','E_ADAPTATION_t','B_POINTS_p','B_POINTS_t']],on='game_id',suffixes=('','_prior'),validate='one_to_one')
    delta=max(float((check[c]-check[c+'_prior']).abs().max()) for c in ['E_ADAPTATION_p','E_ADAPTATION_t','B_POINTS_p','B_POINTS_t'])
    if len(check)!=len(prev) or len(check)!=len(pred) or delta>1e-6:raise ValueError('baseline reproduction failed')
    pred.to_csv(ROOT/'predictions.csv',index=False);f[['game_id','date']+base.cols([],ALL_FIELDS)].to_csv(ROOT/'pregame_quality_features.csv',index=False)
    report={'scope':'Chronological shot-quality proxy conditioned on observed terminal shot family, distance and value, shooter skill separated via lagged residual. No defender distance, passing tracking or named plays. Expected opportunity yield per observed possession uses realized FGA/FTA counts and prior expected make rates; not true pre-action EPV. Historical contexts use only prior dates and exclude focal own FGA, exact substitution clock ties, and nonconfirmed absences. Reuse of historical holdout; no odds fitted; team-season coach proxy outside six pilots.','coverage':cov,'shot_validation':shot,'pregame_audit':audit,'profiles':profiles,'baseline_max_abs_diff':delta,'results':result,'market':lab.market(pred),'manifest':manifest}
    (ROOT/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False));print('QUALITY_REPORT_BEGIN',flush=True);print(json.dumps(report,allow_nan=False),flush=True);print('QUALITY_REPORT_END',flush=True)
if __name__=='__main__':main()
