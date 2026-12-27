"""Chronological research: how much does a fixed pretip official injury report improve H1?
No future boxscore, roster or actual participation in the predictors.
2026 Jan–Feb training; Mar–Apr validation; 2026/27 exploratory replay.
"""
from collections import defaultdict,deque,Counter
from pathlib import Path
from statistics import median
from datetime import datetime,timedelta
import argparse,sys,json,math,numpy as np,pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from scipy.special import ndtr
HERE=Path(__file__).resolve().parent
# local and repository layouts
sys.path.insert(0,str(HERE.parent/'possessions'))
sys.path.insert(0,str(HERE.parent/'h1_possessions'))
from report_parser import parse_official,code,norm,ET
from experiment import build,official_data,current_baseline,stats
LEVELS=('out','doubtful','questionable','probable','available')
BASE=['A_current','B_absence','C_context','D_context_absence','E_expected_availability']
BOXCOLS=['game_id','game_date','season_type','team_abbreviation','athlete_id','athlete_display_name','minutes','points','assists','field_goals_attempted','did_not_play']
def schedule_info(base):
    allg={};names={}
    for y in (2025,2026,2027):
        s=pd.read_csv(base/f'schedule{y}.csv',usecols=['game_id','game_date','date','season_type','status_type_completed','away_abbreviation','home_abbreviation','away_display_name','home_display_name','away_score','home_score'])
        for r in s[(s.season_type==2)&(s.status_type_completed==True)&(s.game_date<='2026-12-26')].itertuples():
            away,home=code(r.away_abbreviation),code(r.home_abbreviation)
            names[r.away_display_name]=away;names[r.home_display_name]=home
            allg[str(r.game_id)]={'day':r.game_date,'tip':datetime.fromisoformat(r.date.replace('Z','+00:00')).astimezone(ET),'away':away,'home':home,'scores':{away:int(r.away_score),home:int(r.home_score)},'season':y}
    names.update({'Los Angeles Clippers':'LAC','LA Clippers':'LAC'})
    return allg,names
def load_boxes(path,sched):
    frames=[]
    for y in (2025,2026,2027):
        f=pd.read_csv(path/f'player{y}.csv',usecols=BOXCOLS,dtype={'athlete_id':str,'game_id':str},low_memory=False)
        f=f[(f.season_type==2)&f.game_id.isin(sched)]
        frames.append(f)
    df=pd.concat(frames,ignore_index=True);out={};bad=0
    for gid,g in df.groupby('game_id',sort=False):
        meta=sched[gid];teams={}
        for t,rs in g.groupby('team_abbreviation'):
            t=code(t);players={};valid=True
            for r in rs.itertuples():
                if r.athlete_id in players:valid=False;break
                minute=float(r.minutes) if pd.notna(r.minutes) else 0
                pts=float(r.points) if pd.notna(r.points) else 0
                ast=float(r.assists) if pd.notna(r.assists) else 0
                fga=float(r.field_goals_attempted) if pd.notna(r.field_goals_attempted) else 0
                players[r.athlete_id]={'name':r.athlete_display_name,'min':minute,'pts':pts,'ast':ast,'fga':fga}
            if not valid or t not in meta['scores'] or abs(sum(x['pts'] for x in players.values())-meta['scores'].get(t,-1))>.01 or sum(x['min']>0 for x in players.values())<5:break
            teams[t]=players
        if set(teams)=={meta['away'],meta['home']}:out[gid]=teams
        else:bad+=1
    return out,{'verified':len(out),'rejected':bad}
def report_features(section,previous,known):
    """Previous team games only; missing report names carry no invented production."""
    feats={s:np.zeros(6) for s in LEVELS};matches=[];unmatched=[];seen=set()
    if not previous:return None,[],[]
    last=list(previous)[-10:]
    for row in section.get('rows',[]):
        status=row['status'].lower();ids=known.get(norm(row['name']),set())
        if len(ids)!=1 or status not in feats:
            unmatched.append(row['name']);continue
        aid=next(iter(ids))
        if aid in seen:unmatched.append(row['name']);continue
        seen.add(aid)
        perf=[g.get(aid) for g in last];active=[p for p in perf if p and p['min']>0]
        # Per team game, including zeros: accounts for persistent absence already reflected by the team baseline.
        avg=np.array([sum(p[k] for p in active)/len(last) for k in ('pts','min','ast','fga')])
        # Return-gap proxy: recent scoring per appearance vs per team game; not a direct player effect.
        played_pts=sum(p['pts'] for p in active)/len(active) if active else 0.
        gap=max(0.,played_pts-avg[0])
        feats[status]+=np.r_[avg,gap,1.]
        matches.append((aid,status,avg[0],avg[1]))
    return np.concatenate([feats[s] for s in LEVELS]),matches,unmatched
def create_rows(base,path):
    sched,names=schedule_info(base);boxes,boxcounts=load_boxes(path,sched)
    records=build(json.loads((base/'h1_possessions.json').read_text())['games'])
    b=current_baseline(official_data(base,'2026-12-26'));lookup={r['id']:dict(r,**b.get(r['id'],{})) for r in records}
    report_cache={};errors=[];manifest=json.loads((path/'report_manifest.json').read_text())
    for item in manifest:
        if not item['ok']:continue
        day=item['date'];pub=datetime.fromisoformat(day+'T16:30:00').replace(tzinfo=ET)
        try:report_cache[day]=parse_official((path/'reports'/f'{day}.txt').read_text(),pub,names)
        except Exception as e:errors.append({'date':day,'error':str(e)})
    histories=defaultdict(lambda:deque(maxlen=20));known=defaultdict(lambda:defaultdict(set));out=[];status_outcomes=defaultdict(list);counts=Counter();pending=[];last=None
    for gid,meta in sorted(sched.items(),key=lambda z:(z[1]['day'],z[0])):
        day=meta['day']
        if last!=day:
            for teams in pending:
                for t,players in teams.items():
                    histories[t].append(players)
                    for aid,p in players.items():
                        if isinstance(aid,str) and isinstance(p['name'],str) and p['name'].strip():known[t][norm(p['name'])].add(aid)
            pending=[];last=day
        if gid in boxes:pending.append(boxes[gid])
        if day not in report_cache or meta['tip']<datetime.fromisoformat(day+'T17:30:00').replace(tzinfo=ET):continue
        counts['time_eligible']+=1
        a,h=meta['away'],meta['home'];key=a+' @ '+h
        sec=[report_cache[day].get((day,key,t),{}) for t in (a,h)]
        if any(s.get('submission')!='submitted' for s in sec):counts['missing_or_unsubmitted']+=1;continue
        counts['both_submitted']+=1
        if gid not in lookup or 'current' not in lookup[gid] or min(len(histories[t]) for t in (a,h))<10:counts['missing_baseline_or_history']+=1;continue
        feats=[];nmatch=0;unmatched=0
        for t,s in zip((a,h),sec):
            f,m,u=report_features(s,histories[t],known[t]);feats.append(f);nmatch+=len(m);unmatched+=len(u)
            # Outcomes for evaluation only, never input to predictors.
            if gid in boxes:
                for aid,status,p,minu in m:
                    played=boxes[gid][t].get(aid,{}).get('min',0)>0
                    status_outcomes[status].append({'played':bool(played),'day':day,'recent_min':float(minu),'season':meta['season']})
        counts['matched_rows']+=nmatch;counts['unmatched_rows']+=unmatched
        f1,f2=feats
        # Aggregate statuses across both teams; retain imbalance, as different replacement patterns may matter.
        sums=f1+f2;gap=np.abs(f1-f2)
        r=lookup[gid]
        # Standardized ridge for residual relative to current mean; no market or actual lineup.
        r['absence_features']=np.r_[sums,gap].tolist()
        r['unmatched']=unmatched;r['matched']=nmatch
        r['report_published']=datetime.fromisoformat(day+'T16:30:00').replace(tzinfo=ET).isoformat()
        r['lead_minutes']=(meta['tip']-datetime.fromisoformat(r['report_published'])).total_seconds()/60
        out.append(r)
    return out,{'box_quality':boxcounts,'manifest_requested':len(manifest),'downloaded':sum(x['ok'] for x in manifest),'parsed':len(report_cache),'parse_errors':errors,'coverage':dict(counts)},status_outcomes
def availability_rates(train,status):
    # All labels are drawn from the training sample only. Rotation threshold is
    # computed from earlier team games, not the target boxscore.
    days={r['date'] for r in train}
    out={}
    for k in LEVELS:
        a=[r for r in status.get(k,[]) if r['day'] in days and r['recent_min']>=10]
        out[k]=(sum(x['played'] for x in a)+1)/(len(a)+2)
    return out
def weighted_features(r,rates):
    sums=np.asarray(r['absence_features'][:len(LEVELS)*6]).reshape(len(LEVELS),6)
    p=np.asarray([rates[k] for k in LEVELS])
    # Three interpretable exposure features. No one-to-one subtraction of player points.
    return [float((sums[:,0]*(1-p)).sum()),float((sums[:,4]*p).sum()),float((sums[:,0]*p*(1-p)).sum())]
def predict(train,test,status):
    rates=availability_rates(train,status)
    for name in BASE[1:]:
        def X(rows):
            return np.array([weighted_features(r,rates) if name=='E_expected_availability' else r['absence_features'] if name=='B_absence' else r['features'] if name=='C_context' else r['features']+r['absence_features'] for r in rows])
        residual=np.array([r['actual']-r['current'] for r in train])
        m=make_pipeline(StandardScaler(),Ridge(alpha=150)).fit(X(train),residual)
        for r,p in zip(test,m.predict(X(test))):r[name]=r['current']+float(p)
    for r in test:r['A_current']=r['current']
def metric(rows,key):
    out=stats(rows,key);p=[];y=[]
    for r in rows:
        center=math.floor(r['league'])+.5
        for off in (-10,-5,0,5,10):
            l=center+off;p.append(float(np.clip(ndtr((r[key]-l)/r['current_sd']),.001,.999)));y.append(int(r['actual']>l))
    if p:
        p=np.array(p);y=np.array(y);out['brier']=float(np.mean((p-y)**2));out['logloss']=float(-np.mean(y*np.log(p)+(1-y)*np.log(1-p)))
    return out
def bootstrap(rows,k,ref='A_current'):
    by=defaultdict(list)
    for r in rows:by[r['date']].append(abs(r[k]-r['actual'])-abs(r[ref]-r['actual']))
    if not by:return None
    s=np.array([sum(v) for v in by.values()]);c=np.array([len(v) for v in by.values()])
    idx=np.random.default_rng(42).integers(0,len(s),(4000,len(s)));d=s[idx].sum(1)/c[idx].sum(1)
    return [float(x) for x in np.quantile(d,[.025,.975])]
def main(base,path):
    rows,quality,status=create_rows(base,path)
    train=[r for r in rows if r['season']==2026 and r['date']<'2026-03-01']
    val=[r for r in rows if r['season']==2026 and r['date']>='2026-03-01']
    hold=[r for r in rows if r['season']==2027]
    if min(map(len,(train,val,hold)))<30:raise ValueError(f'insufficient chronological sample {len(train)}, {len(val)}, {len(hold)}; {quality}')
    predict(train,val,status);predict(train+val,hold,status)
    v={k:metric(val,k) for k in BASE};h={k:metric(hold,k) for k in BASE}
    chosen=min(BASE,key=lambda k:v[k]['mae'])
    for k in BASE[1:]:h[k]['paired_mae_ci95']=bootstrap(hold,k)
    h['D_context_absence']['vs_context_ci95']=bootstrap(hold,'D_context_absence','C_context')
    # Evaluate official availability labels, not a causal estimate of player scoring.
    diagnostic={}
    for season in (2026,2027):
        diagnostic[str(season)]={}
        for k,rs in status.items():
            a=[r for r in rs if r['season']==season]
            active=[r for r in a if r['recent_min']>=10]
            if a:diagnostic[str(season)][k]={'n':len(a),'played':sum(x['played'] for x in a),'rate':sum(x['played'] for x in a)/len(a),'rotation_n':len(active),'rotation_play_rate':sum(x['played'] for x in active)/len(active) if active else None}
    orl=[{k:r[k] for k in ('date','actual','matched','unmatched','lead_minutes')+tuple(BASE)} for r in hold if r['date']=='2026-12-26' and {r['away'],r['home']}=={'ORL','TOR'}]
    out={'note':'Fixed 16:30 ET official report, minimum 60 minutes before scheduled tip. 2027 replay previously examined for other models; no new prospective validation. Two submitted reports required, so selected late-day sample. Boxscore features use earlier days only, actual participation logged solely for diagnostic. Exposure proxies, not individual causal valuations. Synthetic threshold Brier, not market advantage.','quality':quality,'counts':{'train':len(train),'validation':len(val),'replay':len(hold),'all':len(rows)},'selection':chosen,'availability_rates_training_only':{'validation':availability_rates(train,status),'replay':availability_rates(train+val,status)},'followup':'E is an exploratory parsimonious follow-up after the initial four-model result was inspected; not an untouched replay.','validation':v,'replay':h,'official_status_play_rate':diagnostic,'orlando_toronto':orl}
    (path/'report_absences.json').write_text(json.dumps(out,indent=2));(path/'absence_rows.json').write_text(json.dumps([{k:r[k] for k in ('id','date','season','actual','matched','unmatched','lead_minutes')+tuple(BASE)} for r in val+hold],separators=(',',':')))
    print(json.dumps(out,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--base',default='../possessions');p.add_argument('--path',default='.');args=p.parse_args();main(Path(args.base),Path(args.path))
