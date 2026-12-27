"""Chronological research, no market inputs to the independent models.
2025 training, 2026 selection, 2027 untouched holdout. No intra-day lookahead.
"""
import argparse,json,math
from collections import defaultdict
from datetime import date
from pathlib import Path
from statistics import mean
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from first_half import State, calibration, games as score_games
from extract_possessions import lines,truth

def official_data(dir,through):
    result=[]
    for year in (2025,2026,2027):
        s=pd.read_csv(Path(dir)/f'schedule{year}.csv',low_memory=False)
        for g in s[(s.season_type==2)&s.status_type_completed.map(truth)&(s.game_date<=through)].drop_duplicates('game_id').itertuples():
            qa,qh=lines(g.away_linescores),lines(g.home_linescores)
            if len(qa)>=4 and len(qh)>=4 and sum(qa)==g.away_score and sum(qh)==g.home_score:
                result.append({'date':g.game_date,'id':str(g.game_id),'season':year,'teams':{g.away_abbreviation:qa,g.home_abbreviation:qh}})
    return result

def current_baseline(official):
    predictions={}
    for season in sorted({g['season'] for g in official}):
        rows=score_games([], [g for g in official if g['season']==season])
        st=State();pending=[];errors=[];last=None
        for g in rows:
            day,gid,a,b,x,y=g
            if day!=last:
                for old,pr in pending:
                    st.update(old)
                    if pr: errors.append(pr)
                pending=[];last=day
            p=st.predict(a,b)
            err=None
            if p:
                bias,sd=calibration(errors)
                predictions[gid]={'current':p['direct']-bias,'current_sd':sd}
                err={'direct':p['direct'],'actual':x[0]+y[0]}
            pending.append((g,err))
    return predictions

def summary(pairs):
    own=[a for a,_ in pairs];opp=[b for _,b in pairs]
    poss=sum(x['poss'] for x in own);op=sum(x['poss'] for x in opp)
    def rate(k):return sum(x[k] for x in own)/poss
    return {'pace':mean((a['poss']+b['poss'])/2 for a,b in pairs),
            'off':sum(x['pts'] for x in own)/poss,'def':sum(x['pts'] for x in opp)/op,
            'pts':mean(a['pts']+b['pts'] for a,b in pairs),
            'to':rate('to'),'orb':rate('oreb'),'ft':rate('fta'),'three':rate('three'),
            'efg':sum(x['made']+.5*x['made3'] for x in own)/max(1,sum(x['fga'] for x in own))}
def build(games):
    hist=defaultdict(list);league=[];dates={};pending=[];last=None;records=[]
    for row in sorted(games,key=lambda x:(x['date'],x['id'])):
        day=row['date'];a=row['away'];h=row['home'];ta=a['team'];th=h['team']
        if last!=day:
            for g in pending:
                aa,hh=g['away'],g['home']
                hist[aa['team']].append((aa,hh));hist[hh['team']].append((hh,aa))
                league.append((aa,hh))
                dates[aa['team']]=dates[hh['team']]=g['date']
            pending=[];last=day
        if len(league)>=100 and min(len(hist[ta]),len(hist[th]))>=8:
            # At most 20 recent completed games per team. Cross-season carry-over
            # is explicit and subject to validation on the subsequent season.
            l=summary(league[-200:]+[(b,a) for a,b in league[-200:]])
            x,y=summary(hist[ta][-20:]),summary(hist[th][-20:])
            pace=l['pace']+.65*((x['pace']+y['pace'])/2-l['pace'])
            ea=l['off']+.65*((x['off']+y['def'])/2-l['off'])
            eh=l['off']+.65*((y['off']+x['def'])/2-l['off'])
            direct=l['pts']+.65*((x['pts']+y['pts'])/2-l['pts'])
            b=pace*(ea+eh)
            ra=min(7,(date.fromisoformat(day)-date.fromisoformat(dates[ta])).days)
            rh=min(7,(date.fromisoformat(day)-date.fromisoformat(dates[th])).days)
            features=[direct,b,l['pace'],l['off'],pace,ea,eh,x['pace'],y['pace'],abs(x['pace']-y['pace']),
                      x['off'],x['def'],y['off'],y['def'],ra,rh,int(ra==1),int(rh==1)]
            for k in ('to','orb','ft','three','efg'):
                features.extend([x[k],y[k]])
            records.append({'id':row['id'],'date':day,'season':row['season'],'away':ta,'home':th,'actual':a['pts']+h['pts'],
                            'league':l['pts'],'direct_all':direct,'poss_model':b,'pace_pred':pace,'pace_actual':(a['poss']+h['poss'])/2,
                            'eff_pred':ea+eh,'eff_actual':a['pts']/a['poss']+h['pts']/h['poss'],'rest_a':ra,'rest_h':rh,'pace_gap':abs(x['pace']-y['pace']),'features':features})
        pending.append(row)
    return records

def stats(r,key):
    err=np.asarray([x[key]-x['actual'] for x in r],dtype=float)
    if not len(err):return {'n':0}
    return {'n':len(err),'mae':round(float(np.abs(err).mean()),3),'rmse':round(float(np.sqrt(np.mean(err**2))),3),'bias':round(float(err.mean()),3),'sd':round(float(err.std(ddof=1)),3) if len(err)>1 else None,'err15':int((np.abs(err)>=15).sum())}
def score(r,k):return stats(r,k)['mae']
def fit_models(records):
    a=[x for x in records if x['season']==2025];b=[x for x in records if x['season']==2026];c=[x for x in records if x['season']==2027]
    def arrays(r):return np.array([x['features'] for x in r]),np.array([x['actual'] for x in r])
    X,y=arrays(a);XB,yb=arrays(b);XC,yc=arrays(c)
    factories={'ridge_10':lambda:make_pipeline(StandardScaler(),Ridge(alpha=10)),
               'ridge_100':lambda:make_pipeline(StandardScaler(),Ridge(alpha=100)),
               'ridge_500':lambda:make_pipeline(StandardScaler(),Ridge(alpha=500)),
               'hgb_small':lambda:HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=7,min_samples_leaf=50,l2_regularization=8,learning_rate=.045,random_state=17)}
    validation={}
    for name,f in factories.items():
        m=f().fit(X,y);p=m.predict(XB)
        for r,v in zip(b,p):r[name]=float(v)
        validation[name]=stats(b,name)
    choice=min(validation,key=lambda k:validation[k]['mae'])
    for name,f in factories.items():
        m=f().fit(np.concatenate([X,XB]),np.concatenate([y,yb]));p=m.predict(XC)
        for r,v in zip(c,p):r[name]=float(v)
    # Choose only against 2026; 2027 is not used in model selection.
    for r in b+c:r['context']=r[choice]
    return a,b,c,choice,validation

def diagnostic(rows):
    a=np.asarray([x['actual'] for x in rows]); pp=np.asarray([x['pace_pred'] for x in rows]);pa=np.asarray([x['pace_actual'] for x in rows]);ep=np.asarray([x['eff_pred'] for x in rows]);ea=np.asarray([x['eff_actual'] for x in rows])
    return {'pace_mae':float(np.abs(pp-pa).mean()),'pace_bias':float((pp-pa).mean()),'eff_mae_per_team':float(np.abs(ep-ea).mean()/2),'corr_total_pace_error':float(np.corrcoef(pp*ep-a,pp-pa)[0,1]),'corr_total_eff_error':float(np.corrcoef(pp*ep-a,ep-ea)[0,1])}

def market_eval(records,market):
    lookup={(r['date'],r['away'],r['home']):r for r in records}
    out=[]
    for p in market:
        r=lookup.get((p['giorno'],p['a'],p['h']))
        if r and p.get('q') and p.get('t1') is not None and 'current' in r:
            out.append(dict(r,market=p['t1'],archived=p.get('t1p',r['current'])))
    if not out:return {}
    return {k:stats(out,k) for k in ['archived','current','market','poss_model','context']}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dir',default='.');p.add_argument('--through',default='2026-12-26');p.add_argument('--market');a=p.parse_args()
    base=Path(a.dir);data=json.loads((base/'h1_possessions.json').read_text());official=official_data(base,a.through)
    baseline=current_baseline(official);r=build(data['games'])
    for x in r:x.update(baseline.get(x['id'],{}))
    train,dev,hold,choice,validation=fit_models(r)
    keys=['league','direct_all','poss_model','context']
    common=[x for x in hold if 'current' in x];commondev=[x for x in dev if 'current' in x]
    report={'quality':data['quality'],'official_games':len(official),'counts':{'training':len(train),'development':len(dev),'holdout':len(hold),'paired_current':len(common)},
            'selected':choice,'selection_2026':validation,'development':{k:stats(dev,k) for k in keys},
            'holdout':{k:stats(hold,k) for k in keys},'paired_2026':{k:stats(commondev,k) for k in ['current']+keys},
            'paired_2027':{k:stats(common,k) for k in ['current']+keys},'diagnostic':diagnostic(common),
            'splits':{name:{k:stats([x for x in common if cond(x)],k) for k in ['current','poss_model','context']} for name,cond in [('back_to_back',lambda x:x['rest_a']==1 or x['rest_h']==1),('rested',lambda x:x['rest_a']>1 and x['rest_h']>1),('pace_gap_large',lambda x:x['pace_gap']>=2),('pace_gap_small',lambda x:x['pace_gap']<2)]}}
    if a.market: report['market_51']=market_eval(hold,json.loads(Path(a.market).read_text()))
    orl=[x for x in common if x['date']=='2026-12-26' and {x['away'],x['home']}=={'ORL','TOR'}]
    report['orlando_toronto']=[{k:v for k,v in x.items() if k!='features'} for x in orl]
    (base/'report.json').write_text(json.dumps(report,indent=2));(base/'predictions.json').write_text(json.dumps([{k:v for k,v in x.items() if k!='features'} for x in hold],separators=(',',':')))
    print(json.dumps(report,indent=2))
