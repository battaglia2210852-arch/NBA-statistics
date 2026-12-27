"""Append-only four-way first-half shadow protocol, never modifies production.
Fixed coefficients from 2024/25–2025/26. Same pretip source and lines for all.
"""
from pathlib import Path
from datetime import datetime,timedelta,timezone
from collections import defaultdict,Counter
from statistics import median,mean
import argparse,base64,gzip,hashlib,json,math,re,tempfile,subprocess,urllib.request,concurrent.futures
import numpy as np,pandas as pd
from .projection import lineup_intervals,mixture,exposure,model_rows,code
from .report_parser import parse_official,norm,ET
PROTOCOL='H1-four-way-v1'
MODELS=('A','B','C','D')
ROOT=Path(__file__).resolve().parent
SITE='https://battaglia2210852-arch.github.io/NBA-statistics/'
DATA='https://basketball-data.billmill.org/nba/stats/{name}/season=2027/data.parquet'
ESPN='https://github.com/sportsdataverse/sportsdataverse-data/releases/download/espn_nba_schedules/nba_schedule_2027.csv'
def now():return datetime.now(timezone.utc)
def utc(x):
    d=datetime.fromisoformat(str(x).replace('Z','+00:00'))
    if d.tzinfo is None:raise ValueError('naive timestamp')
    return d.astimezone(timezone.utc)
def digest(b):return hashlib.sha256(b).hexdigest()
def canonical(x):return json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()
def get(url,timeout=45):
    with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'Mozilla/5.0'}),timeout=timeout) as r:b=r.read()
    return b,{'url':url,'fetched_at':now().isoformat(),'sha256':digest(b)}
def artifact(root=ROOT):
    m=json.loads((root/'model_manifest.json').read_text())
    b=base64.b64decode(''.join(f.read_text().strip() for f in sorted(root.glob('model_part_*.txt'))),validate=True)
    if digest(b)!=m['compressed_sha256']:raise ValueError('model compressed checksum mismatch')
    b=gzip.decompress(b)
    if digest(b)!=m['json_sha256']:raise ValueError('model checksum mismatch')
    x=json.loads(b)
    if x['protocol']!=PROTOCOL or x['trained_seasons']!=[2025,2026] or x['alpha']!=100:raise ValueError('wrong frozen model')
    return x,m
def load_sources():
    names=['schedule','team_seasons','player_seasons','game_events','game_rotations','team_game_logs']
    def fetch(n):
        b,m=get(DATA.format(name=n),90)
        if b[:4]!=b'PAR1' or b[-4:]!=b'PAR1':raise ValueError('not parquet: '+n)
        import io
        q=pd.read_parquet(io.BytesIO(b))
        if q.empty:raise ValueError('empty source '+n)
        return n,q,m
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        out=list(pool.map(fetch,names))
    d={k:v for k,v,m in out};meta={k:m for k,v,m in out}
    b,m=get(ESPN,90)
    import io
    d['espn']=pd.read_csv(io.BytesIO(b),usecols=['game_id','game_date','season_type','status_type_completed','away_abbreviation','home_abbreviation','away_score','home_score','away_linescores','home_linescores'],low_memory=False)
    meta['espn']=m
    return d,meta
def lines(s):
    # ESPN schedule stores arrays of dict-like period/value objects.
    if not isinstance(s,str):return []
    z=re.findall(r"['\"]value['\"]\s*:\s*(-?\d+(?:\.\d+)?)",s)
    return [int(float(x)) for x in z]
def espn_index(q):
    out={};ambig=set()
    for r in q[(q.season_type==2)&q.status_type_completed.astype(str).str.lower().eq('true')].itertuples(index=False):
        a,h=lines(r.away_linescores),lines(r.home_linescores)
        if len(a)<4 or len(h)<4 or sum(a)!=r.away_score or sum(h)!=r.home_score:continue
        k=(str(r.game_date),code(r.away_abbreviation),code(r.home_abbreviation))
        if k in out:ambig.add(k)
        out[k]={'id':str(r.game_id),'half':[sum(a[:2]),sum(h[:2])],'full':[int(r.away_score),int(r.home_score)]}
    for k in ambig:out.pop(k,None)
    return out
def team_maps(data):
    q=data['team_seasons'];m={str(r.team_id):code(r.nba_abbrev) for r in q[q.is_nba==True].itertuples(index=False)}
    names={r.full_name:code(r.nba_abbrev) for r in q[q.is_nba==True].itertuples(index=False)}
    names.update({'LA Clippers':'LAC','Los Angeles Clippers':'LAC'})
    return m,names
def final_scores(z,e,l,esp,tm):
    a,h=str(z.away_team_id),str(z.home_team_id)
    pair=esp.get((str(z.game_date),tm.get(a),tm.get(h)))
    if pair is None or e is None or l is None or e.empty or len(l)!=2 or not e.matches_box_score.all() or not {1,2}<=set(e.period):return None
    ids={a,h}
    if set(l.team_id.astype(str))!=ids:return None
    full=e.groupby(e.team_id.astype(str)).pts.sum();first=e[e.period<=2];half=first.groupby(first.team_id.astype(str)).pts.sum()
    logs={str(x.team_id):int(x.pts) for x in l.itertuples(index=False)}
    if [int(full.get(a,-1)),int(full.get(h,-1))]!=pair['full'] or [logs[a],logs[h]]!=pair['full'] or [int(half.get(a,-1)),int(half.get(h,-1))]!=pair['half']:return None
    return pair
def build_history(data,tm,esp):
    ev={str(k):v for k,v in data['game_events'].groupby('game_id',sort=False)}
    rg={str(k):v for k,v in data['game_rotations'].groupby('game_id',sort=False)}
    lg={str(k):v for k,v in data['team_game_logs'].groupby('game_id',sort=False)}
    hist=defaultdict(list);finals={};quality=Counter()
    for z in data['schedule'].itertuples(index=False):
        gid=str(z.game_id)
        if z.game_type!='regular_season' or z.status!='final' or utc(z.start_time)>=now():continue
        a,h=str(z.away_team_id),str(z.home_team_id);day=str(z.game_date)
        scores=final_scores(z,ev.get(gid),lg.get(gid),esp,tm)
        if scores is None:quality['unverified_final']+=1;continue
        finals[gid]={'game_id':gid,'game':tm[a]+' @ '+tm[h],'tip':utc(z.start_time).isoformat(),'actual':sum(scores['half']),'espn_id':scores['id'],'half':scores['half'],'full':scores['full']}
        r=rg.get(gid)
        if r is None or not r.matches_box_score.all():quality['invalid_rotations']+=1;continue
        mix=[lineup_intervals(r[r.team_id.astype(str)==t]) for t in (a,h)]
        if any(m is None for m in mix):quality['invalid_rotations']+=1;continue
        for t,m in zip((a,h),mix):hist[t].append((day,gid,m))
        quality['verified_rotations']+=1
    for v in hist.values():v.sort(key=lambda x:(x[0],x[1]))
    quality['verified_finals']=len(finals)
    return hist,finals,dict(quality)
def score_features(rows,coefs):return sum(v*coefs.get(k,0.) for row in rows for k,v in row.items())
def predictions(mu,prior,teams,status,model):
    pred={k:float(mu) for k in MODELS};supported={k:False for k in MODELS};supported['A']=True
    if len(status)!=2 or not all(prior):return pred,supported
    g={'prior':prior,'prior_exposure':[exposure(m) for m in prior],'teams':teams,'status':status}
    for key,mode,which in [('B','players','minutes'),('C','players','mix'),('D','pairs','mix')]:
        x=model_rows(g,mode,which,model['rates'])
        if x is not None:
            v=mu+score_features(x,model['models'][mode])
            if math.isfinite(v):pred[key]=float(v);supported[key]=True
    return pred,supported
def report_links(html,at):
    pat=r'https://ak-static\.cms\.nba\.com/referee/injury/Injury-Report_(\d{4}-\d\d-\d\d)_(\d\d)_(\d\d)(AM|PM)\.pdf'
    return sorted(set((datetime.strptime(' '.join(m.groups()),'%Y-%m-%d %I %M %p').replace(tzinfo=ET).astimezone(timezone.utc),m.group()) for m in re.finditer(pat,html)),reverse=True)
def pick_report(links,tip,at):
    return next(((p,u) for p,u in links if tip-timedelta(hours=24)<=p<=min(at,tip-timedelta(hours=1))),None)
def normal_over(line,mu,sd):
    def cdf(x):return .5*(1+math.erf((x-mu)/sd/math.sqrt(2)))
    if line==int(line):
        a=1-cdf(line+.5);b=cdf(line-.5);return a/(a+b) if a+b else None
    return 1-cdf(line)
def market_reference(rows,tip,frozen):
    valid={}
    for r in rows:
        try:
            l,o,u=[float(r[k]) for k in ('l','o','u')]
            f=utc(r['fetched_at']);s=utc(r['source_updated_at'])
            book=str(r['b']).strip().casefold()
            if not book or not all(math.isfinite(x) for x in (l,o,u)) or min(o,u)<=1 or not s<=f<=frozen<tip or frozen-s>timedelta(minutes=45):continue
            k=(l,book)
            if k not in valid or f>utc(valid[k]['fetched_at']):
                valid[k]={'book':book,'line':l,'over':o,'under':u,'fetched_at':f.isoformat(),'source_updated_at':s.isoformat(),'market_p':(1/o)/(1/o+1/u)}
        except (ValueError,TypeError,KeyError,OverflowError):continue
    if not valid:return None
    lines=defaultdict(list)
    for (l,b),r in valid.items():lines[l].append(r)
    mid=median([l for l,b in valid]);l=min(lines,key=lambda l:(-len(lines[l]),abs(l-mid),l))
    # One common line per game, no repeated alternate bets.
    return {'line':l,'books':len(lines[l]),'market_p':median(r['market_p'] for r in lines[l]),'quotes':lines[l]}
def freeze(data,source,model,manifest,hist,tm,names,root):
    site_raw,site_meta=get(SITE);html=site_raw.decode()
    site=json.JSONDecoder().raw_decode(html[html.index('const D=')+8:])[0]
    h1=site.get('h1model',{});games={(code(a),code(h)):utc(t) for a,h,t in site.get('games',[])}
    at=now()
    # Protect fixed-season protocol from silently continuing with old effects next season.
    if at.astimezone(ET).date().isoformat()>'2027-04-15':raise ValueError('protocol season review required')
    idx_url='https://official.nba.com/nba-injury-report-2026-27-season/'
    try:raw,index_meta=get(idx_url);links=report_links(raw.decode(errors='replace'),utc(index_meta['fetched_at']))
    except Exception as e:links=[];index_meta={'error':type(e).__name__}
    pn=defaultdict(set)
    for r in data['player_seasons'].itertuples(index=False):pn[norm(r.name)].add(str(r.player_id))
    # Exact current model forecast and exact NBA schedule; T-30 minimum for receipt.
    out=[];skips=[];cache={}
    for z in data['schedule'].itertuples(index=False):
        a,h=str(z.away_team_id),str(z.home_team_id);tip=utc(z.start_time)
        if z.game_type!='regular_season' or z.status!='scheduled' or a not in tm or h not in tm or not at+timedelta(minutes=30)<tip<=at+timedelta(hours=4):continue
        key=tm[a]+' @ '+tm[h];day=tip.astimezone(ET).date().isoformat();bm=h1.get('games',{}).get(key)
        try: data_age=(datetime.fromisoformat(day).date()-datetime.fromisoformat(str(h1.get('through'))).date()).days
        except (ValueError,TypeError):data_age=999
        if not h1.get('fresh') or not bm or games.get((tm[a],tm[h]))!=tip or not 1<=data_age<=2:
            skips.append({'game':key,'reason':'exact fresh historical baseline unavailable'});continue
        try:
            mu=float(bm['mu']);sd=float(bm['sd'])
            if not math.isfinite(mu) or not math.isfinite(sd) or sd<=0:raise ValueError()
        except (ValueError,TypeError,KeyError):continue
        prior=[];history_days=[]
        for t in [a,h]:
            old=[x for x in hist.get(t,[]) if x[0]<day][-10:]
            prior.append(mixture([m for d,g,m in old]) if len(old)>=8 else None)
            history_days.append([{'day':d,'game_id':g} for d,g,m in old])
        qualified=pick_report(links,tip,at);st={};unknown=[];report=None
        if qualified:
            pub,url=qualified
            if url not in cache:
                try:
                    pdf,meta=get(url)
                    with tempfile.TemporaryDirectory() as d:
                        f=Path(d)/'r.pdf';f.write_bytes(pdf);text=subprocess.check_output(['pdftotext','-layout',str(f),'-'],timeout=20).decode()
                    cache[url]=(parse_official(text,pub,names),{**meta,'published_at':pub.isoformat()})
                except Exception as e:cache[url]=(None,{'url':url,'error':type(e).__name__})
            sec,report=cache[url]
            if sec:
                for t,c in [(a,tm[a]),(h,tm[h])]:
                    rows=sec.get((day,key,c),{})
                    if rows.get('submission')!='submitted':break
                    st[t]={}
                    for r in rows.get('rows',[]):
                        ids=pn[norm(r['name'])];stt=r['status'].lower()
                        if len(ids)!=1 or stt not in model['rates']:unknown.append(r['name']);continue
                        pid=next(iter(ids))
                        if pid in st[t] and st[t][pid]!=stt:unknown.append(r['name']);continue
                        st[t][pid]=stt
        if unknown:st={}
        pred,support=predictions(mu,prior,[a,h],st,model)
        frozen=now()
        if frozen>tip-timedelta(minutes=30):skips.append({'game':key,'reason':'after T-30'});continue
        market=market_reference(site.get('tempi',{}).get(key,{}).get('h1',[]),tip,frozen)
        if market:market['probabilities']={k:normal_over(market['line'],v,sd) for k,v in pred.items()}
        center=math.floor(mu)+.5
        row={'game_id':str(z.game_id),'game':key,'tip':tip.isoformat(),'frozen_at':frozen.isoformat(),'protocol':PROTOCOL,
             'model_sha256':manifest['json_sha256'],'site':{**site_meta,'generated_label':site.get('agg'),'model_version':h1.get('version'),'through':h1.get('through')},
             'predictions':pred,'supported':support,'sd':sd,'synthetic_lines':[center+x for x in (-10,-5,0,5,10)],
             'report':report,'unknown_names':unknown,'reported_teams':len(st),'history':history_days,'market':market,'source_manifests':dict(source)}
        out.append(row)
    return out,skips,index_meta,site_meta
def write_receipts(root,rows):
    count=0
    for r in rows:
        payload=canonical(r);folder=root/'receipts'/r['game_id'];folder.mkdir(parents=True,exist_ok=True)
        ts=utc(r['frozen_at']).strftime('%Y%m%dT%H%M%S%fZ')
        f=folder/(ts+'-'+digest(payload)[:12]+'.json')
        if f.exists():continue
        with f.open('x') as x:json.dump({'sha256':digest(payload),'payload':r},x,ensure_ascii=False,sort_keys=True,allow_nan=False)
        count+=1
    return count
def select_receipts(root,model_hash):
    chosen={};invalid=0
    for f in sorted((root/'receipts').glob('*/*.json')):
        try:
            wrapper=json.loads(f.read_text());r=wrapper['payload'];t=utc(r['frozen_at']);tip=utc(r['tip'])
            if digest(canonical(r))!=wrapper['sha256'] or r['game_id']!=f.parent.name or r['protocol']!=PROTOCOL or r['model_sha256']!=model_hash or set(r['predictions'])!=set(MODELS) or t>tip-timedelta(minutes=30):raise ValueError('invalid receipt')
            if utc(r['site']['fetched_at'])>t or any(utc(v['fetched_at'])>t for v in r['source_manifests'].values()):raise ValueError('source acquired after freeze')
            if any(r['supported'][k] for k in MODELS[1:]):
                p=r['report']
                if not p or not tip-timedelta(hours=24)<=utc(p['published_at'])<=tip-timedelta(hours=1) or utc(p['fetched_at'])>t:raise ValueError('invalid report timing')
            if r['game_id'] not in chosen or t>utc(chosen[r['game_id']][0]['frozen_at']):chosen[r['game_id']]=(r,wrapper['sha256'])
        except Exception:invalid+=1
    return chosen,invalid
def evaluate_receipts(chosen,finals,root):
    results=[];pending=[];invalid=[]
    for gid,(r,sha) in chosen.items():
        p=root/'results'/f'{gid}.json'
        if p.exists():
            old=json.loads(p.read_text())
            if old['receipt_sha256']!=sha:invalid.append({'game_id':gid,'reason':'receipt changed after score'});continue
            results.append(old);continue
        f=finals.get(gid)
        if not f:pending.append(gid);continue
        if r['tip']!=f['tip'] or r['game']!=f['game']:invalid.append({'game_id':gid,'reason':'final identity/tip mismatch'});continue
        result={'game_id':gid,'game':r['game'],'tip':r['tip'],'frozen_at':r['frozen_at'],'receipt_sha256':sha,'actual':f['actual'],'predictions':r['predictions'],'supported':r['supported'],'sd':r['sd'],'synthetic_lines':r['synthetic_lines'],'market':r['market'],'final':f,'scored_at':now().isoformat()}
        p.parent.mkdir(parents=True,exist_ok=True)
        with p.open('x') as o:json.dump(result,o,indent=2,ensure_ascii=False,allow_nan=False)
        results.append(result)
    return results,pending,invalid
def logmetrics(p,y):
    if not p:return {'n':0}
    p=np.clip(np.asarray(p),.001,.999);y=np.asarray(y)
    return {'n':len(y),'brier':float(np.mean((p-y)**2)),'logloss':float(-np.mean(y*np.log(p)+(1-y)*np.log(1-p)))}
def compare(rows):
    if not rows:return {k:{'n':0} for k in MODELS}
    out={}
    for k in MODELS:
        e=np.array([r['predictions'][k]-r['actual'] for r in rows]);p=[];y=[]
        for r in rows:
            for l in r['synthetic_lines']:p.append(normal_over(l,r['predictions'][k],r['sd']));y.append(int(r['actual']>l))
        out[k]={'n':len(e),'mae':float(np.mean(abs(e))),'rmse':float(np.sqrt(np.mean(e**2))),'bias':float(np.mean(e)),'errors15':int(sum(abs(e)>=15)),'synthetic_probability':logmetrics(p,y)}
        cp=np.maximum(p,1-np.asarray(p));cy=np.where(np.asarray(p)>=.5,y,1-np.asarray(y));i=cp>=.75
        out[k]['confidence75']={'n':int(i.sum()),'mean_probability':float(cp[i].mean()) if i.any() else None,'observed':float(cy[i].mean()) if i.any() else None}
    return out
def market_score(rows):
    out={}
    use=[r for r in rows if r.get('market') and r['actual']!=r['market']['line']]
    for k in ('market',)+MODELS:
        p=[r['market']['market_p'] if k=='market' else r['market']['probabilities'][k] for r in use];y=[int(r['actual']>r['market']['line']) for r in use]
        out[k]=logmetrics(p,y)
    return out
def paired_ci(rows,k):
    by=defaultdict(list)
    for r in rows:by[utc(r['tip']).astimezone(ET).date().isoformat()].append(abs(r['predictions'][k]-r['actual'])-abs(r['predictions']['A']-r['actual']))
    if len(by)<10:return None
    s=np.array([sum(v) for v in by.values()]);c=np.array([len(v) for v in by.values()]);ix=np.random.default_rng(42).integers(0,len(s),(4000,len(s)))
    return [float(v) for v in np.quantile(s[ix].sum(1)/c[ix].sum(1),[.025,.975])]
def summary(root,chosen,results,pending,invalid,integrity,quality,skips,meta):
    common=[r for r in results if all(r['supported'].values())]
    n=len(results)
    out={'protocol':PROTOCOL,'updated_at':now().isoformat(),'target_completed_games':300,'completed':n,'pending':len(pending),'common_supported':len(common),
         'market_games':sum(bool(r.get('market')) and r['actual']!=r['market']['line'] for r in results),'unique_games_frozen':len(chosen),
         'support':{k:sum(r['supported'][k] for r in results) for k in MODELS},'all':compare(results),'common_supported_metrics':compare(common),
         'market_same_line_at_freeze':market_score(results),'paired_mae_ci95_by_day':{k:paired_ci(results,k) for k in MODELS[1:]},
         'integrity_rejected_receipts':integrity,'invalid_results':invalid,'source_quality':quality,'last_run_skips':skips,'sources':meta,
         'gate':'Research only; >=300 completed and >=100 all-supported, >=8 weeks, paired uncertainty, no automatic promotion. Market at freeze, not closing.'}
    days=sorted({utc(r['tip']).astimezone(ET).date() for r in results})
    span=(days[-1]-days[0]).days+1 if days else 0
    out['observed_span_days']=span
    out['review_threshold_met']=n>=300 and len(common)>=100 and span>=56
    root.mkdir(parents=True,exist_ok=True);(root/'latest.json').write_text(json.dumps(out,indent=2,ensure_ascii=False,allow_nan=False))
    table=['# H1 shadow comparison — '+out['updated_at'],'','Research only — no production change.','',f'Completed: {n} / 300 | Pending: {len(pending)} | All supported: {len(common)} | Timestamped market lines: {out["market_games"]}','','| Model | Games | MAE | RMSE | Brier | 15+ point errors |','|---|---:|---:|---:|---:|---:|']
    for k in MODELS:
        q=out['all'][k]
        table.append(f'| {k} | {q["n"]} | '+(f'{q["mae"]:.3f} | {q["rmse"]:.3f} | {q["synthetic_probability"]["brier"]:.5f} | {q["errors15"]} |' if q["n"] else '— | — | — | — |'))
    table.extend(['', 'A = published current baseline; B = minutes; C = lineup mixture; D = player pairs. Synthetic lines used for comparable probability metrics. Same-line market metrics are in latest.json.', '', f'Initial review threshold met: {out["review_threshold_met"]}. No automatic promotion.'])
    (root/'latest.md').write_text('\n'.join(table)+'\n')
    return out
def main(root):
    root.mkdir(parents=True,exist_ok=True);model,m=artifact();data,source=load_sources();tm,names=team_maps(data);esp=espn_index(data['espn'])
    hist,finals,quality=build_history(data,tm,esp)
    try:rows,skips,idx,site=freeze(data,source,model,m,hist,tm,names,root);source['report_index']=idx;source['site']=site
    except Exception as e:rows=[];skips=[{'error':'freeze: '+str(e)}]
    new=write_receipts(root,rows);chosen,invalid=select_receipts(root,m['json_sha256']);res,pending,bad=evaluate_receipts(chosen,finals,root)
    out=summary(root,chosen,res,pending,bad,invalid,quality,skips,source);out['new_receipts']=new
    print(json.dumps(out,indent=2,ensure_ascii=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args();main(Path(a.out))
