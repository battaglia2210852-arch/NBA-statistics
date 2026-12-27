"""Read-only pre-tip information audit. No changes to production predictions.
Archive only observations made before scheduled tip, with provider provenance.
"""
import argparse, concurrent.futures, gzip, hashlib, json, math, re, subprocess, tempfile, unicodedata, urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from statistics import median
from zoneinfo import ZoneInfo
ET=ZoneInfo('America/New_York')
ROME=ZoneInfo('Europe/Rome')
ROOT='https://site.api.espn.com/apis/site/v2/sports/basketball/nba/'
ALIASES={'NYK':'NY','GSW':'GS','SAS':'SA','NOP':'NO','UTA':'UTAH','BKN':'BKN','BRK':'BKN','PHO':'PHX','WAS':'WSH'}
STATUS=re.compile(r'^(Out|Doubtful|Questionable|Probable|Available|NOT YET SUBMITTED|No Injuries to Report)$',re.I)
def now():return datetime.now(timezone.utc)
def dt(s):
    if not s:return None
    d=datetime.fromisoformat(s.replace('Z','+00:00'))
    if d.tzinfo is None:raise ValueError('timestamp without timezone')
    return d.astimezone(timezone.utc)
def code(s):return ALIASES.get(s,s)
def norm(s):return ''.join(c for c in unicodedata.normalize('NFKD',s.casefold()) if c.isalnum() and not unicodedata.combining(c))
def fetch(url):
    with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'Mozilla/5.0'}),timeout=15) as r:return r.read(),now().isoformat()
def get_json(url):
    b,t=fetch(url);return json.loads(b),t
def read_site(path):
    s=Path(path).read_text();return json.JSONDecoder().raw_decode(s[s.index('const D=')+8:])[0]
def fixtures(data):
    out=[]
    for e in data['events']:
        c=e['competitions'][0];teams={x['homeAway']:x['team'] for x in c['competitors']}
        if set(teams)!={'away','home'}:continue
        out.append({'id':str(e['id']),'tip':dt(e['date']).isoformat(),'state':c.get('status',e['status'])['type']['state'],
                    'teams':[{ 'id':str(teams[k]['id']),'code':code(teams[k]['abbreviation']),'name':teams[k]['displayName']} for k in ('away','home')]})
    return out
def roster_payload(p,tid,fetched):
    if str(p.get('team',{}).get('id'))!=tid or p.get('status')!='success':raise ValueError('roster wrong team or invalid')
    a=p['athletes']
    if not isinstance(a,list) or not 8<=len(a)<=25:raise ValueError('unexpected roster size')
    ids={str(x['id']):{'id':str(x['id']),'name':x['displayName'],'roster_status':(x.get('status') or {}).get('name')} for x in a}
    if len(ids)!=len(a):raise ValueError('duplicate roster athletes')
    return {'fetched_at':fetched,'source_timestamp':p.get('timestamp'),'source':ROOT+'teams/'+tid+'/roster','players':ids}
def espn_statuses(p):
    if p.get('status')!='success' or not isinstance(p.get('injuries'),list):raise ValueError('invalid injury payload')
    out={};ambiguous=set()
    for group in p['injuries']:
        tid=str(group['id'])
        for row in group['injuries']:
            a=row['athlete'];aid=a.get('id')
            if not aid:
                matches={m.group(1) for l in a.get('links',[]) if (m:=re.search(r'/id/(\d+)(?:/|$)',l.get('href','')))}
                if len(matches)==1:aid=next(iter(matches))
            if not aid or str((a.get('team') or {}).get('id',tid))!=tid:continue
            k=(tid,str(aid))
            r={'status':row['status'],'updated_at':row.get('date'),'name':a['displayName']}
            if k in out and out[k]!=r:ambiguous.add(k)
            out[k]=r
    for k in ambiguous:out.pop(k,None)
    return out
def official_links(html,at):
    pat=r'https://ak-static\.cms\.nba\.com/referee/injury/Injury-Report_(\d{4}-\d\d-\d\d)_(\d\d)_(\d\d)(AM|PM)\.pdf'
    result=[]
    for m in re.finditer(pat,html):
        t=datetime.strptime(' '.join(m.groups()),'%Y-%m-%d %I %M %p').replace(tzinfo=ET).astimezone(timezone.utc)
        if at-timedelta(hours=36)<=t<=at:result.append((t,m.group()))
    return sorted(set(result),reverse=True)
def parse_official(text,report_time,team_names):
    # PDF layout column offsets vary by page. Split visually separated columns, carry team/matchup across pages.
    header=re.search(r'Injury Report:\s*(\d{2}/\d{2}/\d{2}\s+\d{2}:\d{2}\s+[AP]M)',text)
    if not header:raise ValueError('missing report header')
    published=datetime.strptime(header.group(1),'%m/%d/%y %I:%M %p').replace(tzinfo=ET).astimezone(timezone.utc)
    if published!=report_time:raise ValueError('report timestamp mismatch')
    day=None;match=None;team=None;sections={};unparsed=0
    for line in text.splitlines():
        bits=re.split(r'\s{2,}',line.strip())
        if not bits or not bits[0]:continue
        if re.fullmatch(r'\d{2}/\d{2}/\d{4}',bits[0]):
            day=datetime.strptime(bits[0],'%m/%d/%Y').date().isoformat();match=None;team=None
        for bit in bits:
            if re.fullmatch(r'[A-Z]{2,3}@[A-Z]{2,3}',bit):
                match=' @ '.join(code(x) for x in bit.split('@'));team=None
            if bit in team_names:
                team=team_names[bit]
                if day and match:sections.setdefault((day,match,team),{'submission':'unknown','rows':[]})
        if not day or not match or not team:continue
        idx=next((i for i,x in enumerate(bits) if STATUS.fullmatch(x)),None)
        if idx is None:continue
        section=sections[(day,match,team)];st=bits[idx]
        if st.upper()=='NOT YET SUBMITTED':section['submission']='not_submitted';continue
        if st.lower()=='no injuries to report':section['submission']='submitted';continue
        if idx==0 or ',' not in bits[idx-1]:unparsed+=1;continue
        last,first=bits[idx-1].split(',',1)
        section['submission']='submitted';section['rows'].append({'name':first.strip()+' '+last.strip(),'status':st,'source_name':bits[idx-1]})
    if not sections or unparsed:raise ValueError(f'PDF schema incomplete: {len(sections)} sections, {unparsed} unparsed status rows')
    return sections
def official_report(at,teams):
    year=at.astimezone(ET).year-(at.astimezone(ET).month<9)
    index=f'https://official.nba.com/nba-injury-report-{year}-{str(year+1)[-2:]}-season/'
    raw,_=fetch(index);links=official_links(raw.decode(errors='replace'),at)
    errors=[]
    for published,url in links[:3]:
        try:
            pdf,fetched=fetch(url)
            with tempfile.TemporaryDirectory() as t:
                f=Path(t)/'report.pdf';f.write_bytes(pdf)
                text=subprocess.check_output(['pdftotext','-layout',str(f),'-'],timeout=20).decode()
            sections=parse_official(text,published,teams)
            return sections,{'source':url,'published_at':published.isoformat(),'fetched_at':fetched,'sha256':hashlib.sha256(pdf).hexdigest()}
        except Exception as e:errors.append(str(e))
    raise ValueError('official report unavailable: '+'; '.join(errors))
def status_class(s):
    s=(s or '').casefold().replace('-',' ')
    if s in ('out','suspended','suspension'):return 'out'
    if s in ('available','healthy','active'):return 'available'
    if s in ('doubtful','questionable','probable'):return s
    if s in ('day to day','game time decision'):return 'uncertain'
    return 'unknown'
def team_audit(team,roster,site,espn,section):
    sid=team['id'];sc=team['code'];listed={str(p['id']):p for p in site.get('players',[]) if p['sq']==sc}
    if not roster:return {'team':sc,'roster_ok':False,'known_site_players':len(listed),'official_submission':section.get('submission','unknown'),'error':'roster unavailable'}
    players=roster['players'];match=section.get('rows',[]);by_name={}
    for aid,p in players.items():by_name.setdefault(norm(p['name']),[]).append(aid)
    official={}; unmatched=[];duplicates=[]
    for o in match:
        ids=by_name.get(norm(o['name']),[])
        if len(ids)!=1:unmatched.append(o);continue
        if ids[0] in official:duplicates.append(ids[0]);continue
        official[ids[0]]=o
    for aid in duplicates:official.pop(aid,None)
    rows=[]
    for aid,r in players.items():
        p=listed.get(aid);esp=espn.get((sid,aid));off=official.get(aid)
        official_st=off['status'] if off else None;espn_st=esp['status'] if esp else None
        row={'id':aid,'name':r['name'],'in_site':p is not None,'site_status':p.get('injury_status') if p else None,
             'official_status':official_st,'espn_status':espn_st,'espn_updated_at':esp.get('updated_at') if esp else None,
             'effective_status':('conflict' if off and esp and status_class(official_st)!=status_class(espn_st) else official_st or espn_st or 'unconfirmed'),
             'status_source':'NBA injury report + ESPN' if off and esp else 'NBA injury report' if off else 'ESPN' if esp else 'none',
             'source_disagreement':bool(off and esp and status_class(official_st)!=status_class(espn_st))}
        if p:row['historical_minutes']=p.get('amin')
        rows.append(row)
    return {'team':sc,'roster_ok':True,'roster_count':len(players),'source_timestamp':roster['source_timestamp'],'fetched_at':roster['fetched_at'],
            'official_submission':section.get('submission','unknown'),'official_unmatched':unmatched,'official_duplicate_ids':duplicates,
            'missing_from_site':[p['name'] for p in rows if not p['in_site']],
            'not_on_roster':[p['n'] for aid,p in listed.items() if aid not in players],
            'source_disagreements':[p['name'] for p in rows if p['source_disagreement']],
            'players':rows}
def over(line,mu,sd):
    def cdf(x):return .5*(1+math.erf((x-mu)/sd/math.sqrt(2)))
    if line==int(line):
        o=1-cdf(line+.5);u=cdf(line-.5);return o/(o+u) if o+u else None
    return 1-cdf(line)
def quote_audit(rows,tip,captured,model):
    valid=[];rejected={}
    for r in rows:
        try:
            l,o,u=[float(r[k]) for k in ('l','o','u')]
            if not all(math.isfinite(x) for x in (l,o,u)) or min(o,u)<=1 or not str(r.get('b','')).strip():raise ValueError('invalid_quote')
            fetched=dt(r.get('fetched_at'));source=dt(r.get('source_updated_at'))
            if not fetched or not source:raise ValueError('missing_timestamp')
            if not source<=fetched<=captured<tip:raise ValueError('timestamp_order')
            if captured-source>timedelta(minutes=45):raise ValueError('stale_source')
            valid.append({'book':r['b'],'line':l,'over':o,'under':u,'fetched_at':fetched.isoformat(),'source_updated_at':source.isoformat(),
                          'market_over_no_vig':(1/o)/(1/o+1/u),'model_over':over(l,model['mu'],model['sd']) if model else None})
        except (ValueError,TypeError,KeyError) as e:
            k=str(e);rejected[k]=rejected.get(k,0)+1
    # Compare one consensus per exact line; deduplicate bookmakers (latest observation).
    by={}
    for r in valid:
        k=(r['line'],r['book'].strip().casefold())
        if k not in by or r['fetched_at']>by[k]['fetched_at']:by[k]=r
    lines=[]
    for l in sorted({k[0] for k in by}):
        rr=[v for k,v in by.items() if k[0]==l];m=median(x['market_over_no_vig'] for x in rr);p=rr[0]['model_over']
        lines.append({'line':l,'books':len(rr),'market_over_no_vig':m,'model_over':p,'gap_pp':100*(p-m) if p is not None else None})
    return {'received':len(rows),'valid':len(by),'rejected':rejected,'lines':lines,'quotes':list(by.values())}
def valid_fresh(timestamp,at,max_minutes):
    try:
        t=dt(timestamp);return bool(t and timedelta(0)<=at-t<=timedelta(minutes=max_minutes))
    except (ValueError,TypeError):return False
def build_snapshot(site,fs,rosters,espn,official,meta,captured):
    output=[]
    site_games={(code(a),code(h)):dt(t) for a,h,t in site.get('games',[])}
    h1=site.get('h1model',{});official_meta=meta.get('official',{})
    for g in fs:
        tip=dt(g['tip'])
        if g['state']!='pre' or not captured<tip<=captured+timedelta(hours=26):continue
        a,h=g['teams'];key=a['code']+' @ '+h['code'];day=tip.astimezone(ET).date().isoformat()
        teams=[team_audit(t,rosters.get(t['id']),site,espn,official.get((day,key,t['code']),{})) for t in (a,h)]
        mod=h1.get('games',{}).get(key) if h1.get('fresh') and site_games.get((a['code'],h['code']))==tip else None
        model={'version':h1.get('version'),'through':h1.get('through'),'mu':mod['mu'],'sd':mod['sd'],'site_generated_label':site.get('agg'),'historical_data_through':site.get('data')} if mod and mod.get('sd',0)>0 else None
        quotes=quote_audit(site.get('tempi',{}).get(key,{}).get('h1',[]),tip,captured,model)
        roster_fresh=all(t['roster_ok'] and valid_fresh(t.get('source_timestamp'),captured,45) for t in teams)
        off_fresh=valid_fresh(official_meta.get('published_at'),captured,120)
        off_complete=all(t['official_submission']=='submitted' and not t.get('official_unmatched') and not t.get('official_duplicate_ids') for t in teams)
        espn_fresh=valid_fresh(meta.get('espn',{}).get('source_timestamp'),captured,45)
        integrity={'rosters_fresh':roster_fresh,'official_fresh':off_fresh,'official_complete':off_complete,'espn_fresh':espn_fresh,'model_available':bool(model),'timestamped_h1':quotes['valid']>0,'roster_coverage_complete':all(t['roster_ok'] and not t.get('missing_from_site') and not t.get('not_on_roster') for t in teams),'no_status_conflicts':all(t['roster_ok'] and not t.get('source_disagreements') for t in teams)}
        output.append({'game_id':g['id'],'game':key,'tip':g['tip'],'captured_at':captured.isoformat(),'minutes_to_tip':round((tip-captured).total_seconds()/60,1),'nba_day':day,'teams':teams,'model':model,'quotes':quotes,'integrity':integrity,'research_complete':all(integrity.values())})
    return {'version':1,'captured_at':captured.isoformat(),'sources':meta,'games':output}
def collect(site):
    at=now();today=at.astimezone(ET).date();fs=[];meta={'errors':[]}
    for day in (today,today+timedelta(days=1)):
        try:
            p,t=get_json(ROOT+'scoreboard?dates='+day.strftime('%Y%m%d'));fs.extend(fixtures(p));meta.setdefault('scoreboards',[]).append({'day':day.isoformat(),'fetched_at':t})
        except Exception as e:meta['errors'].append('scoreboard '+day.isoformat()+': '+str(e))
    teams={t['name']:t['code'] for g in fs for t in g['teams']}
    tids={t['id'] for g in fs if g['state']=='pre' and at<dt(g['tip'])<=at+timedelta(hours=26) for t in g['teams']}
    rosters={};espn={};official={}
    def one(tid):
        p,t=get_json(ROOT+'teams/'+tid+'/roster');return roster_payload(p,tid,t)
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        jobs={pool.submit(one,tid):tid for tid in tids}
        for f in concurrent.futures.as_completed(jobs):
            try:rosters[jobs[f]]=f.result()
            except Exception as e:meta['errors'].append('roster '+jobs[f]+': '+str(e))
    try:
        p,t=get_json(ROOT+'injuries');espn={k:v for k,v in espn_statuses(p).items() if v.get('updated_at') and dt(v['updated_at'])<=dt(t)};meta['espn']={'source':ROOT+'injuries','fetched_at':t,'source_timestamp':p.get('timestamp')}
    except Exception as e:meta['errors'].append('ESPN injuries: '+str(e))
    try:official,meta['official']=official_report(now(),teams)
    except Exception as e:meta['errors'].append('NBA official: '+str(e))
    return build_snapshot(site,fs,rosters,espn,official,meta,now())
def checkpoints(root,snap):
    # Choose the closest observation at or BEFORE the cutoff; no retrospective fill from after it.
    latest={g['game_id']:g for g in snap['games']};chosen={}
    at=dt(snap['captured_at'])
    for path in sorted(root.glob('*.json.gz')):
        try:
            file_at=datetime.strptime(path.name,'%Y%m%dT%H%M%SZ.json.gz').replace(tzinfo=timezone.utc)
            if at-file_at>timedelta(hours=52):continue
            with gzip.open(path,'rt',encoding='utf8') as f:old=json.load(f)
            for g in old['games']:
                if g['game_id'] not in latest or g['tip']!=latest[g['game_id']]['tip']:continue
                t=dt(g['captured_at']);tip=dt(g['tip'])
                for minutes,tolerance in [(1440,60),(360,45),(60,30),(15,30)]:
                    cutoff=tip-timedelta(minutes=minutes)
                    if not cutoff-timedelta(minutes=tolerance)<=t<=cutoff:continue
                    k=(g['game_id'],minutes)
                    if k not in chosen or t>dt(chosen[k]['captured_at']):chosen[k]=g
        except (OSError,ValueError,KeyError):continue
    return {gid:{str(m):({'captured_at':chosen[(gid,m)]['captured_at'],'minutes_to_tip':chosen[(gid,m)]['minutes_to_tip'],'complete':chosen[(gid,m)]['research_complete']} if (gid,m) in chosen else None) for m in (1440,360,60,15)} for gid in latest}
def save(snap,root):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    name=dt(snap['captured_at']).strftime('%Y%m%dT%H%M%SZ')+'.json.gz'
    path=root/name
    with gzip.open(path,'xt',encoding='utf8') as f:json.dump(snap,f,separators=(',',':'),ensure_ascii=False)
    report={'captured_at':snap['captured_at'],'games':len(snap['games']),'complete':sum(g['research_complete'] for g in snap['games']),'errors':snap['sources']['errors'],
            'summary':[{'game':g['game'],'minutes_to_tip':g['minutes_to_tip'],'integrity':g['integrity'],'quotes':{k:g['quotes'][k] for k in ('received','valid','rejected')},'teams':[{k:t[k] for k in ('team','roster_ok','missing_from_site','not_on_roster','source_disagreements','official_submission') if k in t} for t in g['teams']]} for g in snap['games']]}
    report['checkpoints']=checkpoints(root,snap)
    (root/'latest.json').write_text(json.dumps(report,indent=2,ensure_ascii=False));return report
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--html',default='docs/index.html');p.add_argument('--out',default='prematch_history');a=p.parse_args()
    print(json.dumps(save(collect(read_site(a.html)),a.out),indent=2,ensure_ascii=False))
