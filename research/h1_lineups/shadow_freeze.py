"""One prospective frozen H1 receipt, no production writes.
Selected 2026 validation candidate B_minutes_100, training seasons 2025+2026.
For a first live trial, use official PDF published by T-60, exact game mapping,
and freeze no later than T-30. Prior rotations are restricted through Dec 26.
"""
from pathlib import Path
from datetime import datetime,timedelta,timezone
from collections import defaultdict
import sys,json,re,hashlib,subprocess,tempfile,urllib.request
import numpy as np,pandas as pd
from experiment_lineups import load,fit,rates,mixture,exposure,model_rows,code
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'absence'));sys.path.insert(0,str(HERE.parent/'h1_absences'))
from report_parser import parse_official,norm,ET
def now():return datetime.now(timezone.utc)
def get(url):
    with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'Mozilla/5.0'}),timeout=15) as r:b=r.read()
    return b,now()
def links(html,at):
    pat=r'https://ak-static\.cms\.nba\.com/referee/injury/Injury-Report_(\d{4}-\d\d-\d\d)_(\d\d)_(\d\d)(AM|PM)\.pdf'
    return sorted(set((datetime.strptime(' '.join(m.groups()),'%Y-%m-%d %I %M %p').replace(tzinfo=ET).astimezone(timezone.utc),m.group()) for m in re.finditer(pat,html)),reverse=True)
def main(base,path):
    rows,_,status=load(base,path)
    train=[r for r in rows if r['season'] in (2025,2026)]
    model=fit(train,'players',100);p=rates(status,[2025,2026])
    tm=pd.read_parquet(path/'team_seasons_2027.parquet');s=pd.read_parquet(path/'schedule_2027.parquet')
    labels={code(r.nba_abbrev):str(r.team_id) for r in tm[tm.is_nba==True].itertuples(index=False)}
    names={r.full_name:code(r.nba_abbrev) for r in tm[tm.is_nba==True].itertuples(index=False)}
    names.update({'LA Clippers':'LAC','Los Angeles Clippers':'LAC'})
    reverse={v:k for k,v in labels.items()}
    pn=pd.read_parquet(path/'player_seasons_2027.parquet');pnmap=defaultdict(set)
    for r in pn.itertuples(index=False):pnmap[norm(r.name)].add(str(r.player_id))
    # Historical actual lineups are used only for completed games strictly before the live date.
    hist=defaultdict(list)
    for g in rows:
        for t,m in zip(g['teams'],g['mix']):hist[t].append((g['date'],m))
    url='https://battaglia2210852-arch.github.io/NBA-statistics/'
    raw,site_at=get(url);html=raw.decode();site=json.JSONDecoder().raw_decode(html[html.index('const D=')+8:])[0]
    h1=site.get('h1model',{});site_games={(code(a),code(h)):datetime.fromisoformat(t).astimezone(timezone.utc) for a,h,t in site['games']}
    at=now();year=at.astimezone(ET).year-(at.astimezone(ET).month<9)
    index=f'https://official.nba.com/nba-injury-report-{year}-{str(year+1)[-2:]}-season/'
    index_html,index_at=get(index);l=links(index_html.decode(errors='replace'),index_at)
    cached={};out=[];skips=[]
    for z in s.itertuples(index=False):
        a,h=str(z.away_team_id),str(z.home_team_id);tip=z.start_time.to_pydatetime()
        if z.status!='scheduled' or a not in reverse or h not in reverse or not(at+timedelta(minutes=30)<tip<=at+timedelta(hours=12)):continue
        side=(reverse[a],reverse[h]);key=' @ '.join(side);day=tip.astimezone(ET).date().isoformat()
        base_mu=h1.get('games',{}).get(key)
        if not h1.get('fresh') or not base_mu or site_games.get(side)!=tip:skips.append({'game':key,'reason':'exact fresh site forecast unavailable'});continue
        candidates=[(t,u) for t,u in l if tip-timedelta(hours=24)<=t<=min(index_at,tip-timedelta(hours=1))]
        if not candidates:skips.append({'game':key,'reason':'no eligible report'});continue
        pub,report_url=candidates[0]
        if report_url not in cached:
            try:
                b,lab=get(report_url)
                with tempfile.TemporaryDirectory() as d:
                    f=Path(d)/'r.pdf';f.write_bytes(b);txt=subprocess.check_output(['pdftotext','-layout',str(f),'-']).decode()
                cached[report_url]=(parse_official(txt,pub,names),{'url':report_url,'published_at':pub.isoformat(),'fetched_at':lab.isoformat(),'sha256':hashlib.sha256(b).hexdigest()})
            except Exception as e:cached[report_url]=(None,{'error':str(e)})
        sections,source=cached[report_url]
        if not sections:skips.append({'game':key,'reason':'report parse failed'});continue
        st={};unmatched=[]
        for t,c in zip([a,h],side):
            sec=sections.get((day,key,c),{})
            if sec.get('submission')!='submitted':break
            st[t]={}
            for r in sec.get('rows',[]):
                ids=pnmap[norm(r['name'])]
                if len(ids)!=1:unmatched.append(r['name']);continue
                st[t][next(iter(ids))]=r['status'].lower()
        prior=[mixture([m for d,m in hist[t] if d<day][-10:]) if len([m for d,m in hist[t] if d<day])>=8 else None for t in (a,h)]
        supported=len(st)==2 and not unmatched and all(prior)
        adj=0.
        if supported:
            g={'prior':prior,'prior_exposure':[exposure(m) for m in prior],'teams':[a,h],'status':st}
            x=model_rows(g,'players','minutes',p)
            if x is None:supported=False
            else:
                v,m=model;adj=float(sum(m.predict(v.transform(x))))
        frozen=now()
        if frozen>tip-timedelta(minutes=30):skips.append({'game':key,'reason':'freeze after T-30'});continue
        out.append({'game_id':str(z.game_id),'game':key,'tip':tip.isoformat(),'frozen_at':frozen.isoformat(),'site_version':h1.get('version'),'baseline_mu':base_mu['mu'],'baseline_sd':base_mu['sd'],'candidate_mu':base_mu['mu']+adj,'adjustment':adj,'supported':bool(supported),'unmatched_report_names':unmatched,'report':source,'report_age_min':(frozen-pub).total_seconds()/60,'reported_teams':len(st)})
    result={'protocol':'H1-B-minutes-100-v1','trained_seasons':[2025,2026],'training_games':len(train),'rates':p,'selection':'2026 development MAE, no deployment','history_through':'2026-12-26','source_site':url,'site_fetched_at':site_at.isoformat(),'site_sha256':hashlib.sha256(raw).hexdigest(),'site_generated_label':site.get('agg'),'created_at':now().isoformat(),'source_manifest_sha256':hashlib.sha256((path/'manifest.json').read_bytes()).hexdigest(),'player_names_sha256':hashlib.sha256((path/'player_seasons_2027.parquet').read_bytes()).hexdigest(),'games':out,'skips':skips}
    (path/'live_receipt.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main(Path('../possessions'),Path('.'))
