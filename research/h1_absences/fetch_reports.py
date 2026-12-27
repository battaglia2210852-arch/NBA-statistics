"""One fixed 16:30 ET report per game day, never a post-cutoff report."""
import json,concurrent.futures,urllib.request,subprocess,hashlib
from pathlib import Path
from datetime import datetime,timedelta
from zoneinfo import ZoneInfo
import pandas as pd
ET=ZoneInfo('America/New_York')
base=Path('../possessions')
days=set()
for y in [2026,2027]:
    s=pd.read_csv(base/f'schedule{y}.csv',usecols=['game_date','season_type','status_type_completed','date'])
    s=s[(s.season_type==2)&(s.status_type_completed==True)&(s.game_date>='2026-01-01')&(s.game_date<='2026-12-26')]
    for r in s.itertuples():
        t=datetime.fromisoformat(r.date.replace('Z','+00:00')).astimezone(ET)
        if t>=datetime.fromisoformat(r.game_date+'T17:30:00').replace(tzinfo=ET):days.add(r.game_date)
root=Path('reports');root.mkdir(exist_ok=True)
def get(day):
    url=f'https://ak-static.cms.nba.com/referee/injury/Injury-Report_{day}_04_30PM.pdf'
    pdf=root/(day+'.pdf');txt=root/(day+'.txt')
    try:
        if not pdf.exists():
            with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'Mozilla/5.0'}),timeout=15) as r:b=r.read()
            if not b.startswith(b'%PDF'):raise ValueError('not PDF')
            pdf.write_bytes(b)
        if not txt.exists():txt.write_bytes(subprocess.check_output(['pdftotext','-layout',str(pdf),'-'],timeout=20))
        return {'date':day,'url':url,'sha256':hashlib.sha256(pdf.read_bytes()).hexdigest(),'ok':True}
    except Exception as e:return {'date':day,'url':url,'ok':False,'error':str(e)}
with concurrent.futures.ThreadPoolExecutor(8) as pool:
    records=[]
    for i,r in enumerate(pool.map(get,sorted(days)),1):
        records.append(r)
        if i%20==0:print(i,len(days),sum(x['ok'] for x in records),flush=True)
Path('report_manifest.json').write_text(json.dumps(records,indent=2))
print('complete',len(records),'successful',sum(x['ok'] for x in records),flush=True)
