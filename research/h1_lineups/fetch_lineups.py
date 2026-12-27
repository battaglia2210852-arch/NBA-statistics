from pathlib import Path
import urllib.request,concurrent.futures,hashlib,json
import pandas as pd
BASE='https://basketball-data.billmill.org/nba/stats/{name}/season={year}/data.parquet'
jobs=[(y,n) for y in (2025,2026,2027) for n in ('schedule','team_seasons','game_events','game_rotations','injury_report','team_game_logs')]
def load(x):
 y,n=x;url=BASE.format(name=n,year=y);p=Path(f'{n}_{y}.parquet')
 try:
  if not p.exists():
   with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'Mozilla/5.0'}),timeout=90) as r:b=r.read()
   if b[:4]!=b'PAR1' or b[-4:]!=b'PAR1':raise ValueError('not parquet')
   p.write_bytes(b)
  d=pd.read_parquet(p);print(y,n,len(d),p.stat().st_size,flush=True)
  return dict(year=y,name=n,url=url,rows=len(d),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),ok=True)
 except Exception as e:print(y,n,type(e).__name__,str(e),flush=True);return dict(year=y,name=n,url=url,ok=False,error=str(e))
with concurrent.futures.ThreadPoolExecutor(5) as ex:rec=list(ex.map(load,jobs))
Path('manifest.json').write_text(json.dumps(rec,indent=2))
