"""Public, versioned data snapshot; no direct NBA API or private credentials."""
import argparse, hashlib, json, os, urllib.request
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd

RELEASE='https://github.com/sportsdataverse/sportsdataverse-data/releases/download'
ASSETS={'shots':('nba_stats_game_report_shots','game_report_shots_2027.parquet'),
        'spotlights':('nba_stats_game_report_spotlights','game_report_spotlights_2027.parquet'),
        'gravity':('nba_stats_gravity','gravity_2027.parquet')}
REQUIRED={'shots':{'game_id','period','game_clock','shot_type','shot_made','shooter_player_id','shooter_team_id','exp_fg_pct','ngss_event_id','shot_clock','contest_distance'},
          'spotlights':{'game_id'},'gravity':{'player_id','season_type'}}
def fetch(root, names=tuple(ASSETS)):
    root.mkdir(exist_ok=True,parents=True);manifest=[];games=[]
    for name in names:
        tag,file=ASSETS[name];url=f'{RELEASE}/{tag}/{file}'
        at=datetime.now(timezone.utc).isoformat()
        with urllib.request.urlopen(url,timeout=100) as response:
            payload=response.read();last_modified=response.headers.get('Last-Modified');etag=response.headers.get('ETag')
        if not payload.startswith(b'PAR1') or not payload.endswith(b'PAR1'):raise ValueError(f'{name}: not parquet')
        f=root/file;tmp=f.with_suffix('.tmp');tmp.write_bytes(payload)
        frame=pd.read_parquet(tmp)
        if frame.empty or not REQUIRED[name]<=set(frame.columns):raise ValueError(f'{name}: empty or schema drift, columns={list(frame.columns)}')
        os.replace(tmp,f)
        completed=datetime.now(timezone.utc).isoformat()
        if 'game_id' in frame:
            # Compact per-game observation receipt; order-independent row hashes.
            # Daily observations can identify first seen and later source revisions.
            for gid,q in frame.groupby('game_id',sort=True):
                hashes=pd.util.hash_pandas_object(q,index=False).sort_values().to_numpy(dtype='uint64')
                games.append(dict(dataset=name,game_id=str(gid),observed_at=completed,rows=int(len(q)),
                    sha256=hashlib.sha256(hashes.astype('<u8').tobytes()).hexdigest()))
        manifest.append(dict(dataset=name,url=url,file=file,retrieved_at=at,completed_at=completed,source_last_modified=last_modified,source_etag=etag,
                             sha256=hashlib.sha256(payload).hexdigest(),bytes=len(payload),rows=len(frame),
                             distinct_games=frame.game_id.nunique() if 'game_id' in frame else None,
                             schema={c:str(t) for c,t in frame.dtypes.items()}))
    (root/'manifest.json').write_text(json.dumps(manifest,indent=2,default=str))
    (root/'game_receipts.json').write_text(json.dumps(games,indent=2,default=str))
    return manifest
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--shots-only',action='store_true');a=p.parse_args()
    print(json.dumps(fetch(a.out,('shots',) if a.shots_only else tuple(ASSETS)),default=str))
