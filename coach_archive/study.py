"""Audit public hoopR coaching-staff archive. Never assume season snapshot is game-level."""
import json,urllib.request,hashlib
from pathlib import Path
import pandas as pd
from tactical_db.study import ARC,SEASONS
from experiments.player_points_return import team_key,name_key
OUT=Path('coach_archive/results')
URL='https://github.com/sportsdataverse/sportsdataverse-data/releases/download/nba_stats_coaches/coaches_{season}.parquet'
def get(url,path):
    with urllib.request.urlopen(url,timeout=60) as r:b=r.read()
    path.write_bytes(b);return hashlib.sha256(b).hexdigest()
def audit_frame(d,tm):
    req={'team_id','coach_name','coach_type','season'}
    if not req<=set(d):raise ValueError('missing documented coach fields')
    x=d.copy();x['team']=x.team_id.astype(str).map(tm)
    types=x.coach_type.fillna('').astype(str).str.strip().str.lower()
    # Do not infer role from an ambiguous assistant code or sorting order.
    head=x[types.isin(['head coach','interim head coach'])].copy()
    # This is a season staff snapshot, not per-game data. Retain all explicit head-coach candidates
    # across source season_type values; do not silently discard rows with a non-game label.
    season_types=sorted(set(d.season_type.dropna().astype(str))) if 'season_type' in d else []
    names=head.dropna(subset=['team','coach_name']).groupby('team').coach_name.agg(lambda x:sorted(set(x))).to_dict()
    return {'columns':list(d.columns),'role_values':sorted(set(types)),'season_type_values':season_types,'season_type_missing':int(d.season_type.isna().sum()) if 'season_type' in d else None,'raw_rows':len(d),'head_rows':len(head),'teams':len(names),
            'single_head_teams':sum(len(v)==1 for v in names.values()),'multiple_heads':{k:v for k,v in names.items() if len(v)>1},
            'head_candidates':names,'game_id_present':'game_id' in d.columns,'game_level_usable':bool('game_id' in d.columns and head.game_id.notna().all() and len(head)>0)},head
def main():
    OUT.mkdir(parents=True,exist_ok=True);summary={};rows=[]
    for s in SEASONS:
        url=URL.format(season=s)
        try:
            path=OUT/f'coach_{s}.parquet';h=get(url,path)
            t=OUT/f'team_{s}.parquet';get(ARC.format(group='stats',ds='team_seasons',season=s),t)
            tm0=pd.read_parquet(t);tm={str(r.team_id):team_key(r.nba_abbrev) for r in tm0[tm0.is_nba==True].itertuples(index=False)}
            d=pd.read_parquet(path);a,x=audit_frame(d,tm);summary[str(s)]={**a,'source':url,'sha256':h}
            rows.append(x[[k for k in ['season','team','coach_name','coach_type','season_type'] if k in x]].drop_duplicates());path.unlink();t.unlink()
        except Exception as e:summary[str(s)]={'source':url,'error':str(e)[:300]}
        print('COACH_SEASON',s,json.dumps(summary[str(s)],ensure_ascii=True),flush=True)
    if rows:pd.concat(rows).to_csv(OUT/'coach_season_candidates.csv',index=False)
    report={'scope':'Archive of explicit head coach candidates by team-season. Season snapshots are NOT game-day tenure evidence; mid-season changes and temporary substitutions require date-stamped releases or game records. No model feature changes.','seasons':summary}
    (OUT/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False));print('COACH_ARCHIVE_BEGIN',flush=True);print(json.dumps(report,allow_nan=False),flush=True);print('COACH_ARCHIVE_END',flush=True)
if __name__=='__main__':main()
