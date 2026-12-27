"""Research-only ingestion and matched screen-pair descriptives from public NBA tables.

Snapshot dates are collection dates, not historical as-of dates. No model updates.
"""
from __future__ import annotations
from collections import defaultdict, Counter
from datetime import date
from pathlib import Path
import argparse, hashlib, json, math, re

BALL_COLS = ('ball_handler','screener','team','coverage','poss','screens','freq_pct','ppp',
             'reject_pct','rescreen_pct','snake_pct','roll_pct','pop_pct','slip_pct','ghost_pct','other_pct')
GRAV_COLS = ('player_team','gp','mp','gravity_minutes','gravity','perim_on_minutes','perim_on_gravity',
             'interior_on_minutes','interior_on_gravity','perim_off_minutes','perim_off_gravity',
             'interior_off_minutes','interior_off_gravity','pts','reb','ast')
COVERAGES = {'All','Drop','Switch','Other','Blitz','Up to Touch','Contain','Show'}
TEAMS = set('ATL BOS BKN CHA CHI CLE DAL DEN DET GSW HOU IND LAC LAL MEM MIA MIL MIN NOP NYK OKC ORL PHI PHX POR SAC SAS TOR UTA WAS'.split())

def num(s):
    v = float(s)
    if not math.isfinite(v): raise ValueError(f'nonfinite: {s}')
    return v

def player_id(link, season):
    m = re.search(r'/stats/player/(\d+)/',link)
    if not m or f'Season={season}' not in link:
        raise ValueError(f'bad player identity or season: {link}')
    return int(m.group(1))

def usable_asof(observed_date: str, forecast_date: str) -> bool:
    # Date-only snapshots; require a strictly later day, never same-day assumed ordering.
    return date.fromisoformat(observed_date) < date.fromisoformat(forecast_date)

def parse_ball(snapshot):
    season = snapshot['season']
    if (snapshot['mode'],snapshot['side'],snapshot['season_type']) != ('Totals','Offense','Regular Season'):
        raise ValueError('wrong scope')
    if tuple(snapshot['columns']) != BALL_COLS:
        raise ValueError('unexpected ball screen schema')
    if not snapshot['source_url'].startswith('https://www.nba.com/inside-the-game/player/ball-screens'):
        raise ValueError('unexpected source')
    output, keys = [], set()
    for raw in snapshot['rows']:
        cells,links=raw['cells'],raw['player_links']
        if len(cells)!=16 or len(links)!=2: raise ValueError('incomplete row')
        r=dict(zip(BALL_COLS,cells))
        r['handler_id'],r['screener_id']=[player_id(v,season) for v in links]
        for col in BALL_COLS[4:]: r[col]=num(r[col])
        key=(r['team'],r['handler_id'],r['screener_id'],r['coverage'])
        if key in keys: raise ValueError(f'duplicate: {key}')
        if r['team'] not in TEAMS or r['coverage'] not in COVERAGES: raise ValueError('unknown team/coverage')
        if not (r['poss']>=1 and r['screens']>=1 and r['poss'].is_integer() and r['screens'].is_integer() and r['ppp']>=0):
            raise ValueError('invalid screen counts or PPP')
        if any(not 0<=r[col]<=100 for col in ('freq_pct',*BALL_COLS[8:])): raise ValueError('invalid frequency')
        if r['coverage']=='All' and r['freq_pct']!=100: raise ValueError('invalid aggregate coverage')
        keys.add(key); output.append(r)
    for r in output:
        key=(r['team'],r['handler_id'],r['screener_id'],'All')
        if key not in keys: raise ValueError('missing aggregate')
    return output

def parse_gravity(snapshot):
    if snapshot['season_type']!='Regular Season' or snapshot['filters']!=[snapshot['season'],'Regular Season','All']:
        raise ValueError('wrong gravity scope')
    if not snapshot['source_url'].startswith('https://www.nba.com/inside-the-game/player/gravity'):
        raise ValueError('unexpected source')
    out,ids=[],set()
    for row in snapshot['rows']:
        if len(row['cells'])!=16 or len(row['player_links'])!=1: raise ValueError('incomplete gravity row')
        obj=dict(zip(GRAV_COLS,row['cells']))
        obj['player_id']=player_id(row['player_links'][0],snapshot['season'])
        if obj['player_id'] in ids: raise ValueError('duplicate gravity ID')
        ids.add(obj['player_id'])
        obj['team']=obj['player_team'][-3:]
        obj['player']=obj['player_team'][:-3]
        if obj['team'] not in TEAMS: raise ValueError('unknown gravity team')
        for col in GRAV_COLS[1:]: obj[col]=num(obj[col])
        # Gravity itself can be negative.
        if any(obj[col]<0 for col in ('gp','mp','gravity_minutes','perim_on_minutes','interior_on_minutes','perim_off_minutes','interior_off_minutes')):
            raise ValueError('negative minutes/games')
        out.append(obj)
    return out

def matched(rows, team, focal, alternate, role='handler', min_poss=20, coverage_adjusted=True):
    """Match same partner AND same coverage, using min counts as overlap weights.

    Descriptive comparison of observed pair outcomes; not a causal absence penalty.
    No mixing ALL with detailed coverage (the same possessions may be counted again).
    """
    assert role in ('handler','screener')
    role_id=role+'_id'
    partner_id=('screener' if role=='handler' else 'handler')+'_id'
    partner_name='screener' if role=='handler' else 'ball_handler'
    sides={}
    for r in rows:
        if r['team']!=team or r[role_id] not in (focal,alternate) or (r['coverage']=='All')==coverage_adjusted:
            continue
        if r['poss']<min_poss: continue
        sides.setdefault((r[partner_id],r['coverage']),{})[r[role_id]]=r
    strata=[]
    for (_,cov),side in sides.items():
        if focal not in side or alternate not in side: continue
        a,b=side[focal],side[alternate]
        strata.append(dict(partner=a[partner_name],coverage=cov,focal_poss=int(a['poss']),alt_poss=int(b['poss']),
                           focal_ppp=a['ppp'],alt_ppp=b['ppp'],weight=int(min(a['poss'],b['poss']))))
    n=sum(r['weight'] for r in strata)
    f=sum(r['weight']*r['focal_ppp'] for r in strata)/n if n else None
    a=sum(r['weight']*r['alt_ppp'] for r in strata)/n if n else None
    return dict(team=team,role=role,focal_id=focal,alternate_id=alternate,coverage_adjusted=coverage_adjusted,
                min_poss_each=min_poss,strata_count=len(strata),overlap_weight=n,
                focal_ppp=round(f,4) if n else None,alternate_ppp=round(a,4) if n else None,
                delta_ppp=round(f-a,4) if n else None,strata=strata)

def summarize(ball,gravity):
    r=parse_ball(ball); g=parse_gravity(gravity)
    agg=[a for a in r if a['coverage']=='All']
    grav_ids={a['player_id']:a for a in g}
    roles=defaultdict(list)
    for a in agg:
        roles[(a['team'],a['handler_id'],'handler')].append(a)
        roles[(a['team'],a['screener_id'],'screener')].append(a)
    profiles=[]
    for (team,pid,role),rs in roles.items():
        poss=sum(x['poss'] for x in rs)
        name=rs[0]['ball_handler' if role=='handler' else 'screener']
        profiles.append(dict(team=team,player_id=pid,player=name,role=role,poss=int(poss),
                             partner_count=len(rs),ppp=round(sum(x['ppp']*x['poss'] for x in rs)/poss,4),
                             gravity=grav_ids.get(pid,{}).get('gravity') if grav_ids.get(pid,{}).get('team')==team else None))
    focus=[]
    for team in sorted(TEAMS):
        for role in ('handler','screener'):
            ranking=sorted([p for p in profiles if p['team']==team and p['role']==role],key=lambda p:-p['poss'])
            if len(ranking)>=2:
                p,q=ranking[:2]
                analysis=matched(r,team,p['player_id'],q['player_id'],role,min_poss=20)
                analysis.update(focal=p['player'],alternate=q['player'])
                focus.append(analysis)
    lal=matched(r,'LAL',1629029,1630559, min_poss=20)
    lal_all=matched(r,'LAL',1629029,1630559, min_poss=20, coverage_adjusted=False)
    return dict(season=ball['season'],observed_date=ball['observed_date'],
                rows=len(r),aggregate_pairs=len(agg),coverage_rows=len(r)-len(agg),
                franchises=len({a['team'] for a in agg}),pair_possessions_sum=int(sum(a['poss'] for a in agg)),
                gravity_rows=len(g),gravity_franchises=len({a['team'] for a in g}),
                distinct_ball_players=len({a[k] for a in agg for k in ('handler_id','screener_id')}),
                coverage_counts=dict(Counter(a['coverage'] for a in r)),
                gravity_top=[{'player':a['player'],'team':a['team'],'gravity':a['gravity'],'perim_on':a['perim_on_gravity'],'perim_off':a['perim_off_gravity']} for a in sorted(g,key=lambda a:-a['gravity'])[:10]],
                role_comparisons=focus,roles_with_gravity=sum(p['gravity'] is not None for p in profiles),
                roles=len(profiles),lal_luka_vs_reaves_adjusted=lal,lal_luka_vs_reaves_same_screener=lal_all,
                lal_coverage_sensitivity=[{k:v for k,v in matched(r,'LAL',1629029,1630559,min_poss=cut).items() if k!='strata'} for cut in (10,20,30,50)],
                lal_gravity=[{k:a[k] for k in ('player','gp','gravity','perim_on_gravity','perim_off_gravity')} for a in g if a['player_id'] in (1629029,1630559)])

def main():
    p=argparse.ArgumentParser(); p.add_argument('--snapshots',type=Path,required=True); p.add_argument('--out',type=Path,required=True); args=p.parse_args()
    report={'scope':'research only; season-level public table snapshots, not game-level or causal. Observed 2026-12-27. Do not use any of these snapshots to predict a match on or before that date. Coverage-specific pair possessions may overlap; avoid adding to ALL. Pair aggregate sums are not unique team possessions. No historical accuracy measurement. No video viewed.','seasons':[],'sources':[]}
    for season in ('2025-26','2026-27'):
        ball=args.snapshots/f'nba-ball-screens-{season}-offense.json'
        grav=args.snapshots/f'nba-gravity-{season}.json'
        for f in (ball,grav):
            raw=f.read_bytes(); j=json.loads(raw)
            report['sources'].append(dict(file=f.name,sha256=hashlib.sha256(raw).hexdigest(),
                                         rows=len(j['rows']),url=j['source_url'],observed_date=j['observed_date']))
        report['seasons'].append(summarize(json.loads(ball.read_text()),json.loads(grav.read_text())))
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
if __name__=='__main__': main()
