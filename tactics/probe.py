"""Read-only pilot for the NBA Stats tactical data sources.
No paid odds API, no production deployment. Aggregates with no date filter
are stamped at retrieval and can ONLY be used after that timestamp.
If the service is unreachable, stop rather than circumvent restrictions.
"""
from datetime import datetime, timezone
from pathlib import Path
import json
import time

def main():
    from nba_api.stats.endpoints import SynergyPlayTypes, LeagueDashPtStats, TeamPlayerOnOffSummary
    root=Path("tactics/results");root.mkdir(parents=True,exist_ok=True)
    season="2026-27";day="12/24/2026"
    jobs=[]
    # Interleave two source families to distinguish endpoint failure from general unavailability.
    for scope in ("Team","Player"):
        for measure in ("Passing","Possessions"):
            jobs.append((f"tracking_{scope}_{measure}",LeagueDashPtStats,
                         dict(player_or_team=scope,pt_measure_type=measure,season=season,
                              season_type_all_star="Regular Season",per_mode_simple="Totals",
                              date_to_nullable=day),day))
    for typ in ("PRBallHandler","Isolation","Transition","Spotup","PRRollman","Handoff","Postup","Cut","OffScreen"):
        for scope in ("T","P"):
            jobs.append((f"playtype_{scope}_{typ}",SynergyPlayTypes,
                         dict(player_or_team_abbreviation=scope,play_type_nullable=typ,
                              type_grouping_nullable="offensive",season=season,
                              season_type_all_star="Regular Season",per_mode_simple="Totals"),None))
    jobs.append(("LAL_on_off",TeamPlayerOnOffSummary,dict(team_id=1610612747,season=season,
                season_type_all_star="Regular Season",measure_type_detailed_defense="Advanced",
                per_mode_detailed="Totals"),None))
    manifest=[];fail=0
    for name,fn,params,cut in jobs:
        try:
            q=fn(**params,timeout=12)
            frames=q.get_data_frames();observed=datetime.now(timezone.utc).isoformat()
            meta=[]
            for i,df in enumerate(frames):
                if df.empty: continue
                path=root/f"{name}_{i}.csv"
                df.to_csv(path,index=False)
                meta.append(dict(path=path.name,rows=len(df),columns=list(df.columns),
                                 teams=int(df.TEAM_ID.nunique()) if "TEAM_ID" in df else None))
            if not meta:raise RuntimeError("empty response")
            manifest.append(dict(dataset=name,status="ok",observed_at=observed,season=season,cutoff_requested=cut,
                                 date_filter_verified=False,files=meta))
            fail=0
        except Exception as e:
            manifest.append(dict(dataset=name,status="unavailable",error_type=type(e).__name__,reason=str(e)[:200]))
            fail+=1
        print(json.dumps(manifest[-1]),flush=True)
        if fail>=3:
            manifest.append(dict(status="stopped",reason="three consecutive unavailable or empty responses; no bypass"))
            break
        time.sleep(2)
    result={"scope":"Source feasibility only. Aggregates and stated date-filter requests are NOT validated as historical pregame features. On-court/off-court is not the same as absent-game comparison. Per-game tactical and coach data still needed.", "manifest":manifest}
    (root/"manifest.json").write_text(json.dumps(result,indent=2))
    print("TACTICAL_PROBE_END",json.dumps(result),flush=True)

if __name__=="__main__":main()
