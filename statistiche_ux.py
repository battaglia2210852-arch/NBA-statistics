"""Read-only sports analytics export for the UI.

Uses the exact box-score CSVs already downloaded by aggiorna.py and the existing
zone.json cache. Does not read predictions, change D, or calculate bets/EV.
"""
from pathlib import Path
import csv
import json
from collections import defaultdict
from datetime import date

TEAMS = set("ATL BKN BOS CHA CHI CLE DAL DEN DET GS HOU IND LAC LAL MEM MIA MIL MIN NO NY OKC ORL PHI PHX POR SA SAC TOR UTAH WSH".split())
ALIASES = {"GSW":"GS", "NYK":"NY", "NOP":"NO", "SAS":"SA", "UTA":"UTAH", "WAS":"WSH", "BRK":"BKN", "PHO":"PHX"}
FIELDS = ("minutes", "points", "rebounds", "assists", "three_point_field_goals_made", "steals", "blocks", "turnovers",
          "field_goals_made", "field_goals_attempted", "three_point_field_goals_attempted", "free_throws_made", "free_throws_attempted")
def team(s):
    return ALIASES.get(s, s)

def number(s):
    try:
        x = float(s)
        if not (0 <= x < 1000):
            return None
        return int(x) if x.is_integer() else x
    except (TypeError, ValueError):
        return None

def build_analytics(data_dir, season, cutoff, zone_path):
    """Build the most recent 10 H2H per team pair (regular + playoffs), and
    current regular season actuals, for players who appeared. The cutoff is the
    same completed-data date used by the engine (not the scheduled game date).
    """
    data_dir = Path(data_dir)
    cutoff = str(cutoff)[:10]
    date.fromisoformat(cutoff)
    games, bad_games, players, teams, last_games = {}, set(), {}, {}, {}
    seasons_read = []
    for year in range(season-4, season+1):
        p = data_dir / f"player_box_{year}.csv"
        if not p.exists():
            continue
        seasons_read.append(year)
        with p.open(encoding="utf-8", newline="") as stream:
            for r in csv.DictReader(stream):
                dt, gid, st = r.get("game_date", ""), r.get("game_id", ""), r.get("season_type", "")
                a, b = team(r.get("team_abbreviation")), team(r.get("opponent_team_abbreviation"))
                if not dt or dt > cutoff or not gid or st not in ("2","3") or a not in TEAMS or b not in TEAMS or a == b:
                    continue
                score, opp = number(r.get("team_score")), number(r.get("opponent_team_score"))
                side = r.get("home_away")
                if score is not None and opp is not None and score > 0 and opp > 0 and score != opp and side in ("home", "away"):
                    away, home, sa, sh = (a,b,score,opp) if side == "away" else (b,a,opp,score)
                    candidate = (dt, gid, away, home, sa, sh, int(st))
                    if gid in games and games[gid] != candidate:
                        bad_games.add(gid)
                    else:
                        games[gid] = candidate
                if year != season or st != "2" or r.get("did_not_play","").lower() == "true":
                    continue
                vals = [number(r.get(k)) for k in FIELDS]
                pid, name = r.get("athlete_id", ""), r.get("athlete_display_name", "")
                if not pid or not name or not vals[0] or score is None or opp is None or score <= 0 or opp <= 0 or score == opp:
                    continue
                key = (dt, gid)
                record = players.setdefault(pid, {"games": {}, "meta": {}})
                record["games"][key] = [dt,b,*vals]
                record["meta"][key] = (name,a,r.get("athlete_position_abbreviation",""))
                teams[a] = r.get("team_display_name") or a
                teams[b] = r.get("opponent_team_display_name") or b
                # Last game per team, derived independently of model predictions.
                old = last_games.get(a)
                if old is None or key > old["key"]:
                    last_games[a] = {"key":key, "opp":b, "score":score, "opp_score":opp, "players":{}}
                if last_games[a]["key"] == key:
                    last_games[a]["players"][pid] = [pid,name,*vals]
    if season not in seasons_read or not players:
        raise ValueError("Current season player box scores unavailable")
    pairs = defaultdict(list)
    for gid, g in games.items():
        if gid in bad_games:
            continue
        pairs["|".join(sorted((g[2],g[3])))].append(g)
    pairs = {k:[list(g) for g in sorted(v, reverse=True)[:10]] for k,v in pairs.items()}
    roster = []
    for pid, row in players.items():
        keys = sorted(row["games"])
        hist = [row["games"][k] for k in keys]
        n, t, pos = row["meta"][keys[-1]]
        counts = [sum(x[i+2] is not None for x in hist) for i in range(len(FIELDS))]
        totals = [sum(x[i+2] for x in hist if x[i+2] is not None) if counts[i] else None for i in range(len(FIELDS))]
        roster.append({"id":pid,"n":n,"sq":t,"pos":pos,"gp":len(hist),"last":keys[-1][0],
                       "tot":totals,"counts":counts,"recent":hist[-10:]})
    roster.sort(key=lambda p: p["n"].casefold())
    highlights = {}
    for t, g in last_games.items():
        valid = [v for v in g["players"].values() if v[3] is not None]
        if valid:
            best = sorted(valid, key=lambda x:(-x[3], -(x[4] or 0), x[1].casefold()))[0]
            highlights[t] = {"date":g["key"][0], "opp":g["opp"], "score":g["score"],"opp_score":g["opp_score"],"player":best,
                             "tied":sum(v[3]==best[3] for v in valid)>1}
    maps, map_date, league = {}, None, []
    try:
        zone = json.loads(Path(zone_path).read_text(encoding="utf-8"))
        zrows = zone.get("righe",[])
        map_date = max((x[1] for x in zrows),default=None)
        if zone.get("stagione") == season and map_date and map_date <= cutoff:
            maps = {str(k):v for k,v in zone.get("gioc",{}).items() if len(v)==21 and v[0]>0}
            league = [sum(r[4+i] for r in zrows) for i in range(20)]
        else:
            map_date = None
    except (OSError, ValueError, TypeError, IndexError):
        pass
    return {"season":season,"cutoff":cutoff,"seasonsRead":seasons_read,"fields":list(FIELDS),
            "players":roster,"teams":teams,"h2h":pairs,"highlights":highlights,"shots":maps,"shotDate":map_date,"zoneLeague":league,
            "source":"SportsDataverse / ESPN · box score NBA e cache play-by-play del progetto"}

def esporta(data_dir, season, cutoff, zone_path, destination):
    data = build_analytics(data_dir, season, cutoff, zone_path)
    dest = Path(destination)
    dest.parent.mkdir(parents=True, exist_ok=True)
    js = "globalThis.NBA_ANALYTICS=" + json.dumps(data, ensure_ascii=False, separators=(",",":")).replace("<","\\u003c") + ";\n"
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(js,encoding="utf-8")
    tmp.replace(dest)
    print(f"Statistiche UX: {len(data['players'])} giocatori, {len(data['h2h'])} coppie, {len(data['shots'])} mappe")
    return data

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data",default="dati")
    parser.add_argument("--season",type=int,required=True)
    parser.add_argument("--cutoff",required=True)
    parser.add_argument("--zone",default="zone.json")
    parser.add_argument("--out",default="docs/assets/nba-analytics.js")
    a=parser.parse_args()
    esporta(a.data,a.season,a.cutoff,a.zone,a.out)
