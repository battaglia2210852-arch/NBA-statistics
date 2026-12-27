"""Reconcile recent final NBA games against the ESPN scoreboard before fitting.
Never append partial games or use a live boxscore. Keep provenance separate.
"""
import csv
import json
import os
import urllib.request
from collections import defaultdict
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

ROOT = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/"
ET = ZoneInfo("America/New_York")
STAT = {"MIN":"minutes", "PTS":"points", "OREB":"offensive_rebounds",
        "DREB":"defensive_rebounds", "REB":"rebounds", "AST":"assists",
        "STL":"steals", "BLK":"blocks", "TO":"turnovers", "PF":"fouls",
        "+/-":"plus_minus"}
PAIRS = {"FG":("field_goals_made","field_goals_attempted"),
         "3PT":("three_point_field_goals_made","three_point_field_goals_attempted"),
         "FT":("free_throws_made","free_throws_attempted")}
REQUIRED = set(STAT) - {"+/-"} | set(PAIRS)

def get_json(url):
    request = urllib.request.Request(url, headers={"User-Agent":"Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=20) as response:
        return json.load(response)

def injury_class(status):
    """Preserve the exact source status; do not map Available to doubtful."""
    key = str(status or "").strip().lower().replace("-", " ")
    if key in {"out","suspension","suspended"}:
        return "out"
    if key in {"available","active","healthy"}:
        return "ok"
    if key in {"doubtful","questionable","probable","day to day","game time decision","gtd"}:
        return "dub"
    return "unknown"

def number(value):
    return float(value)

def minutes(value):
    value = str(value)
    if ":" in value:
        m, s = value.split(":")
        if not 0 <= int(s) < 60:
            raise ValueError("invalid seconds")
        return int(m) + int(s) / 60
    return number(value)

def recent_finals(payload, start, end):
    if not isinstance(payload.get("events"), list):
        raise ValueError("invalid scoreboard response")
    games = {}
    for e in payload["events"]:
        c = e["competitions"][0]
        if not c.get("status", e.get("status", {})).get("type", {}).get("completed"):
            continue
        if str((e.get("season") or payload.get("season") or {}).get("type")) != "2":
            continue
        day = datetime.fromisoformat(e["date"].replace("Z","+00:00")).astimezone(ET).date()
        if not start <= day <= end:
            continue
        teams = {x["homeAway"]:x for x in c["competitors"]}
        if set(teams) != {"home","away"} or any(int(t["score"]) <= 0 for t in teams.values()):
            raise ValueError("invalid final score")
        games[str(e["id"])] = {"date":day.isoformat(),"teams":teams}
    return games

def fetch_finals(start, end, fetch=get_json):
    games = {}
    day = start
    while day <= end:
        data = fetch(ROOT+"scoreboard?dates="+day.strftime("%Y%m%d"))
        games.update(recent_finals(data, day, day))
        day += timedelta(days=1)
    return games

def valid_game(rows, game):
    """Both team IDs, scores, unique players and plausible playing minutes."""
    expected = {str(t["team"]["id"]):int(t["score"]) for t in game["teams"].values()}
    grouped = defaultdict(list)
    try:
        for r in rows:
            if str(r.get("did_not_play","")).lower()=="true" or str(r.get("minutes","")).strip() in {"","NA"}:
                continue
            if minutes(r["minutes"]) > 0:
                grouped[str(r["team_id"])].append(r)
        if set(grouped) != set(expected):
            return False
        for tid, rs in grouped.items():
            opp = next(x for x in expected if x != tid)
            if len({r["athlete_id"] for r in rs}) != len(rs):
                return False
            if len(rs) < 5 or sum(number(r["points"]) for r in rs) != expected[tid]:
                return False
            if any(number(r["team_score"]) != expected[tid] or number(r["opponent_team_score"]) != expected[opp] for r in rs):
                return False
            # 240 minutes plus 25 per overtime, tolerate rounded source minutes.
            total = sum(minutes(r["minutes"]) for r in rs)
            if total < 234 or abs((total-240)/25-round((total-240)/25))*25 > 6:
                return False
        return True
    except (ValueError,TypeError,KeyError,StopIteration):
        return False

def summary_rows(payload, gid, game, season):
    header = payload["header"]["competitions"][0]
    if not header["status"]["type"]["completed"] or str(header.get("id")) != gid:
        raise ValueError("summary not final or wrong ID")
    teams = game["teams"]
    expected = {str(x["team"]["id"]):int(x["score"]) for x in teams.values()}
    if {str(x["team"]["id"]):int(x["score"]) for x in header["competitors"]} != expected:
        raise ValueError("scoreboard/summary score mismatch")
    rows = []
    for group in payload["boxscore"]["players"]:
        tid = str(group["team"]["id"])
        side = next(k for k,v in teams.items() if str(v["team"]["id"]) == tid)
        own = teams[side]; opp = teams["away" if side=="home" else "home"]
        t, o = own["team"], opp["team"]
        for block in group["statistics"]:
            labels = block["labels"]
            if "TOV" in labels:
                labels = ["TO" if k=="TOV" else k for k in labels]
            if not REQUIRED.issubset(labels):
                raise ValueError("unsupported player-stat schema")
            for player in block["athletes"]:
                if player.get("didNotPlay"):
                    continue
                stats = dict(zip(labels,player["stats"]))
                if len(player["stats"]) != len(labels):
                    raise ValueError("incomplete player stats")
                if minutes(stats["MIN"]) <= 0:
                    continue
                a = player["athlete"]
                row = {"game_id":gid,"game_date":game["date"],"season":season,"season_type":2,
                       "team_id":tid,"opponent_team_id":str(o["id"]),"team_abbreviation":t["abbreviation"],
                       "opponent_team_abbreviation":o["abbreviation"],"home_away":side,
                       "team_score":own["score"],"opponent_team_score":opp["score"],
                       "athlete_id":str(a["id"]),"athlete_display_name":a["displayName"],
                       "athlete_position_abbreviation":(a.get("position") or {}).get("abbreviation",""),
                       "starter":str(bool(player.get("starter"))),"did_not_play":"False"}
                for prefix, team in (("team",t),("opponent_team",o)):
                    for field, key in (("display_name","displayName"),("short_display_name","shortDisplayName"),("color","color"),("alternate_color","alternateColor"),("name","name"),("location","location")):
                        row[prefix+"_"+field] = team.get(key,"")
                for k,v in STAT.items():
                    if k in stats:
                        row[v] = minutes(stats[k]) if k=="MIN" else int(stats[k])
                for k,(made,attempted) in PAIRS.items():
                    row[made],row[attempted] = map(int,stats[k].split("-"))
                rows.append(row)
    if not valid_game(rows,game):
        raise ValueError("summary fails completeness checks")
    return rows

def final_periods(gid, game, team_meta):
    """Extract final scoreboard periods, checked against each team's final points."""
    teams = {}
    try:
        for t in game["teams"].values():
            raw = t["linescores"]
            numbers = [float(q["value"]) for q in raw]
            if len(numbers) < 4 or any(not x.is_integer() or x < 0 for x in numbers):
                return None
            if sum(numbers) != int(t["score"]):
                return None
            tid = str(t["team"]["id"])
            name = team_meta.get(tid, {}).get("team_abbreviation") or t["team"]["abbreviation"]
            teams[name] = [int(x) for x in numbers]
        if len(teams) == 2:
            return {"id":gid, "date":game["date"], "teams":teams}
    except (ValueError, KeyError, TypeError):
        return None


def reconcile(path, season, target_day, fetch=get_json, window=7):
    end = date.fromisoformat(target_day)-timedelta(days=1)
    start = end-timedelta(days=window-1)
    report = {"source":"ESPN scoreboard + final boxscore","checked":False,
              "from":start.isoformat(),"through":end.isoformat(),"repaired":[],
              "missing":[],"errors":[]}
    try:
        games = fetch_finals(start,end,fetch)
        # During the regular season, an empty week is not a verified data source.
        if not games:
            raise ValueError("no final games in requested window")
        report["checked"] = True
    except Exception as exc:
        report["errors"].append("scoreboard: "+str(exc))
        return report
    with open(path,encoding="utf-8",newline="") as f:
        reader = csv.DictReader(f); fields = reader.fieldnames; rows = list(reader)
    by_game = defaultdict(list)
    team_meta = {}
    for r in rows:
        by_game[str(r["game_id"])].append(r)
        team_meta[str(r["team_id"])] = r
    replacements = {}
    for gid, game in sorted(games.items(), key=lambda item:(item[1]["date"],item[0])):
        if valid_game(by_game[gid],game):
            continue
        try:
            new = summary_rows(fetch(ROOT+"summary?event="+gid),gid,game,season)
            # Preserve the source's team metadata and abbreviations via known IDs.
            for row in new:
                for prefix, tid in (("team",row["team_id"]),("opponent_team",row["opponent_team_id"])):
                    meta = team_meta.get(tid,{})
                    if not meta:
                        raise ValueError("unknown team ID "+tid)
                    for suffix in ("abbreviation","display_name","short_display_name","color","alternate_color","name","location"):
                        if meta.get("team_"+suffix):
                            row[prefix+"_"+suffix] = meta["team_"+suffix]
            replacements[gid] = new
            report["repaired"].append({"id":gid,"date":game["date"],"teams":[r["team"]["abbreviation"] for r in game["teams"].values()]})
        except Exception as exc:
            report["missing"].append({"id":gid,"date":game["date"],"teams":[r["team"]["abbreviation"] for r in game["teams"].values()]})
            report["errors"].append(gid+": "+str(exc))
    report["final_games"] = len(games)
    report["final_game_ids"] = sorted(games)
    report["period_games"] = [p for gid,g in games.items() if (p := final_periods(gid,g,team_meta)) is not None]
    if replacements:
        temp = str(path)+".reconciled"
        with open(temp,"w",encoding="utf-8",newline="") as f:
            writer = csv.DictWriter(f,fieldnames=fields,extrasaction="ignore")
            writer.writeheader()
            writer.writerows(r for r in rows if str(r["game_id"]) not in replacements)
            for new in replacements.values():
                writer.writerows(new)
        os.replace(temp,path)
    # Back-to-back is driven by actual final events, not delayed player CSV.
    report["played_yesterday"] = sorted({str(t["team"]["id"]) for game in games.values()
        if game["date"]==end.isoformat() for t in game["teams"].values()})
    report["played_yesterday_codes"] = sorted({team_meta.get(tid,{}).get("team_abbreviation","") for tid in report["played_yesterday"]}-{""})
    return report

