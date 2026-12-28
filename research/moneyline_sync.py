"""Read-only, same-refresh pregame snapshot; never requests odds or changes predictions."""
import argparse
import csv
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
from statistics import median
import subprocess
from zoneinfo import ZoneInfo

ROME = ZoneInfo("Europe/Rome")
TEAM = dict(zip("Atlanta Hawks|Boston Celtics|Brooklyn Nets|Charlotte Hornets|Chicago Bulls|Cleveland Cavaliers|Dallas Mavericks|Denver Nuggets|Detroit Pistons|Golden State Warriors|Houston Rockets|Indiana Pacers|Los Angeles Clippers|Los Angeles Lakers|Memphis Grizzlies|Miami Heat|Milwaukee Bucks|Minnesota Timberwolves|New Orleans Pelicans|New York Knicks|Oklahoma City Thunder|Orlando Magic|Philadelphia 76ers|Phoenix Suns|Portland Trail Blazers|Sacramento Kings|San Antonio Spurs|Toronto Raptors|Utah Jazz|Washington Wizards".split("|"), "ATL BOS BKN CHA CHI CLE DAL DEN DET GSW HOU IND LAC LAL MEM MIA MIL MIN NOP NYK OKC ORL PHI PHX POR SAC SAS TOR UTA WAS".split()))
TEAM["LA Clippers"]="LAC"
TEAM.update({v:v for v in list(TEAM.values())})
TEAM.update({"GS":"GSW","NO":"NOP","NY":"NYK","SA":"SAS","UTAH":"UTA","WSH":"WAS","BRK":"BKN","PHO":"PHX","BKN":"BKN"})
MAX_TIP_OFFSET=15
PROTOCOL="same-refresh-moneyline-v1"

def utc(s):
    d=datetime.fromisoformat(s.replace("Z","+00:00"))
    if d.tzinfo is None: raise ValueError("timezone missing")
    return d.astimezone(timezone.utc)

def minutes(later, earlier): return (later-earlier).total_seconds()/60
def sha(data): return hashlib.sha256(data).hexdigest()
def json_bytes(x): return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
def finite_p(x):
    p=float(x)
    if not math.isfinite(p) or not 0<p<1: raise ValueError("invalid probability")
    return p

def generated_at(label, now):
    m=re.fullmatch(r"(\d{2})/(\d{2}) alle (\d{2}):(\d{2})",str(label))
    if not m: raise ValueError("bad generation label")
    d,mo,h,mi=map(int,m.groups())
    candidates=[]
    for year in range(now.astimezone(ROME).year-1,now.astimezone(ROME).year+2):
        try: candidates.append(datetime(year,mo,d,h,mi,tzinfo=ROME).astimezone(timezone.utc))
        except ValueError: pass
    if not candidates: raise ValueError("bad generation date")
    stamp=min(candidates,key=lambda x:abs(minutes(now,x)))
    if not 0<=minutes(now,stamp)<=120: raise ValueError("stale or future model")
    return stamp

def calendar_index(rows):
    idx=defaultdict(set)
    for r in rows:
        try: idx[(TEAM[r["home_abbreviation"]],TEAM[r["away_abbreviation"]],utc(r["date"]))].add(str(r["id"]))
        except (KeyError,ValueError,TypeError): continue
    return idx

def load_odds(root, at):
    """Read only previous persisted or same-run raw responses; never use cache price."""
    for day in (at.date()-timedelta(days=1),at.date()):
        for p in sorted((Path(root)/day.isoformat()).glob("*.jsonl")):
            data=p.read_bytes()
            digest=sha(data)
            for raw in data.splitlines():
                try: row=json.loads(raw)
                except (ValueError,UnicodeDecodeError): continue
                if row.get("market")=="h2h": yield row,str(p.relative_to(root)),digest

def select_market(odds, home, away, tip, at, cached_id):
    """Identify oriented fixture and provider ID, then take latest paired prices per book."""
    candidates=[]
    for z,file,digest in odds:
        try:
            if TEAM[z["home"]]!=home or TEAM[z["away"]]!=away: continue
            start=utc(z["commence_time"]); obs=utc(z["observed_at"])
            if abs(minutes(start,tip))>MAX_TIP_OFFSET or not obs<=at<min(start,tip): continue
            if not z.get("event_id") or not z.get("bookmaker"): continue
            candidates.append((obs,start,z,file,digest))
        except (KeyError,ValueError,TypeError): continue
    if not candidates: return {"status":"no_archived_event"}
    ids={z["event_id"] for _,_,z,_,_ in candidates}
    if len(ids)!=1 or (cached_id and cached_id not in ids): return {"status":"ambiguous_or_mismatched_event","candidate_events":len(ids)}
    starts={start for _,start,_,_,_ in candidates}
    if len(starts)!=1: return {"status":"ambiguous_provider_tip"}
    provider_tip=next(iter(starts))
    latest=max(obs for obs,_,_,_,_ in candidates)
    # A single market-wide response time: no blending disparate quote snapshots.
    # Multiple rows at that timestamp are okay only if identical for each side.
    groups=defaultdict(list)
    for obs,_,z,file,digest in candidates:
        if obs==latest: groups[z["bookmaker"]].append((z,file,digest))
    rejected=Counter(); books=[]
    age_limit=30 if minutes(tip,at)<=60 else 60
    for book,group in sorted(groups.items()):
        legs=defaultdict(set); files={}
        reason=None
        for z,file,digest in group:
            try:
                side="h" if z["selection"]==z["home"] else "a" if z["selection"]==z["away"] else None
                if not side: raise ValueError("bad_selection")
                p=float(z["price"])
                if not math.isfinite(p) or p<=1: raise ValueError("invalid_price")
                if not z.get("source_updated_at"): raise ValueError("missing_source_update")
                src=utc(z["source_updated_at"])
                if src>latest: raise ValueError("future_source_update")
                legs[side].add((p,src))
                files[file]=digest
            except (KeyError,TypeError,ValueError) as e:
                reason=str(e) if isinstance(e,ValueError) else "malformed"
                break
        if reason: rejected[reason]+=1;continue
        if set(legs)!={"h","a"} or any(len(v)!=1 for v in legs.values()):
            rejected["unpaired_or_conflicting"]+=1;continue
        hp,hs=next(iter(legs["h"]));ap,aws=next(iter(legs["a"]))
        src=min(hs,aws)
        fresh=minutes(at,latest)<=age_limit and minutes(at,src)<=age_limit
        if not fresh: rejected["stale"]+=1
        books.append(dict(book=book,home_price=hp,away_price=ap,home_source_updated_at=hs.isoformat(),away_source_updated_at=aws.isoformat(),source_age_minutes=minutes(at,src),p=(1/hp)/(1/hp+1/ap),fresh=fresh,raw_files=files))
    fresh=[b["p"] for b in books if b["fresh"]]
    result=dict(status="fresh" if len(fresh)>=2 else "insufficient_fresh_books",event_id=next(iter(ids)),provider_tip=provider_tip.isoformat(),provider_offset_minutes=minutes(provider_tip,tip),identity_basis="oriented teams + unique event + scheduled tip tolerance; cache ID corroborated" if cached_id else "oriented teams + unique event + scheduled tip tolerance; no cache ID",observed_at=latest.isoformat(),observation_age_minutes=minutes(at,latest),max_age_minutes=age_limit,paired_books=len(books),fresh_books=len(fresh),rejected=dict(rejected),books=books)
    if len(fresh)>=2: result["market_p"]=median(fresh)
    return result

def capture(snapshot, calendar, odds, quotes, at, *, html_hash, source_commit, run_id, replay=False):
    generated=generated_at(snapshot["agg"],at)
    game_day=snapshot["giorno"]
    idx=calendar_index(calendar); rows=[]; excluded=Counter()
    # Freeze all available per-game predictions, including those without odds.
    # Per-game cutoff, not the earliest game of the day.
    seen=set()
    for g in snapshot["games"]:
        try:
            home,away,tip=TEAM[g["h"]],TEAM[g["a"]],utc(g["t"])
            if not at<tip: excluded["started"]+=1;continue
            if tip-at>timedelta(hours=30): excluded["too_far"]+=1;continue
            identity=(home,away,tip)
            if identity in seen: raise ValueError("duplicate snapshot game")
            ids=idx.get(identity,set())
            if len(ids)!=1: excluded["calendar_unmatched"]+=1;continue
            p=finite_p(g["ph"])
            key=f'{game_day}|{g["a"]} @ {g["h"]}'
            event=quotes.get("storico",{}).get(key,{}).get("id")
            market=select_market(odds,home,away,tip,at,event)
            row=dict(espn_game_id=next(iter(ids)),home=home,away=away,tipoff=tip.isoformat(),market_key=key,baseline_p=p,forecast_at=generated.isoformat(),observed_at=at.isoformat(),minutes_to_tip=minutes(tip,at),forecast_sha256=sha(json_bytes(g)),market=market)
            model_limit=60 if minutes(tip,at)<=60 else 120
            row["forecast_age_minutes"]=minutes(at,generated)
            row["comparison_status"]=("stale_model" if row["forecast_age_minutes"]>model_limit else market["status"])
            if "market_p" in market and row["comparison_status"]=="fresh": row["gap_pp"]=100*(p-market["market_p"])
            rows.append(row);seen.add(identity)
        except (KeyError,TypeError,ValueError): excluded["invalid_forecast"]+=1
    return dict(protocol=PROTOCOL,mode="diagnostic_replay" if replay else "live_capture",captured_at=at.isoformat(),input_commit=source_commit,run_id=run_id,site_sha256=html_hash,forecast_snapshot_sha256=sha(json_bytes(snapshot)),forecast_label=snapshot["agg"],nba_day=game_day,summary=dict(games=len(rows),fresh_pairs=sum("gap_pp" in r for r in rows),market_status=dict(Counter(r["market"]["status"] for r in rows)),excluded=dict(excluded)),games=rows)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=Path("."))
    p.add_argument("--calendar",type=Path,default=Path("dati/calendario.csv"))
    p.add_argument("--out",type=Path,default=Path("prematch_history/moneyline_sync"))
    args=p.parse_args();root=args.root.resolve()
    html=root/"docs/index.html"
    # Local, deterministic extractor already used by the production verification.
    model=json.loads(subprocess.check_output(["node","snapshot.js",str(html)],cwd=root,text=True,timeout=300))
    at=datetime.now(timezone.utc)
    with (root/args.calendar).open(encoding="utf-8") as f: calendar=list(csv.DictReader(f))
    odds=list(load_odds(root/"odds_history",at))
    quotes_path=root/"quote.json"
    quotes=json.loads(quotes_path.read_text()) if quotes_path.exists() else {}
    run_id=os.environ.get("GITHUB_RUN_ID","local")+"-"+os.environ.get("GITHUB_RUN_ATTEMPT","1")
    if not re.fullmatch(r"[a-zA-Z0-9-]+",run_id): raise ValueError("invalid run ID")
    commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=root,text=True).strip()
    receipt=capture(model,calendar,odds,quotes,at,html_hash=sha(html.read_bytes()),source_commit=commit,run_id=run_id)
    out=root/args.out
    out.mkdir(parents=True,exist_ok=True)
    name=at.strftime("%Y%m%dT%H%M%S%fZ")+"-"+run_id+".json"
    # O_EXCL prevents rewriting earlier observations under any condition.
    with (out/name).open("x",encoding="utf-8") as f: json.dump(receipt,f,indent=2,allow_nan=False)
    print("MONEYLINE_SYNC",json.dumps(receipt["summary"]),flush=True)
if __name__=="__main__": main()
