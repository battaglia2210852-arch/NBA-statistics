"""Timestamp-aligned read-only moneyline audit; no network or model changes."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone, timedelta
import hashlib
import json
import math
from pathlib import Path
from statistics import median, mean

WINDOWS = {360: 60, 180: 60, 60: 30, 30: 30}
TEAMS = dict(zip(
    "Atlanta Hawks|Boston Celtics|Brooklyn Nets|Charlotte Hornets|Chicago Bulls|Cleveland Cavaliers|Dallas Mavericks|Denver Nuggets|Detroit Pistons|Golden State Warriors|Houston Rockets|Indiana Pacers|Los Angeles Clippers|Los Angeles Lakers|Memphis Grizzlies|Miami Heat|Milwaukee Bucks|Minnesota Timberwolves|New Orleans Pelicans|New York Knicks|Oklahoma City Thunder|Orlando Magic|Philadelphia 76ers|Phoenix Suns|Portland Trail Blazers|Sacramento Kings|San Antonio Spurs|Toronto Raptors|Utah Jazz|Washington Wizards".split("|"),
    "ATL BOS BKN CHA CHI CLE DAL DEN DET GSW HOU IND LAC LAL MEM MIA MIL MIN NOP NYK OKC ORL PHI PHX POR SAC SAS TOR UTA WAS".split()))
TEAMS["LA Clippers"] = "LAC"
TEAMS.update({v: v for v in list(TEAMS.values())})
TEAMS.update({"GS": "GSW", "NO": "NOP", "NY": "NYK", "SA": "SAS", "UTAH": "UTA", "WSH": "WAS", "BRK": "BKN", "PHO": "PHX"})
def utc(x):
    d = datetime.fromisoformat(x.replace("Z", "+00:00"))
    if d.tzinfo is None: raise ValueError("timezone required")
    return d.astimezone(timezone.utc)
def mins(a, b): return (a-b).total_seconds()/60
def probability(x):
    p = float(x)
    if not 0 < p < 1: raise ValueError("bad probability")
    return p
def identity(z, kind):
    return (TEAMS[z["home"]], TEAMS[z["away"]], utc(z["tipoff" if kind=="forecast" else "commence_time"]))
def js(x): return json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False)
def receipt_valid(r):
    h = r["receipt_sha256"]
    return hashlib.sha256(js({k:v for k,v in r.items() if k!="receipt_sha256"}).encode()).hexdigest()==h
def read_archive(root, asof, errors):
    games, receipts, outcomes = defaultdict(list), {}, defaultdict(list)
    for name in ("observations", "receipts", "outcomes"):
        for p in sorted((root/"runs").glob(f"*/{name}.json")):
            for z in json.loads(p.read_text()):
                try:
                    if name=="observations":
                        at, generated = utc(z["observed_at"]), utc(z["forecast_at"])
                        ident = identity(z,"forecast")
                        probability(z["baseline_p"])
                        if not generated <= at < ident[2] or at > asof: raise ValueError()
                        games[str(z["game_id"])].append((at, generated, ident, z))
                    elif name=="receipts":
                        if not receipt_valid(z): raise ValueError()
                        if utc(z["frozen_at"]) <= asof: receipts[z["receipt_sha256"]]=z
                    else:
                        if utc(z["observed_at"])<=asof: outcomes[str(z["game_id"])].append(z)
                except (KeyError, ValueError, TypeError):
                    errors[f"invalid_{name}"]+=1
    return games, receipts, outcomes
def read_synchronized(production, games, asof, errors):
    """Use only actually captured live production records, never diagnostic replays.
    Bridge ESPN IDs to official NBA IDs via exact oriented fixture and tip.
    If no official shadow observation yet, retain ESPN ID for coverage only.
    """
    identities=defaultdict(set)
    for gid,rows in games.items():
        for r in rows: identities[r[2]].add(gid)
    pending=defaultdict(list)
    for path in sorted((production/"prematch_history"/"moneyline_sync").glob("*.json")):
        try:
            j=json.loads(path.read_text())
            if j.get("protocol")!="same-refresh-moneyline-v1" or j.get("mode")!="live_capture": continue
            at=utc(j["captured_at"])
            if at>asof: continue
            parsed=[]
            for z in j["games"]:
                generated=utc(z["forecast_at"]); ident=identity(z,"forecast")
                probability(z["baseline_p"])
                if utc(z["observed_at"])!=at or not generated<=at<ident[2]: raise ValueError("invalid synchronized timing")
                h=z.get("forecast_sha256")
                if not isinstance(h,str) or len(h)!=64: raise ValueError("missing forecast hash")
                espn=str(z["espn_game_id"])
                if not espn.isdigit(): raise ValueError("invalid ESPN ID")
                parsed.append((ident,espn,(at,generated,ident,{**z,"forecast_source":"same-refresh capture"})))
            for ident,espn,row in parsed: pending[ident].append((espn,row))
        except (OSError,ValueError,TypeError,KeyError):
            errors["invalid_synchronized_file"]+=1
    n=0
    for ident,entries in pending.items():
        espn={x[0] for x in entries}
        if len(espn)!=1 or len(identities[ident])>1:
            errors["ambiguous_synchronized_fixture"]+=1;continue
        gid=next(iter(identities[ident])) if identities[ident] else "espn:"+next(iter(espn))
        games[gid].extend(r for _,r in entries);n+=len(entries)
    return n

def read_odds(directory, game_identities, asof, errors, tip_tolerance=0):
    matches=defaultdict(list); files=0; diagnostics=Counter(); near=defaultdict(set)
    days={d.date().isoformat() for _,_,tip in game_identities for d in (tip,tip-timedelta(days=1))}
    for day in sorted(days):
        for p in sorted((directory/day).glob("*.jsonl")):
            files+=1
            for line in p.read_text().splitlines():
                try:
                    z=json.loads(line)
                    if z.get("market")!="h2h": continue
                    diagnostics["moneyline_rows"]+=1
                    ident=identity(z,"odds")
                    candidates=[]
                    for target in game_identities:
                        if target[:2]!=ident[:2]: continue
                        delta=mins(ident[2],target[2])
                        if delta and abs(delta)<=720: near[target].add(round(delta,3))
                        if abs(delta)<=tip_tolerance: candidates.append(target)
                    if len(candidates)!=1:
                        if len(candidates)>1: diagnostics["ambiguous_game_rows"]+=1
                        continue
                    target=candidates[0]
                    exact=target==ident
                    diagnostics["exact_identity_rows" if exact else "offset_identity_rows"]+=1
                    at=utc(z["observed_at"])
                    # Always stop at the earlier of official and provider time.
                    if at<=asof and at<min(ident[2],target[2]):
                        matches[target].append((at,z));diagnostics["exact_pregame_rows" if exact else "offset_pregame_rows"]+=1
                except (KeyError,ValueError,TypeError):
                    errors["invalid_odds_row"]+=1
    return matches, files, dict(diagnostics), near
def choose_forecast(rows, cutoff, tolerance):
    eligible=[r for r in rows if r[0]<=cutoff]
    if not eligible: return None,"no_earlier_forecast"
    at=max(r[0] for r in eligible)
    latest=[r for r in eligible if r[0]==at]
    if len({(r[1],r[3]["baseline_p"],r[3].get("forecast_sha256")) for r in latest})!=1: return None,"conflicting_forecast"
    r=latest[0]
    if mins(cutoff,at)>tolerance: return None,"stale_observation"
    if mins(cutoff,r[1])>2*tolerance: return None,"stale_forecast_generation"
    return r,"ok"
def choose_market(rows, cutoff, tolerance, forecast_at=None):
    earlier=[(at,z) for at,z in rows if at<=cutoff]
    seen=[(at,z) for at,z in earlier if mins(cutoff,at)<=tolerance]
    if not seen: return None,"no_recent_odds"
    if len({z.get("event_id") for _,z in earlier})!=1 or not seen[0][1].get("event_id"): return None,"ambiguous_event"
    snapshots=defaultdict(list)
    for at,z in seen:
        if z.get("bookmaker"): snapshots[(z["bookmaker"],at)].append(z)
    last={}
    for book,at in snapshots:
        if book not in last or at>last[book]: last[book]=at
    books=[]; rejected=Counter()
    for book,at in sorted(last.items()):
        legs=defaultdict(set)
        try:
            if forecast_at is not None and abs(mins(at,forecast_at))>tolerance: raise ValueError("clock_skew")
            for z in snapshots[book,at]:
                side=("h" if z["selection"]==z["home"] else "a" if z["selection"]==z["away"] else None)
                if side is None: raise ValueError("invalid_side")
                price=float(z["price"])
                if not math.isfinite(price) or price<=1: raise ValueError("invalid_price")
                if not z.get("source_updated_at"): raise ValueError("no_source_update")
                source=utc(z["source_updated_at"])
                if source>at: raise ValueError("future_source_update")
                if mins(cutoff,source)>tolerance: raise ValueError("stale_source_update")
                legs[side].add((price,source))
            if set(legs)!={"h","a"} or any(len(v)!=1 for v in legs.values()): raise ValueError("unpaired_or_conflicting")
            (h,hs), (a,as_) = next(iter(legs["h"])),next(iter(legs["a"]))
            books.append(dict(book=book,observed_at=at.isoformat(),source_updated_at=min(hs,as_).isoformat(),p=(1/h)/(1/h+1/a)))
        except (KeyError,ValueError,TypeError) as e:
            rejected[str(e) if isinstance(e,ValueError) else "malformed"]+=1
    detail=dict(event_id=seen[0][1]["event_id"],book_count=len(books),books=books,rejected=dict(rejected))
    if len(books)<2: return detail,"insufficient_fresh_paired_books"
    detail["market_p"]=median(b["p"] for b in books)
    return detail,"ok"
def outcome_for(gid, ident, outcomes, receipts):
    ys=set()
    for o in outcomes.get(gid,[]):
        try:
            r=receipts[o["receipt_sha256"]]; f=r["forecast"]; live=r["live"]
            if str(f["game_id"])!=gid or (TEAMS[live["home"]],TEAMS[live["away"]],utc(f["tipoff"]))!=ident: continue
            if utc(o["observed_at"])<=ident[2] or o["home_win"] not in (0,1): continue
            hp,ap=float(o["home_pts"]),float(o["away_pts"])
            if not all(map(math.isfinite,(hp,ap))) or min(hp,ap)<=0 or hp==ap or int(hp>ap)!=o["home_win"]: continue
            ys.add(o["home_win"])
        except (KeyError,TypeError,ValueError): continue
    return next(iter(ys)) if len(ys)==1 else None
def metrics(rows):
    q=[r for r in rows if r.get("win") is not None and r.get("matched")]
    ans={"n":len(q)}
    if not q: return ans
    for name in ("baseline_p","market_p"):
        pairs=[(r[name],r["win"]) for r in q]
        ans[name]={"accuracy":mean(int((p>=.5)==y) for p,y in pairs),"brier":mean((p-y)**2 for p,y in pairs),"logloss":mean(-math.log(p if y else 1-p) for p,y in pairs)}
    return ans
def run(production, archive, asof, tip_tolerance=0):
    errors=Counter(); games,receipts,outcomes=read_archive(archive,asof,errors)
    synchronized_count=read_synchronized(production,games,asof,errors)
    ids={}
    for gid,rows in games.items():
        identities={r[2] for r in rows}
        if len(identities)!=1: errors["ambiguous_game_schedule"]+=1; continue
        ids[gid]=next(iter(identities))
    counts=Counter(ids.values())
    ids={g:i for g,i in ids.items() if counts[i]==1}
    odds,files,odds_diag,near=read_odds(production/"odds_history",set(ids.values()),asof,errors,tip_tolerance)
    results=[]; report={}
    for horizon,tolerance in WINDOWS.items():
        rows=[]
        for gid,ident in sorted(ids.items()):
            h,a,tip=ident; cutoff=tip-timedelta(minutes=horizon)
            if cutoff>asof: continue
            # Include only games whose observation archive started no later than cutoff.
            # Later-discovered games are counted separately, not silently scored.
            f,fs=choose_forecast(games[gid],cutoff,tolerance)
            market,ms=choose_market(odds.get(ident,[]),cutoff,tolerance,f[0] if f else None)
            earlier=[at for at,_ in odds.get(ident,[]) if at<=cutoff]
            z=dict(game_id=gid,home=h,away=a,tipoff=tip.isoformat(),cutoff=cutoff.isoformat(),horizon=horizon,
                   nearest_earlier_odds_age=mins(cutoff,max(earlier)) if earlier else None,forecast_status=fs,market_status=ms,matched=fs==ms=="ok",win=outcome_for(gid,ident,outcomes,receipts))
            if f:
                z.update(baseline_p=f[3]["baseline_p"],forecast_at=f[1].isoformat(),observed_at=f[0].isoformat(),forecast_age=mins(cutoff,f[1]),observation_age=mins(cutoff,f[0]),forecast_sha256=f[3].get("forecast_sha256"))
            if market: z.update(market)
            if z["matched"]: z["gap"]=abs(z["baseline_p"]-z["market_p"])
            rows.append(z)
        matched=[z for z in rows if z["matched"]]
        rejections=Counter()
        for z in rows: rejections.update(z.get("rejected",{}))
        ages=[z["nearest_earlier_odds_age"] for z in rows if z["nearest_earlier_odds_age"] is not None]
        report[str(horizon)]=dict(games_with_earlier_exact_odds=len(ages),median_age_minutes=median(ages) if ages else None,book_rejections=dict(rejections),opportunities=len(rows),forecast_status=dict(Counter(z["forecast_status"] for z in rows)),market_status=dict(Counter(z["market_status"] for z in rows)),matched=len(matched),completed=sum(z["win"] is not None for z in rows),scored=metrics(rows),gap_ge_10pp=sum(z["gap"]>=.1 for z in matched),mean_gap=mean(z["gap"] for z in matched) if matched else None)
        results.extend(rows)
    common=set.intersection(*[{z["game_id"] for z in results if z["horizon"]==h and z["matched"] and z["win"] is not None} for h in WINDOWS])
    return dict(protocol="same-time-moneyline-v1",tip_tolerance_minutes=tip_tolerance,synchronized_forecast_records=synchronized_count,as_of=asof.isoformat(),observed_games=len(ids),odds_files_scanned=files,odds_diagnostics=odds_diag,games_with_exact_pregame_odds=len(odds),near_tip_mismatches={g:sorted(near[i]) for g,i in ids.items() if i in near},errors=dict(errors),windows=report,common_completed_games=len(common),common_cohort={str(h):metrics([z for z in results if z["horizon"]==h and z["game_id"] in common]) for h in WINDOWS}),results
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--production",type=Path,required=True); p.add_argument("--archive",type=Path,required=True); p.add_argument("--out",type=Path,required=True); p.add_argument("--as-of")
    a=p.parse_args(); r,rows=run(a.production,a.archive,utc(a.as_of) if a.as_of else datetime.now(timezone.utc))
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/"report.json").write_text(json.dumps(r,indent=2,allow_nan=False))
    (a.out/"pairs.json").write_text(json.dumps(rows,indent=2,allow_nan=False))
    print("TIME_REPORT",json.dumps(r,allow_nan=False),flush=True)
    # Sensitivity only: the exact match remains the primary result.
    alt,altrows=run(a.production,a.archive,utc(a.as_of) if a.as_of else utc(r["as_of"]),15)
    (a.out/"offset_report.json").write_text(json.dumps(alt,indent=2,allow_nan=False))
    (a.out/"offset_pairs.json").write_text(json.dumps(altrows,indent=2,allow_nan=False))
    print("OFFSET_REPORT",json.dumps(alt,allow_nan=False),flush=True)
if __name__=="__main__":main()
