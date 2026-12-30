"""Offline-only slate timing policy. Never accesses odds, files, or network.
Inputs at each opportunity: calendar then known, accepted capture history,
hard call allotment after reserving H1/other credits, and actual current time.
A bulk H2H+totals call costs 2 credits. A cell is a timing opportunity, not a quote.
"""
from datetime import timedelta
HORIZONS = (360,180,60,30)
WEIGHTS = {360:1,180:1,60:2,30:2}
WINDOW = {360:60,180:60,60:30,30:30}

def cells(tips, stamp):
    return {(game,h) for game,tip in tips.items() for h in HORIZONS
            if tip-timedelta(minutes=h+WINDOW[h]) <= stamp <= tip-timedelta(minutes=h)}

def score(cs):
    return sum(WEIGHTS[h] for _,h in cs)

def decide(tips, now, calls, cap, cadence=45):
    """Causal greedy replan on a *nominal*, not observed future, cadence.
    First eligible capture is reserved for event IDs / H1. Later captures
    must add coverage and beat/equal the planned alternatives. A caller
    must separately enforce real remaining-credit and H1 reservations.
    """
    if cap < 0 or cadence <= 0 or len(calls) >= cap or not tips:
        return False
    if not any(now < t <= now+timedelta(hours=14) for t in tips.values()):
        return False
    if any(t >= now for t in calls):
        return False
    if not calls:
        return True
    covered = set().union(*(cells(tips,t) for t in calls))
    if not cells(tips,now)-covered:
        return False
    candidates=[]
    t=now
    while t < max(tips.values()):
        if cells(tips,t)-covered:
            candidates.append(t)
        t += timedelta(minutes=cadence)
    # Replan each actual opportunity; ties favor earliest, avoiding needless wait.
    chosen=[]
    for _ in range(cap-len(calls)):
        if not candidates: break
        t=max(candidates,key=lambda x:(score(cells(tips,x)-covered),-x.timestamp()))
        new=cells(tips,t)-covered
        if not new: break
        covered |= new
        chosen.append(t)
        candidates.remove(t)
    return now in chosen

def replay(tips, opportunities, cap, cadence=45, policy="slate"):
    """Read opportunities one at a time; no future realized timings passed in."""
    calls=[]
    for now in sorted(set(opportunities)):
        if len(calls)>=cap: break
        if policy=='3h':
            fire=any(now<t<=now+timedelta(hours=14) for t in tips.values()) and (
                not calls or now-calls[-1]>timedelta(hours=3))
        else:
            fire=decide(tips,now,calls,cap,cadence)
        if fire: calls.append(now)
    return calls
