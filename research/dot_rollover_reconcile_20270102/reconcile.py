"""Research-only quota reconciliation. No network access.
Caller must serialize state/paid requests and persist CAS with an atomic store.
The caller supplies headers from a documented zero-credit /sports response.
"""
from dataclasses import dataclass,replace
from datetime import datetime,timezone,timedelta
import calendar,re

@dataclass(frozen=True)
class Ledger:
    revision:int
    day:str
    opening:int
    remaining:int
    used:int
    observed_at:datetime
    unresolved:int=0
    verified:bool=True

def utc(t):
    if t.tzinfo is None or t.utcoffset() is None:raise ValueError("naive timestamp")
    return t.astimezone(timezone.utc)

def header_counts(headers):
    # Reject missing, fractional, negative, boolean, ambiguous casing or nonzero probe cost.
    lower={}
    for k,v in headers.items():
        key=k.lower()
        if key in lower:raise ValueError("duplicated header")
        lower[key]=v
    def count(k):
        v=lower.get(k)
        if not isinstance(v,str) or not re.fullmatch(r"[0-9]+",v.strip()):
            raise ValueError("invalid quota header")
        return int(v)
    rem,used,last=(count(k) for k in ("x-requests-remaining","x-requests-used","x-requests-last"))
    if last!=0:raise ValueError("probe not zero cost")
    return rem,used

def reconcile(old, *, expected_revision, started, received, now, status, headers):
    """Return (new_state, reason). On rejected observation keep credits but block spend.
    Stale writer must not replace a more recent state; atomic CAS external."""
    if expected_revision!=old.revision:return old,"revision_conflict"
    def blocked(reason):
        return replace(old,revision=old.revision+1,verified=False),reason
    try:
        started,received,now=map(utc,(started,received,now))
        if not utc(old.observed_at)<received<=now or not started<=received or now-received>timedelta(minutes=5) or started.date()!=received.date() or received.date()!=now.date():
            return blocked("invalid_or_cross_day_timestamp")
        if status!=200:return blocked("probe_failed")
        remaining,used=header_counts(headers)
    except (ValueError,TypeError,AttributeError):
        return blocked("invalid_probe")
    day=received.date().isoformat()
    # Never infer a new quota from the calendar. Verified current response sets
    # actual balance, even if identical or zero. Nothing releases pending holds.
    if day==old.day and old.verified and (remaining>old.remaining or used<old.used):
        return blocked("unexpected_same_day_balance")
    # Keep daily baseline on repeat probes, including recovery after a failed probe.
    opening=old.opening if day==old.day else remaining
    if day==old.day and remaining>opening:
        return blocked("above_day_opening")
    return Ledger(old.revision+1,day,opening,remaining,used,received,old.unresolved,True),"verified"

def allowed(ledger, *, now, h1_reserved, slate_cap, slate_attempts, monthly_floor=10):
    """Conservative equivalent of previous daily gate. No release of reservations."""
    try:day=utc(now).date()
    except (ValueError,AttributeError):return 0
    values=(ledger.opening,ledger.remaining,ledger.unresolved,h1_reserved,slate_cap,slate_attempts,monthly_floor)
    if not ledger.verified or day.isoformat()!=ledger.day or any(type(v)!=int or v<0 for v in values):return 0
    if ledger.remaining>ledger.opening or slate_attempts>slate_cap:return 0
    days=calendar.monthrange(day.year,day.month)[1]-day.day+1
    daily=ledger.opening//days-(ledger.opening-ledger.remaining)
    return max(0,min(slate_cap-slate_attempts,(min(daily,ledger.remaining-monthly_floor)-ledger.unresolved-h1_reserved)//2))
