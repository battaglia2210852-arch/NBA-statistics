"""Research-only conservative credit gate. Pure calculations, no API access.
Requires a verified UTC-day ledger and a precommitted per-slate bulk-call cap.
An ambiguous charged attempt is counted until account balance is reconciled.
"""
import calendar
from datetime import datetime, timezone

def allowed_bulk_slots(*, now, ledger_day, opening_credits, observed_remaining,
                       h1_reserved, unresolved_credits, slate_cap, slate_attempts,
                       monthly_floor=10):
    if now.tzinfo is None or now.utcoffset() is None: return 0
    day=now.astimezone(timezone.utc).date()
    if ledger_day != day.isoformat(): return 0
    numbers=(opening_credits,observed_remaining,h1_reserved,unresolved_credits,
             slate_cap,slate_attempts,monthly_floor)
    # Provider balances serialized as integer-valued floats are valid.
    try:
        if any(isinstance(v,bool) or int(v)!=v or v<0 for v in numbers): return 0
    except (TypeError,ValueError,OverflowError): return 0
    opening,remaining,reserved,pending,cap,attempts,floor=map(int,numbers)
    if opening<remaining or attempts>cap: return 0
    days=calendar.monthrange(day.year,day.month)[1]-day.day+1
    # Round down, matching the original allowance's integer-credit feasibility.
    daily=opening//days-(opening-remaining)
    spendable=min(daily,remaining-floor)-reserved-pending
    return max(0,min(cap-attempts,spendable//2))
