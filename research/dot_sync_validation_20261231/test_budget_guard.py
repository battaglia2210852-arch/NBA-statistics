import unittest
from datetime import datetime,timezone,timedelta
from budget_guard import allowed_bulk_slots
class Tests(unittest.TestCase):
    def go(self,**change):
        values=dict(now=datetime(2026,12,30,22,tzinfo=timezone.utc),
                    ledger_day='2026-12-30',opening_credits=40,observed_remaining=34,
                    h1_reserved=8,unresolved_credits=0,slate_cap=5,slate_attempts=1)
        return allowed_bulk_slots(**(values|change))
    def test_daily_and_reserve(self):
        self.assertEqual(self.go(),3)
        self.assertEqual(self.go(h1_reserved=14),0)
        self.assertEqual(self.go(h1_reserved=12),1)
    def test_pending_charge_and_attempt(self):
        self.assertEqual(self.go(unresolved_credits=2,slate_attempts=2),2)
        self.assertEqual(self.go(slate_attempts=5),0)
    def test_utc_rollover_fails_closed(self):
        t=datetime(2026,12,31,1,tzinfo=timezone(timedelta(hours=2))) # Dec30 UTC
        self.assertEqual(self.go(now=t),3)
        self.assertEqual(self.go(now=datetime(2026,12,31,0,tzinfo=timezone.utc)),0)
        self.assertEqual(self.go(now=datetime(2027,1,1,0,tzinfo=timezone.utc),ledger_day='2027-01-01',opening_credits=500,observed_remaining=500,h1_reserved=12),2)
    def test_month_floor_and_inconsistent_balance(self):
        self.assertEqual(self.go(observed_remaining=9),0)
        self.assertEqual(self.go(observed_remaining=41),0)
        self.assertEqual(self.go(observed_remaining=float('nan')),0)
        self.assertEqual(self.go(opening_credits=None),0)
    def test_global_and_per_slate_cap(self):
        self.assertEqual(self.go(slate_cap=1,slate_attempts=0),1)
        self.assertEqual(self.go(h1_reserved=0,slate_cap=99,slate_attempts=0),7)
        self.assertEqual(self.go(h1_reserved=7,slate_cap=99,slate_attempts=0),3)
if __name__=='__main__':unittest.main()
