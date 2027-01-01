"""Offline regression for month rollover with last month's 7 credits."""
import copy
import os
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import patch
import quote

NOW = datetime(2027, 1, 1, 23, 26, tzinfo=timezone.utc)
class Clock(datetime):
    @classmethod
    def now(cls, tz=None):
        return NOW

def cache():
    return dict(t="2026-12-31T21:04:58+00:00", rimasti=7, storico={}, props={}, tempi={}, tempi_meta={}, alt={}, inizio={"g":"2027-01-01","r":7})

class MonthRollover(unittest.TestCase):
    def run_update(self, state, response=None, fail=False):
        event = {"id":"a", "home_team":"Home", "away_team":"Away", "bookmakers":[{"title":"Test","key":"test","markets":[{"key":"h2h","outcomes":[{"name":"Home","price":1.5},{"name":"Away","price":2.5}]}]}]}
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"ODDS_API_KEY":"test"}), patch.object(quote, "FILE", tmp+"/q.json"), patch.object(quote,"carica",return_value=state), patch.object(quote,"datetime",Clock), patch.object(quote,"mercato_evento",return_value=({},498)), patch.object(quote,"chiama",side_effect=RuntimeError("test") if fail else None,return_value=([event],response)) as call:
            result=quote.aggiorna([("A","H",NOW+timedelta(minutes=45),"a")],{"A":{"nome":"Away"},"H":{"nome":"Home"}},"2027-01-01")
            return result,call.call_count
    def test_rollover(self):
        c=cache()
        result,n=self.run_update(c,498)
        self.assertEqual(n,1)
        self.assertIn("A @ H",result)
        self.assertEqual(c["credit_month"],"2027-01")
        self.assertEqual(c["inizio"],{"g":"2027-01-01","r":500})
        _,n=self.run_update(c,498)
        self.assertEqual(n,0)
    def test_failure_does_not_repeat_same_day(self):
        c=cache()
        _,n=self.run_update(c,fail=True)
        self.assertEqual(n,1)
        self.assertEqual(c["rimasti"],7)
        _,n=self.run_update(c,fail=True)
        self.assertEqual(n,0)
    def test_refresh_not_confirmed(self):
        c=cache()
        _,n=self.run_update(c,5)
        self.assertEqual(n,1)
        self.assertEqual(c["credit_month"],"2026-12")
        _,n=self.run_update(c,5)
        self.assertEqual(n,0)

if __name__=="__main__":
    unittest.main()
