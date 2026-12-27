import os
import unittest
from unittest.mock import patch
from datetime import datetime, timedelta, timezone
import sys
import types
try:
    import quote
except ModuleNotFoundError:
    sys.modules["research"] = types.ModuleType("research")
    sys.modules["research.odds_archive"] = types.SimpleNamespace(archive_response=lambda *a: None)
    import quote

class QuoteRefreshTests(unittest.TestCase):
    def run_refresh(self, credits=100, started=False, already=False):
        now=datetime.now(timezone.utc)
        k="2026-12-27|A @ B"
        c={"t":now.isoformat(),"rimasti":credits,"storico":{k:{"id":"id","v":2}},
           "tempi":{k:{"h1":[{"l":100.5}],"h2":[{"l":101.5}]}},
           "tempi_meta":{k:{"initial":(now-timedelta(hours=2)).isoformat(),**({"late":now.isoformat()} if already else {})}},
           "props":{k:{}},"alt":{k:{}},"inizio":{}}
        fixtures=[("A","B",now+timedelta(minutes=-5 if started else 30),"id")]
        with patch.object(quote,"carica",return_value=c),patch.object(quote,"disponibile",return_value=credits),patch.object(quote,"mercato_evento",return_value=({"h1":[{"l":105.5}]},credits-1)) as api,patch.object(quote.json,"dump"),patch("builtins.open",unittest.mock.mock_open()),patch.dict(os.environ,{"ODDS_API_KEY":"test"}):
            quote.aggiorna(fixtures,{},"2026-12-27")
            return c,api.call_count
    def test_refresh_only_h1(self):
        c,n=self.run_refresh()
        self.assertEqual(n,1)
        self.assertEqual(c["tempi"]["2026-12-27|A @ B"]["h1"][0]["l"],105.5)
        self.assertEqual(c["tempi"]["2026-12-27|A @ B"]["h2"][0]["l"],101.5)
    def test_budget_and_freeze(self):
        for args in ({"credits":0},{"started":True},{"already":True}):
            self.assertEqual(self.run_refresh(**args)[1],0)

if __name__=="__main__":
    unittest.main()
