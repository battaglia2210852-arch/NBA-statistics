"""Regression tests for match-specific pretip period snapshots."""
import unittest
from datetime import datetime, timezone
from verifica import period_prediction, tempo1, unisci, h1_calibration


class PeriodSnapshotTests(unittest.TestCase):
    def test_exact_and_legacy(self):
        old = {"QS": [.25] * 4}
        game = {"tot": 220, "qp": [52, 53, 56, 59]}
        self.assertEqual(period_prediction(game, old), ([52, 53, 56, 59], "match"))
        self.assertEqual(period_prediction({"tot": 220}, old), ([55] * 4, "legacy_global"))

    def test_legacy_provenance(self):
        games = [{"t1": 102, "t1p": 103, "q": [49, 51], "period_source": "match"},
                 {"t1": 102, "t1p": 107, "q": [49, 51], "period_source": "legacy_global"}]
        r = tempo1(games)
        self.assertEqual((r["n_exact"], r["n_legacy"], r["mae_exact"]), (1, 1, 3))

    def test_calibration_excludes_push_and_legacy(self):
        base = {"period_source": "match", "q": [51, 52], "t1": 102.5,
                "h1_quotes": [{"b": "A", "l": 102.5, "o": 2, "u": 2, "p": .7}]}
        push = dict(base, q=[51, 52], t1=103,
                    h1_quotes=[{"b": "A", "l": 103, "o": 2, "u": 2, "p": .7}])
        r = h1_calibration([base, push, dict(base, period_source="legacy_global")])
        self.assertEqual((r["n"], r["brier_model"], r["brier_market"]), (1, .09, .25))

    def test_only_future_game_updates(self):
        now = datetime(2026, 12, 27, 1, tzinfo=timezone.utc)
        a = {"a": "A", "h": "B", "t": "2026-12-27T00:00:00+00:00", "tot": 200}
        b = {"a": "C", "h": "D", "t": "2026-12-27T02:00:00+00:00", "tot": 200}
        old = {"games": [a, b], "players": []}
        new = {"games": [dict(a, tot=205), dict(b, tot=210)], "players": []}
        self.assertEqual(unisci(old, new, now), 1)
        self.assertEqual([g["tot"] for g in old["games"]], [200, 210])


if __name__ == "__main__":
    unittest.main()
