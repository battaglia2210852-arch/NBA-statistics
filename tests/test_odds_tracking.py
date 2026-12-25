import io
import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch
import quote
from research.odds_archive import archive_response
from research.odds_time_report import report, load_rows, clock_bucket
from research.odds_legacy_report import legacy_rows


def stamp(hour, minute=0):
    return datetime(2030, 1, 2, hour, minute, tzinfo=timezone.utc)


def event(start=stamp(20), price=2.1, line=220.5):
    return dict(id="game", home_team="H", away_team="A", commence_time=start.isoformat(),
                bookmakers=[dict(key="book", markets=[
                    dict(key="totals", last_update="2030-01-02T10:00:00Z",
                         outcomes=[dict(name="Over", point=line, price=price),
                                   dict(name="Under", point=line, price=1.8)]),
                    dict(key="h2h", outcomes=[dict(name="H", price=2), dict(name="A", price=2)])
                ])])


class Response(io.StringIO):
    headers = {"x-requests-remaining": "42"}


class OddsTests(unittest.TestCase):
    def test_existing_request_archives_without_second_call(self):
        payload = [event()]
        url = quote.BASE + "odds?regions=eu&markets=h2h,totals&oddsFormat=decimal&apiKey=SECRET"
        with tempfile.TemporaryDirectory() as d:
            def archive(*args):
                return archive_response(*args, root=d)
            with patch("quote.urllib.request.urlopen", return_value=Response(json.dumps(payload))) as call, \
                 patch("quote.archive_response", side_effect=archive) as hook:
                data, left = quote.chiama(url)
                self.assertEqual(call.call_count, 1)
                self.assertEqual(hook.call_count, 1)
                self.assertEqual((data,left), (payload,42))
            files = list(Path(d).glob("*/*.jsonl"))
            self.assertEqual(len(files), 1)
            self.assertNotIn("SECRET", files[0].read_text())
            self.assertEqual(len(list(load_rows(d))), 4)

    def test_archive_failure_does_not_break_predictions(self):
        payload = [event()]
        url = quote.BASE + "odds?regions=eu&markets=totals&apiKey=SECRET"
        with patch("quote.urllib.request.urlopen",return_value=Response(json.dumps(payload))) as call, \
             patch("quote.archive_response",side_effect=OSError("disk error")):
            self.assertEqual(quote.chiama(url), (payload,42))
            self.assertEqual(call.call_count, 1)

    def test_event_endpoint_single_object_and_market_filter(self):
        with tempfile.TemporaryDirectory() as d:
            p = archive_response(event(), stamp(18), "us", "totals", d)
            self.assertTrue(p.exists())
            rows = list(load_rows(d))
            self.assertEqual(len(rows),2)
            self.assertTrue(all(r["market"]=="totals" and r["region"]=="us" for r in rows))

    def test_no_live_or_invalid_quotes(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertIsNone(archive_response(event(),stamp(20),"eu","totals",d))
            self.assertIsNone(archive_response(event(price=float("nan")),stamp(21),"eu","totals",d))
            archive_response(event(price=float("nan")),stamp(18),"eu","totals",d)
            self.assertEqual(len(list(load_rows(d))),1)

    def test_immutable_snapshots_and_price_change(self):
        with tempfile.TemporaryDirectory() as d:
            a = archive_response(event(price=2.1), stamp(10), "eu", "totals", d)
            b = archive_response(event(price=2.0), stamp(19,30), "eu", "totals", d)
            self.assertNotEqual(a,b)
            rows = list(load_rows(d))
            self.assertEqual(len(rows),4)
            self.assertEqual(json.loads(a.read_text().splitlines()[0])["price"],2.1)
            result=report(rows, now=stamp(21))
            item=next(x for x in result["results"] if x["kind"]=="italy_clock")
            self.assertEqual(item["bucket"],"06-12")
            self.assertEqual(item["pairs"],2)
            self.assertAlmostEqual(item["mean_event_price_clv_pct"],2.5)

    def test_changed_line_is_not_comparable(self):
        with tempfile.TemporaryDirectory() as d:
            archive_response(event(line=220.5),stamp(10),"eu","totals",d)
            archive_response(event(line=221.5),stamp(19,30),"eu","totals",d)
            self.assertEqual(report(load_rows(d),now=stamp(21))["results"],[])

    def test_far_from_tipoff_and_future_games_excluded(self):
        with tempfile.TemporaryDirectory() as d:
            archive_response(event(),stamp(10),"eu","totals",d)
            archive_response(event(),stamp(18),"eu","totals",d)
            self.assertEqual(report(load_rows(d),now=stamp(21))["results"],[])
            self.assertEqual(report(load_rows(d),now=stamp(19))["coverage"],{})

    def test_same_bucket_uses_last_not_best(self):
        with tempfile.TemporaryDirectory() as d:
            archive_response(event(price=2.4),stamp(7),"eu","totals",d)
            archive_response(event(price=2.0),stamp(10),"eu","totals",d)
            archive_response(event(price=2.0),stamp(19,30),"eu","totals",d)
            item=next(x for x in report(load_rows(d),now=stamp(21))["results"] if x["kind"]=="italy_clock")
            self.assertEqual(item["mean_event_price_clv_pct"],0)

    def test_timezone_dst(self):
        self.assertEqual(clock_bucket(datetime(2030,7,2,4,30,tzinfo=timezone.utc)),"06-12")
        self.assertEqual(clock_bucket(stamp(4,30)),"00-06")

    def test_legacy_dedup_and_no_relative_time(self):
        s=dict(id="g",t=stamp(10).isoformat(),lib=[dict(k="b",qh=2)])
        later={**s,"t":stamp(19).isoformat(),"lib":[dict(k="b",qh=1.8)]}
        rows=list(legacy_rows([s,s,later]))
        self.assertEqual(len(rows),2)
        r=report(rows,now=stamp(21),legacy=True)
        self.assertEqual(len(r["results"]),1)
        self.assertEqual(r["results"][0]["kind"],"italy_clock")


if __name__ == "__main__":
    unittest.main()
