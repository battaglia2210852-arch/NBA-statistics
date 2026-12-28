from datetime import timedelta
import unittest
from research.moneyline_sync import *

AT=utc("2026-12-28T20:00:00Z")
TIP=AT+timedelta(hours=3)
def legs(book="a",at=AT,source=None,start=TIP+timedelta(minutes=10),eid="E",prices=(1.8,2.1)):
    return [(dict(home="Boston Celtics",away="Los Angeles Lakers",selection=side,price=p,source_updated_at=(source or at).isoformat(),observed_at=at.isoformat(),commence_time=start.isoformat(),event_id=eid,bookmaker=book,market="h2h"),"day/file.jsonl","hash") for side,p in zip(("Boston Celtics","Los Angeles Lakers"),prices)]
def market(rows,cached="E",at=AT,tip=TIP):
    return select_market(rows,"BOS","LAL",tip,at,cached)
def sample(rows,at=AT,tip=TIP,calendar=None,label="28/12 alle 20:59"):
    s={"agg":label,"giorno":"2026-12-28","games":[{"h":"BOS","a":"LAL","t":tip.isoformat(),"ph":.62}]}
    cal=[{"id":"123","home_abbreviation":"BOS","away_abbreviation":"LAL","date":tip.isoformat()}] if calendar is None else calendar
    return capture(s,cal,rows,{"storico":{"2026-12-28|LAL @ BOS":{"id":"E"}}},at,html_hash="sample",source_commit="test",run_id="test",replay=True)
class Sync(unittest.TestCase):
    def test_paired_devig(self):
        r=market(legs()+legs("b"))
        self.assertEqual(r["status"],"fresh");self.assertEqual(r["fresh_books"],2)
        self.assertAlmostEqual(r["market_p"],2.1/3.9)
        self.assertEqual(r["provider_offset_minutes"],10)
    def test_stale(self):
        r=market(legs(at=AT-timedelta(minutes=61))+legs("b",at=AT-timedelta(minutes=61)))
        self.assertEqual(r["status"],"insufficient_fresh_books");self.assertNotIn("market_p",r)
    def test_source_age(self):
        r=market(legs(source=AT-timedelta(minutes=61))+legs("b",source=AT-timedelta(minutes=61)))
        self.assertEqual(r["fresh_books"],0)
    def test_future_update(self):
        r=market(legs(source=AT+timedelta(seconds=1))+legs("b"))
        self.assertEqual(r["fresh_books"],1);self.assertNotIn("market_p",r)
    def test_event_id(self):
        self.assertEqual(market(legs()+legs("b",eid="E2"))["status"],"ambiguous_or_mismatched_event")
        self.assertEqual(market(legs(),cached="OTHER")["status"],"ambiguous_or_mismatched_event")
    def test_provider_tip(self):
        self.assertEqual(market(legs(start=TIP+timedelta(minutes=16)))["status"],"no_archived_event")
    def test_no_live_even_if_provider_later(self):
        self.assertEqual(market(legs(at=TIP+timedelta(minutes=1)),at=TIP+timedelta(minutes=1))["status"],"no_archived_event")
    def test_no_future_quote(self):
        self.assertEqual(market(legs(at=AT+timedelta(seconds=1)))["status"],"no_archived_event")
    def test_no_mixing_book_times(self):
        r=market(legs()[:1]+legs(at=AT-timedelta(seconds=1))[1:]+legs("b"))
        self.assertEqual(r["paired_books"],1)
    def test_latest_market_snapshot_only(self):
        r=market(legs()+legs("b",at=AT-timedelta(minutes=1)))
        self.assertEqual(r["paired_books"],1)
    def test_conflicting_prices(self):
        r=market(legs()+legs(prices=(1.9,2.1))+legs("b"))
        self.assertEqual(r["paired_books"],1)
    def test_keep_forecast_without_market(self):
        r=sample([])
        self.assertEqual(r["mode"],"diagnostic_replay")
        self.assertEqual(r["summary"]["games"],1);self.assertEqual(r["summary"]["fresh_pairs"],0)
    def test_calendar_and_tip_guards(self):
        self.assertEqual(sample(legs(),calendar=[])["summary"]["excluded"]["calendar_unmatched"],1)
        self.assertEqual(sample(legs(),at=AT,tip=AT)["summary"]["excluded"]["started"],1)
    def test_model_generation(self):
        with self.assertRaises(ValueError): sample([],label="28/12 alle 21:01")
        with self.assertRaises(ValueError): sample([],label="28/12 alle 17:00")
        self.assertEqual(generated_at("31/12 alle 23:59",utc("2027-01-01T00:01:00Z")).year,2026)
    def test_older_model_late_window_is_not_comparable(self):
        r=sample(legs(start=AT+timedelta(minutes=40))+legs("b",start=AT+timedelta(minutes=40)),tip=AT+timedelta(minutes=30),label="28/12 alle 19:59")
        self.assertEqual(r["games"][0]["comparison_status"],"stale_model")
        self.assertEqual(r["summary"]["fresh_pairs"],0)
if __name__=="__main__":unittest.main()
