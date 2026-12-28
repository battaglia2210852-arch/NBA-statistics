import unittest
from tempfile import TemporaryDirectory
from datetime import timedelta
from same_time_market.audit import *
T=utc("2026-12-29T00:00:00Z")
C=T-timedelta(hours=1)
I=("BOS","LAL",T)
def forecast(at,gen,p=.6):
    return at,gen,I,{"baseline_p":p,"forecast_sha256":"a"}
def legs(book,at,source=None,event="one",price=(1.8,2.1)):
    return [(at,dict(event_id=event,bookmaker=book,selection=s,home="Boston Celtics",away="Los Angeles Lakers",price=p,source_updated_at=(source or at).isoformat())) for s,p in zip(("Boston Celtics","Los Angeles Lakers"),price)]
class Temporal(unittest.TestCase):
    def test_future_capture(self):
        r,status=choose_forecast([forecast(C+timedelta(seconds=1),C-timedelta(minutes=1))],C,30)
        self.assertIsNone(r);self.assertEqual(status,"no_earlier_forecast")
    def test_stale_capture_and_generation(self):
        self.assertEqual(choose_forecast([forecast(C-timedelta(minutes=31),C-timedelta(minutes=32))],C,30)[1],"stale_observation")
        self.assertEqual(choose_forecast([forecast(C,C-timedelta(minutes=61))],C,30)[1],"stale_forecast_generation")
    def test_select_latest_not_future(self):
        r,s=choose_forecast([forecast(C,C,.7),forecast(C+timedelta(seconds=1),C,.8),forecast(C-timedelta(minutes=5),C-timedelta(minutes=5),.5)],C,30)
        self.assertEqual(s,"ok");self.assertEqual(r[3]["baseline_p"],.7)
    def test_devig(self):
        d,s=choose_market(legs("a",C)+legs("b",C)+legs("c",C+timedelta(seconds=1)),C,30)
        self.assertEqual(s,"ok");self.assertEqual(d["book_count"],2);self.assertAlmostEqual(d["market_p"],2.1/3.9)
    def test_no_stale_or_future_source(self):
        d,s=choose_market(legs("a",C,C-timedelta(minutes=31))+legs("b",C,C+timedelta(seconds=1)),C,30)
        self.assertEqual(s,"insufficient_fresh_paired_books");self.assertEqual(d["book_count"],0)
    def test_ambiguous_event(self):
        self.assertEqual(choose_market(legs("a",C)+legs("b",C,event="two"),C,30)[1],"ambiguous_event")
    def test_dont_mix_pair_times(self):
        d,s=choose_market(legs("a",C)[:1]+legs("a",C-timedelta(seconds=1))[1:]+legs("b",C),C,30)
        self.assertEqual(s,"insufficient_fresh_paired_books");self.assertEqual(d["book_count"],1)
    def test_duplicate_conflict(self):
        d,s=choose_market(legs("a",C)+legs("a",C,price=(1.9,2.1))+legs("b",C),C,30)
        self.assertEqual(s,"insufficient_fresh_paired_books");self.assertEqual(d["book_count"],1)
    def test_earlier_event_ambiguity(self):
        self.assertEqual(choose_market(legs("a",C)+legs("b",C)+legs("c",C-timedelta(hours=2),event="two"),C,30)[1],"ambiguous_event")
    def test_tip_offset_sensitivity_uses_earlier_tip(self):
        with TemporaryDirectory() as d:
            root=Path(d); day=root/T.date().isoformat(); day.mkdir()
            rows=[]
            for at,z in legs("a",C)+legs("b",T+timedelta(minutes=1)):
                rows.append(dict(z,market="h2h",observed_at=at.isoformat(),commence_time=(T+timedelta(minutes=10)).isoformat()))
            (day/"odds.jsonl").write_text("\n".join(map(json.dumps,rows)))
            strict,*_=read_odds(root,{I},T+timedelta(hours=1),Counter())
            alt,*_=read_odds(root,{I},T+timedelta(hours=1),Counter(),15)
            self.assertFalse(strict);self.assertEqual(len(alt[I]),2)
    def test_live_sync_bridge_and_replay_exclusion(self):
        with TemporaryDirectory() as d:
            root=Path(d); folder=root/"prematch_history"/"moneyline_sync"; folder.mkdir(parents=True)
            z={"home":"BOS","away":"LAL","tipoff":T.isoformat(),"espn_game_id":"123","baseline_p":.62,"forecast_at":C.isoformat(),"observed_at":C.isoformat(),"forecast_sha256":"a"*64}
            record=dict(protocol="same-refresh-moneyline-v1",mode="live_capture",captured_at=C.isoformat(),games=[z])
            (folder/"live.json").write_text(json.dumps(record))
            (folder/"replay.json").write_text(json.dumps(dict(record,mode="diagnostic_replay")))
            (folder/"bad.json").write_text(json.dumps(dict(record,games=[z,dict(z,observed_at=T.isoformat())])))
            games=defaultdict(list,{"nba1":[forecast(C-timedelta(minutes=1),C-timedelta(minutes=1))]})
            errors=Counter()
            self.assertEqual(read_synchronized(root,games,T,errors),1)
            self.assertEqual(len(games["nba1"]),2);self.assertEqual(errors["invalid_synchronized_file"],1)
            self.assertEqual(games["nba1"][-1][3]["forecast_source"],"same-refresh capture")
    def test_no_single_book(self):
        self.assertEqual(choose_market(legs("a",C),C,30)[1],"insufficient_fresh_paired_books")
    def test_score_only_same_pairs(self):
        r=metrics([{"baseline_p":.9,"market_p":.6,"win":0,"matched":True},{"baseline_p":.5,"win":1,"matched":False},{"baseline_p":.6,"market_p":.5,"win":None,"matched":True}])
        self.assertEqual(r["n"],1);self.assertAlmostEqual(r["baseline_p"]["brier"],.81)
if __name__=="__main__":unittest.main()
