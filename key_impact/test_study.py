import unittest
from collections import defaultdict,deque
import numpy as np
import pandas as pd
from key_impact.study import select_pregame_reports, rank_players, effect_summary, pregame_features, role_score, METRICS

class StudyTests(unittest.TestCase):
    def test_strict_pregame_cutoff_and_latest_allowed_report(self):
        mapped=pd.DataFrame({"nba_game":["n"],"game_id":["e"],"tipoff":pd.to_datetime(["2026-01-02T03:00:00Z"],utc=True)})
        r=pd.DataFrame({"game_id":["n"]*3,"team_id":["t"]*3,"player_id":["p"]*3,
            "report_time":["2026-01-02T01:00Z","2026-01-02T02:25Z","2026-01-02T02:50Z"],
            "status":["Questionable","Out","Available"]})
        known,out,_=select_pregame_reports(r,mapped,{"t":"LAL"},{"p":"player"})
        self.assertEqual(known,{"e"});self.assertEqual(out[("e","LAL")],{"player"})
    def test_no_pregame_report_is_unknown(self):
        mapped=pd.DataFrame({"nba_game":["n"],"game_id":["e"],"tipoff":pd.to_datetime(["2026-01-02T03:00Z"],utc=True)})
        r=pd.DataFrame({"game_id":["n"],"team_id":["t"],"player_id":["p"],"report_time":["2026-01-02T03:01Z"],"status":["Out"]})
        known,out,_=select_pregame_reports(r,mapped,{"t":"LAL"},{"p":"player"})
        self.assertEqual(known,set());self.assertEqual(out,{})
    def test_role_uses_creation_not_just_points(self):
        h={"a":deque((i,("Creator",np.array([35,20,.23,.49]))) for i in range(10)),
           "b":deque((i,("Scorer",np.array([35,30,.31,.05]))) for i in range(10))}
        _,keys=rank_players(h,10,{"a":"T","b":"T"},"T")
        self.assertEqual(keys[0]["id"],"a")
    def test_future_and_traded_players_not_ranked(self):
        h={"a":deque((i,("A",np.array([35,25,.3,.4]))) for i in range(10)),
           "b":deque((i+10,("B",np.array([39,50,.6,.7]))) for i in range(10))}
        self.assertEqual(rank_players(h,10,{"a":"OTHER","b":"T"},"T")[0],[])
    def test_history_shrinks_and_no_future(self):
        q=[(i,"with",np.zeros(len(METRICS))) for i in range(10)]
        q += [(i,"out",np.full(len(METRICS),-10.)) for i in range(10,13)]
        q += [(13,"out",np.full(len(METRICS),-100.))]
        r=effect_summary(q,13)
        self.assertEqual(r["out_n"],3);self.assertEqual(r["delta"]["net_adj"],-10)
        self.assertTrue(-10<r["shrunken"]["net_adj"]<0)
    def test_missing_player_effect_only_on_reported_out(self):
        h=defaultdict(deque,{"a":deque((i,("Creator",np.array([35,20,.3,.45]))) for i in range(10))})
        e=defaultdict(deque)
        f,_=pregame_features(h,e,10,{"a":"T"},"T",set())
        self.assertEqual(f["out_key_count"],0)
        f,_=pregame_features(h,e,10,{"a":"T"},"T",{"creator"})
        self.assertEqual(f["out_key_count"],1);self.assertEqual(f["out_points"],20)
        self.assertEqual(f["hist_coverage"],0)
    def test_small_absence_sample_not_treated_as_impact(self):
        q=[(i,"with",np.zeros(len(METRICS))) for i in range(10)]+[(10,"out",np.full(len(METRICS),-25.))]
        r=effect_summary(q,11)
        self.assertFalse(r["reliable"]);self.assertEqual(r["shrunken"]["off_adj"],0.)

if __name__=="__main__":unittest.main()
