import unittest
import numpy as np
import pandas as pd
from tactical_db.study import clock,lineup,prep,agg,vector,zeros,groupdiff,coach,segment
class Tests(unittest.TestCase):
    def test_clock(self):
        self.assertAlmostEqual(clock("10:03.50"),603.5)
        self.assertTrue(np.isnan(clock("bad")))
    def test_lineup(self):
        self.assertEqual(lineup("1 A, 2 B Jr., 3 C, 4 D, 5 E"),("1","2","3","4","5"))
        self.assertEqual(lineup("1 A, 1 B, 3 C, 4 D, 5 E"),())
    def test_possessions(self):
        z="1 A, 2 B, 3 C, 4 D, 5 E"
        d=pd.DataFrame(dict(game_id=["1"]*3,team_poss=["LAL"]*3,opp=["PHI"]*3,start_time=["12:00","10:00","09:00"],end_time=["11:54","09:49","08:38"],lineup_team=[z]*3,lineup_opp=[z]*3,pts_poss=[3,0,2],events_seq=["fg3","fg2, turnover","fg2"]))
        x=vector(agg(prep(d)))
        self.assertAlmostEqual(x["ppp"],5/3)
        self.assertEqual(x["quick_ppp"],3)
        self.assertEqual(x["long_ppp"],2)
        self.assertAlmostEqual(x["three_rate"],1/3)
        self.assertAlmostEqual(x["tov_rate"],1/3)
    def test_shrink(self):
        self.assertEqual(groupdiff(zeros(),zeros()),[0,0,0,0])
        a=np.array([100,120,40,48,30,36,30,36,30,10])
        b=np.array([100,90,20,18,40,36,40,36,20,20])
        self.assertLess(groupdiff(a,b)[0],0)
        self.assertGreater(groupdiff(a,b)[3],0)
    def test_coach_change(self):
        self.assertEqual(coach("DEN",pd.Timestamp("2025-04-07")),"Michael Malone")
        self.assertEqual(coach("DEN",pd.Timestamp("2025-04-08")),"David Adelman")
        self.assertNotEqual(segment(2025,"DEN",pd.Timestamp("2025-04-07")),segment(2025,"DEN",pd.Timestamp("2025-04-08")))
        self.assertEqual(coach("MIA",pd.Timestamp("2026-01-01")),"unverified")
