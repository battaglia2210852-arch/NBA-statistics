import unittest
import numpy as np
import pandas as pd
from execution_impact.study import classify,distance_bucket,presence,weighted_stat,matched
class ExecutionTests(unittest.TestCase):
    def test_explicit_types(self):
        for label,expected in [("Cutting Layup Shot","cutting"),("Alley Oop Dunk Shot","alley_oop"),("Driving Floating Jump Shot","driving"),("Step Back Jump shot","pullup_stepback"),("Running Pull-Up Jump Shot","running"),("Putback Layup Shot","putback_tip"),("Turnaround Fadeaway shot","turnaround_fade_hook"),("Jump Shot","generic_jump")]:
            self.assertEqual(classify(label),expected)
        self.assertEqual(classify(None),"other_unknown")
    def test_boundary(self):
        on,off,b=presence([0,5,10,12,15,20,25],[0,15],[10,20])
        self.assertEqual(on.tolist(),[False,True,False,False,False,False,False])
        self.assertEqual(off.tolist(),[False,False,False,True,False,False,True])
        self.assertEqual(int(b.sum()),4)
    def test_matched_no_overlap(self):
        a,w=weighted_stat(np.array([2,1]),np.array([3,0]),np.array([4,2]),np.array([3,0]),[np.array([True,True])])
        self.assertEqual(w.tolist(),[2,0]);self.assertEqual(float(a[0]),-100)
    def test_outcome_selection(self):
        rows=[]
        for i in range(10):
            for state,pts in [("on",2),("on",0),("bench",0),("bench",0)]:
                rows.append(dict(game_id=str(i),shooter="1",family="cutting",shot_value=2,zone="0_4",condition=state,pts=pts,assisted_made=0))
        v=matched(pd.DataFrame(rows),"on","bench",["game_id","shooter","family","shot_value","zone"],True)["ALL"]
        self.assertEqual(v["matched_min_attempts"],20)
        self.assertEqual(v["matched_delta_points_per100"],-100.)
        self.assertEqual(v["reference"]["n"],20)
        self.assertEqual(v["comparison"]["n"],20)
        self.assertIsNone(v["ci95_game_cluster"]) # below min matched weight
    def test_distance(self):
        self.assertEqual(distance_bucket(4),"0_4")
        self.assertEqual(distance_bucket(24),"23_plus")
        self.assertEqual(distance_bucket(np.nan),"unknown")
