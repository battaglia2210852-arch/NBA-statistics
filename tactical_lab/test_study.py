import unittest
import pandas as pd
from tactical_lab.study import tdi,role_profiles,adapt_summary,shot_summary,differential
from tactical_lab.annotations import validate,evaluate
from collections import deque
import numpy as np
class Tests(unittest.TestCase):
    def test_tdi_missing(self):
        self.assertAlmostEqual(tdi(1,None,None,None,None)[0],100)
        self.assertAlmostEqual(tdi(1,None,None,None,None)[1],.3)
        self.assertEqual(tdi(None,None,None,None,None),(0,0))
    def test_role_no_future_or_inactive(self):
        v=dict(name="Star",minutes=35,points=30,creation=.4,usage=.3,ast=8,tov=3,shots=20)
        h={"1":deque((i,v) for i in range(1,11))}
        self.assertEqual(role_profiles(h,5,"LAL",{"1":"LAL"},set())[0],[])
        self.assertEqual(role_profiles(h,40,"LAL",{"1":"LAL"},set())[0],[])
        self.assertEqual(len(role_profiles(h,40,"LAL",{"1":"LAL"},{"star"})[1]),1)
        self.assertEqual(role_profiles(h,40,"LAL",{"1":"DAL"},{"star"})[0],[])
    def test_shrink(self):
        self.assertEqual(shot_summary([{"on":np.array([10,14]),"bench":np.array([10,8])}]),(0,0))
        v,w=shot_summary([{"on":np.array([300,360]),"bench":np.array([300,300])}])
        self.assertAlmostEqual(v,-5);self.assertAlmostEqual(w,.25)
        self.assertEqual(adapt_summary([(1,1.),(4,1.2)]),(0,0))
        self.assertGreater(adapt_summary([(1,1.)]*3+[(4,1.2)]*4)[0],0)
    def test_annotated_only(self):
        q=pd.DataFrame({"annotation_id":["a","b"]})
        a=pd.DataFrame([dict(annotation_id="a",reviewer="R",video_authorized_reference="authorized review",primary_set="pick_roll",scheme_completed="yes",confidence="high")])
        k=pd.DataFrame([dict(annotation_id="a",game_id="1",team="LAL",coach="Redick",condition="on",pts_poss=0)])
        r=evaluate(q,a,k)
        self.assertEqual(r["consensus_n"],1)
        self.assertEqual(r["profiles"]["LAL / Redick"]["on"]["schemes"]["pick_roll"]["execution_rate"],1)
        self.assertEqual(r["profiles"]["LAL / Redick"]["on"]["schemes"]["pick_roll"]["ppp"],0)
        a.loc[0,"video_authorized_reference"]=""
        with self.assertRaises(ValueError):validate(q,a)
if __name__=="__main__":unittest.main()
