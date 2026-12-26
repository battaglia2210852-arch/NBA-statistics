import unittest
from pbp_context.study import masks, accum,finalize
class Checks(unittest.TestCase):
    def test_substitution_boundary(self):
        on,off,boundary=masks([0,5,10,12,15,20,25],[0,15],[10,20])
        self.assertEqual(on.tolist(),[False,True,False,False,False,False,False])
        self.assertEqual(off.tolist(),[False,False,False,True,False,False,True])
        self.assertEqual(int(boundary.sum()),4)
    def test_margin_rate(self):
        s=accum();s["seconds"]=1440;s["margin"]=6
        self.assertEqual(finalize(s)["net_per_48"],12)
        self.assertIsNone(finalize(s)["efg_pct"])
