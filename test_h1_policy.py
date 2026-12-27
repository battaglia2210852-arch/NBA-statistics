import unittest
from verifica import h1_policy, h1_calibration
from datetime import date,timedelta

class ProbabilityPolicy(unittest.TestCase):
    def events(self,n,shift=False):
        result=[]
        for i in range(n):
            day=(date(2025,1,1)+timedelta(days=i)).isoformat()
            y=i%2
            m=.85 if y else .15
            if shift and i>=150: m=1-m
            result.append((day,m,.5,y))
        return result

    def test_no_sample_uses_market(self):
        r=h1_policy(self.events(100))
        self.assertEqual(r["weight"],0)
        self.assertFalse(r["validated"])

    def test_holdout_rejects_bad_model(self):
        r=h1_policy(self.events(200,True))
        self.assertFalse(r["validated"])
        self.assertEqual(r["weight"],0)

    def test_good_model_can_pass_temporal_check(self):
        r=h1_policy(self.events(200))
        self.assertTrue(r["validated"])
        self.assertEqual(r["weight"],1)
        self.assertEqual((r["train"],r["holdout"]),(150,50))

    def test_market_requires_same_line_and_push_excluded(self):
        x={"giorno":"2025-01-01","period_source":"match","q":[50,51,50,51],"t1":100.5,
            "h1_quotes":[{"b":"A","l":100.5,"o":2.,"u":2.,"p":.6},{"b":"B","l":110.5,"o":3.,"u":1.5,"p":.2}]}
        r=h1_calibration([x])
        self.assertEqual(r["n"],1)
        self.assertEqual(r["brier_market"],.25)
        self.assertEqual(r["brier_model"],.16)
        self.assertEqual(r["policy"]["weight"],0)
        self.assertEqual(h1_calibration([dict(x,q=[50,50,50,50],t1=100,h1_quotes=[{"b":"A","l":100,"o":2.,"u":2.,"p":.6}])])["n"],0)
if __name__=="__main__": unittest.main()
