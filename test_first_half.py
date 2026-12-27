import unittest
from first_half import games, walk, forecast, calibration
from data_freshness import final_periods

def event(day, gid, a="A", b="B"):
    return {"date":day,"id":gid,"teams":{a:[25,26,27,28],b:[26,27,28,29]}}

class FirstHalfTests(unittest.TestCase):
    def test_final_source_validates_scores(self):
        def team(code, score):
            return {"team":{"id":code,"abbreviation":code},"score":str(score),
                    "linescores":[{"value":25}]*4}
        g={"date":"2026-12-26","teams":{"away":team("A",100),"home":team("B",100)}}
        self.assertEqual(final_periods("x",g,{})["teams"]["A"],[25]*4)
        g["teams"]["away"]["score"]="99"
        self.assertIsNone(final_periods("x",g,{}))
    def test_official_periods_fill_without_shooting(self):
        g=games([], [event("2026-12-26","1")])[0]
        self.assertEqual((g[4][0],g[5][0]),(51,53))
        self.assertIsNone(g[4][1])
    def test_only_prior_dates(self):
        g=[event("2026-12-25",str(i)) for i in range(110)]
        g += [event("2026-12-26","future")]
        state, rows=walk([], "2026-12-26", g)
        self.assertEqual(len(state.past),110)
        self.assertEqual(len(rows),0)  # all same-day: no prior training
        result=forecast([],g,"2026-12-26",[("A","B")],True,["future"])
        self.assertFalse(result["fresh"])
        self.assertEqual(result["games"],{})
    def test_freshness_fail_closed(self):
        g=[event("2026-12-25",str(i)) for i in range(110)]
        result=forecast([],g,"2026-12-26",[("A","B")],True,["0"])
        self.assertTrue(result["fresh"])
        self.assertAlmostEqual(result["games"]["A @ B"]["mu"],104)
        self.assertFalse(forecast([],g,"2026-12-26",[("A","B")],False)["fresh"])
    def test_calibration_sanity(self):
        self.assertEqual(calibration([]),(0.,13.))
        b,sd=calibration([{"direct":105.,"actual":100.}]*100)
        self.assertGreater(b,0)
        self.assertGreaterEqual(sd,12.5)

if __name__=="__main__":
    unittest.main()
