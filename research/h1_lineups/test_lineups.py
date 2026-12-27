import unittest,pandas as pd
from experiment_lineups import *
class LineupTests(unittest.TestCase):
    def test_exact_five_and_cross_quarter(self):
        r=pd.DataFrame([{'player_id':str(i),'in_time':0.,'out_time':1440.} for i in range(5)])
        m=lineup_intervals(r);self.assertEqual(sum(m.values()),1.)
        self.assertAlmostEqual(sum(exposure(m).values()),120.)
        self.assertIsNone(lineup_intervals(r.iloc[:4]))
        r.loc[4,'out_time']=720.
        self.assertIsNone(lineup_intervals(r))
    def test_reweight_only_observed_lineups(self):
        p={('1','2','3','4','5'):.6,('1','2','3','4','6'):.4}
        q,s=reweight(p,{'5':0})
        self.assertAlmostEqual(s,.4);self.assertEqual(q,{('1','2','3','4','6'):1.})
        self.assertIsNone(reweight(p,{'1':0})[0])
    def test_redistribution_capped(self):
        p={'p:'+str(i):20. for i in range(6)}
        q=redistribute(p,{'5':0});self.assertAlmostEqual(sum(q.values()),120.)
        self.assertTrue(all(v<=24 for v in q.values()));self.assertNotIn('p:5',q)
        self.assertIsNone(redistribute(p,{'5':0,'4':0}))
    def test_prediction_does_not_read_actual_rotations(self):
        a={('1','2','3','4','5'):.6,('1','2','3','4','6'):.4};b={('7','8','9','10','11'):1.}
        g={'teams':['a','b'],'prior':[a,b],'prior_exposure':[exposure(a),exposure(b)],'status':{'a':{'5':'out'},'b':{}},'mix':[a,b]}
        p=model_rows(g,'pairs','mix',{'out':0.});g['mix']=[{},{}]
        self.assertEqual(p,model_rows(g,'pairs','mix',{'out':0.}))
    def test_status_rates_only_prior_years(self):
        q=[{'season':2025,'status':'out','played':False},{'season':2027,'status':'out','played':True}]
        self.assertAlmostEqual(rates(q,[2025])['out'],1/3)
if __name__=='__main__':unittest.main()
