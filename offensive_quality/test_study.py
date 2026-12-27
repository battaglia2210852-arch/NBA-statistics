import unittest
import numpy as np,pandas as pd
from offensive_quality.study import ShotModel,context,injury_history,gap
class Tests(unittest.TestCase):
    def test_strictly_prior_shot_model(self):
        m=ShotModel();q=pd.DataFrame({'shot_value':[2,2],'family':['cutting']*2,'zone':['0_4']*2,'shooter':['abc']*2,'made':[1,1]})
        p=m.predict(q);self.assertEqual(p[0,1],p[1,1]);self.assertEqual(p[0,1],.5)
        q['made']=0;np.testing.assert_equal(m.predict(q),p)
        q['made']=1;m.update(q,p);self.assertGreater(m.predict(q)[0,1],.5)
    def test_league_quality_vs_shooter_skill(self):
        m=ShotModel();q=pd.DataFrame({'shot_value':[3]*200,'family':['generic_jump']*200,'zone':['23_plus']*200,'shooter':['abc']*200,'made':[1]*100+[0]*100})
        p=m.predict(q);m.update(q,p)
        a=m.probabilities(3,'generic_jump','23_plus','abc');b=m.probabilities(3,'generic_jump','23_plus','other')
        self.assertAlmostEqual(a[1],b[1]);self.assertGreater(a[2],b[2])
    def test_own_and_boundary(self):
        v=context(np.array(['a','b','b','b']),np.array([2.,2.,0.,0.]),np.array([1.,1.4,1.,1.]),np.array([1.,1.5,1.,1.]),np.array([1.,2.,3.,4.]),'a',np.array([[0.,3.]]),False)
        self.assertEqual(list(v[::4]),[1,1,0]);self.assertAlmostEqual(v[2],1.4)
    def test_shrink(self):
        a=np.array([300,340,330,335]);b=np.array([300,280,300,305])
        q,r,w=gap(a,b);self.assertAlmostEqual(q,-2.5);self.assertLess(r,0);self.assertEqual(w,.25)
        self.assertEqual(injury_history([]),[0.]*5)
if __name__=='__main__':unittest.main()
