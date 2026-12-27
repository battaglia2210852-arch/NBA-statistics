import unittest
import numpy as np
import pandas as pd
from adjusted_tracking import study as s

class TestAdjusted(unittest.TestCase):
    def test_lineups(self):
        r={str(i):np.array([[0,40]]) for i in range(5)}
        self.assertEqual(s.lineups([10,0,40],r),[('0','1','2','3','4'),None,None])
        self.assertEqual(s.lineups([10],{k:v for k,v in r.items() if k!='4'}),[None])
    def test_overlap_same_shooter(self):
        a=pd.DataFrame({'shooter':['1','1','2'],'xpts':[1.,1.4,1.8]})
        b=pd.DataFrame({'shooter':['1','3'],'xpts':[.7,.8]})
        n,d=s.overlap(a,b,['shooter']);self.assertEqual(n,1);self.assertAlmostEqual(d,-.5)
    def test_four(self):
        a=pd.DataFrame(dict(shooter=['1'],own_lineup=[('1','2','3','4','9')],opp_lineup=[('a','b','c','d','e')],time=[10.],xpts=[1.4]))
        b=pd.DataFrame(dict(shooter=['1','1'],own_lineup=[('1','2','3','4','8'),('1','2','3','4','7')],opp_lineup=[('a','b','c','d','e')]*2,time=[11.,12.],xpts=[.7,.9]))
        n,d=s.shared_four(a,b,'9');self.assertEqual(n,1);self.assertAlmostEqual(d,-.7)
    def test_absence_lag_and_reference_games(self):
        rows=[]
        for i,date in enumerate(pd.to_datetime(['2026-10-20','2026-10-21','2026-10-22','2026-10-23','2026-10-24'])):
            rows.append(dict(game_id=str(i),date=date,team='LAL',coach='JJ Redick',pid='9',opponent='BOS',side='home',band=1,state='on' if i<3 else 'absent',shooter='1',n=20,xpts=20. if i<3 else 14.))
        out=s.absence_replay(pd.DataFrame(rows))
        q=out[(out['mode']=='tier')&(out.reference=='on')].sort_values('date')
        self.assertEqual(q.n.tolist(),[0,20])
        self.assertAlmostEqual(q.iloc[-1].sum_delta,-6.)
    def test_shrink_no_support(self):
        self.assertEqual(s.feature_value([(100,-20.)]*2),(0.,0))
        v,n=s.feature_value([(100,-20.)]*3);self.assertEqual(n,3);self.assertTrue(-20<v<0)
    def test_zero_candidate(self):
        q=pd.DataFrame([{'h_matched_abs':0.,'a_matched_abs':0.,'margin':5.,'total':220.,s.BASE+'_p':.6,s.BASE+'_m':2.,s.BASE+'_t':218.}]*8)
        p,m,t=s.correction(q,q)
        np.testing.assert_allclose(p,.6);np.testing.assert_allclose(m,2);np.testing.assert_allclose(t,218)
