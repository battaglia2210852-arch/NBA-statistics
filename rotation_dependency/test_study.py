import unittest
import numpy as np
import pandas as pd
from rotation_dependency.study import rotation_mix,mix_players,select_mix,rotation_effect,fit_shots,design,walk

class RotationTest(unittest.TestCase):
    def roster(self):
        return {str(i):[[0,2880]] for i in range(1,5)}|{'5':[[0,1440]],'6':[[1440,2880]]}
    def test_exact_minutes(self):
        m,d=rotation_mix(self.roster())
        self.assertEqual(d,2880);p=mix_players(m)
        self.assertAlmostEqual(sum(p.values()),5)
        self.assertEqual(p['5'],.5);self.assertEqual(p['6'],.5)
    def test_overlap_reject(self):
        r=self.roster();r['5']=[[0,1500],[1200,1440]]
        self.assertIsNone(rotation_mix(r))
    def test_invalid_five(self):
        r=self.roster();r['5']=[[0,1000]]
        self.assertIsNone(rotation_mix(r))
    def test_overtime(self):
        r={str(i):[[0,3180]] for i in range(5)}
        self.assertEqual(rotation_mix(r)[1],3180)
    def test_explicit_and_lag(self):
        dt=pd.Timestamp('2026-12-10')
        def g(delta,appeared,absent):return {'date':dt-pd.Timedelta(days=delta),'appeared':set(appeared),'absent':set(absent)}
        rows=[g(1,['1'],[]),g(2,['1'],[]),g(4,[],[]),g(5,[],['1']),g(7,['1'],['1']),g(-1,[],['1']),g(70,[],['1'])]
        ref,alt=select_mix(rows,{'1'},dt)
        self.assertEqual(len(ref),1);self.assertEqual(len(alt),1)
        self.assertEqual(alt[0]['date'],dt-pd.Timedelta(days=5))
    def test_multiple_absences(self):
        dt=pd.Timestamp('2026-12-10')
        r={'date':dt-pd.Timedelta(days=3),'appeared':set(),'absent':{'1'}}
        self.assertEqual(select_mix([r],{'1','2'},dt),([],[]))
    def test_direction_and_shrinkage(self):
        a={'players':{'1':1,'2':1,'3':1,'4':1,'5':1}}
        b={'players':{'6':1,'2':1,'3':1,'4':1,'5':1}}
        cf={k+str(p):0. for k in ('off:','def:') for p in range(1,7)}
        cf['off:1']=.15;cf['def:6']=.05
        r=rotation_effect([a]*5,[b]*5,cf)
        self.assertAlmostEqual(r['raw_off'],-15);self.assertAlmostEqual(r['raw_def'],5)
        self.assertAlmostEqual(r['off'],-3.75);self.assertAlmostEqual(r['shift'],.2)
        self.assertAlmostEqual(r['minute_changes']['6'],48)
    def test_support(self):
        a={'players':{str(i):1 for i in range(5)}}
        self.assertEqual(rotation_effect([a]*2,[a]*5,{})['support'],0)
        self.assertEqual(rotation_effect([a]*5,[a]*5,{})['support'],0)
    def test_no_training_on_too_few_games(self):
        self.assertIsNone(fit_shots(pd.DataFrame({'game_id':['1']})))
    def test_design_sign(self):
        q=pd.DataFrame({'h_off':[-4.],'a_off':[0.],'h_def':[1.],'a_def':[0.]})
        np.testing.assert_array_equal(design(q),[[-5.,-3.]])
    def test_holdout_coldstart(self):
        n=81
        d=pd.DataFrame({'game_id':[str(i) for i in range(n)],'date':pd.date_range('2026-09-01',periods=n),
            'margin':1.,'total':220.,'h_out_key_count':1,'a_out_key_count':0,
            'I_OPPORTUNITY_p':.6,'I_OPPORTUNITY_m':4.,'I_OPPORTUNITY_t':225.})
        f=d[['game_id','date']].assign(h_support=0.,a_support=0.,h_off=0.,a_off=0.,h_def=0.,a_def=0.)
        q,r=walk(d,f,d.tail(1),d[['game_id']])
        self.assertEqual(q.W_ROTATION_SAFE_p.iloc[0],.6)
        self.assertEqual(q.X_ROTATION_WIDE_t.iloc[0],225.)
        self.assertEqual(r['all']['n'],1)

if __name__=='__main__':unittest.main()
