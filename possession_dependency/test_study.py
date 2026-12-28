import unittest
import numpy as np
import pandas as pd
from possession_dependency.study import (token_vector,shares,parse_minutes,duration,opponent_adjust,select,
    direct_effect,lineup_effect,fit_rating,rating_design,design,walk,FIELDS,MODELS)

class Tests(unittest.TestCase):
    def test_tokens(self):
        self.assertEqual(token_vector('fg2, fg3, ft_2'),(0,1,1,0,2,0))
        self.assertEqual(token_vector('turnover'),(1,0,0,1,0,0))
        self.assertEqual(token_vector('fg3, ft_tech_opp'),(0,0,0,0,1,0))
        self.assertEqual(token_vector('last_poss'),(0,0,0,1,0,1))
    def test_shares(self):
        a=shares([('1','2','3','4','5'),('1','2','3','4','6')])
        self.assertEqual(sum(a.values()),5);self.assertEqual(a['6'],.5)
    def test_pace(self):
        self.assertEqual(parse_minutes('265:00'),53)
        self.assertIsNone(parse_minutes('41'))
        self.assertEqual(duration(pd.DataFrame({'period':[1,2,3,4,5]}),[None,None]),53)
        self.assertIsNone(duration(pd.DataFrame({'period':[1,3,4]}),[None,None]))
        self.assertIsNone(duration(pd.DataFrame(),[48,53]))
    def test_explicit_and_lag(self):
        dt=pd.Timestamp('2026-12-10')
        def g(delta,appeared,absent):return {'date':dt-pd.Timedelta(days=delta),'played':set(appeared),'absent':set(absent)}
        rows=[g(1,['1'],[]),g(2,['1'],[]),g(4,[],[]),g(5,[],['1']),g(7,['1'],['1']),g(-1,[],['1']),g(121,[],['1'])]
        ref,alt=select(rows,{'1'},dt);self.assertEqual(len(ref),1);self.assertEqual(len(alt),1)
        self.assertEqual(alt[0]['date'],dt-pd.Timedelta(days=5))
    def test_multiple(self):
        dt=pd.Timestamp('2026-12-10');r={'date':dt-pd.Timedelta(days=3),'played':set(),'absent':{'1'}}
        self.assertEqual(select([r],{'1','2'},dt),([],[]))
    def test_opponent_lag(self):
        def g(dt,team,opp,off,df):
            return {'date':pd.Timestamp(dt),'season':2027,'team':team,'opp':opp,'off':off,'def_':df,
                'pace':100,'tov':12,'ft':20,'oreb':10,'multi':8,'no_shot':15,'def_tov':12,'def_ft':20,'def_oreb':10,'def_multi':8,'def_no_shot':15}
        rows=[g('2026-12-'+str(i).zfill(2),'B','C',110,100) for i in [1,2,3,4,5]]
        rows+=[g('2026-12-06','B','C',200,200),g('2026-12-07','A','B',120,90)]
        out=opponent_adjust(rows);z=next(x for x in out if x['team']=='A')
        self.assertEqual(z['adj_off'],20);self.assertEqual(z['adj_def_'],-20)
    def test_direct(self):
        a={'adj_off':5,'adj_def_':0,'adj_pace':0}
        b={'adj_off':-5,'adj_def_':2,'adj_pace':3}
        z=direct_effect([a]*5,[b]*5)
        self.assertEqual(z['off'],-2.5);self.assertEqual(z['def'],.5);self.assertEqual(z['pace'],.75)
        self.assertEqual(z['oreb_support'],0)
        self.assertEqual(direct_effect([a]*2,[b]*5)['support'],0)
    def test_lineup(self):
        a={'offshares':{str(i):1 for i in range(1,6)},'defshares':{str(i):1 for i in range(1,6)}}
        b={'offshares':{str(i):1 for i in range(2,7)},'defshares':{str(i):1 for i in range(2,7)}}
        c={k+str(i):0. for i in range(1,7) for k in ('off:','def:')}
        c['off:1']=.12;c['def:6']=.04
        x,y,w=lineup_effect([a]*5,[b]*5,c);self.assertAlmostEqual(x,-3);self.assertAlmostEqual(y,1);self.assertEqual(w,.25)
        self.assertEqual(lineup_effect([a]*5,[b]*5,{})[2],0)
    def test_rating_insufficient(self):
        self.assertIsNone(fit_rating([{'game_id':'1'}]))
    def test_design_sign(self):
        q=pd.DataFrame({s+'_'+k:[0.] for s in ('h','a') for k in FIELDS})
        q['h_off']=-4.;q['h_def']=1.
        np.testing.assert_array_equal(design(q,MODELS[0]),[[-5.,-3.,0.]])
    def test_cold_start(self):
        d=pd.DataFrame({'game_id':['1','2'],'date':pd.to_datetime(['2026-10-01','2026-10-02']),'season':2027,
            'margin':[1,-1],'total':[220,230],'h_out_key_count':1,'a_out_key_count':0,
            'I_OPPORTUNITY_p':.6,'I_OPPORTUNITY_m':4.,'I_OPPORTUNITY_t':225.})
        f=d[['game_id','date']].assign(**{s+'_'+k:0. for s in ('h','a') for k in FIELDS})
        q,r=walk(d,f,d[['game_id']])
        for m in MODELS:self.assertTrue(q[m+'_p'].eq(.6).all());self.assertTrue(q[m+'_t'].eq(225.).all())
        self.assertEqual(r['all']['n'],2)
if __name__=='__main__':unittest.main()
