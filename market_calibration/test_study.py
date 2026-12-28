import unittest
import numpy as np
import pandas as pd
from market_calibration.study import american,join,fit,apply,walk,diag,subgroups,paired,metrics,BASE,P,ELIG,MIN_TRAIN,CAL

def preds():
    return pd.DataFrame({'game_id':['1','2','3'],'date':pd.to_datetime(['2026-01-01','2026-01-02','2026-01-03']),'season':2026,
        'home':['LAL']*3,'away':['PHI']*3,'margin':[10,-10,5],'total':[210,220,215],
        BASE:[.66,.35,.60],P:[.62,.55,.60],ELIG:[True,True,False],
        'h_out_key_count':[1,1,0],'a_out_key_count':0})

def archive():
    return pd.DataFrame({'game_id':['1','2','3'],'date':pd.to_datetime(['2026-01-01','2026-01-02','2026-01-03']),'season':2026,
        'home':['LAL']*3,'away':['PHI']*3,'home_pts':[110,105,110],'away_pts':[100,115,105],
        'provider_id':'100','close_home_moneyline':[-110,125,-150],'close_away_moneyline':[-110,-140,130]})

def synthetic(n=300,start='2026-01-01',season=2026):
    rng=np.random.default_rng(42);p=rng.uniform(.22,.78,n)
    return pd.DataFrame({'date':pd.date_range(start,periods=n),'season':season,'game_id':[str(i)+start for i in range(n)],
        'I_RAW':p,'P_RAW':np.clip(p+.015,.01,.99),'MARKET_RAW':np.clip(p-.025,.01,.99),'y':(rng.random(n)<p).astype(int),
        'p_eligible':True,'key_out':True,'gap':.025,'big_gap':False,'very_big_gap':False})

class Tests(unittest.TestCase):
    def test_american(self):
        np.testing.assert_allclose(american([-100,100,-200,200]),[.5,.5,2/3,1/3])
    def test_join(self):
        q,a=join(preds(),archive());self.assertEqual(a['paired_games'],3);self.assertAlmostEqual(q.MARKET_RAW.iloc[0],.5)
        self.assertEqual(q.big_gap.iloc[0],True);self.assertEqual(list(q.y),[1,0,1])
    def test_reject_swapped_teams_and_date(self):
        m=archive();m.loc[0,['home','away']]=['PHI','LAL'];m.loc[1,'date']=pd.Timestamp('2026-01-03')
        q,a=join(preds(),m);self.assertEqual(a['identity_mismatches'],2);self.assertEqual(len(q),1)
    def test_reject_bad_score_prices(self):
        m=archive();m.loc[0,'home_pts']=109;m.loc[1,'close_away_moneyline']=-80
        q,a=join(preds(),m);self.assertEqual(a['score_mismatches'],1);self.assertEqual(a['invalid_or_missing_price'],1)
        self.assertEqual(len(q),1)
    def test_reject_duplicate_archive(self):
        m=pd.concat([archive(),archive().iloc[:1]],ignore_index=True);q,a=join(preds(),m)
        self.assertEqual(a['archive_duplicate_rows_excluded'],2);self.assertEqual(len(q),2)
    def test_no_vig_both_sides(self):
        m=archive();m.loc[0,'close_home_moneyline']=-200;m.loc[0,'close_away_moneyline']=160
        q,_=join(preds(),m);self.assertAlmostEqual(q.MARKET_RAW.iloc[0],(2/3)/(2/3+100/260))
    def test_fit_and_bounds(self):
        q=synthetic();b=fit(q,'MARKET_I_PLUS_PDELTA')
        self.assertEqual(len(b),4);self.assertTrue(0<=b[2]<=1);self.assertTrue(-2<=b[3]<=2)
    def test_temporal_guard(self):
        q=synthetic()
        with self.assertRaises(ValueError):apply(q.iloc[:250],q.iloc[249:])
        with self.assertRaises(ValueError):apply(q.iloc[:50],q.iloc[250:])
    def test_frozen_holdout(self):
        train=synthetic(250,'2025-10-01',2026);test=synthetic(40,'2026-10-01',2027)
        a,_,c=walk(pd.concat([train,test],ignore_index=True))
        test['y']=1-test.y
        b,_,d=walk(pd.concat([train,test],ignore_index=True))
        self.assertEqual(c,d);np.testing.assert_allclose(a[CAL],b[CAL]);self.assertEqual(a.train_n.iloc[0],250)
    def test_flip_diagnostic(self):
        q,_=join(preds(),archive());d=diag(q)
        self.assertEqual(d['favorite_flips'],1);self.assertEqual(d['flips_correct_to_wrong'],1)
    def test_calibration_metrics_and_pairs(self):
        q=synthetic(50);q['same']=q.I_RAW
        self.assertEqual(paired(q,'I_RAW','same')['delta_logloss'],0)
        self.assertEqual(metrics(q,'I_RAW')['n'],50)
        self.assertEqual(sum(b['n'] for b in metrics(q,'I_RAW')['bins']),50)

if __name__=='__main__':unittest.main()
