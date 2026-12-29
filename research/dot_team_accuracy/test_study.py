import unittest
import pandas as pd,numpy as np
from study import features,BASE_M,BASE_T,PACE_M,PACE_T,FACT_M,FACT_T,ROOT,market_join
class TestChronology(unittest.TestCase):
 def test_no_same_day_result_leakage(self):
  rows=[]
  for i in range(10):
   for j,(h,a) in enumerate([('BOS','NYK'),('LAL','GSW')]):
    hp,ap=110+i+j,100+j
    rows.append(dict(game_id=f'{i}-{j}',season=2025,date=pd.Timestamp('2024-10-20')+pd.Timedelta(days=i),home=h,away=a,home_pts=hp,away_pts=ap,margin=hp-ap,total=hp+ap,hv=np.array([100,1.1,.55,.12,.25,.25]),av=np.array([100,1.0,.48,.12,.25,.25])))
  d=pd.DataFrame(rows); changed=d.copy(deep=True);sel=changed.date==changed.date.iloc[-1];changed.loc[sel,'home_pts']=190;changed.loc[sel,'margin']=90;changed.loc[sel,'total']=290
  for ix in changed.index[sel]:changed.at[ix,'hv']=np.array([105,1.9,.8,.02,.4,.5])
  a,b=features(d),features(changed);cols=sorted(set(BASE_M+BASE_T+PACE_M+PACE_T+FACT_M+FACT_T));np.testing.assert_allclose(a[cols],b[cols])
 def test_prior_result_can_affect_next_day(self):
  v=np.array([100,1.1,.54,.12,.25,.25]); d=pd.DataFrame([dict(game_id='1',season=2025,date=pd.Timestamp('2024-10-20'),home='BOS',away='NYK',home_pts=110,away_pts=100,margin=10,total=210,hv=v,av=v),dict(game_id='2',season=2025,date=pd.Timestamp('2024-10-21'),home='BOS',away='NYK',home_pts=110,away_pts=100,margin=10,total=210,hv=v,av=v)])
  c=d.copy();c.loc[0,['home_pts','margin','total']]=[120,20,220];self.assertNotEqual(features(d).iloc[1]['elo'],features(c).iloc[1]['elo'])
 def test_predictions_holdout_and_market_match(self):
  q=pd.read_csv(ROOT/'predictions.csv',parse_dates=['date','train_end'],dtype={'game_id':str}); self.assertTrue(q.train_end.lt(q.date).all());self.assertFalse(q.game_id.duplicated().any()); self.assertTrue(q.season.isin([2026,2027]).all());self.assertTrue(q.CORE_p.between(0,1).all());m=market_join(q);self.assertFalse(m.game_id.duplicated().any());self.assertTrue(m.MARKET_p.between(0,1).all());self.assertTrue(m.date.notna().all())
if __name__=='__main__':unittest.main()
