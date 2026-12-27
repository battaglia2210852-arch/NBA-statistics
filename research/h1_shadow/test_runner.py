import unittest,tempfile,json
from pathlib import Path
from datetime import datetime,timedelta,timezone
from .runner import *
class ShadowTest(unittest.TestCase):
    def setUp(self):
        self.t=datetime(2026,12,27,22,tzinfo=timezone.utc);self.tip=self.t+timedelta(hours=1)
    def row(self):
        return {'game_id':'1','game':'A @ B','tip':self.tip.isoformat(),'frozen_at':self.t.isoformat(),'protocol':PROTOCOL,'model_sha256':'m',
                'site':{'fetched_at':self.t.isoformat()},'source_manifests':{},'predictions':{'A':110.,'B':111.,'C':112.,'D':113.},'supported':{'A':True,'B':False,'C':False,'D':False},'sd':12.5,'synthetic_lines':[100.5,105.5,110.5,115.5,120.5],'market':None}
    def test_hash_and_latest_pre_tip(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);r=self.row()
            write_receipts(root,[r,dict(r,frozen_at=(self.t+timedelta(minutes=10)).isoformat()),dict(r,frozen_at=(self.tip-timedelta(minutes=1)).isoformat())])
            c,bad=select_receipts(root,'m')
            self.assertEqual(len(c),1);self.assertEqual(bad,1);self.assertEqual(utc(c['1'][0]['frozen_at']),self.t+timedelta(minutes=10))
            f=next((root/'receipts'/'1').glob('*.json'));x=json.loads(f.read_text());x['payload']['predictions']['B']=999;f.write_text(json.dumps(x))
            _,bad=select_receipts(root,'m');self.assertGreaterEqual(bad,1)
    def test_report_timing(self):
        r=self.row();r['supported']['B']=True;r['report']={'published_at':(self.tip-timedelta(minutes=40)).isoformat(),'fetched_at':self.t.isoformat()}
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);write_receipts(root,[r]);x,bad=select_receipts(root,'m');self.assertEqual(len(x),0);self.assertEqual(bad,1)
    def test_market_requires_fresh_paired_timestamps(self):
        q={'b':'X','l':110.5,'o':1.9,'u':1.9,'fetched_at':self.t.isoformat(),'source_updated_at':(self.t-timedelta(minutes=5)).isoformat()}
        m=market_reference([q,dict(q,b='Y',source_updated_at=None),dict(q,b='Z',source_updated_at=(self.t-timedelta(hours=2)).isoformat())],self.tip,self.t)
        self.assertEqual(m['books'],1);self.assertAlmostEqual(m['market_p'],.5)
        self.assertIsNone(market_reference([q],self.tip,self.tip))
    def test_same_sample_and_pending(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);r=self.row();write_receipts(root,[r]);c,_=select_receipts(root,'m')
            res,pending,bad=evaluate_receipts(c,{},root);self.assertEqual(pending,['1']);self.assertFalse(res)
            finals={'1':{'game_id':'1','game':'A @ B','tip':r['tip'],'actual':112}}
            res,pending,bad=evaluate_receipts(c,finals,root)
            self.assertEqual(compare(res)['A']['mae'],2);self.assertEqual(compare(res)['C']['mae'],0);self.assertFalse(pending)
            self.assertEqual(len(evaluate_receipts(c,finals,root)[0]),1)
    def test_model_artifact_and_fallback(self):
        m,manifest=artifact();self.assertEqual(m['training_games'],2205)
        p,s=predictions(110,[None,None],['1','2'],{},m);self.assertEqual(p,dict.fromkeys(MODELS,110.));self.assertFalse(s['B'])
    def test_final_scores_must_match(self):
        from types import SimpleNamespace
        z=SimpleNamespace(away_team_id='1',home_team_id='2',game_date='2026-12-27')
        e=pd.DataFrame([{'team_id':t,'pts':v,'period':p,'matches_box_score':True} for t,v in [('1',25),('2',26)] for p in (1,2,3,4)])
        l=pd.DataFrame([{'team_id':'1','pts':100},{'team_id':'2','pts':104}])
        esp={('2026-12-27','A','B'):{'id':'x','half':[50,52],'full':[100,104]}}
        self.assertIsNotNone(final_scores(z,e,l,esp,{'1':'A','2':'B'}))
        l.loc[0,'pts']=99;self.assertIsNone(final_scores(z,e,l,esp,{'1':'A','2':'B'}))
if __name__=='__main__':unittest.main()
