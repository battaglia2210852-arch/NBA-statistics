import unittest,pandas as pd
from score_shadow import evaluate
class ShadowScoreTests(unittest.TestCase):
    def setUp(self):
        self.r={'created_at':'2026-12-27T22:00:00+00:00','games':[{'game_id':'1','game':'A @ B','tip':'2026-12-27T23:00:00+00:00','baseline_mu':100.,'candidate_mu':101.,'supported':True}]}
        self.s=pd.DataFrame([{'game_id':'1','status':'final','start_time':pd.Timestamp('2026-12-27T23:00Z'),'home_team_id':'B','away_team_id':'A'}])
        self.e=pd.DataFrame([{'game_id':'1','period':p,'pts':v,'team_id':t,'matches_box_score':True} for p in (1,2,3,4) for t,v in [('A',25),('B',26)]])
        self.l=pd.DataFrame([{'game_id':'1','team_id':'A','pts':100},{'game_id':'1','team_id':'B','pts':104}])
    def test_final_only_and_exact_scoring(self):
        x=evaluate(self.r,self.s,self.e,self.l)
        self.assertEqual(x['results'][0]['actual'],102)
        self.assertEqual(x['all']['difference'],-1)
        self.s.loc[0,'status']='scheduled'
        x=evaluate(self.r,self.s,self.e,self.l)
        self.assertEqual(x['pending'],['1']);self.assertEqual(x['all']['n'],0)
    def test_changed_tip_and_score_mismatch(self):
        self.s.loc[0,'start_time']=pd.Timestamp('2026-12-28T00:00Z')
        self.assertEqual(len(evaluate(self.r,self.s,self.e,self.l)['invalid']),1)
        self.s.loc[0,'start_time']=pd.Timestamp('2026-12-27T23:00Z')
        self.l.loc[0,'pts']=101
        self.assertEqual(len(evaluate(self.r,self.s,self.e,self.l)['invalid']),1)
if __name__=='__main__':unittest.main()
