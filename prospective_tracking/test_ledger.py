import unittest
from prospective_tracking import ledger as p
class TestProspective(unittest.TestCase):
    def setUp(self):
        self.now='2026-12-28T13:00:00+00:00'
        self.z={'game_id':'1','tipoff':'2026-12-28T20:00:00+00:00','injury_report_at':'2026-12-28T12:00:00+00:00','baseline_p':.60,'candidate_p':.57,'supported':True,'key_out':True}
        self.m=[{'completed_at':'2026-12-28T12:30:00+00:00','sha256':'a'*64}]
    def test_bad_future_data(self):
        with self.assertRaises(ValueError):p.receipt(self.z,[{'completed_at':'2026-12-28T13:01:00+00:00','sha256':'a'*64}],self.now)
    def test_late(self):
        with self.assertRaises(ValueError):p.receipt(self.z,self.m,'2026-12-28T19:40:00+00:00')
    def test_unsupported(self):
        with self.assertRaises(ValueError):p.receipt({**self.z,'supported':False},self.m,self.now)
    def test_integrity(self):
        r=p.receipt(self.z,self.m,self.now);r['forecast']['baseline_p']=.9
        with self.assertRaises(ValueError):p.validate(r)
    def test_gate(self):
        r=p.receipt(self.z,self.m,self.now)
        out=[{'game_id':'1','observed_at':'2026-12-28T23:00:00+00:00','home_win':0,'market_p':.55,'market_at':'2026-12-28T19:59:00+00:00'}]
        self.assertEqual(p.score([r],out)['status'],'hold research only')
        with self.assertRaises(ValueError):p.score([r,r],out)
