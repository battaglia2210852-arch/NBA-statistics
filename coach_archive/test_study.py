import unittest,pandas as pd
from coach_archive.study import audit_frame
class Test(unittest.TestCase):
    def test_explicit_roles_only(self):
        d=pd.DataFrame({'season':[2026]*3,'team_id':[1]*3,'coach_name':['A','B','C'],'coach_type':['Head Coach','Assistant Coach','Interim Head Coach'],'season_type':['Regular Season']*3})
        a,_=audit_frame(d,{'1':'LAL'})
        self.assertEqual(a['head_candidates'],{'LAL':['A','C']})
        self.assertFalse(a['game_level_usable'])
if __name__=='__main__':unittest.main()
