import unittest,tempfile
from pathlib import Path
try:
    from research.prematch_information import *
except ImportError:
    from prematch_information import *
T=dt('2026-12-27T21:30:00Z')
class InformationTests(unittest.TestCase):
    def test_pdf_date_match_and_page_carry(self):
        text='''Injury Report: 12/27/26 04:30 PM
12/27/2026   09:00 (ET)   PHI@LAC   Philadelphia 76ers    Embiid, Joel   Doubtful
\fInjury Report: 12/27/26 04:30 PM
                                     James, LeBron   Out
          LA Clippers   NOT YET SUBMITTED
12/28/2026   09:00 (ET)   PHI@LAC   Philadelphia 76ers   NOT YET SUBMITTED'''
        x=parse_official(text,T,{'Philadelphia 76ers':'PHI','LA Clippers':'LAC'})
        self.assertEqual(len(x[('2026-12-27','PHI @ LAC','PHI')]['rows']),2)
        self.assertEqual(x[('2026-12-27','PHI @ LAC','LAC')]['submission'],'not_submitted')
        self.assertEqual(x[('2026-12-28','PHI @ LAC','PHI')]['submission'],'not_submitted')
        with self.assertRaises(ValueError):parse_official(text,T+timedelta(minutes=15),{})
    def test_official_link_never_future(self):
        b='https://ak-static.cms.nba.com/referee/injury/Injury-Report_2026-12-27_'
        l=official_links(b+'04_30PM.pdf '+b+'04_45PM.pdf',T)
        self.assertEqual(len(l),1)
    def test_identity_conflict_and_unconfirmed(self):
        team={'id':'20','code':'PHI'};roster={'players':{'1':{'name':'Joel Embiid'},'2':{'name':'New Player'}},'source_timestamp':T.isoformat(),'fetched_at':T.isoformat()}
        site={'players':[{'sq':'PHI','id':'1','n':'Joel Embiid','injury_status':'Out'},{'sq':'PHI','id':'9','n':'Old Player'}]}
        x=team_audit(team,roster,site,{('20','1'):{'status':'Out'}},{'submission':'submitted','rows':[{'name':'Joel Embiid','status':'Doubtful'}]})
        self.assertEqual(x['players'][0]['effective_status'],'conflict')
        self.assertEqual(x['players'][1]['effective_status'],'unconfirmed')
        self.assertEqual(x['missing_from_site'],['New Player'])
        self.assertEqual(x['not_on_roster'],['Old Player'])
    def test_quote_rejects_unknown_stale_and_post_tip(self):
        tip=T+timedelta(minutes=15);r={'b':'X','l':110.5,'o':1.9,'u':1.9,'fetched_at':T.isoformat(),'source_updated_at':(T-timedelta(minutes=2)).isoformat()}
        x=quote_audit([r,dict(r,b='Y',source_updated_at=None),dict(r,b='Z',source_updated_at=(T-timedelta(hours=2)).isoformat()),dict(r,b='W',fetched_at=tip.isoformat())],tip,T,{'mu':110.5,'sd':12.5})
        self.assertEqual(x['valid'],1)
        self.assertEqual(sum(x['rejected'].values()),3)
        self.assertAlmostEqual(x['lines'][0]['gap_pp'],0)
        self.assertEqual(quote_audit([r],tip,tip,None)['valid'],0)
    def test_no_in_game_archive(self):
        teams=[{'id':'1','code':'A','name':'A'},{'id':'2','code':'B','name':'B'}]
        fs=[{'id':'1','state':'in','tip':(T+timedelta(hours=1)).isoformat(),'teams':teams},{'id':'2','state':'pre','tip':T.isoformat(),'teams':teams}]
        self.assertEqual(build_snapshot({},fs,{}, {}, {}, {},T)['games'],[])
    def test_checkpoint_no_future(self):
        t=T+timedelta(minutes=60);g={'game_id':'1','tip':t.isoformat(),'captured_at':T.isoformat(),'minutes_to_tip':60,'research_complete':True}
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            for delta in [-1,1]:
                cap=T+timedelta(minutes=delta);p=root/(cap.strftime('%Y%m%dT%H%M%SZ')+'.json.gz')
                with gzip.open(p,'wt') as f:json.dump({'games':[dict(g,captured_at=cap.isoformat())]},f)
            cp=checkpoints(root,{'captured_at':(T+timedelta(minutes=2)).isoformat(),'games':[g]})
            self.assertEqual(cp['1']['60']['captured_at'],(T-timedelta(minutes=1)).isoformat())
if __name__=='__main__':unittest.main()
