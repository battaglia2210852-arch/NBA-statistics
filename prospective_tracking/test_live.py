import unittest
import tempfile,json
from pathlib import Path
from datetime import datetime,timezone
import pandas as pd
import numpy as np
from prospective_tracking import live as l
from prospective_tracking import live_history as h

class TestLive(unittest.TestCase):
    def test_exact_game(self):
        tip=pd.Timestamp('2026-12-28T01:00:00Z')
        s=pd.DataFrame({'home':['NYK','NYK'],'away':['BKN','BKN'],'tipoff':[tip,tip+pd.Timedelta(days=1)],'status':['scheduled','scheduled']})
        self.assertIsNotNone(l.match_game({'home':'NYK','away':'BKN','tipoff':tip},s))
        self.assertIsNone(l.match_game({'home':'BKN','away':'NYK','tipoff':tip},s))
    def test_injury_latest_pre_cutoff(self):
        tip=pd.Timestamp('2026-12-28T01:00:00Z')
        s=pd.DataFrame({'game_id':['0022600001'],'tipoff':[tip]})
        a=pd.DataFrame({'game_id':['0022600001']*3,'player_id':['1']*3,'team_id':['2']*3,'status':['Out','Available','Out'],
                        'report_time':[tip-pd.Timedelta(hours=2),tip-pd.Timedelta(hours=1),tip-pd.Timedelta(minutes=20)]})
        out=h.report_map(a,s,tip-pd.Timedelta(minutes=45))
        self.assertEqual(out['0022600001'].status.iloc[0],'Available')
    def test_cold_start(self):
        self.assertEqual(l.candidate_probability(.62,None,-2.,0,True),(.62,False))
        self.assertEqual(l.candidate_probability(.62,(np.array([.5,0]),np.ones(2)),-2.,0,False),(.62,False))
        p,active=l.candidate_probability(.62,(np.array([.5,0]),np.ones(2)),-2.,0,True)
        self.assertTrue(active);self.assertLess(p,.62);self.assertGreater(p,.59)
    def test_shadow_fit_cold(self):
        self.assertIsNone(l.fit_shadow({}, {}, datetime.now(timezone.utc))[0])
    def test_future_history_rejected(self):
        hist=pd.DataFrame(dict(team=['LAL']*3,pid=['1']*3,coach=['c']*3,mode=['tier']*3,reference=['on']*3,n=[40]*3,sum_delta=[-6.]*3,date=['2026-12-23','2026-12-24','2026-12-27']))
        self.assertEqual(l.feature(hist,'LAL','1','c',datetime(2026,12,27,17,tzinfo=timezone.utc)),(0.,0))

    def test_closing_median(self):
        tip=datetime(2026,12,28,1,tzinfo=timezone.utc);at=tip-pd.Timedelta(minutes=10)
        q={'storico':{'x':{'id':'g','t':'2026-12-27T18:00:00Z','qh':1.5,'qa':2.8}}}
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);p=root/'odds_history'/'2026-12-28';p.mkdir(parents=True)
            rows=[]
            for book,prices in [('a',(2.,2.)),('b',(1.5,3.))]:
                for sel,price in zip(['home','away'],prices):
                    rows.append(dict(event_id='g',market='h2h',observed_at=at.isoformat(),commence_time=tip.isoformat(),home='home',away='away',selection=sel,bookmaker=book,price=price))
            (p/'odds.jsonl').write_text('\n'.join(json.dumps(z) for z in rows))
            v=l.closing_market(q,root,{'live':{'market_key':'x'}},tip)
            self.assertEqual(v['market_book_count'],2);self.assertAlmostEqual(v['market_p'],(0.5+2/3)/2)
