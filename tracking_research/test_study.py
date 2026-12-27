import unittest
import numpy as np
import pandas as pd
from tracking_research import study as s

class TrackingTests(unittest.TestCase):
    def shots(self):
        return pd.DataFrame(dict(game_id=['0022600001']*3,ngss_event_id=[1,2,3],shooter_team_id=[123]*3,shooter_player_id=[10,20,20],
            shot_type=['2pt','3pt','2pt'],shot_made=[True,False,True],shot_result=['MADE','MISS','MADE'],
            exp_fg_pct=[.5,.4,.7],game_clock=['11:50','11:40','11:30'],period=[1]*3,shot_clock=[20,15,12],contest_distance=[20,30,40]))
    def test_duplicates(self):
        g=self.shots();a,audit=s.clean(pd.concat([g,g.iloc[:1]]))
        self.assertEqual(len(a),3);self.assertEqual(audit['exact_duplicate_rows'],1)
        other=g.iloc[:1].copy();other['exp_fg_pct']=.6
        self.assertTrue(s.clean(pd.concat([g,other]))[0].empty)
    def test_clock(self):
        self.assertEqual(s.elapsed(5,'4:30'),2910);self.assertEqual(s.elapsed(2,'12:00'),720)
        self.assertTrue(np.isnan(s.elapsed(5,'8:00')))
    def test_align(self):
        a,_=s.clean(self.shots());b=a[s.MATCH].copy()
        b['time']=[10,20,30];b['action_id']=[1,2,3];b['shot_distance']=[4,25,10]
        self.assertEqual(s.align(a,b)[1],'ok')
        b.loc[0,'time']+=2;self.assertEqual(s.align(a,b)[1],'clock_mismatch')
        self.assertEqual(s.align(a,b.iloc[:2])[1],'count_mismatch')
    def test_partial(self):
        a,_=s.clean(self.shots());b=a[s.MATCH].copy()
        b['time']=[10,20,30];b['action_id']=[1,2,3];b['shot_distance']=[4,25,10]
        self.assertEqual(s.align_partial(a,b)[2],3)
        self.assertIsNone(s.align_partial(a,b.iloc[:2])[0])
        b.loc[0,'time']+=5
        self.assertIsNone(s.align_partial(a,b)[0])
    def test_context(self):
        a,_=s.clean(self.shots());a['time']=a.track_time
        v=s.context(a,'10',np.array([[0,20]]),False)
        self.assertEqual(list(v[::s.DIM]),[0.,1.,0.])
        self.assertIsNone(s.context(a,'10',None,True))
        self.assertEqual(s.context(a,'99',None,True)[2*s.DIM],3)
    def test_support(self):
        a=np.array([100,110,100,50,5,100]);b=np.array([100,90,90,40,5,100])
        q,w=s.gap(a,b);self.assertLess(q,0);self.assertGreater(w,0)
        self.assertEqual(s.gap(a,b*.5),(0.,0.))
    def test_replay_lag(self):
        team=[];v=[100,110,115,50,10,100]
        for date in ['2026-10-25','2026-10-26','2026-10-27']:
            team.append(dict(team='LAL',coach=s.tac.segment(2027,'LAL',pd.Timestamp(date))[2],date=date,
                 **{f'v{i}':x for i,x in enumerate(v)},**{f'd{i}':x for i,x in enumerate(v)}))
        d=pd.DataFrame(dict(date=pd.to_datetime(['2026-10-28','2026-10-29']),game_id=['1','2'],home=['LAL']*2,away=['BOS']*2,key_h=['',''],key_a=['',''],known_report=[True]*2))
        features,_=s.replay(d,pd.DataFrame(team),pd.DataFrame(columns=['date']),{})
        self.assertEqual(features.iloc[0].h_track_team_support,0)
        self.assertGreater(features.iloc[1].h_track_team_support,0)
    def test_no_adjustment_for_zero(self):
        z={side+'_'+f:0. for f in s.ALL_FIELDS for side in ['h','a']}
        tr=pd.DataFrame([{**z,'margin':2.,'total':222.,'I_OPPORTUNITY_p':.6,'I_OPPORTUNITY_m':4.,'I_OPPORTUNITY_t':220.} for _ in range(10)])
        p,m,t=s.corrections(tr,tr,True)
        np.testing.assert_allclose(p,.6);np.testing.assert_allclose(m,4.);np.testing.assert_allclose(t,220.)
