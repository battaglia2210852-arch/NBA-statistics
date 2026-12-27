import copy
import unittest
from study import BALL_COLS, parse_ball, matched, usable_asof

def row(h,s,c,p,ppp):
    return {'cells':[str(h),str(s),'LAL',c,str(p),str(p),'100' if c=='All' else '50',str(ppp)]+['0']*8,
            'player_links':[f'/stats/player/{x}/?Season=2026-27' for x in (h,s)]}

def snapshot(rows):
    return {'season':'2026-27','season_type':'Regular Season','source_url':'https://www.nba.com/inside-the-game/player/ball-screens',
            'side':'Offense','mode':'Totals','columns':list(BALL_COLS),'rows':rows}

class Tests(unittest.TestCase):
    def setUp(self):
        self.raw=snapshot([row(1,3,'All',100,1.3),row(2,3,'All',100,1.0),row(1,3,'Drop',80,1.25),row(2,3,'Drop',60,1.05),row(1,3,'Switch',20,1.5),row(2,3,'Switch',40,0.9)])
    def test_duplicates(self):
        self.raw['rows'] += [copy.deepcopy(self.raw['rows'][0])]
        with self.assertRaises(ValueError): parse_ball(self.raw)
    def test_wrong_season(self):
        self.raw['rows'][0]['player_links'][0]='/stats/player/1/?Season=2025-26'
        with self.assertRaises(ValueError): parse_ball(self.raw)
    def test_match(self):
        r=matched(parse_ball(self.raw),'LAL',1,2,min_poss=20)
        self.assertEqual(r['strata_count'],2);self.assertEqual(r['overlap_weight'],80)
        self.assertAlmostEqual(r['delta_ppp'],0.3)
    def test_separate_aggregate(self):
        r=matched(parse_ball(self.raw),'LAL',1,2,coverage_adjusted=False)
        self.assertEqual(r['strata_count'],1);self.assertEqual(r['overlap_weight'],100)
        self.assertAlmostEqual(r['delta_ppp'],0.3)
    def test_threshold(self):
        r=matched(parse_ball(self.raw),'LAL',1,2,min_poss=70)
        self.assertIsNone(r['delta_ppp']);self.assertEqual(r['overlap_weight'],0)
    def test_no_lookahead(self):
        self.assertFalse(usable_asof('2026-12-27','2026-12-25'))
        self.assertFalse(usable_asof('2026-12-27','2026-12-27'))
        self.assertTrue(usable_asof('2026-12-27','2026-12-28'))

if __name__=='__main__': unittest.main()
