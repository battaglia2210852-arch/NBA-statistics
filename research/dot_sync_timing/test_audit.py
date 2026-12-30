import unittest,os
from datetime import datetime,timedelta,timezone
from audit import coverage,inspect
from pathlib import Path
class Test(unittest.TestCase):
 def test_no_later_than_target(self):
  tip=datetime(2026,12,30,0,tzinfo=timezone.utc)
  self.assertIn(60,coverage(tip,tip-timedelta(minutes=60)))
  self.assertNotIn(60,coverage(tip,tip-timedelta(minutes=59)))
  self.assertNotIn(30,coverage(tip,tip))
 def test_window_lag(self):
  tip=datetime(2026,12,30,0,tzinfo=timezone.utc)
  self.assertIn(360,coverage(tip,tip-timedelta(minutes=420)))
  self.assertNotIn(360,coverage(tip,tip-timedelta(minutes=421)))
  self.assertIn(30,coverage(tip,tip-timedelta(minutes=59)))
 def test_sample(self):
  r=inspect(Path(os.environ.get('NBA_REPO','..')),'2026-12-29')
  self.assertEqual(r['games'],9);self.assertEqual(r['latest_tight']['n'],9)
  self.assertEqual(r['distinct_game_capture_pairs'],42)
  self.assertEqual([r['fixed_tight'][h]['unique_games'] for h in (360,180,60,30)],[6,4,0,3])
  c=r['timing_capacity'];self.assertEqual(c['number_of_calls'],5);self.assertEqual(c['actual_ideal_cells'],13);self.assertEqual(c['balanced_ideal_cells'],21)
if __name__=='__main__':unittest.main()
