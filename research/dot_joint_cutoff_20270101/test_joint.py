import unittest
from joint import classify,dt, inwindow, late_diagnostic
def snap(stamp, published='2026-12-31T12:00:00Z', state='submitted'):
    return ({'captured_at':stamp,'teams':[{'official_submission':state},{'official_submission':'submitted'}]},
            {'published_at':published,'fetched_at':stamp})
class TestCutoff(unittest.TestCase):
    cutoff=dt('2026-12-31T13:00:00Z')
    def test_future_excluded(self):
        self.assertEqual(classify([snap('2026-12-31T13:00:01Z')],self.cutoff)['state'],'no_prior_snapshot')
    def test_age_boundary(self):
        self.assertEqual(classify([snap('2026-12-31T12:50:00Z')],self.cutoff)['state'],'fresh_prior_both')
        self.assertEqual(classify([snap('2026-12-31T12:49:59Z')],self.cutoff)['state'],'older_prior_both')
    def test_latest_incomplete_not_overridden(self):
        self.assertEqual(classify([snap('2026-12-31T12:50:00Z'),snap('2026-12-31T12:59:00Z',state='not_submitted')],self.cutoff)['state'],'not_both_submitted')
    def test_provenance(self):
        self.assertEqual(classify([snap('2026-12-31T12:50:00Z','2026-12-31T12:59:00Z')],self.cutoff)['state'],'invalid_provenance')
    def test_pre_target_boundary(self):
        self.assertTrue(inwindow(dt('2026-12-31T14:00:00Z'), self.cutoff,60))
        self.assertFalse(inwindow(dt('2026-12-31T13:59:59Z'),self.cutoff,60))
    def test_future_invariance(self):
        a=snap('2026-12-31T12:50:00Z')
        self.assertEqual(classify([a],self.cutoff), classify([a,snap('2026-12-31T13:00:01Z')],self.cutoff))
if __name__=='__main__':unittest.main()
