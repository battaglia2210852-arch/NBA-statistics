import unittest
from collections import defaultdict
from experiment_absences import report_features,availability_rates,weighted_features,LEVELS
class AbsenceTests(unittest.TestCase):
    def test_long_absence_is_not_counted_as_full_recent_exposure(self):
        games=[{'11':{'pts':20,'min':30,'ast':5,'fga':15}}]+[{} for _ in range(9)]
        s={'rows':[{'name':'Ex Player','status':'Out'}]}
        f,m,u=report_features(s,games,{'explayer':{'11'}})
        self.assertAlmostEqual(f[0],2.)
        self.assertAlmostEqual(f[1],3.)
        self.assertAlmostEqual(f[4],18.)
    def test_unknown_or_ambiguous_names_do_not_get_invented_points(self):
        s={'rows':[{'name':'Unknown','status':'Out'},{'name':'Ambiguous','status':'Out'}]}
        f,m,u=report_features(s,[{} for _ in range(10)],{'ambiguous':{'1','2'}})
        self.assertEqual(len(u),2);self.assertEqual(sum(f),0);self.assertFalse(m)
    def test_training_rates_ignore_future_labels(self):
        status={'questionable':[{'day':'2026-02-01','played':True,'recent_min':20},{'day':'2026-12-01','played':False,'recent_min':20}]}
        p=availability_rates([{'date':'2026-02-01'}],status)
        self.assertAlmostEqual(p['questionable'],2/3)
    def test_weighted_features_not_automatic_full_scoring_subtraction(self):
        x=[0.]*(len(LEVELS)*12);x[0]=10;x[4]=6
        f=weighted_features({'absence_features':x},{k:.25 for k in LEVELS})
        self.assertAlmostEqual(f[0],7.5);self.assertAlmostEqual(f[1],1.5)
if __name__=='__main__':unittest.main()
