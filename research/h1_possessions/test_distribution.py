import unittest
import numpy as np
from experiment_distribution import empirical,knots,cdf,quantile,over,calibrators,evaluate,NAMES,LEVELS
class DistributionTests(unittest.TestCase):
    def setUp(self):
        self.row={'current':110.,'current_sd':12.5,'boost':110.,'quantiles':110+np.linspace(-25,25,len(LEVELS))}
        self.cal={'B_empirical':empirical(np.linspace(-2,2,100)),'D_boosting':empirical(np.linspace(-25,25,100))}
    def test_probabilities_monotonic_and_bounded(self):
        for n in NAMES:
            p=[over(self.row,n,self.cal,i+.5) for i in range(60,160)]
            self.assertTrue(all(.001<=x<=.999 for x in p))
            self.assertTrue(all(a>=b for a,b in zip(p,p[1:])))
    def test_push_is_conditional(self):
        for n in NAMES:
            self.assertAlmostEqual(over(self.row,n,self.cal,110),.5,places=5)
    def test_quantile_roundtrip(self):
        for n in NAMES:
            for p in [.1,.5,.9]:
                self.assertAlmostEqual(float(cdf(self.row,n,self.cal,quantile(self.row,n,self.cal,p))),p,places=6)
    def test_repeated_quantiles(self):
        self.row['quantiles']=np.full(len(LEVELS),110.)
        q,p=knots(self.row,'C_quantile',self.cal)
        self.assertTrue(np.all(np.diff(q)>0))
        self.assertTrue(np.all(np.diff(p)>0))
    def test_outcome_does_not_change_probability(self):
        for n in NAMES:
            before=over(self.row,n,self.cal,110.5)
            self.row['actual']=20
            self.assertEqual(before,over(self.row,n,self.cal,110.5))
if __name__=='__main__':unittest.main()
