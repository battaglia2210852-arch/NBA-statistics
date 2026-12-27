import unittest
import numpy as np
from league_execution.study import context_row,history,gaps,matched_stats
class Tests(unittest.TestCase):
    def test_own_and_boundary_excluded(self):
        shooter=np.array(['a','b','b','b','b']);times=np.array([1.,2.,3.,5.,6.])
        points=np.array([2.,2.,0.,3.,0.]);ast=np.array([0.,1.,0.,1.,0.]);ct=np.zeros(5)
        v,n=context_row(shooter,points,ast,ct,np.array([0,1,1,1,1]),times,'a',np.array([[0.,3.],[4.,5.]]),False)
        self.assertEqual(n,2);self.assertEqual(v[0],1);self.assertEqual(v[1],2);self.assertEqual(v[4],1);self.assertEqual(v[8],0)
        self.assertEqual(v[12],1);self.assertEqual(v[13],-2)
    def test_confirmed_absence_only(self):
        x=np.array(['b','b']);p=np.array([2.,0.]);z=np.zeros(2);t=np.array([1.,2.])
        self.assertIsNone(context_row(x,p,z,z,z.astype(int),t,'a',None,False)[0])
        v,_=context_row(x,p,z,z,z.astype(int),t,'a',None,True)
        self.assertEqual(v[8],2);self.assertEqual(v[9],2)
        self.assertIsNone(context_row(x,p,z,z,z.astype(int),t,'b',None,True)[0])
    def test_own_off_conflict_rejected(self):
        x=np.array(['a','b']);p=np.array([2.,0.]);z=np.zeros(2);t=np.array([1.,2.])
        self.assertIsNone(context_row(x,p,z,z,z.astype(int),t,'a',np.array([[1.5,3.]]),False)[0])
    def test_history_shrink_and_signed_direction(self):
        v=np.array([300,360,100,20,300,300,70,10,300,270,60,8,150,-30])
        h=history([v]);self.assertAlmostEqual(h[0],-5);self.assertAlmostEqual(h[1],.25)
        self.assertLess(h[2],0);self.assertAlmostEqual(h[4],-10)
        self.assertEqual(history([]),[0.]*8)
if __name__=='__main__':unittest.main()
