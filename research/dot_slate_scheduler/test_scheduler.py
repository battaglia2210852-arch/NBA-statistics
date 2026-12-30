import unittest
from datetime import datetime, timezone, timedelta
from scheduler import cells, decide, replay
BASE=datetime(2026,12,30,0,tzinfo=timezone.utc)
def at(m): return BASE+timedelta(minutes=m)
class Tests(unittest.TestCase):
    def test_cells(self):
        tips={'a':at(360)}
        self.assertIn(('a',360),cells(tips,at(0)))
        self.assertNotIn(('a',360),cells(tips,at(1)))
        self.assertIn(('a',30),cells(tips,at(300)))
        self.assertIn(('a',60),cells(tips,at(300)))
        self.assertNotIn(('a',30),cells(tips,at(331)))
        self.assertFalse(cells(tips,at(361)))
    def test_first_and_cap(self):
        self.assertTrue(decide({'a':at(500)},at(0),[],1))
        self.assertFalse(decide({'a':at(500)},at(0),[],0))
        self.assertFalse(decide({'a':at(500)},at(30),[at(0)],1))
        self.assertFalse(decide({'a':at(500)},at(500),[],5))
        self.assertFalse(decide({'a':at(900)},at(0),[],5))
    def test_prefix_invariance(self):
        tips={'a':at(700),'b':at(800)}
        ops=[at(x) for x in range(0,840,47)]
        a=replay(tips,ops[:9],3)
        b=replay(tips,ops,3)
        self.assertEqual(a,[t for t in b if t<=ops[8]])
        self.assertLessEqual(len(b),3)
    def test_no_duplicates_post_tip_or_extra(self):
        tips={'a':at(300),'b':at(360)}
        ops=[at(x) for x in range(-600,500,15)]*2
        for pol in ('slate','3h'):
            c=replay(tips,ops,4,policy=pol)
            self.assertLessEqual(len(c),4)
            self.assertEqual(c,sorted(set(c)))
            self.assertTrue(all(t<max(tips.values()) for t in c))
if __name__=='__main__': unittest.main()
