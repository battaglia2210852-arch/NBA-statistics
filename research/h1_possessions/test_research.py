import unittest
from extract_possessions import lines
from experiment import build
from probability_report import over

class ResearchTests(unittest.TestCase):
    def test_schedule_lines(self):
        self.assertEqual(lines("[{'period': 1, 'value': 23.0} {'value': 24.0} {'value': 25.0} {'value': 26.0}]"),[23,24,25,26])
        self.assertEqual(lines("invalid"),[])
    def test_push_is_conditional(self):
        self.assertAlmostEqual(over(100,100,12.5),.5)
        self.assertGreater(over(100,105,12.5),.5)
    def test_same_day_is_excluded(self):
        from datetime import date,timedelta
        def g(i,day):
            a={'team':'A','pts':55,'poss':50,'to':6,'oreb':10,'fta':10,'three':18,'made':20,'made3':5,'fga':44}
            b=dict(a,team='B')
            return {'id':str(i),'date':day,'season':2025,'away':a,'home':b}
        rows=[g(i,(date(2024,10,1)+timedelta(days=i)).isoformat()) for i in range(100)]
        rows += [g(100,'2025-01-20'),g(101,'2025-01-20')]
        rows[100]['away']['pts']=500
        preds=build(rows)
        self.assertEqual(len(preds),2)
        self.assertEqual(preds[0]['features'],preds[1]['features'])
if __name__=='__main__':unittest.main()
