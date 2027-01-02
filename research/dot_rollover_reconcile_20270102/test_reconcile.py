import unittest
from datetime import datetime,timezone,timedelta
from reconcile import Ledger,reconcile,allowed
UTC=timezone.utc
P=datetime(2026,12,31,21,4,tzinfo=UTC)
N=datetime(2027,1,1,10,tzinfo=UTC)
def hdr(rem="500",used="0",last="0"):
    return {"X-Requests-Remaining":rem,"x-requests-used":used,"x-requests-last":last}
class Test(unittest.TestCase):
    def setUp(self):self.old=Ledger(4,"2026-12-31",7,7,493,P,2)
    def f(self,old=None,**kw):
        old=old or self.old
        a=dict(expected_revision=old.revision,started=N-timedelta(seconds=1),received=N,now=N,status=200,headers=hdr())
        a.update(kw);return reconcile(old,**a)
    def slots(self,l,**kw):
        a=dict(now=N,h1_reserved=8,slate_cap=5,slate_attempts=0);a.update(kw);return allowed(l,**a)
    def test_reset(self):
        l,r=self.f();self.assertEqual((r,l.day,l.opening,l.remaining,l.unresolved),("verified","2027-01-01",500,500,2))
        self.assertEqual(self.slots(l),3)
    def test_unchanged(self):
        l,r=self.f(headers=hdr("7","493"));self.assertEqual((r,self.slots(l)),("verified",0))
    def test_zero(self):
        l,r=self.f(headers=hdr("0","500"));self.assertEqual((r,self.slots(l)),("verified",0))
    def test_failures(self):
        for h in [{},hdr("NaN"),hdr("-1"),hdr("3.5"),hdr("500","0","2"),hdr(True),dict(hdr(),**{"x-requests-remaining":"4"})]:
            l,r=self.f(headers=h);self.assertEqual(r,"invalid_probe");self.assertEqual(self.slots(l),0)
        l,r=self.f(status=503);self.assertEqual(r,"probe_failed");self.assertEqual(self.slots(l),0)
    def test_stale_writer(self):
        l,r=self.f();m,s=self.f(l,expected_revision=4);self.assertEqual((m,s),(l,"revision_conflict"))
    def test_cross_day(self):
        l,r=self.f(started=datetime(2026,12,31,23,59,tzinfo=UTC))
        self.assertEqual((r,self.slots(l)),("invalid_or_cross_day_timestamp",0))
    def test_stale_response(self):
        l,r=self.f(now=N+timedelta(minutes=6));self.assertEqual((r,self.slots(l)),("invalid_or_cross_day_timestamp",0))
    def test_repeat_does_not_restore_daily_budget(self):
        l,_=self.f()
        m,r=self.f(l,started=N,received=N+timedelta(minutes=1),now=N+timedelta(minutes=1),headers=hdr("490","10"))
        self.assertEqual((r,m.opening,m.remaining,m.unresolved,self.slots(m)),("verified",500,490,2,0))
    def test_bad_balance_and_pending(self):
        l,_=self.f()
        self.assertEqual(self.slots(l,h1_reserved=16),0)
        self.assertEqual(self.slots(l,slate_attempts=5),0)
        self.assertEqual(self.slots(l,now=N+timedelta(days=1)),0)
        m,r=self.f(l,started=N,received=N+timedelta(minutes=1),now=N+timedelta(minutes=1),headers=hdr("501","0"))
        self.assertEqual((r,self.slots(m)),("unexpected_same_day_balance",0))
    def test_failure_retry(self):
        l,_=self.f(status=503)
        m,r=self.f(l,started=N,received=N+timedelta(minutes=1),now=N+timedelta(minutes=1),headers=hdr("480","20"))
        self.assertEqual((r,m.opening,m.remaining),("verified",480,480))
if __name__=="__main__":unittest.main()
