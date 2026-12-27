import os,tempfile,unittest
from datetime import datetime,timedelta,timezone
from pathlib import Path
from unittest.mock import patch
import quote
class H1BudgetTests(unittest.TestCase):
    def run_case(self,remaining,legacy=True,empty=False):
        now=datetime.now(timezone.utc);day=now.date().isoformat()
        starts=[('A','B',now+timedelta(hours=2),'1'),('C','D',now+timedelta(hours=3),'2')]
        keys=[day+'|A @ B',day+'|C @ D']
        cache={'t':now.isoformat(),'rimasti':100,'storico':{k:{'id':str(i),'v':2} for i,k in enumerate(keys)},
               'tempi':{keys[0]:{'h1':[{'b':'old','l':100.5,'o':1.9,'u':1.9}]}} if legacy else {},'tempi_meta':{},'props':{},'alt':{},'inizio':{}}
        calls=[]
        def allowance(c,_):return remaining-len(calls)
        def event(eid,key,markets,tipo):
            calls.append((eid,markets))
            if empty:return {},100-len(calls)
            return {'h1':[{'b':'new','l':101.5,'o':1.9,'u':1.9,'fetched_at':now.isoformat(),'source_updated_at':now.isoformat()}]},100-len(calls)
        with tempfile.TemporaryDirectory() as d,patch.object(quote,'FILE',str(Path(d)/'q.json')),patch.object(quote,'carica',return_value=cache),patch.object(quote,'disponibile',side_effect=allowance),patch.object(quote,'mercato_evento',side_effect=event),patch.dict(os.environ,{'ODDS_API_KEY':'test-key'}):
            quote.aggiorna(starts,{},day)
        return calls,cache,keys
    def test_priority_legacy_and_budget(self):
        calls,c,keys=self.run_case(2)
        self.assertEqual(calls,[('0','totals_h1'),('1','totals_h1')])
        self.assertEqual(c['tempi'][keys[0]]['h1'][0]['b'],'new')
    def test_empty_preserved(self):
        calls,c,keys=self.run_case(5,empty=True)
        self.assertEqual(calls,[('0','totals_h1'),('1','totals_h1')])
        self.assertEqual(c['tempi'][keys[0]]['h1'][0]['b'],'old')
if __name__=='__main__':unittest.main()
