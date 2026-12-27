import csv
import tempfile
import unittest
from pathlib import Path
from datetime import datetime
from data_freshness import reconcile, injury_class, recent_finals, summary_rows

def fixture():
    teams = [dict(homeAway="home",score="100",team=dict(id="1",abbreviation="LAC")),
             dict(homeAway="away",score="120",team=dict(id="2",abbreviation="MEM"))]
    final = {"type":{"completed":True}}
    event = {"id":"99","date":"2026-12-27T03:00:00Z","season":{"type":2},
             "competitions":[{"competitors":teams,"status":final}]}
    labels = "MIN FG 3PT FT OREB DREB REB AST STL BLK TO PF +/- PTS".split()
    box = []
    for t in teams:
        players = []
        for i in range(5):
            n=int(t["score"])//5
            players.append({"athlete":{"id":t["team"]["id"]+str(i),"displayName":"Player "+str(i)},
                            "starter":True,"stats":["48",f"{n//2}-{n//2}","0-0","0-0","1","2","3","4","1","1","2","1","0",str(n)]})
        box.append({"team":t["team"],"statistics":[{"labels":labels,"athletes":players}]})
    summary = {"header":{"competitions":[{"id":"99","status":final,"competitors":teams}]},"boxscore":{"players":box}}
    return {"events":[event]},summary

class FreshnessTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.path=Path(self.temp.name)/"players.csv"
        self.score,self.summary=fixture()
        self.game=recent_finals(self.score,datetime(2026,12,26).date(),datetime(2026,12,26).date())["99"]
        self.rows=summary_rows(self.summary,"99",self.game,2027)
        self.fields=list(self.rows[0])
        with self.path.open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=self.fields)
            writer.writeheader()
            for row in self.rows:
                writer.writerow(dict(row,game_id="98",game_date="2026-12-25"))
    def tearDown(self):
        self.temp.cleanup()
    def fetch(self,url):
        return self.score if "scoreboard" in url else self.summary
    def read(self):
        with self.path.open() as f:
            return list(csv.DictReader(f))
    def test_missing_game_repaired_and_back_to_back(self):
        q=reconcile(self.path,2027,"2026-12-27",self.fetch)
        self.assertTrue(q["checked"])
        self.assertEqual(len(q["repaired"]),1)
        self.assertEqual(q["missing"],[])
        self.assertEqual(q["played_yesterday_codes"],["LAC","MEM"])
        self.assertEqual(len(self.read()),20)
        self.assertEqual(reconcile(self.path,2027,"2026-12-27",self.fetch)["repaired"],[])
        self.assertEqual(len(self.read()),20)
    def test_partial_summary_never_written(self):
        self.summary["boxscore"]["players"][0]["statistics"][0]["athletes"].pop()
        q=reconcile(self.path,2027,"2026-12-27",self.fetch)
        self.assertEqual(len(q["missing"]),1)
        self.assertEqual(len(self.read()),10)
    def test_live_game_not_imported(self):
        self.score["events"][0]["competitions"][0]["status"]["type"]["completed"]=False
        q=reconcile(self.path,2027,"2026-12-27",self.fetch)
        self.assertFalse(q["checked"])
        self.assertEqual(len(self.read()),10)
    def test_unavailable_source(self):
        def fail(_): raise OSError("timeout")
        self.assertFalse(reconcile(self.path,2027,"2026-12-27",fail)["checked"])
        self.assertEqual(len(self.read()),10)
    def test_exact_statuses(self):
        for status,expected in [("Available","ok"),("Out","out"),("Doubtful","dub"),("Questionable","dub"),("Day-To-Day","dub"),("Probable","dub"),("unrecognized","unknown")]:
            self.assertEqual(injury_class(status),expected)
    def test_score_disagreement_rejected(self):
        self.summary["header"]["competitions"][0]["competitors"]=[dict(t) for t in self.game["teams"].values()]
        self.summary["header"]["competitions"][0]["competitors"][0]["score"]="101"
        q=reconcile(self.path,2027,"2026-12-27",self.fetch)
        self.assertEqual(len(q["missing"]),1)
        self.assertEqual(len(self.read()),10)
if __name__=="__main__":
    unittest.main()
