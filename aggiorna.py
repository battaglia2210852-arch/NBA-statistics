"""Scarica i dati, ricalcola i modelli e rigenera docs/index.html."""
import csv, json, os, subprocess, sys, unicodedata, urllib.request
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

ROMA = ZoneInfo("Europe/Rome")
REL = "https://github.com/sportsdataverse/sportsdataverse-data/releases/download"
INFORTUNI = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/injuries"
ORA = datetime.now(timezone.utc)
STAGIONE = ORA.year + (1 if ORA.month >= 9 else 0)
MESI = "gennaio febbraio marzo aprile maggio giugno luglio agosto settembre ottobre novembre dicembre".split()
GIORNI = "Lunedì Martedì Mercoledì Giovedì Venerdì Sabato Domenica".split()


def scarica(url, dove):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120) as r:
        dati = r.read()
    with open(dove, "wb") as f:
        f.write(dati)


def norm(s):
    return "".join(c for c in unicodedata.normalize("NFD", s.lower()) if c.isalnum())


os.makedirs("dati", exist_ok=True)
for anno in range(STAGIONE - 4, STAGIONE + 1):
    file = f"dati/player_box_{anno}.csv"
    if anno >= STAGIONE - 1 or not os.path.exists(file):
        scarica(f"{REL}/espn_nba_player_boxscores/player_box_{anno}.csv", file)
scarica(f"{REL}/espn_nba_schedules/nba_schedule_{STAGIONE}.csv", "dati/calendario.csv")

# prima giornata NBA con almeno una partita non ancora finita
giornate = {}
with open("dati/calendario.csv", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        t = datetime.fromisoformat(r["date"].replace("Z", "+00:00"))
        giornate.setdefault(r["game_date"], []).append((r["away_abbreviation"], r["home_abbreviation"], t))
future = [g for g in sorted(giornate) if max(t for *_, t in giornate[g]) + timedelta(hours=3) > ORA]
if not future:
    sys.exit("Nessuna partita in calendario")
giorno = future[0]
partite = sorted(giornate[giorno], key=lambda x: x[2])

subprocess.run(["Rscript", "modello.R"], check=True)
D = json.load(open("beta.json", encoding="utf-8"))
D["team"] = json.load(open("team.json", encoding="utf-8"))

# squadre senza storico (es. All-Star) escluse
partite = [p for p in partite if p[0] in D["teams"] and p[1] in D["teams"]]
squadre = {s for p in partite for s in p[:2]}
D["mediaAvv"] = {k: sum(v[k] for v in D["teams"].values()) / len(D["teams"]) for k in ("points", "rebounds", "assists", "threes", "tpa")}
D["players"] = [p for p in D["players"] if p["sq"] in squadre]
D["teams"] = {s: D["teams"][s] for s in squadre}
D["games"] = [[a, h, t.astimezone(ROMA).isoformat()] for a, h, t in partite]

# infortuni: se la fonte non risponde si tiene l'ultima copia valida
quando = ORA
try:
    scarica(INFORTUNI, "dati/infortuni.tmp")
    inf = json.load(open("dati/infortuni.tmp", encoding="utf-8"))
    stati = {norm(x["athlete"]["displayName"]): x["status"] for squadra in inf["injuries"] for x in squadra["injuries"]}
    tipi = {norm(x["athlete"]["displayName"]): (x.get("details") or {}).get("type") for squadra in inf["injuries"] for x in squadra["injuries"]}
    json.dump({"quando": ORA.isoformat(), "stati": stati, "tipi": tipi}, open("infortuni.json", "w"))
except Exception as e:
    print("Infortuni non scaricati:", e)
    salvati = json.load(open("infortuni.json"))
    stati, quando = salvati["stati"], datetime.fromisoformat(salvati["quando"])
    tipi = salvati.get("tipi", {})
for p in D["players"]:
    stato = stati.get(norm(p["n"]))
    if stato:
        p["inf"] = "out" if stato in ("Out", "Suspension") else "dub"
        if tipi.get(norm(p["n"])):
            p["motivo"] = tipi[norm(p["n"])]

data = datetime.fromisoformat(giorno)

# numeri di squadra della stagione in corso, per spiegare le stime
punti, info = {}, {}
with open(f"dati/player_box_{STAGIONE}.csv", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        if r["season_type"] != "2" or not r["points"] or r["points"] == "NA":
            continue
        g = punti.setdefault(r["team_abbreviation"], {}).setdefault((r["game_date"], r["game_id"]), [0, float(r["opponent_team_score"])])
        g[0] += float(r["points"])
        info.setdefault(r["team_abbreviation"], {"nome": r["team_short_display_name"], "colore": "#" + r["team_color"], "colore2": "#" + r["team_alternate_color"]})
media = lambda v: round(sum(v) / len(v), 1)
ieri = (data - timedelta(days=1)).date().isoformat()
tutte = {}
for t, gare in punti.items():
    if len(gare) < 5:
        continue
    ordinate = [gare[k] for k in sorted(gare)]
    tutte[t] = {"pf": media([g[0] for g in ordinate]), "ps": media([g[1] for g in ordinate]),
                "tot10": media([g[0] + g[1] for g in ordinate[-10:]]), "vinte10": sum(g[0] > g[1] for g in ordinate[-10:]),
                "b2b": any(k[0] == ieri for k in gare), **info[t]}
for chiave, verso in (("pf", True), ("ps", False)):
    for pos, t in enumerate(sorted(tutte, key=lambda t: tutte[t][chiave], reverse=verso), 1):
        tutte[t]["pos_" + chiave] = pos
D["info"] = {t: tutte[t] for t in squadre}
D["lega"] = {"pt": media([v["pf"] for v in tutte.values()]), "n": len(tutte)}
D["giorno"] = giorno
D["titolo"] = f"{GIORNI[data.weekday()]} {data.day} {MESI[data.month - 1]}"
D["agg"] = ORA.astimezone(ROMA).strftime("%d/%m alle %H:%M")
D["inj"] = quando.astimezone(ROMA).strftime("%d/%m alle %H:%M")

pagina = open("modello.html", encoding="utf-8").read()
dati = json.dumps(D, separators=(",", ":"), ensure_ascii=False).replace("<", "\\u003c")
testa = '<!doctype html>\n<html lang="it"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover"><style>body{margin:0}img{max-width:100%}[hidden]{display:none!important}</style></head><body>\n'
os.makedirs("docs", exist_ok=True)
with open("docs/index.html", "w", encoding="utf-8") as f:
    f.write(testa + pagina.replace("__DATI__", dati) + "\n</body></html>\n")
print(f"Fatto: {D['titolo']}, {len(partite)} partite, {sum('inf' in p for p in D['players'])} giocatori segnalati")
