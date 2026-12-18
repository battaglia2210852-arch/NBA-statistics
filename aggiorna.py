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
    note = {}
    for squadra in inf["injuries"]:
        for x in squadra["injuries"]:
            d = x.get("details") or {}
            note[norm(x["athlete"]["displayName"])] = {"data": (x.get("date") or "")[:10], "stato": x.get("status"),
                "testo": (x.get("shortComment") or x.get("longComment") or "")[:400], "ritorno": d.get("returnDate") or "", "parte": d.get("detail") or ""}
    json.dump({"quando": ORA.isoformat(), "stati": stati, "tipi": tipi, "note": note}, open("infortuni.json", "w"))
except Exception as e:
    print("Infortuni non scaricati:", e)
    salvati = json.load(open("infortuni.json"))
    stati, quando = salvati["stati"], datetime.fromisoformat(salvati["quando"])
    note = {}
    tipi, note = salvati.get("tipi", {}), salvati.get("note", {})
for p in D["players"]:
    stato = stati.get(norm(p["n"]))
    if stato:
        p["inf"] = "out" if stato in ("Out", "Suspension") else "dub"
        if tipi.get(norm(p["n"])):
            p["motivo"] = tipi[norm(p["n"])]
    if note.get(norm(p["n"])):
        p["nota"] = note[norm(p["n"])]

data = datetime.fromisoformat(giorno)

# rientri da lunghe assenze: partite di squadra saltate prima dell'ultima apparizione
date_squadra, giocate = {}, {}
with open(f"dati/player_box_{STAGIONE}.csv", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        if r["season_type"] != "2" or not r["minutes"] or r["minutes"] in ("NA", "0"):
            continue
        date_squadra.setdefault(r["team_abbreviation"], set()).add(r["game_date"])
        giocate.setdefault((r["athlete_id"], r["team_abbreviation"]), set()).add(r["game_date"])
for p in D["players"]:
    mie = sorted(giocate.get((p["id"], p["sq"]), []))
    gare = sorted(date_squadra.get(p["sq"], []))
    if len(mie) < 10:
        continue
    salti = [sum(1 for d in gare if a < d < b) for a, b in zip(mie, mie[1:])]
    ultimo_salto = max([i for i, v in enumerate(salti) if v >= 7], default=None)
    if ultimo_salto is not None:
        dopo = len(mie) - 1 - ultimo_salto          # partite giocate dopo il rientro
        if dopo <= 3:
            p["rientro"] = {"salti": salti[ultimo_salto], "dopo": dopo}
    fermo = sum(1 for d in gare if d > mie[-1])
    if fermo >= 7 and "inf" not in p:
        p["rientro"] = {"salti": fermo, "dopo": 0}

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
# titoli ufficiali ESPN (facoltativo: se la fonte non risponde la sezione resta con le sole note infortuni)
D["titoli"] = []
try:
    scarica("https://site.api.espn.com/apis/site/v2/sports/basketball/nba/news?limit=50", "dati/news.tmp")
    nomi = {norm(p["n"]): p["n"] for p in D["players"] if p["amin"] >= 18}
    for a in json.load(open("dati/news.tmp", encoding="utf-8")).get("articles", []):
        testo = norm((a.get("headline") or "") + (a.get("description") or ""))
        link = ((a.get("links") or {}).get("web") or {}).get("href", "")
        gi = [n for k, n in nomi.items() if k in testo]
        if gi and link.startswith("https://"):
            D["titoli"].append({"titolo": a.get("headline", "")[:160], "data": (a.get("published") or "")[:10], "link": link, "giocatori": gi[:3], "fonte": "ESPN"})
except Exception as e:
    print("Notizie non scaricate:", e)
D["giorno"] = giorno
D["titolo"] = f"{GIORNI[data.weekday()]} {data.day} {MESI[data.month - 1]}"
D["agg"] = ORA.astimezone(ROMA).strftime("%d/%m alle %H:%M")
D["inj"] = quando.astimezone(ROMA).strftime("%d/%m alle %H:%M")

# dati per lo studio: ultime partite, storico contro l'avversario di stasera, statistiche di squadra
def val(r, k):
    try:
        return float(r[k])
    except (KeyError, ValueError):
        return 0.0
avv_stasera = {}
for a, h, _ in D["games"]:
    avv_stasera[a], avv_stasera[h] = h, a
righe, squadra_g = {}, {}
CAMPI = ("points", "rebounds", "assists", "three_point_field_goals_made")
SOMME = ("field_goals_made", "field_goals_attempted", "three_point_field_goals_made", "three_point_field_goals_attempted", "free_throws_made",
         "free_throws_attempted", "rebounds", "assists", "steals", "blocks", "turnovers", "fouls", "points")
for anno in range(STAGIONE - 3, STAGIONE + 1):
    with open(f"dati/player_box_{anno}.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["season_type"] != "2" or val(r, "minutes") <= 0:
                continue
            righe.setdefault(r["athlete_id"], []).append((r["game_date"], r["opponent_team_abbreviation"], round(val(r, "minutes")), *[int(val(r, k)) for k in CAMPI]))
            if anno == STAGIONE:
                g = squadra_g.setdefault(r["team_abbreviation"], {}).setdefault(r["game_date"] + r["game_id"], dict.fromkeys(SOMME, 0))
                for k in SOMME:
                    g[k] += val(r, k)
for p in D["players"]:
    v = sorted(righe.get(p["id"], []))
    p["gare"] = [list(x) for x in v[-10:]]
    opp = avv_stasera.get(p["sq"])
    p["vs"] = [list(x) for x in v if x[1] == opp][-8:]
    ult = v[-40:]
    if ult:
        p["base"] = [round(sum(x[3 + i] for x in ult) / len(ult), 1) for i in range(4)]
for t in squadre:
    ultime = [squadra_g[t][k] for k in sorted(squadra_g.get(t, {}))][-15:]
    if ultime:
        m = {k: sum(g[k] for g in ultime) / len(ultime) for k in SOMME}
        D["info"][t]["st"] = {"pf": m["points"], "reb": m["rebounds"], "ast": m["assists"], "fg": 100 * m["field_goals_made"] / max(m["field_goals_attempted"], 1),
                              "tp": 100 * m["three_point_field_goals_made"] / max(m["three_point_field_goals_attempted"], 1), "tpa": m["three_point_field_goals_attempted"],
                              "fta": m["free_throws_attempted"], "ft": 100 * m["free_throws_made"] / max(m["free_throws_attempted"], 1),
                              "tov": m["turnovers"], "stl": m["steals"], "blk": m["blocks"], "fou": m["fouls"]}

# zone di tiro dal play-by-play (file grande: ricalcolato al massimo una volta ogni 20 ore)
def zone_squadre():
    import zone
    righe = None
    gioc = {}
    try:
        c = json.load(open("zone.json", encoding="utf-8"))
        if datetime.fromisoformat(c["agg"]) > ORA - timedelta(hours=20) and c.get("stagione") == STAGIONE and "gioc" in c:
            righe = c["righe"]
            gioc = c["gioc"]
    except Exception:
        pass
    if righe is None:
        try:
            scarica(f"{REL}/espn_nba_pbp/play_by_play_{STAGIONE}.csv", "dati/pbp.csv")
            righe = zone.righe("dati/pbp.csv")
            gioc = zone.giocatori()
            json.dump({"agg": ORA.isoformat(), "stagione": STAGIONE, "righe": righe, "gioc": gioc}, open("zone.json", "w"), separators=(",", ":"))
            os.remove("dati/pbp.csv")
        except Exception as e:
            print("zone non aggiornate:", e)
            return {}
    per = {}
    for r in sorted(righe, key=lambda r: r[1]):
        per.setdefault(r[2], []).append(r)
    N = len(righe[0]) - 4 if righe else 0
    z = {"lega": [sum(r[4 + i] for r in righe) for i in range(N)], "gare": len(righe)}
    for t, v in per.items():
        v = v[-20:]
        ids = {r[0] for r in v}
        sub = [r for o, w in per.items() if o != t for r in w if r[3] == t and r[0] in ids]
        z[t] = {"n": len(v), "a": [sum(r[4 + i] for r in v) for i in range(N)], "s": [sum(r[4 + i] for r in sub) for i in range(N)]}
    z["gioc"] = gioc
    return z


D["zone"] = zone_squadre()
_g = D["zone"].pop("gioc", {})
D["zg"] = {p["id"]: _g[p["id"]] for p in D["players"] if p["id"] in _g and _g[p["id"]][0] >= 8}

# quote dei bookmaker (The Odds API, regione EU). Serve la chiave ODDS_API_KEY nei segreti di GitHub; senza chiave si salta.
def quote_mercato():
    import statistics
    chiave = os.environ.get("ODDS_API_KEY", "").strip()
    ev, cache = None, None
    try:
        cache = json.load(open("quote.json", encoding="utf-8"))
        eta = ORA - datetime.fromisoformat(cache["agg"])
        if eta < timedelta(hours=4) or (not chiave and eta < timedelta(hours=12)):
            ev = cache["ev"]
    except Exception:
        pass
    if ev is None and chiave:
        try:
            url = f"https://api.the-odds-api.com/v4/sports/basketball_nba/odds?apiKey={chiave}&regions=eu&markets=h2h,totals&oddsFormat=decimal"
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=60) as r:
                grezzo = json.load(r)
            ev = []
            for e in grezzo:
                tot, h2h = {}, {}
                for b in e.get("bookmakers", []):
                    for m in b.get("markets", []):
                        for o in m.get("outcomes", []):
                            if m["key"] == "totals" and "point" in o:
                                tot.setdefault(o["point"], {"Over": [], "Under": []})[o["name"]].append(o["price"])
                            elif m["key"] == "h2h":
                                h2h.setdefault(o["name"], []).append(o["price"])
                x = {"h": e["home_team"], "a": e["away_team"], "n": len(e.get("bookmakers", []))}
                if tot:
                    punto = max(tot, key=lambda p: len(tot[p]["Over"]))
                    if tot[punto]["Over"] and tot[punto]["Under"]:
                        x["tot"] = {"l": punto, "o": round(statistics.median(tot[punto]["Over"]), 2), "u": round(statistics.median(tot[punto]["Under"]), 2)}
                if e["home_team"] in h2h and e["away_team"] in h2h:
                    x["h2h"] = {"h": round(statistics.median(h2h[e["home_team"]]), 2), "a": round(statistics.median(h2h[e["away_team"]]), 2)}
                ev.append(x)
            json.dump({"agg": ORA.isoformat(), "ev": ev}, open("quote.json", "w"), separators=(",", ":"))
        except Exception as e:
            print("quote non scaricate:", e)
            ev = cache["ev"] if cache else None
    out = {}
    for x in ev or []:
        def abb(nome):
            for t, i in D["info"].items():
                if i["nome"] and (" " + nome.lower()).endswith(" " + i["nome"].lower()):
                    return t
        a, h = abb(x["a"]), abb(x["h"])
        if a and h and any(g[0] == a and g[1] == h for g in D["games"]):
            out[f"{a} @ {h}"] = {k: v for k, v in x.items() if k in ("tot", "h2h", "n")}
    return out


D["quote"] = quote_mercato()

pagina = open("modello.html", encoding="utf-8").read()
dati = json.dumps(D, separators=(",", ":"), ensure_ascii=False).replace("<", "\\u003c")
testa = '<!doctype html>\n<html lang="it"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover"><style>body{margin:0}img{max-width:100%}[hidden]{display:none!important}</style></head><body>\n'
os.makedirs("docs", exist_ok=True)
with open("docs/index.html", "w", encoding="utf-8") as f:
    f.write(testa + pagina.replace("__DATI__", dati) + "\n</body></html>\n")
print(f"Fatto: {D['titolo']}, {len(partite)} partite, {sum('inf' in p for p in D['players'])} giocatori segnalati")
