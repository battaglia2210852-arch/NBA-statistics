"""Scarica i dati, ricalcola i modelli e rigenera docs/index.html."""
import csv, json, os, subprocess, sys, unicodedata, urllib.request
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo
from data_freshness import reconcile, injury_class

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
        giornate.setdefault(r["game_date"], []).append((r["away_abbreviation"], r["home_abbreviation"], t, r["id"]))
future = [g for g in sorted(giornate) if max(x[2] for x in giornate[g]) + timedelta(hours=3) > ORA]
if not future:
    sys.exit("Nessuna partita in calendario")
giorno = future[0]
partite = sorted(giornate[giorno], key=lambda x: x[2])

freshness = reconcile(f"dati/player_box_{STAGIONE}.csv", STAGIONE, giorno)
print("Data freshness:", json.dumps(freshness, ensure_ascii=False))
subprocess.run(["Rscript", "modello.R"], check=True)
D = json.load(open("beta.json", encoding="utf-8"))
D["team"] = json.load(open("team.json", encoding="utf-8"))
D["freshness"] = freshness

# squadre senza storico (es. All-Star) escluse
partite = [p for p in partite if p[0] in D["teams"] and p[1] in D["teams"]]
squadre = {s for p in partite for s in p[:2]}
D["mediaAvv"] = {k: sum(v[k] for v in D["teams"].values()) / len(D["teams"]) for k in ("points", "rebounds", "assists", "threes", "tpa")}
D["players"] = [p for p in D["players"] if p["sq"] in squadre]
D["teams"] = {s: D["teams"][s] for s in squadre}
D["games"] = [[a, h, t.astimezone(ROMA).isoformat()] for a, h, t, _ in partite]
GID = {f"{a} @ {h}": gid for a, h, _, gid in partite}

# infortuni: se la fonte non risponde si tiene l'ultima copia valida
quando = ORA
injury_live = True
try:
    scarica(INFORTUNI, "dati/infortuni.tmp")
    inf = json.load(open("dati/infortuni.tmp", encoding="utf-8"))
    if not isinstance(inf.get("injuries"), list) or not inf["injuries"] or not any(s.get("injuries") for s in inf["injuries"]):
        raise ValueError("Injury feed empty or invalid")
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
    injury_live = False
    try:
        salvati = json.load(open("infortuni.json"))
        stati, quando = salvati["stati"], datetime.fromisoformat(salvati["quando"])
        tipi, note = salvati.get("tipi", {}), salvati.get("note", {})
    except (OSError, ValueError, KeyError):
        stati, tipi, note, quando = {}, {}, {}, None
for p in D["players"]:
    stato = stati.get(norm(p["n"]))
    if stato:
        p["injury_status"] = stato
        classification = injury_class(stato)
        if classification != "ok":
            p["inf"] = "out" if classification == "out" else "dub"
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
                "b2b": (t in freshness.get("played_yesterday_codes", []) or any(k[0] == ieri for k in gare)), **info[t]}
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
try:
    D["sync"] = open("sync.txt").read().strip().rstrip("/")
except OSError:
    D["sync"] = ""
D["titolo"] = f"{GIORNI[data.weekday()]} {data.day} {MESI[data.month - 1]}"
D["agg"] = ORA.astimezone(ROMA).strftime("%d/%m alle %H:%M")
D["inj"] = quando.astimezone(ROMA).strftime("%d/%m alle %H:%M") if quando else "non disponibile"
freshness["injury"] = {"source":"ESPN", "fetched_at":quando.isoformat() if quando else None, "live":injury_live}
freshness["ready"] = bool(freshness["checked"] and not freshness["missing"] and injury_live)
if not freshness["ready"]:
    print("ATTENZIONE: dati incompleti; avvisi automatici sospesi.")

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
            try:
                from shot_density import export_density
                export_density("dati/pbp.csv", D["data"], "docs/assets/nba-shot-density.js")
            except Exception as e:
                print("Densità tiri UX non aggiornata:", e)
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


def quota_tempo1():
    """quota di punti segnati nel 1° tempo per squadra (ultime 20 partite), dal play-by-play già in zone.json"""
    try:
        R = json.load(open("zone.json", encoding="utf-8"))["righe"]
        G = {}
        for r in R:
            a = r[4:]
            pp = [2 * a[20 + p * 6] + 3 * a[22 + p * 6] + a[24 + p * 6] for p in range(5)]
            G.setdefault(r[0], {})[r[2]] = (pp, r[1])
        sh = {}
        for g, v in sorted(G.items(), key=lambda kv: list(kv[1].values())[0][1]):
            if len(v) != 2 or sum(x[0][4] for x in v.values()) > 0:
                continue
            t = sum(sum(x[0][:4]) for x in v.values())
            if t <= 0:
                continue
            q = sum(sum(x[0][:2]) for x in v.values()) / t
            for k in v:
                sh.setdefault(k, []).append(q)
        tutti = [x for v in sh.values() for x in v]
        return {"lega": sum(tutti) / len(tutti), "sq": {k: sum(v[-20:]) / len(v[-20:]) for k, v in sh.items() if len(v) >= 10}}
    except Exception as e:
        print("quota 1° tempo non calcolata:", e)
        return {}


D["zone"] = zone_squadre()
D["h1"] = quota_tempo1()
# First-half scoring has its own chronological history, supplemented on every
# refresh by verified final ESPN line scores (including games missing from PBP).
try:
    from first_half import forecast
    try:
        rows_h1 = json.load(open("zone.json",encoding="utf-8"))["righe"]
    except Exception:
        rows_h1 = []
    D["h1model"] = forecast(rows_h1, freshness.get("period_games", []), giorno,
                           D["games"], freshness.get("checked", False),
                           freshness.get("final_game_ids", []))
    print("First half:", {k:v for k,v in D["h1model"].items() if k != "games"})
except Exception as exc:
    D["h1model"] = {"fresh":False,"games":{}}
    print("First half unavailable:", exc)
# Keep raw scores out of the web payload; the model carries its provenance.
D["freshness"].pop("period_games",None)
D["freshness"].pop("final_game_ids",None)


def forma_squadre():
    """ultime 5 partite di ogni squadra (esito e punteggio), dal play-by-play già in zone.json"""
    try:
        R = json.load(open("zone.json", encoding="utf-8"))["righe"]
        G = {}
        for r in R:
            a = r[4:]
            G.setdefault(r[0], {})[r[2]] = (sum(2 * a[20 + p * 6] + 3 * a[22 + p * 6] + a[24 + p * 6] for p in range(5)), r[1], r[3])
        F = {}
        for g, v in sorted(G.items(), key=lambda kv: list(kv[1].values())[0][1]):
            if len(v) != 2:
                continue
            for t, (pt, d, o) in v.items():
                po = v[o][0] if o in v else None
                if po is not None:
                    F.setdefault(t, []).append([d, o, pt, po])
        return {t: l[-5:] for t, l in F.items()}
    except Exception as e:
        print("forma non calcolata:", e)
        return {}


D["forma"] = {t: [[d, next((other for other, gs in punti.items() if other != t and (d,gid) in gs), ""), int(score[0]), int(score[1])] for (d,gid),score in sorted(punti[t].items())[-5:]] for t in squadre}
_g = D["zone"].pop("gioc", {})
D["zg"] = {p["id"]: _g[p["id"]] for p in D["players"] if p["id"] in _g and _g[p["id"]][0] >= 8}


# arbitri di stasera (ESPN) e notifica sul telefono quando vengono assegnati
def arbitri_stasera():
    try:
        stat = json.load(open("arbitri_stat.json", encoding="utf-8"))
    except Exception:
        stat = {}
    try:
        gia = json.load(open("notificati.json", encoding="utf-8"))
    except Exception:
        gia = {}
    topic = os.environ.get("NTFY_TOPIC", "").strip()
    out, nomi, nuovi = {}, set(), []
    for id_, gid in GID.items():
        try:
            req = urllib.request.Request(f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/summary?event={gid}", headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=30) as r:
                j = json.load(r)
            off = [o.get("fullName") or o.get("displayName") for o in (j.get("gameInfo") or {}).get("officials") or []]
            off = [o for o in off if o]
        except Exception as e:
            print("arbitri non letti", id_, e)
            continue
        if off:
            out[id_] = off
            nomi.update(off)
            if gid not in gia:
                nuovi.append((id_, gid, off))
    print(f"arbitri assegnati per {len(out)} partite su {len(GID)}")
    for id_, gid, off in nuovi:
        eff = [stat[o] for o in off if o in stat]
        riga = ""
        if eff:
            fo = 0.75 * sum(e[1] for e in eff) / len(eff)
            ft = 0.84 * sum(e[2] for e in eff) / len(eff)
            riga = f"Effetto atteso: falli {fo:+.1f}, tiri liberi {ft:+.1f} rispetto al normale. "
        gia[gid] = ORA.isoformat()  # arbitri solo come informazione, nessuna notifica
    gia = {g: v for g, v in gia.items() if datetime.fromisoformat(v) > ORA - timedelta(days=5)}
    json.dump(gia, open("notificati.json", "w"))
    return out, {o: stat[o] for o in nomi if o in stat}


D["arbitri"], D["arbstat"] = arbitri_stasera()

try:
    import quote
    D["quote"] = quote.aggiorna(partite, D["info"], giorno)
    D["props"] = quote.props(giorno, {quote.nn(p["n"]) for p in D["players"]})
    D["tempi"] = quote.tempi(giorno)
    D["alt"] = quote.alt(giorno)
except Exception as e:
    print("quote non lette:", e)
    D["quote"] = {}
    D["props"] = {}
    D["tempi"] = {}
    D["alt"] = {}

try:
    import verifica
    D["verifica"] = verifica.calcola()
except Exception as e:
    print("verifica non calcolata:", e)
    D["verifica"] = {}

# Esportazione consultiva UX: non modifica D, quote o modello.
try:
    from statistiche_ux import esporta
    esporta("dati", STAGIONE, D["data"], "zone.json", "docs/assets/nba-analytics.js")
except Exception as e:
    print("Statistiche UX non aggiornate:", e)

pagina = open("modello.html", encoding="utf-8").read()
dati = json.dumps(D, separators=(",", ":"), ensure_ascii=False).replace("<", "\\u003c")
testa = '<!doctype html>\n<html lang="it"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover"><meta name="theme-color" content="#101b26"><link rel="manifest" href="manifest.webmanifest"><link rel="icon" type="image/svg+xml" href="nba-icon.svg"><link rel="icon" type="image/png" sizes="192x192" href="nba-icon-192.png"><link rel="apple-touch-icon" sizes="192x192" href="nba-icon-192.png"><meta name="apple-mobile-web-app-capable" content="yes"><meta name="mobile-web-app-capable" content="yes"><meta name="apple-mobile-web-app-title" content="NBA Statistics"><style>body{margin:0}img{max-width:100%}[hidden]{display:none!important}</style></head><body>\n'
os.makedirs("docs", exist_ok=True)
with open("docs/index.html", "w", encoding="utf-8") as f:
    f.write(testa + pagina.replace("__DATI__", dati) + "\n<script>if('serviceWorker' in navigator)navigator.serviceWorker.register('sw.js').catch(()=>{})</script>\n</body></html>\n")
print(f"Fatto: {D['titolo']}, {len(partite)} partite, {sum('inf' in p for p in D['players'])} giocatori segnalati")

try:
    verifica.aggiorna_oggi("docs/index.html")
except Exception as e:
    print("istantanea non salvata:", e)

try:
    import valore
    if freshness["ready"]:
        valore.avvisa(verifica.esegui_istantanea("docs/index.html"), D)
except Exception as e:
    print("avvisi quote non inviati:", e)

