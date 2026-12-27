"""Archivia le previsioni del giorno e le confronta con i risultati reali."""
import csv, glob, gzip, json, math, os, re, subprocess, sys
from datetime import datetime, timedelta, timezone
from statistics import median

DIR = "previsioni"
STAT = {"points": "points", "rebounds": "rebounds", "assists": "assists", "threes": "three_point_field_goals_made"}
NOMI = {"points": "Punti", "rebounds": "Rimbalzi", "assists": "Assist", "threes": "Triple"}


def esegui_istantanea(html):
    r = subprocess.run(["node", "snapshot.js", html], capture_output=True, text=True, timeout=300)
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-300:])
    return json.loads(r.stdout)


def salva(snap):
    os.makedirs(DIR, exist_ok=True)
    with gzip.open(f"{DIR}/{snap['giorno']}.json.gz", "wt", encoding="utf-8") as f:
        json.dump(snap, f, separators=(",", ":"), ensure_ascii=False)


def unisci(vecchia, nuova, ora):
    """Aggiorna le stime gara non ancora iniziate e integra le nuove giocate."""
    t_sq = {}
    for g in nuova["games"]:
        t_sq[g["a"]] = t_sq[g["h"]] = datetime.fromisoformat(g["t"])
    righe = {(r["id"], r["s"]): r for r in nuova["players"]}
    gia = {(r["id"], r["s"]) for r in vecchia["players"]}
    # Freeze game projections individually; later tips continue to receive updates.
    n = 0
    by_game = {(g["a"], g["h"]): g for g in nuova["games"]}
    for i, g in enumerate(vecchia["games"]):
        fresh = by_game.get((g["a"], g["h"]))
        if (fresh and datetime.fromisoformat(g["t"]) > ora
                and datetime.fromisoformat(fresh["t"]) > ora and fresh != g):
            vecchia["games"][i] = fresh
            n += 1
    for chiave in ("oltre", "cons"):
        presenti = {(c["id"], c["s"]) for c in vecchia.get(chiave, [])}
        for c in nuova.get(chiave, []):
            k = (c["id"], c["s"])
            r = righe.get(k)
            if k in presenti or not r or t_sq.get(r["sq"], ora) <= ora:
                continue
            vecchia.setdefault(chiave, []).append(c)
            if k not in gia:
                vecchia["players"].append(r)
                gia.add(k)
            n += 1
    return n


def aggiorna_oggi(html="docs/index.html"):
    """Salva (e tiene aggiornata) l'istantanea del giorno fino al primo fischio d'inizio, poi la congela."""
    try:
        snap = esegui_istantanea(html)
    except Exception as e:
        print("istantanea non creata:", e)
        return
    primo = min(datetime.fromisoformat(g["t"]) for g in snap["games"])
    f = f"{DIR}/{snap['giorno']}.json.gz"
    if os.path.exists(f) and datetime.now(timezone.utc) >= primo:
        try:
            vecchia = json.load(gzip.open(f, "rt", encoding="utf-8"))
            if unisci(vecchia, snap, datetime.now(timezone.utc)):
                salva(vecchia)
                print("istantanea integrata con giocate nuove", snap["giorno"])
        except Exception as e:
            print("integrazione non riuscita:", e)
        return
    if datetime.now(timezone.utc) < primo or not os.path.exists(f"{DIR}/{snap['giorno']}.json.gz"):
        if datetime.now(timezone.utc) < primo + timedelta(minutes=1):
            salva(snap)
            print("istantanea salvata", snap["giorno"])


def recupera():
    """Ricostruisce dalle versioni passate del sito le previsioni dei giorni già giocati."""
    log = subprocess.run(["git", "log", "--reverse", "--format=%H %cI", "--", "docs/index.html"], capture_output=True, text=True).stdout.split("\n")
    per_giorno = {}
    for riga in log:
        if not riga.strip():
            continue
        sha, quando = riga.split()
        t = subprocess.run(["git", "show", f"{sha}:docs/index.html"], capture_output=True, text=True).stdout
        g = re.search(r'"giorno":"([0-9-]+)"', t)
        p = re.search(r'"games":\[\["[A-Z]+","[A-Z]+","([^"]+)"', t)
        if not g or not p:
            continue
        primo = datetime.fromisoformat(p.group(1))
        if datetime.fromisoformat(quando) < primo:
            per_giorno[g.group(1)] = sha
    for giorno, sha in per_giorno.items():
        if os.path.exists(f"{DIR}/{giorno}.json.gz"):
            continue
        open("/tmp/_vecchia.html", "w", encoding="utf-8").write(subprocess.run(["git", "show", f"{sha}:docs/index.html"], capture_output=True, text=True).stdout)
        try:
            snap = esegui_istantanea("/tmp/_vecchia.html")
            salva(snap)
            print("recuperato", giorno, len(snap["players"]), "righe giocatore")
        except Exception as e:
            print("non recuperabile", giorno, e)


def carica_risultati(anni):
    G = {}
    for anno in anni:
        f = f"dati/player_box_{anno}.csv"
        if not os.path.exists(f):
            continue
        with open(f, encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                if r["season_type"] != "2":
                    continue
                g = G.setdefault(r["game_id"], {"data": r["game_date"], "sq": {}, "gioc": {}})
                try:
                    pts = float(r["team_score"])
                except ValueError:
                    continue
                s = g["sq"].setdefault(r["team_abbreviation"], {"pts": pts, "casa": r["home_away"] == "home", "opp": r["opponent_team_abbreviation"], "fou": 0.0, "fta": 0.0})
                for k, c in (("fou", "fouls"), ("fta", "free_throws_attempted")):
                    try:
                        s[k] += float(r[c])
                    except ValueError:
                        pass
                try:
                    mn = float(r["minutes"])
                except ValueError:
                    mn = 0
                if r["did_not_play"].lower() != "true" and mn > 0:
                    try:
                        g["gioc"][r["athlete_id"]] = {"min": mn, **{k: float(r[c] or 0) for k, c in STAT.items()}}
                    except ValueError:
                        pass
    return G


def periodi():
    try:
        righe = json.load(open("zone.json", encoding="utf-8"))["righe"]
    except Exception:
        return {}
    out = {}
    for r in righe:
        pts = [2 * r[4 + 20 + p * 6] + 3 * r[4 + 22 + p * 6] + r[4 + 24 + p * 6] for p in range(5)]
        out.setdefault(r[0], {})[r[2]] = pts
    return out


def trova(G, a, h, giorno):
    d0 = datetime.fromisoformat(giorno)
    for gid, g in G.items():
        if a in g["sq"] and h in g["sq"] and g["sq"][a]["opp"] == h and not g["sq"][a]["casa"]:
            if abs((datetime.fromisoformat(g["data"]) - d0).days) <= 1:
                return gid, g
    return None, None


def calendario():
    righe = []
    try:
        with open("dati/calendario.csv", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                righe.append((r["id"], r["away_abbreviation"], r["home_abbreviation"], r["date"][:10]))
    except Exception:
        pass
    return righe


def gid_per(cal, a, h, giorno):
    d0 = datetime.fromisoformat(giorno)
    for gid, aa, hh, d in cal:
        if aa == a and hh == h and abs((datetime.fromisoformat(d) - d0).days) <= 1:
            return gid
    return None


def leggi_sommario(j):
    """Risultato finale di una partita dal sommario ESPN (None se non è finita)."""
    comp = j["header"]["competitions"][0]
    if not comp["status"]["type"].get("completed"):
        return None
    sq, q = {}, {}
    cs = comp["competitors"]
    for c in cs:
        ab = c["team"]["abbreviation"]
        altro = next(x for x in cs if x is not c)["team"]["abbreviation"]
        sq[ab] = {"pts": float(c["score"]), "casa": c["homeAway"] == "home", "opp": altro, "fou": 0.0, "fta": 0.0}
        q[ab] = [float(l.get("value", l.get("displayValue", 0)) or 0) for l in c.get("linescores", [])]
    gioc = {}
    for blocco in j["boxscore"]["players"]:
        ab = blocco["team"]["abbreviation"]
        for gr in blocco["statistics"]:
            lab = gr["labels"]
            ix = {l: i for i, l in enumerate(lab)}
            for a in gr["athletes"]:
                st = a.get("stats") or []
                if a.get("didNotPlay") or not st or len(st) < len(lab):
                    continue
                try:
                    mn = float(st[ix["MIN"]])
                    pf = float(st[ix["PF"]]) if "PF" in ix else 0.0
                    fta = float(st[ix["FT"]].split("-")[1]) if "FT" in ix else 0.0
                except (ValueError, IndexError):
                    continue
                if ab in sq:
                    sq[ab]["fou"] += pf
                    sq[ab]["fta"] += fta
                if mn <= 0:
                    continue
                try:
                    gioc[str(a["athlete"]["id"])] = {"min": mn, "points": float(st[ix["PTS"]]), "rebounds": float(st[ix["REB"]]), "assists": float(st[ix["AST"]]), "threes": float(st[ix["3PT"]].split("-")[0])}
                except (ValueError, KeyError, IndexError):
                    continue
    return {"data": comp.get("date", "")[:10], "sq": sq, "gioc": gioc, "q": q}


def da_espn(gid, cache):
    if gid in cache:
        return cache[gid]
    import urllib.request
    try:
        req = urllib.request.Request(f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/summary?event={gid}", headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=30) as r:
            R = leggi_sommario(json.load(r))
    except Exception as e:
        print("risultato ESPN non letto", gid, e)
        return None
    if R:
        cache[gid] = R
        print("risultato da ESPN", gid)
    return R


class Acc:
    def __init__(s):
        s.e = []

    def add(s, e):
        s.e.append(e)

    def out(s):
        n = len(s.e)
        if not n:
            return {"n": 0}
        m = sum(s.e) / n
        return {"n": n, "mae": round(sum(abs(x) for x in s.e) / n, 2), "bias": round(m, 2), "sd": round(math.sqrt(sum((x - m) ** 2 for x in s.e) / max(1, n - 1)), 2)}


def fasce(eventi, passi=(50, 55, 60, 65, 70, 75, 80, 85)):
    out = []
    for i, lo in enumerate(passi):
        hi = passi[i + 1] if i + 1 < len(passi) else 90
        v = [(p, o) for p, o in eventi if lo <= p * 100 < hi]
        if v:
            out.append({"lo": lo, "hi": min(hi, 100), "n": len(v), "pred": round(100 * sum(p for p, _ in v) / len(v), 1), "obs": round(100 * sum(o for _, o in v) / len(v), 1)})
    return out


def period_prediction(game, snapshot):
    """Use published match-level points; old snapshots are explicitly approximate."""
    q = game.get("qp")
    if isinstance(q, list) and len(q) == 4 and all(isinstance(x, (int, float)) and math.isfinite(x) for x in q):
        return q, "match"
    return [x * game["tot"] for x in snapshot["QS"]], "legacy_global"


def h1_policy(events):
    """Select a blend on older dates only; require improvement on a later holdout.
    Each event is (day, independent probability, same-line market probability, result).
    The market remains a reference, never proof of a winning strategy.
    """
    base = {"weight": 0.0, "validated": False, "reason": "Campione indipendente insufficiente", "train": 0, "holdout": 0}
    if len(events) < 200:
        return base
    e = sorted(events)
    boundary = e[int(len(e)*.75)][0]
    train = [r for r in e if r[0] < boundary]
    test = [r for r in e if r[0] >= boundary]
    base.update(train=len(train), holdout=len(test))
    if len(train) < 150 or len(test) < 50:
        return base
    def scores(rows, w):
        probs = [(max(1e-6, min(1-1e-6, w*m+(1-w)*b)), y) for _,m,b,y in rows]
        return (sum((p-y)**2 for p,y in probs)/len(rows),
                -sum(y*math.log(p)+(1-y)*math.log(1-p) for p,y in probs)/len(rows))
    w = min((0,.1,.25,.5,.75,1.), key=lambda w: scores(train,w))
    a, b = scores(test,w), scores(test,0)
    base.update(candidate=w, brier_candidate=round(a[0],5), brier_market=round(b[0],5),
                logloss_candidate=round(a[1],5), logloss_market=round(b[1],5))
    # A small buffer guards against rounding-level changes. No auto betting promotion.
    if w > 0 and a[0] + .001 < b[0] and a[1] + .001 < b[1]:
        base.update(weight=w, validated=True, reason="Combinazione candidata: supera il mercato nel test temporale")
    else:
        base["reason"] = "Nessun miglioramento confermato nel test temporale"
    return base


def h1_calibration(partite):
    """One equally weighted market line per match, with pushes excluded."""
    events = []
    for p in partite:
        if p.get("period_source") != "match" or not p.get("q"):
            continue
        lines = {}
        for r in p.get("h1_quotes", []):
            l, o, u, prob = (r.get(k) for k in ("l", "o", "u", "p"))
            if not all(isinstance(x, (int, float)) and math.isfinite(x) for x in (l, o, u, prob)):
                continue
            if o <= 1 or u <= 1 or not 0 <= prob <= 1:
                continue
            book = str(r.get("b") or "").strip().lower()
            if book:
                lines.setdefault(l, {}).setdefault(book, []).append((prob, (1/o)/(1/o+1/u)))
        if not lines:
            continue
        keys = sorted(lines)
        central = p.get("t1")
        if central is None:
            central = keys[(len(keys)-1)//2]
        line = min(keys, key=lambda l: (abs(l-central), l))
        actual = sum(p["q"][:2])
        if actual == line:
            continue
        values = list(lines[line].values())
        model = median(median(x[0] for x in book) for book in values)
        market = median(median(x[1] for x in book) for book in values)
        events.append((str(p.get("giorno") or ""), model, market, int(actual > line)))
    policy = h1_policy(events)
    if not events:
        return {"n": 0, "policy": policy}
    n = len(events)
    favored = [(m, y) if m >= .5 else (1-m, 1-y) for _, m, _, y in events]
    return {"n": n, "policy": policy,
            "brier_model": round(sum((m-y)**2 for _, m, _, y in events)/n, 4),
            "brier_market": round(sum((b-y)**2 for _, _, b, y in events)/n, 4),
            "fasce": fasce(favored)}


def tempo1(partite):
    """1° tempo: errore medio nostro contro la linea mediana dei bookmaker (solo partite con linea salvata e punteggio per tempo)."""
    P = [p for p in partite if p.get("t1") is not None and p.get("q")]
    if not P:
        return {"n": 0}
    r = [p["q"][0] + p["q"][1] for p in P]
    exact = [p for p in P if p.get("period_source") == "match"]
    exact_mae = (round(sum(abs(p["t1p"] - sum(p["q"][:2])) for p in exact) / len(exact), 2)
                 if exact else None)
    return {"n": len(P), "n_exact": len(exact), "n_legacy": len(P) - len(exact), "mae_exact": exact_mae, "noi": round(sum(abs(p["t1p"] - x) for p, x in zip(P, r)) / len(P), 2), "mer": round(sum(abs(p["t1"] - x) for p, x in zip(P, r)) / len(P), 2),
            "bias_noi": round(sum(p["t1p"] - x for p, x in zip(P, r)) / len(P), 2), "bias_mer": round(sum(p["t1"] - x for p, x in zip(P, r)) / len(P), 2)}


def mercato(partite):
    """Noi contro il mercato sulle partite con la quota di riferimento salvata prima della palla a due."""
    P = [p for p in partite if p.get("mk") and p["mk"].get("linea") is not None]
    if not P:
        return {"n": 0}
    noi = [abs(p["tp"] - p["tr"]) for p in P]
    mer = [abs(p["mk"]["linea"] - p["tr"]) for p in P]
    dif = [abs(p["tp"] - p["mk"]["linea"]) for p in P]
    # stessa parte della linea (sopra/sotto) del totale reale?
    stessa = sum((p["tp"] > p["mk"]["linea"]) == (p["tr"] > p["mk"]["linea"]) for p in P)
    mw = [p for p in P if p["mk"].get("ph") is not None]
    return {"n": len(P), "mae_noi": round(sum(noi) / len(P), 2), "mae_mer": round(sum(mer) / len(P), 2), "diff": round(sum(dif) / len(P), 2),
            "lato": stessa, "vinc_n": len(mw), "vinc_noi": sum((p["ph"] > .5) == (p["mr"] > 0) for p in mw), "vinc_mer": sum((p["mk"]["ph"] > .5) == (p["mr"] > 0) for p in mw)}


def calcola(oggi=None):
    files = sorted(glob.glob(f"{DIR}/*.json.gz"))
    if not files:
        return {}
    stagione = datetime.now().year + (1 if datetime.now().month >= 9 else 0)
    G = carica_risultati((stagione - 1, stagione))
    per = periodi()
    calend = calendario()
    try:
        cache = json.load(open("risultati.json", encoding="utf-8"))
    except Exception:
        cache = {}
    n_cache = len(cache)
    A = {k: Acc() for k in ("tot", "mar", "fou", "fta", "Q1", "Q2", "Q3", "Q4", "T1", "T2")}
    vinc = []
    gioc = {s: {"err": Acc(), "min": Acc(), "n": 0, "dnp": 0, "dentro": 0, "tot_int": 0} for s in STAT}
    cal = {"tutti": [], **{s: [] for s in STAT}}
    cal_linea = []
    cons = []
    oltre = []
    giorni, partite, recenti = [], [], []
    try:
        QS_ = json.load(open("quote.json", encoding="utf-8")).get("storico", {})
    except Exception:
        QS_ = {}
    try:
        TQ_ = json.load(open("quote.json", encoding="utf-8")).get("tempi", {})
    except Exception:
        TQ_ = {}

    def t1_linea(k):
        L = sorted(x["l"] for x in (TQ_.get(k) or {}).get("h1", []))
        return L[len(L) // 2] if L else None
    for f in files:
        with gzip.open(f, "rt", encoding="utf-8") as fh:
            sn = json.load(fh)
        giorno = sn["giorno"]
        trov = {}
        dett = {}
        gd = {"giorno": giorno, "partite": 0, "tot": Acc(), "mar": Acc(), "ok": 0, "gioc": Acc()}
        for g in sn["games"]:
            gid, R = trova(G, g["a"], g["h"], giorno)
            if not R:
                gid = gid_per(calend, g["a"], g["h"], giorno)
                R = da_espn(gid, cache) if gid else None
                if not R:
                    continue
                G[gid] = R
            trov[(g["a"], g["h"])] = gid
            pa, ph = R["sq"][g["a"]]["pts"], R["sq"][g["h"]]["pts"]
            tot, mar = pa + ph, ph - pa
            A["tot"].add(g["tot"] - tot)
            A["mar"].add(g["m"] - mar)
            gd["tot"].add(g["tot"] - tot)
            gd["mar"].add(g["m"] - mar)
            gd["partite"] += 1
            casa_vince = ph > pa
            vinc.append((g["ph"], 1 if casa_vince else 0))
            gd["ok"] += 1 if (g["ph"] > .5) == casa_vince else 0
            if g.get("fou") is not None:
                A["fou"].add(g["fou"] - (R["sq"][g["a"]]["fou"] + R["sq"][g["h"]]["fou"]))
                A["fta"].add(g["fta"] - (R["sq"][g["a"]]["fta"] + R["sq"][g["h"]]["fta"]))
            if not R.get("q") and gid:
                _E = da_espn(gid, cache)
                if _E and _E.get("q"):
                    R["q"] = _E["q"]
            qp = None
            pred_q, period_source = period_prediction(g, sn)
            if R.get("q") and len(R["q"].get(g["a"], [])) >= 4 and len(R["q"].get(g["h"], [])) >= 4:
                q = [R["q"][g["a"]][i] + R["q"][g["h"]][i] for i in range(4)]
                for i in range(4):
                    A[f"Q{i+1}"].add(pred_q[i] - q[i])
                A["T1"].add(sum(pred_q[:2]) - (q[0] + q[1]))
                A["T2"].add(sum(pred_q[2:]) - (q[2] + q[3]))
                qp = q
            elif gid in per and g["a"] in per[gid] and g["h"] in per[gid]:
                q = [per[gid][g["a"]][i] + per[gid][g["h"]][i] for i in range(4)]
                if abs(sum(q) + per[gid][g["a"]][4] + per[gid][g["h"]][4] - tot) <= 1:
                    for i in range(4):
                        A[f"Q{i+1}"].add(pred_q[i] - q[i])
                    A["T1"].add(sum(pred_q[:2]) - (q[0] + q[1]))
                    A["T2"].add(sum(pred_q[2:]) - (q[2] + q[3]))
                    qp = q
            dett[(g["a"], g["h"])] = {"a": g["a"], "h": g["h"], "tp": round(g["tot"], 1), "tr": tot, "mp": round(g["m"], 1), "mr": mar, "ph": round(g["ph"], 3),
                                      "pa": pa, "pc": ph, "q": qp, "qp": [round(x, 1) for x in pred_q], "period_source": period_source, "period_model":g.get("period_model"), "h1_sd":g.get("h1_sd"),
                                      "fp": g.get("fou"), "fr": R["sq"][g["a"]]["fou"] + R["sq"][g["h"]]["fou"],
                                      "lp": g.get("fta"), "lr": R["sq"][g["a"]]["fta"] + R["sq"][g["h"]]["fta"], "g": []}
            partite.append({"giorno": giorno, "a": g["a"], "h": g["h"], "tp": round(g["tot"], 1), "tr": tot, "mp": round(g["m"], 1), "mr": mar, "ph": round(g["ph"], 3), "pa": pa, "pc": ph, "q": qp, "mk": QS_.get(f"{giorno}|{g['a']} @ {g['h']}"), "t1": t1_linea(f"{giorno}|{g['a']} @ {g['h']}"), "t1p": round(sum(pred_q[:2]), 1), "period_source": period_source, "period_model":g.get("period_model"), "h1_quotes": g.get("h1", [])})
        for r in sn["players"]:
            gid = trov.get((next((g["a"] for g in sn["games"] if r["sq"] in (g["a"], g["h"])), None), next((g["h"] for g in sn["games"] if r["sq"] in (g["a"], g["h"])), None)))
            if not gid:
                continue
            real = G[gid]["gioc"].get(r["id"])
            s = r["s"]
            gg0 = next((g for g in sn["games"] if r["sq"] in (g["a"], g["h"])), None)
            dg = dett.get((gg0["a"], gg0["h"])) if gg0 else None
            riga = None
            if dg is not None:
                riga = next((z for z in dg["g"] if z["id"] == r["id"]), None)
                if riga is None:
                    riga = {"id": r["id"], "n": r["n"], "sq": r["sq"], "mp": r["mins"], "mr": None if real is None else real["min"], "s": {}}
                    dg["g"].append(riga)
            if real is None:
                gioc[s]["dnp"] += 1
                continue
            x = real[s]
            gioc[s]["n"] += 1
            gioc[s]["err"].add(r["mu"] - x)
            gioc[s]["min"].add(r["mins"] - real["min"])
            gd["gioc"].add(r["mu"] - x)
            P = r["P"]
            lo = max([n for n in range(1, len(P) + 1) if P[n - 1] >= .9], default=0)
            hi = max([n for n in range(1, len(P) + 1) if P[n - 1] >= .1], default=0)
            if riga is not None:
                riga["s"][s] = [round(r["mu"], 1), x, lo, hi]
            gioc[s]["tot_int"] += 1
            gioc[s]["dentro"] += 1 if lo <= x <= hi else 0
            for n in range(1, len(P) + 1):
                po = P[n - 1]
                pr = max(po, 1 - po)
                if .5 < pr < .9:
                    ev = ((po if po >= .5 else 1 - po), 1 if ((x >= n) == (po >= .5)) else 0)
                    cal["tutti"].append(ev)
                    cal[s].append(ev)
            n = max(1, round(r["mu"]))
            if n <= len(P) and r["mins"] >= 24:
                po = P[n - 1]
                cal_linea.append((max(po, 1 - po), 1 if ((x >= n) == (po >= .5)) else 0))
        ps = {(r["id"], r["s"]): r for r in sn["players"]}
        for c in sn.get("cons", []):
            r = ps.get((c["id"], c["s"]))
            gid = None
            if r:
                gg = next((g for g in sn["games"] if r["sq"] in (g["a"], g["h"])), None)
                gid = trov.get((gg["a"], gg["h"])) if gg else None
            real = G[gid]["gioc"].get(c["id"]) if gid else None
            if real is None:
                continue
            x = real[c["s"]]
            ok = (x >= c["n"]) == c["sopra"]
            cons.append({"giorno": giorno, "n": r["n"] if r else "", "s": c["s"], "linea": c["n"] - .5, "sopra": c["sopra"], "pr": c["pr"], "mu": r["mu"] if r else None, "x": x, "ok": ok})
        for c in sn.get("oltre", []):
            r = ps.get((c["id"], c["s"]))
            gid = None
            if r:
                gg = next((g for g in sn["games"] if r["sq"] in (g["a"], g["h"])), None)
                gid = trov.get((gg["a"], gg["h"])) if gg else None
            real = G[gid]["gioc"].get(c["id"]) if gid else None
            if real is None:
                continue
            oltre.append({"giorno": giorno, "n": r["n"] if r else "", "s": c["s"], "linea": c["n"] - .5, "tipo": c["tipo"], "pr": c["pr"], "mu": r["mu"] if r else None, "x": real[c["s"]], "ok": real[c["s"]] >= c["n"]})
        if gd["partite"]:
            for dg in dett.values():
                dg["g"].sort(key=lambda z: -(z["mr"] or 0))
            recenti.append({"giorno": giorno, "partite": list(dett.values())})
            giorni.append({"giorno": giorno, "partite": gd["partite"], "tot": gd["tot"].out(), "mar": gd["mar"].out(), "vinc": f"{gd['ok']}/{gd['partite']}", "gioc": gd["gioc"].out()})
    if len(cache) != n_cache:
        json.dump(cache, open("risultati.json", "w", encoding="utf-8"), separators=(",", ":"))
    brier = sum((p - o) ** 2 for p, o in vinc) / len(vinc) if vinc else None
    corretti = sum(1 for p, o in vinc if (p > .5) == (o == 1))
    fav = [(max(p, 1 - p), 1 if (p > .5) == (o == 1) else 0) for p, o in vinc]
    return {
        "agg": datetime.now(timezone.utc).isoformat(), "giorni": giorni, "partite": partite[-60:],
        "tot": A["tot"].out(), "mar": A["mar"].out(), "fou": A["fou"].out(), "fta": A["fta"].out(),
        "quarti": {k: A[k].out() for k in ("Q1", "Q2", "Q3", "Q4", "T1", "T2")},
        "vincente": {"n": len(vinc), "ok": corretti, "brier": round(brier, 3) if brier is not None else None, "fasce": fasce(fav, (50, 60, 70, 80))},
        "gioc": {s: {**{k: v for k, v in gioc[s]["err"].out().items()}, "min": gioc[s]["min"].out().get("mae"), "dnp": gioc[s]["dnp"], "dentro": round(100 * gioc[s]["dentro"] / max(1, gioc[s]["tot_int"]), 1)} for s in STAT},
        "cal": {k: fasce(v) for k, v in cal.items()}, "cal_linea": fasce(cal_linea),
        "oltre": {"n": len(oltre), "ok": sum(1 for c in oltre if c["ok"]), "pred": round(100 * sum(c["pr"] for c in oltre) / max(1, len(oltre)), 1), "voci": oltre[-600:]},
        "cons": {"n": len(cons), "ok": sum(1 for c in cons if c["ok"]), "pred": round(100 * sum(c["pr"] for c in cons) / max(1, len(cons)), 1), "voci": cons[-80:]},
        "recenti": recenti[-3:],
        "mercato": mercato(partite),
        "tempo1": tempo1(partite),
        "h1_calibration": h1_calibration([p for p in partite if p.get("period_model") == "h1_direct_v1"]),
        "h1_direct": tempo1([p for p in partite if p.get("period_model") == "h1_direct_v1"]),
    }


if __name__ == "__main__":
    if "--recupera" in sys.argv:
        recupera()
    v = calcola()
    json.dump(v, open("verifica.json", "w", encoding="utf-8"), separators=(",", ":"), ensure_ascii=False)
    print(json.dumps({k: v[k] for k in ("tot", "mar", "fou", "fta", "quarti", "vincente", "gioc", "cons")} if v else {}, ensure_ascii=False)[:3500])
    print("calibrazione tutti:", v.get("cal", {}).get("tutti"))
    print("linea vicina:", v.get("cal_linea"))
    print("giorni:", [(g["giorno"], g["partite"]) for g in v.get("giorni", [])])

