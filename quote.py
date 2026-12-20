"""Quote di riferimento (mercato) da The Odds API, piano gratuito (500 crediti al mese).
Ogni richiesta (h2h + totals, regione eu) costa 2 crediti: si scarica al massimo ogni 4 ore,
solo se ci sono partite non ancora iniziate nelle prossime 14 ore. Dopo la palla a due la quota resta congelata."""
import json, os, re, unicodedata, urllib.request
from datetime import datetime, timedelta, timezone

FILE = "quote.json"
URL = "https://api.the-odds-api.com/v4/sports/basketball_nba/odds?regions=eu&markets=h2h,totals&oddsFormat=decimal&apiKey="
PREF = ["pinnacle", "betfair_ex_eu", "matchbook", "marathonbet", "williamhill", "unibet_eu", "betsson", "nordicbet"]


URLP = "https://api.the-odds-api.com/v4/sports/basketball_nba/events/{}/odds?regions=us&markets=player_points&oddsFormat=decimal&apiKey="


def nn(s):
    s = "".join(ch for ch in unicodedata.normalize("NFKD", s) if not unicodedata.combining(ch)).lower()
    s = re.sub(r"[.'’\-]", " ", s)
    s = re.sub(r"\b(jr|sr|ii|iii|iv)\b", "", s)
    return re.sub(r"\s+", " ", s).strip()


def props_evento(eid, chiave):
    with urllib.request.urlopen(URLP.format(eid) + chiave, timeout=30) as r:
        ev = json.load(r)
        rim = float(r.headers.get("x-requests-remaining", "nan"))
    out = {}
    for b in ev.get("bookmakers", []):
        for m in b.get("markets", []):
            if m["key"] != "player_points":
                continue
            per = {}
            for o in m["outcomes"]:
                per.setdefault(o["description"], {})[o["name"]] = o
            for nome, x in per.items():
                if "Over" in x and "Under" in x:
                    e = out.setdefault(nn(nome), {"n": nome, "lib": []})
                    e["lib"].append({"b": b["title"], "l": x["Over"]["point"], "o": x["Over"]["price"], "u": x["Under"]["price"]})
    for e in out.values():
        e["lib"] = e["lib"][:8]
    return out, rim


def props(giorno, nomi):
    """Quote dei punti dei giocatori già salvate per oggi, solo per i giocatori che stimiamo."""
    c = carica()
    r = {}
    for k, v in c.get("props", {}).items():
        if k.startswith(giorno + "|"):
            r[k.split("|")[1]] = {n: e for n, e in v.items() if n in nomi}
    return r


def carica():
    try:
        return json.load(open(FILE, encoding="utf-8"))
    except Exception:
        return {"t": None, "rimasti": None, "storico": {}}


def _sq(nome, info):
    for a, v in info.items():
        n = v["nome"]
        if nome == n or nome.endswith(" " + n):
            return a
    return None


def _scegli(books):
    """Libro di riferimento: il primo preferito disponibile, altrimenti il primo."""
    per = {b["key"]: b for b in books}
    for k in PREF:
        if k in per:
            return per[k]
    return books[0] if books else None


def _devig(a, b):
    ia, ib = 1 / a, 1 / b
    return ia / (ia + ib)


def estrai(ev, info):
    h, a = _sq(ev["home_team"], info), _sq(ev["away_team"], info)
    b = _scegli(ev.get("bookmakers", []))
    if not h or not a or not b:
        return None, None
    r = {"b": b["title"], "n": len(ev["bookmakers"]), "id": ev["id"]}
    for m in b["markets"]:
        o = {x["name"]: x for x in m["outcomes"]}
        if m["key"] == "h2h" and ev["home_team"] in o and ev["away_team"] in o:
            r["qh"], r["qa"] = o[ev["home_team"]]["price"], o[ev["away_team"]]["price"]
            r["ph"] = round(_devig(r["qh"], r["qa"]), 4)
        if m["key"] == "totals" and "Over" in o and "Under" in o:
            r["linea"], r["qo"], r["qu"] = o["Over"]["point"], o["Over"]["price"], o["Under"]["price"]
            r["po"] = round(_devig(r["qo"], r["qu"]), 4)
    return f"{a} @ {h}", r


def aggiorna(partite, info, giorno):
    """partite: lista (away, home, inizio UTC, id). Ritorna {"A @ H": quote} per le partite di oggi."""
    c = carica()
    chiave = os.environ.get("ODDS_API_KEY", "").strip()
    ora = datetime.now(timezone.utc)
    future = [p for p in partite if ora < p[2] < ora + timedelta(hours=14)]
    ultimo = datetime.fromisoformat(c["t"]) if c.get("t") else None
    senza_id = any(v.get("id") is None for k, v in c["storico"].items() if k.startswith(giorno + "|"))
    if chiave and future and (ultimo is None or senza_id or ora - ultimo > timedelta(hours=8)) and (c.get("rimasti") is None or c["rimasti"] > 40):
        try:
            with urllib.request.urlopen(URL + chiave, timeout=30) as r:
                dati = json.load(r)
                c["rimasti"] = float(r.headers.get("x-requests-remaining", "nan"))
            c["t"] = ora.isoformat()
            inizi = {f"{p[0]} @ {p[1]}": p[2] for p in partite}
            for ev in dati:
                k, q = estrai(ev, info)
                if not k or k not in inizi or inizi[k] <= ora or not q:
                    continue  # partita iniziata: resta l'ultima quota prima del fischio
                q["t"] = ora.isoformat()
                c["storico"][f"{giorno}|{k}"] = q
            print("quote scaricate; crediti rimasti:", c["rimasti"])
        except Exception as e:
            print("quote non scaricate:", e)
    elif not chiave:
        print("quote: manca ODDS_API_KEY")
    # punti dei giocatori: una sola volta per partita, nelle 7 ore prima del via
    c.setdefault("props", {})
    if chiave:
        inizi = {f"{p[0]} @ {p[1]}": p[2] for p in partite}
        for k, q in list(c["storico"].items()):
            if not k.startswith(giorno + "|") or k in c["props"] or not q.get("id"):
                continue
            gk = k.split("|")[1]
            if gk not in inizi or not (ora < inizi[gk] < ora + timedelta(hours=7)) or (c.get("rimasti") or 999) < 80:
                continue
            try:
                c["props"][k], c["rimasti"] = props_evento(q["id"], chiave)
                print("punti giocatori", gk, len(c["props"][k]), "giocatori; crediti rimasti:", c["rimasti"])
            except Exception as e:
                print("punti giocatori non scaricati", gk, e)
    json.dump(c, open(FILE, "w", encoding="utf-8"), ensure_ascii=False)
    return {k.split("|")[1]: v for k, v in c["storico"].items() if k.startswith(giorno + "|")}
