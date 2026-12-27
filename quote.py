"""Quote reali dei bookmaker (The Odds API, piano gratuito da 500 crediti al mese).
Si salvano le quote vere, sito per sito, non stime. Le richieste sono dosate con un budget giornaliero
(crediti rimasti / giorni rimasti del mese). Priorità: totale e vincente di tutte le partite (2 crediti in tutto),
poi i due tempi (2 crediti a partita), poi i punti dei giocatori (1 credito a partita).
Dopo la palla a due le quote restano congelate all'ultimo valore prima del via."""
import calendar, json, os, re, unicodedata, urllib.request
from datetime import datetime, timedelta, timezone
from urllib.parse import urlsplit, parse_qs
from research.odds_archive import archive_response

FILE = "quote.json"
BASE = "https://api.the-odds-api.com/v4/sports/basketball_nba/"
PREF = ["pinnacle", "betfair_ex_eu", "matchbook", "marathonbet", "williamhill", "unibet_eu", "betsson", "nordicbet"]


def nn(s):
    s = "".join(ch for ch in unicodedata.normalize("NFKD", s) if not unicodedata.combining(ch)).lower()
    s = re.sub(r"[.'’\-]", " ", s)
    s = re.sub(r"\b(jr|sr|ii|iii|iv)\b", "", s)
    return re.sub(r"\s+", " ", s).strip()


def carica():
    try:
        c = json.load(open(FILE, encoding="utf-8"))
    except Exception:
        c = {}
    for k, v in (("t", None), ("rimasti", None), ("storico", {}), ("props", {}), ("tempi", {}), ("tempi_meta", {}), ("alt", {}), ("inizio", {})):
        c.setdefault(k, v)
    return c


def chiama(url):
    with urllib.request.urlopen(url, timeout=30) as r:
        dati = json.load(r)
        rim = float(r.headers.get("x-requests-remaining", "nan"))
    # Archive only successful existing requests, timestamped AFTER receipt.
    # Never log the URL (it contains the API key), and do not interrupt predictions
    # if archival storage is temporarily unavailable.
    try:
        query = parse_qs(urlsplit(url).query)
        if url.startswith(BASE) and urlsplit(url).path.endswith("/odds"):
            path = archive_response(dati, datetime.now(timezone.utc),
                                    query["regions"][0], query["markets"][0])
            if path:
                print("quote: snapshot archiviato", path)
    except Exception as e:
        print("ATTENZIONE: archivio quote non salvato:", type(e).__name__)
    return dati, rim


def _sq(nome, info):
    for a, v in info.items():
        if nome == v["nome"] or nome.endswith(" " + v["nome"]):
            return a
    return None


def _devig(a, b):
    ia, ib = 1 / a, 1 / b
    return ia / (ia + ib)


def estrai(ev, info):
    h, a = _sq(ev["home_team"], info), _sq(ev["away_team"], info)
    if not h or not a:
        return None, None
    lib = []
    for b in ev.get("bookmakers", []):
        x = {"b": b["title"], "k": b["key"]}
        for m in b["markets"]:
            o = {y["name"]: y for y in m["outcomes"]}
            if m["key"] == "h2h" and ev["home_team"] in o and ev["away_team"] in o:
                x["qh"], x["qa"] = o[ev["home_team"]]["price"], o[ev["away_team"]]["price"]
            if m["key"] == "totals" and "Over" in o and "Under" in o:
                x["l"], x["qo"], x["qu"] = o["Over"]["point"], o["Over"]["price"], o["Under"]["price"]
        if len(x) > 2:
            lib.append(x)
    if not lib:
        return None, None
    per = {x["k"]: x for x in lib}
    rif = next((per[k] for k in PREF if k in per), lib[0])
    r = {"id": ev["id"], "b": rif["b"], "n": len(lib), "lib": lib, "v": 2}
    if "qh" in rif:
        r["qh"], r["qa"], r["ph"] = rif["qh"], rif["qa"], round(_devig(rif["qh"], rif["qa"]), 4)
    if "l" in rif:
        r["linea"], r["qo"], r["qu"], r["po"] = rif["l"], rif["qo"], rif["qu"], round(_devig(rif["qo"], rif["qu"]), 4)
    return f"{a} @ {h}", r


def mercato_evento(eid, chiave, mercati, tipo):
    """tipo 'tempi': {'h1':[{b,l,o,u}],'h2':[...]}; tipo 'punti': {nome normalizzato:{n,lib:[...]}}"""
    ev, rim = chiama(f"{BASE}events/{eid}/odds?regions=us&markets={mercati}&oddsFormat=decimal&apiKey={chiave}")
    out = {}
    fetched = datetime.now(timezone.utc).isoformat()
    for b in ev.get("bookmakers", []):
        for m in b.get("markets", []):
            per = {}
            for o in m["outcomes"]:
                per.setdefault((o.get("description") or "", o.get("point")), {})[o["name"]] = o
            for (nome, pt), x in per.items():
                if tipo == "alt":
                    if m["key"] == "alternate_totals" and ("Over" in x or "Under" in x):
                        out.setdefault("alt", []).append({"b": b["title"], "l": pt, "o": x["Over"]["price"] if "Over" in x else None, "u": x["Under"]["price"] if "Under" in x else None})
                    continue
                if "Over" not in x or "Under" not in x:
                    continue
                riga = {"b": b["title"], "l": x["Over"]["point"], "o": x["Over"]["price"], "u": x["Under"]["price"]}
                if tipo == "tempi" and m["key"] in ("totals_h1", "totals_h2"):
                    out.setdefault(m["key"][-2:], []).append(dict(riga, fetched_at=fetched, source_updated_at=m.get("last_update") or b.get("last_update")))
                elif tipo == "punti" and m["key"] == "player_points":
                    out.setdefault(nn(nome), {"n": nome, "lib": []})["lib"].append(riga)
    if tipo == "punti":
        for e in out.values():
            e["lib"] = e["lib"][:8]
    return out, rim


def disponibile(c, ora):
    """Crediti che si possono ancora spendere oggi: rimasti / giorni rimasti del mese, meno quanto già speso oggi."""
    oggi = ora.strftime("%Y-%m-%d")
    rim = c["rimasti"] if c["rimasti"] is not None else 500
    if c["inizio"].get("g") != oggi:
        c["inizio"] = {"g": oggi, "r": rim}
    giorni = calendar.monthrange(ora.year, ora.month)[1] - ora.day + 1
    return c["inizio"]["r"] / giorni - (c["inizio"]["r"] - rim)


def aggiorna(partite, info, giorno):
    """partite: lista (away, home, inizio UTC, id). Scarica quando serve e salva in quote.json."""
    c = carica()
    chiave = os.environ.get("ODDS_API_KEY", "").strip()
    ora = datetime.now(timezone.utc)
    inizi = {f"{p[0]} @ {p[1]}": p[2] for p in partite}
    if not chiave:
        print("quote: manca ODDS_API_KEY")
    else:
        # 1) totale e vincente di tutte le partite, ogni 3 ore, da 14 ore prima del primo via
        future = [t for t in inizi.values() if ora < t < ora + timedelta(hours=14)]
        ultimo = datetime.fromisoformat(c["t"]) if c.get("t") else None
        if future and (ultimo is None or ora - ultimo > timedelta(hours=3) or any(v.get("v") != 2 for k, v in c["storico"].items() if k.startswith(giorno + "|"))) and disponibile(c, ora) >= 2:
            try:
                dati, c["rimasti"] = chiama(BASE + "odds?regions=eu&markets=h2h,totals&oddsFormat=decimal&apiKey=" + chiave)
                c["t"] = ora.isoformat()
                for ev in dati:
                    k, q = estrai(ev, info)
                    if not k or k not in inizi or inizi[k] <= ora:
                        continue  # già iniziata: resta l'ultima quota prima del via
                    q["t"] = ora.isoformat()
                    c["storico"][f"{giorno}|{k}"] = q
                print("quote scaricate; crediti rimasti:", c["rimasti"])
            except Exception as e:
                print("quote non scaricate:", e)
        # A second H1-only pull in the final hour, at most once per match.
        # Never overspend daily allowance or overwrite valid quotes with an empty response.
        for k, q in sorted(c["storico"].items(), key=lambda item: inizi.get(item[0].split("|")[-1], ora)):
            gk = k.split("|")[-1]
            if not k.startswith(giorno+"|") or gk not in inizi or not q.get("id") or k not in c["tempi"]:
                continue
            now = datetime.now(timezone.utc)
            if not (timedelta(minutes=5) < inizi[gk]-now <= timedelta(hours=1)):
                continue
            meta = c["tempi_meta"].setdefault(k, {})
            if meta.get("late") or disponibile(c, ora) < 1 or (c["rimasti"] is not None and c["rimasti"] < 10):
                continue
            # If first retrieval was already in the last hour do not pay twice.
            if meta.get("initial") and inizi[gk]-datetime.fromisoformat(meta["initial"]) <= timedelta(hours=1):
                continue
            try:
                fresh, c["rimasti"] = mercato_evento(q["id"], chiave, "totals_h1", "tempi")
                meta["late"] = now.isoformat()
                if fresh.get("h1") and datetime.now(timezone.utc) < inizi[gk]:
                    c["tempi"][k]["h1"] = fresh["h1"]
            except Exception as e:
                print("aggiornamento H1 non riuscito:", type(e).__name__)

        # 2) tempi e 3) punti dei giocatori: una volta per partita, nelle 7 ore prima del via, finché il budget lo permette
        for nome_c, mercati, tipo, costo in (("tempi", "totals_h1,totals_h2", "tempi", 2), ("alt", "alternate_totals", "alt", 1), ("props", "player_points", "punti", 1)):
            for k, q in list(c["storico"].items()):
                gk = k.split("|")[-1]
                if not k.startswith(giorno + "|") or k in c[nome_c] or not q.get("id") or gk not in inizi:
                    continue
                now = datetime.now(timezone.utc)
                if not (now < inizi[gk] < now + timedelta(hours=7)) or disponibile(c, ora) < costo or (c["rimasti"] or 999) < 10:
                    continue
                try:
                    fresh, c["rimasti"] = mercato_evento(q["id"], chiave, mercati, tipo)
                    if datetime.now(timezone.utc) >= inizi[gk]:
                        continue
                    c[nome_c][k] = fresh
                    if nome_c == "tempi":
                        c["tempi_meta"][k] = {"initial": now.isoformat()}
                    print(nome_c, gk, len(c[nome_c][k]), "voci; crediti rimasti:", c["rimasti"])
                except Exception as e:
                    print(nome_c, "non scaricati", gk, e)
    json.dump(c, open(FILE, "w", encoding="utf-8"), ensure_ascii=False)
    return {k.split("|")[1]: v for k, v in c["storico"].items() if k.startswith(giorno + "|")}


def _oggi(c, nome, giorno):
    return {k.split("|")[1]: v for k, v in c.get(nome, {}).items() if k.startswith(giorno + "|")}


def tempi(giorno):
    return _oggi(carica(), "tempi", giorno)


def alt(giorno):
    return {k: v.get("alt", []) for k, v in _oggi(carica(), "alt", giorno).items()}


def props(giorno, nomi):
    r = {}
    for gk, v in _oggi(carica(), "props", giorno).items():
        r[gk] = {n: e for n, e in v.items() if n in nomi}
    return r


