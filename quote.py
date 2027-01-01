"""Quote reali dei bookmaker (The Odds API, piano gratuito da 500 crediti al mese).
Si salvano le quote vere, sito per sito, non stime. Le richieste sono dosate con un budget giornaliero
(crediti rimasti / giorni rimasti del mese). Priorità: totale e vincente di tutte le partite (2 crediti in tutto),
poi H1 (1 credito a partita), poi un richiamo H1 vicino al via e gli altri mercati se resta budget.
Dopo la palla a due le quote restano congelate all'ultimo valore prima del via."""
import calendar, json, math, os, re, unicodedata, urllib.request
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
                        out.setdefault("alt", []).append({"b": b["title"], "l": pt, "o": x["Over"]["price"] if "Over" in x else None, "u": x["Under"]["price"] if "Under" in x else None, "fetched_at": fetched, "source_updated_at": m.get("last_update") or b.get("last_update")})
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
        # Il saldo memorizzato del mese precedente non deve impedire la prima
        # richiesta del nuovo mese. Una sola verifica al giorno finché il saldo
        # non viene realmente confermato dal provider; nessun saldo inventato.
        mese = ora.strftime("%Y-%m")
        oggi = ora.strftime("%Y-%m-%d")
        mese_crediti = c.get("credit_month") or (ultimo.strftime("%Y-%m") if ultimo else mese)
        c["credit_month"] = mese_crediti
        cambio_mese = mese_crediti != mese
        verifica_mese = cambio_mese and c.get("month_probe_day") != oggi
        scaduta = ultimo is None or ora - ultimo > timedelta(hours=3) or any(v.get("v") != 2 for k, v in c["storico"].items() if k.startswith(giorno + "|"))
        saldo_giorno = disponibile(c, ora)
        if future and (verifica_mese or (not cambio_mese and scaduta and saldo_giorno >= 2)):
            if verifica_mese:
                c["month_probe_day"] = oggi
            try:
                precedente = c["rimasti"]
                dati, nuovo = chiama(BASE + "odds?regions=eu&markets=h2h,totals&oddsFormat=decimal&apiKey=" + chiave)
                if math.isfinite(nuovo) and nuovo >= 0:
                    c["rimasti"] = nuovo
                    if cambio_mese and (precedente is None or not math.isfinite(precedente) or nuovo > precedente or nuovo >= 2 * (calendar.monthrange(ora.year, ora.month)[1] - ora.day + 1)):
                        c["credit_month"] = mese
                        c["inizio"] = {"g": oggi, "r": nuovo + 2}
                c["t"] = ora.isoformat()
                for ev in dati:
                    k, q = estrai(ev, info)
                    if not k or k not in inizi or inizi[k] <= ora:
                        continue  # già iniziata: resta l'ultima quota prima del via
                    q["t"] = ora.isoformat()
                    c["storico"][f"{giorno}|{k}"] = q
                print("quote scaricate; crediti rimasti:", c["rimasti"])
            except Exception as e:
                print("quote non scaricate:", type(e).__name__)
        # H1 is the research priority. An initial H1-only call costs one
        # credit, rather than coupling it to H2. Do not spend on API calls
        # for already begun games or overwrite a valid cache with empty data.
        def budget(costo):
            rim = c["rimasti"]
            return c.get("credit_month") == ora.strftime("%Y-%m") and (rim is None or (math.isfinite(rim) and rim >= max(10,costo))) and disponibile(c, ora) >= costo

        def eligible(k,q):
            gk=k.split("|")[-1]
            return k.startswith(giorno+"|") and gk in inizi and q.get("id")

        def timestamped(rows):
            return any(x.get("fetched_at") and x.get("source_updated_at") for x in rows)

        candidates=sorted(((k,q) for k,q in c["storico"].items() if eligible(k,q)),
                          key=lambda item: inizi[item[0].split("|")[-1]])
        for k,q in candidates:
            gk=k.split("|")[-1];now=datetime.now(timezone.utc)
            if not (timedelta(minutes=5)<inizi[gk]-now<=timedelta(hours=7)) or not budget(1):
                continue
            existing=c["tempi"].get(k,{}).get("h1",[])
            if timestamped(existing):continue
            meta=c["tempi_meta"].setdefault(k,{})
            attempt=meta.get("h1_attempt")
            if attempt and now-datetime.fromisoformat(attempt)<timedelta(minutes=90):continue
            meta["h1_attempt"]=now.isoformat()
            try:
                fresh,c["rimasti"]=mercato_evento(q["id"],chiave,"totals_h1","tempi")
                if timestamped(fresh.get("h1",[])) and datetime.now(timezone.utc)<inizi[gk]:
                    c["tempi"].setdefault(k,{})["h1"]=fresh["h1"]
                    meta["initial"]=now.isoformat()
                    print("H1 initial",gk,"crediti rimasti:",c["rimasti"])
            except Exception as e:
                print("H1 initial non riuscito:",type(e).__name__)

        # Refresh after initial H1 coverage, only once in the last hour.
        for k,q in candidates:
            gk=k.split("|")[-1];now=datetime.now(timezone.utc)
            if not (timedelta(minutes=5)<inizi[gk]-now<=timedelta(hours=1)) or not budget(1):
                continue
            if not timestamped(c["tempi"].get(k,{}).get("h1",[])):continue
            meta=c["tempi_meta"].setdefault(k,{})
            if meta.get("late"):continue
            if meta.get("initial") and inizi[gk]-datetime.fromisoformat(meta["initial"])<=timedelta(hours=1):continue
            meta["late"]=now.isoformat()
            try:
                fresh,c["rimasti"]=mercato_evento(q["id"],chiave,"totals_h1","tempi")
                if timestamped(fresh.get("h1",[])) and datetime.now(timezone.utc)<inizi[gk]:
                    c["tempi"][k]["h1"]=fresh["h1"]
            except Exception as e:
                print("aggiornamento H1 non riuscito:",type(e).__name__)

        # H2, alternate full-game totals and props are optional, after H1.
        for nome_c,mercati,tipo in (("tempi","totals_h2","tempi"),("alt","alternate_totals","alt"),("props","player_points","punti")):
            for k,q in candidates:
                gk=k.split("|")[-1];now=datetime.now(timezone.utc)
                if not (timedelta(minutes=5)<inizi[gk]-now<=timedelta(hours=7)) or not budget(1):continue
                if nome_c=="tempi" and c["tempi"].get(k,{}).get("h2"):continue
                if nome_c!="tempi" and k in c[nome_c]:continue
                # Do not consume optional credits while an eligible game lacks H1 provenance.
                if any(timedelta(minutes=5)<inizi[kk.split("|")[-1]]-now<=timedelta(hours=7) and not timestamped(c["tempi"].get(kk,{}).get("h1",[])) for kk,_ in candidates):continue
                # Preserve the remaining budget for the final-hour H1 refreshes.
                reserve=sum(1 for kk,_ in candidates if not c["tempi_meta"].get(kk,{}).get("late") and
                            datetime.now(timezone.utc)<inizi[kk.split("|")[-1]]<=ora+timedelta(hours=7) and
                            timestamped(c["tempi"].get(kk,{}).get("h1",[])) and not
                            (c["tempi_meta"].get(kk,{}).get("initial") and inizi[kk.split("|")[-1]]-datetime.fromisoformat(c["tempi_meta"][kk]["initial"])<=timedelta(hours=1)))
                if disponibile(c,ora)<1+reserve:continue
                meta=c["tempi_meta"].setdefault(k,{})
                attempt=meta.get(nome_c+"_optional_attempt")
                if attempt and now-datetime.fromisoformat(attempt)<timedelta(minutes=90):continue
                meta[nome_c+"_optional_attempt"]=now.isoformat()
                try:
                    fresh,c["rimasti"]=mercato_evento(q["id"],chiave,mercati,tipo)
                    if datetime.now(timezone.utc)>=inizi[gk] or not fresh:continue
                    if nome_c=="tempi":
                        if fresh.get("h2"):c["tempi"].setdefault(k,{})["h2"]=fresh["h2"]
                    else:c[nome_c][k]=fresh
                except Exception as e:
                    print(nome_c,"non scaricati",gk,type(e).__name__)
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


