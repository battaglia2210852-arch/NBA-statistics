"""Scarica gli arbitri di ogni partita (ESPN) e misura se la squadra arbitrale cambia falli, tiri liberi e punti."""
import csv, json, os, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

REL = "https://github.com/sportsdataverse/sportsdataverse-data/releases/download"
SUMMARY = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/summary?event="
ORA = datetime.now(timezone.utc)
STAGIONE = ORA.year + (1 if ORA.month >= 9 else 0)
BUDGET = float(os.environ.get("BUDGET_MIN", "40")) * 60
T0 = time.time()


def get(url, tries=3):
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=30) as r:
                return json.load(r)
        except Exception as e:
            err = e
            time.sleep(1 + k)
    raise err


def arbitri_partita(gid):
    j = get(SUMMARY + gid)
    off = (j.get("gameInfo") or {}).get("officials") or []
    return [o.get("fullName") or o.get("displayName") for o in off if (o.get("fullName") or o.get("displayName"))]


def partite():
    os.makedirs("dati", exist_ok=True)
    G = {}
    for anno in (STAGIONE - 2, STAGIONE - 1, STAGIONE):
        f = f"dati/player_box_{anno}.csv"
        if not os.path.exists(f):
            req = urllib.request.Request(f"{REL}/espn_nba_player_boxscores/player_box_{anno}.csv", headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=120) as r, open(f, "wb") as o:
                o.write(r.read())
        with open(f, encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                if r["season_type"] != "2":
                    continue
                try:
                    m = float(r["minutes"])
                except ValueError:
                    continue
                if m <= 0:
                    continue
                g = G.setdefault(r["game_id"], {"data": r["game_date"], "sq": {}})
                s = g["sq"].setdefault(r["team_abbreviation"], {"fou": 0, "fta": 0, "pts": 0})
                for k, c in (("fou", "fouls"), ("fta", "free_throws_attempted"), ("pts", "points")):
                    try:
                        s[k] += float(r[c])
                    except ValueError:
                        pass
    return {g: v for g, v in G.items() if len(v["sq"]) == 2}


def scarica(G):
    try:
        A = json.load(open("arbitri.json", encoding="utf-8"))
    except Exception:
        A = {}
    manca = [g for g in sorted(G, key=lambda g: G[g]["data"], reverse=True) if g not in A]
    print(f"partite {len(G)}, arbitri noti {len(A)}, da scaricare {len(manca)}", flush=True)
    if not manca:
        return A
    prova = []
    for g in manca[:5]:
        try:
            prova.append(arbitri_partita(g))
        except Exception as e:
            prova.append(f"errore {e}")
    print("prova:", prova, flush=True)
    if not any(isinstance(p, list) and p for p in prova):
        print("Nessun arbitro trovato nelle risposte di ESPN: mi fermo.")
        return A
    fatte = 0

    def lavora(g):
        if time.time() - T0 > BUDGET:
            return g, None
        try:
            return g, arbitri_partita(g)
        except Exception:
            return g, None

    with ThreadPoolExecutor(6) as ex:
        for g, a in ex.map(lavora, manca):
            if a:
                A[g] = a
                fatte += 1
                if fatte % 200 == 0:
                    json.dump(A, open("arbitri.json", "w"), separators=(",", ":"))
                    print("scaricate", fatte, flush=True)
    json.dump(A, open("arbitri.json", "w"), separators=(",", ":"))
    return A


def analisi(G, A):
    import numpy as np
    import pandas as pd
    righe = []
    for g, v in G.items():
        if g not in A or len(A[g]) < 2:
            continue
        (t1, a), (t2, b) = list(v["sq"].items())
        righe.append({"g": g, "d": v["data"], "t1": t1, "t2": t2, "fou": a["fou"] + b["fou"], "fta": a["fta"] + b["fta"], "pts": a["pts"] + b["pts"], "arb": A[g]})
    df = pd.DataFrame(righe).sort_values(["d", "g"]).reset_index(drop=True)
    print("partite con arbitri:", len(df))
    if len(df) < 400:
        print("Troppo poche per un test.")
        return
    # attesa di base: media delle ultime 15 partite delle due squadre (totali di partita)
    for k in ("fou", "fta", "pts"):
        sto = {}
        base = []
        for r in df.itertuples():
            m = []
            for t in (r.t1, r.t2):
                h = sto.get(t, [])
                m.append(np.mean(h[-15:]) if len(h) >= 5 else np.nan)
            base.append(np.mean(m))
            for t in (r.t1, r.t2):
                sto.setdefault(t, []).append(getattr(r, k))
        df["b_" + k] = base
        df["e_" + k] = df[k] - df["b_" + k]
    # tendenza di ogni arbitro: media (ristretta) dei residui falli nelle partite precedenti
    somma, cont = {}, {}
    for k in ("fou", "fta", "pts"):
        somma[k], cont[k] = {}, {}
    cr = {k: [] for k in ("fou", "fta", "pts")}
    n_min = []
    for r in df.itertuples():
        for k in cr:
            sc = []
            for o in r.arb:
                s, n = somma[k].get(o, 0.0), cont[k].get(o, 0)
                sc.append(s / (n + 15))
            cr[k].append(np.mean(sc))
        n_min.append(min(cont["fou"].get(o, 0) for o in r.arb))
        for k in cr:
            e = getattr(r, "e_" + k)
            if e == e:
                for o in r.arb:
                    somma[k][o] = somma[k].get(o, 0.0) + e
                    cont[k][o] = cont[k].get(o, 0) + 1
    for k in cr:
        df["c_" + k] = cr[k]
    df["nmin"] = n_min
    d = df.dropna(subset=["e_fou", "e_fta", "e_pts"])
    d = d[d.nmin >= 15].reset_index(drop=True)
    print("partite con arbitri già osservati almeno 15 volte:", len(d))
    arbitri_unici = len({o for a in d.arb for o in a})
    print("arbitri diversi:", arbitri_unici)
    cut = int(len(d) * .6)
    for y, nome in (("fou", "falli totali"), ("fta", "tiri liberi totali"), ("pts", "punti totali")):
        for x in (y, "fou"):
            if y == "fou" and x != "fou":
                continue
            X = d["c_" + x].values
            Y = d["e_" + y].values
            b = np.polyfit(X[:cut], Y[:cut], 1)
            ptest = np.polyval(b, X[cut:])
            mae0 = np.mean(np.abs(Y[cut:] - np.mean(Y[:cut])))
            mae1 = np.mean(np.abs(Y[cut:] - ptest))
            r = np.corrcoef(X, Y)[0, 1]
            sd = np.std(d["c_" + x])
            print(f"{nome} ~ tendenza arbitri su {x}: correlazione {r:.3f}, pendenza {b[0]:.2f} per unità, 1 dev.std. di tendenza = {b[0]*sd:+.2f} (scarto tipico della squadra arbitrale), errore medio test {mae0:.3f} -> {mae1:.3f}")
    # estremi
    q = d["c_fou"]
    hi = d[q >= q.quantile(.9)]
    lo = d[q <= q.quantile(.1)]
    for k, nome in (("fou", "falli"), ("fta", "tiri liberi"), ("pts", "punti")):
        print(f"squadre arbitrali più fischiatrici (top 10%): {nome} {hi['e_'+k].mean():+.2f} sul previsto; meno fischiatrici (bottom 10%): {lo['e_'+k].mean():+.2f}")
    stat = {}
    for o in somma["fou"]:
        n = cont["fou"][o]
        if n >= 10:
            stat[o] = [n, round(somma["fou"][o] / (n + 15), 3), round(somma["fta"].get(o, 0.0) / (n + 15), 3)]
    json.dump(stat, open("arbitri_stat.json", "w"), separators=(",", ":"), ensure_ascii=False)
    print("arbitri con tendenza salvata:", len(stat))
    # classifica arbitri
    cl = sorted(((somma["fou"][o] / (cont["fou"][o] + 15), cont["fou"][o], o) for o in somma["fou"] if cont["fou"][o] >= 30), reverse=True)
    print("più fischiatori:", [(o, round(s, 2), n) for s, n, o in cl[:5]])
    print("meno fischiatori:", [(o, round(s, 2), n) for s, n, o in cl[-5:]])


if __name__ == "__main__":
    G = partite()
    A = scarica(G)
    if "--solo-analisi" in sys.argv or True:
        analisi(G, A)
