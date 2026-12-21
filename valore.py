# Avvisi sul telefono: una quota diventa vantaggiosa (valore tra 3% e 15%), un evento per partita
import json, math, os, urllib.request
from datetime import datetime, timezone

FILE = "avvisi.json"
EV_MIN, EV_MAX, P_MIN, P_MAX = 0.03, 0.15, 0.55, 0.85


def fi(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def eventi(snap, D):
    st, sm = D["team"]["st"], D["team"]["sm"]
    ora = datetime.now(timezone.utc)
    out = []
    for g in snap["games"]:
        if datetime.fromisoformat(g["t"]) <= ora:
            continue
        gid = f'{g["a"]} @ {g["h"]}'
        q = (D.get("quote") or {}).get(gid) or {}
        lib = q.get("lib") or []
        righe = [{"l": x["l"], "qo": x.get("qo"), "qu": x.get("qu")} for x in lib if x.get("l")]
        righe += [{"l": x["l"], "qo": x.get("o"), "qu": x.get("u")} for x in (D.get("alt") or {}).get(gid, [])]
        cand = []
        for l in {r["l"] for r in righe}:
            po = 1 - fi((l - g["tot"]) / st)
            for lato, p, k in (("Over", po, "qo"), ("Under", 1 - po, "qu")):
                v = [r[k] for r in righe if r["l"] == l and r[k]]
                if v:
                    cand.append((f"{lato} {l:g}", p, max(v)))
        pc = g["ph"]
        for nome, p, k in ((f'Vince {g["h"]}', pc, "qh"), (f'Vince {g["a"]}', 1 - pc, "qa")):
            v = [x[k] for x in lib if x.get(k)]
            if v:
                cand.append((nome, p, max(v)))
        buoni = [(n, p, qt, p * qt - 1) for n, p, qt in cand if P_MIN <= p <= P_MAX and EV_MIN <= p * qt - 1 <= EV_MAX]
        if buoni:
            n, p, qt, ev = max(buoni, key=lambda x: x[1])
            out.append((gid, n, p, qt, ev))
    return out


def avvisa(snap, D):
    topic = os.environ.get("NTFY_TOPIC", "").strip()
    try:
        gia = json.load(open(FILE, encoding="utf-8"))
    except Exception:
        gia = {}
    oggi = snap["giorno"]
    gia = {k: v for k, v in gia.items() if v.get("g") == oggi}
    for gid, n, p, qt, ev in eventi(snap, D):
        v = gia.get(gid)
        if v and v["n"] == n and ev < v["ev"] + 0.03 and abs(qt - v["q"]) < 0.05:
            continue
        testo = f"{gid}: {n} a {qt:.2f}. Probabilità nostra {p*100:.0f}%, valore {ev*100:+.0f}%."
        if topic:
            try:
                req = urllib.request.Request(f"https://ntfy.sh/{topic}", data=testo.encode("utf-8"), method="POST",
                                             headers={"Title": "Quota vantaggiosa".encode("utf-8"), "Click": "https://battaglia2210852-arch.github.io/NBA-statistics/", "Tags": "chart_with_upwards_trend"})
                urllib.request.urlopen(req, timeout=30).read()
                print("avviso inviato:", testo)
            except Exception as e:
                print("avviso non inviato:", e)
                continue
        gia[gid] = {"g": oggi, "n": n, "q": qt, "ev": ev}
    json.dump(gia, open(FILE, "w"), separators=(",", ":"))
