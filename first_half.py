"""Chronological first-half model: shot volume and scoring efficiency.

FGA + .44 FTA is a shot-opportunity proxy, NOT possessions (turnovers and
offensive rebounds are absent in the source). No bookmaker input or lookahead.
"""
import json
import math
from collections import defaultdict
from statistics import mean, stdev
from datetime import date

VERSION = "h1_direct_v1"


def games(rows, official=()):
    grouped = defaultdict(dict)
    for r in rows:
        if len(r) < 54:
            continue
        q = [2*r[24+6*i] + 3*r[26+6*i] + r[28+6*i] for i in range(4)]
        volume = sum(r[25+6*i] + r[27+6*i] + .44*r[29+6*i] for i in range(2))
        if min(q) <= 0 or volume <= 0:
            continue
        grouped[(r[1], r[0])][r[2]] = (sum(q[:2]), volume, r[3], sum(q), q)
    # Official final line scores replace stale/missing PBP scoring, never live scores.
    for game in official:
        day, gid, teams = game["date"], game["id"], game["teams"]
        if len(teams) != 2:
            continue
        a, b = sorted(teams)
        key = (day, gid)
        old = grouped.get(key, {})
        for t, o in ((a,b),(b,a)):
            q = teams[t]
            if len(q) < 4 or min(q[:4]) <= 0:
                break
        else:
            for k in [k for k in grouped if k[1] == gid and k != key]:
                del grouped[k]
            grouped[key] = {t: (sum(teams[t][:2]), old[t][1] if t in old and old[t][4] == teams[t][:4] else None,
                                 o, sum(teams[t][:4]), teams[t][:4]) for t,o in ((a,b),(b,a))}
    out = []
    for (day, gid), teams in sorted(grouped.items()):
        if len(teams) != 2:
            continue
        a, b = sorted(teams)
        x, y = teams[a], teams[b]
        if x[2] == b and y[2] == a:
            out.append((day, gid, a, b, x, y))
    return out


class State:
    def __init__(self):
        self.past = []
        self.team = defaultdict(list)

    def update(self, game):
        _, _, a, b, x, y = game
        self.past.append(game)
        self.team[a].append((x, y))
        self.team[b].append((y, x))

    def predict(self, a, b):
        if len(self.past) < 100 or min(len(self.team[a]), len(self.team[b])) < 8:
            return None
        historical = self.past[-200:]
        lp = mean(x[i][0] for x in historical for i in (4, 5))
        volumes = [x[i][1] for x in historical for i in (4, 5) if x[i][1] is not None]
        lv = mean(volumes) if volumes else 50.
        le = lp/lv
        def stats(t, side):
            v = [r[side] for r in self.team[t][-20:]]
            points = mean(x[0] for x in v)
            with_volume = [x for x in v if x[1] is not None]
            volume = mean(x[1] for x in with_volume) if with_volume else lv
            eff = mean(x[0] for x in with_volume)/volume if with_volume else le
            return points, volume, eff
        def score(t, o):
            off, de = stats(t, 0), stats(o, 1)
            raw = (off[0]+de[0])/2
            volume = lv + .65*((off[1]+de[1])/2-lv)
            eff = le + .65*((off[2]+de[2])/2-le)
            return lp+.65*(raw-lp), volume*eff, volume, eff
        u,v = score(a,b),score(b,a)
        recent = mean([mean(x[0][0]+x[1][0] for x in self.team[t][-20:]) for t in (a,b)])
        return {"league":2*lp, "direct":2*lp+.65*(recent-2*lp),
                "offdef":u[0]+v[0], "shooting":u[1]+v[1],
                "mu_a":u[0], "mu_b":v[0], "volume_a":u[2], "volume_b":v[2], "eff_a":u[3], "eff_b":v[3]}


def walk(rows, cutoff=None, official=()):
    state = State()
    records = []
    pending = []
    last_day = None
    for g in games(rows, official):
        day, _, a, b, x, y = g
        if cutoff is not None and day >= cutoff:
            break
        if day != last_day:
            for prev in pending:
                state.update(prev)
            pending = []
            last_day = day
        p = state.predict(a,b)
        if p:
            records.append(dict(p, day=day, actual=x[0]+y[0], a=a,b=b))
        pending.append(g)
    for prev in pending:
        state.update(prev)
    return state, records


def metrics(records, key):
    errors = [r[key]-r["actual"] for r in records]
    return {"n":len(errors),"mae":round(mean(abs(x) for x in errors),3),
            "bias":round(mean(errors),3),"sd":round(stdev(errors),3)}


def calibration(records):
    errors = [r["direct"]-r["actual"] for r in records[-150:]]
    if len(errors) < 40:
        return 0., 13.
    # A conservative prior from the archived pretip residuals; do not make
    # probabilities sharper merely because the most recent window was quiet.
    w = len(errors)/(len(errors)+60)
    bias = w*mean(errors)
    sd = math.sqrt(w*stdev(errors)**2+(1-w)*13.**2)
    return bias, max(12.5, sd)


def forecast(rows, official, target_day, fixtures, checked, expected=()):
    state, records = walk(rows, target_day, official)
    bias, sd = calibration(records)
    last_day = state.past[-1][0] if state.past else None
    prior_day = date.fromisoformat(target_day)
    age = (prior_day-date.fromisoformat(last_day)).days if last_day else 999
    missing = sorted(set(expected)-{g[1] for g in state.past})
    fresh = checked and age <= 2 and not missing
    result = {"version":VERSION, "through":last_day, "fresh":fresh, "n":len(records), "sd":sd,
              "bias":bias, "missing":missing, "games":{}, "source":"PBP + ESPN final line scores"}
    if not fresh:
        return result
    for a,h,*_ in fixtures:
        p = state.predict(a,h)
        if p:
            result["games"][a+" @ "+h] = {"mu":p["direct"]-bias,
                       "mu_a":p["mu_a"]-bias/2, "mu_h":p["mu_b"]-bias/2,
                       "sd":sd, "shooting_shadow":p["shooting"]}
    return result


def evaluate(rows):
    _, r = walk(rows)
    for i, x in enumerate(r):
        prior = [p for p in r[:i] if p["day"] < x["day"]]
        bias, sd = calibration(prior)
        x["calibrated"] = x["direct"]-bias
        x["sd"] = sd
    train, holdout = r[:-100], r[-100:]
    return {k: {"development":metrics(train,k),"holdout":metrics(holdout,k)}
            for k in ("league","direct","offdef","shooting","calibrated")}


if __name__ == "__main__":
    print(json.dumps(evaluate(json.load(open("zone.json"))["righe"]), indent=2))
