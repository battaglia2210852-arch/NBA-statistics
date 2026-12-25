"""Read-only, regular-season shot-location and period statistics for the UX."""
from pathlib import Path
from collections import defaultdict
import csv, json, math

NX, NY = 25, 24  # roughly 2-foot court cells; no invented individual points

def zone(x,y,three):
    dx=x-25
    if three:
        if y<=9.75 and abs(dx)>=19:
            return 5 if dx<0 else 6
        return 7 if dx<-8 else (9 if dx>8 else 8)
    if math.hypot(dx,y-1.0)<=4.2:return 0
    if abs(dx)<=8 and y<=14.75:return 1
    return 2 if dx<-8 else (4 if dx>8 else 3)

def export_density(path, cutoff, destination):
    cutoff=str(cutoff)[:10]; players={}; seen=set(); last=None; total=0; invalid=0
    with Path(path).open(encoding="utf-8",newline="") as stream:
        for r in csv.DictReader(stream):
            d=r.get("game_date","");gid=r.get("game_id","");pa=r.get("points_attempted","")
            if not d or d>cutoff or r.get("season_type")!="2" or r.get("shooting_play","").lower()!="true" or pa not in ("1","2","3"):
                continue
            pid=r.get("shooter_player_id") or r.get("athlete_id_1")
            if not pid or not pid.isdigit():continue
            key=(gid,r.get("id",""))
            if not key[1] or key in seen:continue
            seen.add(key)
            last=max(last or d,d)
            try: period=int(float(r["period_number"]))
            except (ValueError,TypeError,KeyError):continue
            if period<1:continue
            p=players.setdefault(pid,{"bins":defaultdict(lambda:[0,0]),"z":[0]*20,"p":[[0]*6 for _ in range(5)],"g":set(),"cg":set(),"missing":0})
            p["g"].add(gid)
            made=r.get("scoring_play","").lower()=="true"
            i={"2":0,"3":2,"1":4}[pa];p["p"][min(period,5)-1][i+1]+=1
            if made:p["p"][min(period,5)-1][i]+=1
            if pa=="1":continue
            total+=1
            try:x,y=float(r["coordinate_x_raw"]),float(r["coordinate_y_raw"])
            except (ValueError,TypeError,KeyError):x,y=-1,-1
            if not(math.isfinite(x) and math.isfinite(y) and 0<=x<=50 and 0<=y<=94):
                p["missing"]+=1;invalid+=1;continue
            if y>47:x,y=50-x,94-y
            # Fold both halves of the original court onto a single attacking half court.
            ix=min(NX-1,int(x/50*NX));iy=min(NY-1,int(y/47*NY))
            cell=iy*NX+ix;bucket=p["bins"][cell];bucket[0]+=1
            z=zone(x,y,pa=="3");p["z"][z]+=1
            if made:bucket[1]+=1;p["z"][10+z]+=1
            p["cg"].add(gid)
    out={"cutoff":last,"nx":NX,"ny":NY,"regular":True,"totalFGA":total,"excludedFGA":invalid,"players":{}}
    if not last:raise ValueError("No current-season shot events")
    for pid,p in players.items():
        out["players"][pid]={"games":len(p["g"]),"coordGames":len(p["cg"]),"bins":[[k,*v] for k,v in sorted(p["bins"].items())],
                              "zones":p["z"],"periods":p["p"],"excluded":p["missing"]}
    dest=Path(destination);dest.parent.mkdir(parents=True,exist_ok=True)
    tmp=dest.with_suffix(".tmp");tmp.write_text("globalThis.NBA_SHOT_DENSITY="+json.dumps(out,separators=(",",":"))+";\n",encoding="utf-8");tmp.replace(dest)
    print(f"Densità tiri UX: {len(players)} giocatori, {total-invalid}/{total} tiri dal campo con coordinate valide")
    return out

if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--pbp",required=True);parser.add_argument("--cutoff",required=True);parser.add_argument("--out",required=True)
    args=parser.parse_args();export_density(args.pbp,args.cutoff,args.out)
