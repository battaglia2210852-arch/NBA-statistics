# Calcola i tiri per zona di ogni squadra in ogni partita dal play-by-play
import csv, sys, json, math
ZONE=["ristretta","area","media_sx","media_c","media_dx","angolo_sx","angolo_dx","arco_sx","arco_c","arco_dx"]
def zona(x,y,tre):
    if y>47: y=94-y; x=50-x
    dx=x-25; d=math.hypot(dx,y-1.0)
    if tre:
        if y<=9.75 and abs(dx)>=19: return 5 if dx<0 else 6
        return 7 if dx<-8 else (9 if dx>8 else 8)
    if d<=4.2: return 0
    if abs(dx)<=8 and y<=14.75: return 1
    return 2 if dx<-8 else (4 if dx>8 else 3)
def leggi(path):
    global GIOC
    GIOC={}
    G={}  # (partita,squadra)->[20 zone] + [5 periodi x (m2,a2,m3,a3,mL,aL)]
    meta={}
    with open(path,newline='',encoding='utf8') as f:
        for row in csv.DictReader(f):
            if row['shooting_play'].lower()!='true': continue
            pa=row['points_attempted']
            if pa not in('1','2','3'): continue
            k=(row['game_id'],row['team_id'])
            a=G.setdefault(k,[0]*50)
            fatto=row['scoring_play'].lower()=='true'
            try: per=min(int(float(row['period_number'])),5)-1
            except: per=0
            b=20+per*6+{'2':0,'3':2,'1':4}[pa]
            a[b+1]+=1
            if fatto: a[b]+=1
            meta[row['game_id']]=(row['game_date'],row['home_team_id'],row['home_team_abbrev'],row['away_team_abbrev'])
            if pa=='1': continue
            try: x=float(row['coordinate_x_raw']); y=float(row['coordinate_y_raw'])
            except: continue
            z=zona(x,y,pa=='3')
            a[z]+=1
            if fatto: a[10+z]+=1
            pid=row.get('athlete_id_1','')
            if pid:
                b2=GIOC.setdefault((row['game_date'],row['game_id'],row['team_id'],pid),[0]*20)
                b2[z]+=1
                if fatto: b2[10+z]+=1
    return G,meta
def righe(path):
    """[partita, data, squadra, avversaria, fga x10 zone, fgm x10 zone]"""
    G,meta=leggi(path); out=[]
    for (g,t),a in G.items():
        d,hid,h,aw=meta[g]
        me,ot=(h,aw) if t==hid else (aw,h)
        out.append([g,d,me,ot]+a)
    return out
if __name__=="__main__":
    r=righe(sys.argv[1]); json.dump(r,open(sys.argv[2],'w')); print(len(r))

def giocatori(ultime=30):
    """dopo leggi(): per ogni giocatore somma delle ultime partite -> [partite, tiri x10 zone, segnati x10 zone]"""
    per={}
    for (d,g,t,p),a in sorted(GIOC.items()):
        per.setdefault(p,[]).append(a)
    out={}
    for p,v in per.items():
        v=v[-ultime:]
        out[p]=[len(v)]+[sum(x[i] for x in v) for i in range(20)]
    return out
