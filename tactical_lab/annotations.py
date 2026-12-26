"""Validate and score actual manually observed sets; never infer labels from box scores."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score
SETS={"pick_roll","handoff","isolation","post_up","off_screen","cut","transition","other","unknown"}
VALID={"yes","no","unclear"}
REQUIRED={"annotation_id","reviewer","video_authorized_reference","primary_set","scheme_completed","confidence"}
def validate(queue,submitted):
    if not REQUIRED.issubset(submitted):raise ValueError("missing annotation columns")
    a=submitted.copy().fillna("")
    if a.duplicated(["annotation_id","reviewer"]).any():raise ValueError("duplicate annotation/reviewer")
    if not set(a.annotation_id)<=set(queue.annotation_id):raise ValueError("unknown possession")
    if not a.primary_set.isin(SETS).all() or not a.scheme_completed.isin(VALID).all():raise ValueError("invalid or blank labels")
    if not a.confidence.isin(["high","medium","low"]).all():raise ValueError("invalid confidence")
    if (a.reviewer.str.strip()=="").any() or (a.video_authorized_reference.str.strip()=="").any():raise ValueError("reviewer and authorized full-possession source required")
    if ((a.primary_set=="unknown")&(a.scheme_completed!="unclear")).any():raise ValueError("unknown set requires unclear execution")
    return a
def agreement(a):
    rows=[]
    for (x,y) in __import__("itertools").combinations(sorted(a.reviewer.unique()),2):
        z=a[a.reviewer==x].merge(a[a.reviewer==y],on="annotation_id",suffixes=("_x","_y"))
        if z.empty:continue
        row={"reviewers":[x,y],"overlap":len(z)}
        for k in ["primary_set","scheme_completed"]:
            l,r=z[k+"_x"],z[k+"_y"]
            v=cohen_kappa_score(l,r) if len(set(l)|set(r))>=2 else np.nan
            row[k]={"agreement":float((l==r).mean()),"kappa":float(v) if np.isfinite(v) else None}
        rows.append(row)
    return rows
def stats(q,den):
    x=q[q.scheme_completed!="unclear"];yes=(x.scheme_completed=="yes").sum()
    return dict(n=len(q),games=int(q.game_id.nunique()),frequency=len(q)/den if den else None,
      ppp=float(q.pts_poss.mean()) if len(q) else None,execution_rate=float(yes/len(x)) if len(x) else None,execution_n=len(x))
def difference(a,b):
    if min(a.game_id.nunique(),b.game_id.nunique())<10:return None
    ids=sorted(set(a.game_id)|set(b.game_id));rng=np.random.default_rng(42)
    def pooled(q):
        return q.groupby("game_id").pts_poss.agg(["sum","size"]).reindex(ids,fill_value=0).to_numpy(float)
    x,y=pooled(a),pooled(b);boot=[]
    for _ in range(1000):
        i=rng.integers(len(ids),size=len(ids));s=x[i].sum(axis=0);t=y[i].sum(axis=0)
        if min(s[1],t[1])>0:boot.append(t[0]/t[1]-s[0]/s[1])
    return list(map(float,np.quantile(boot,[.025,.975]))) if len(boot)>=800 else None
def evaluate(queue,labels,key):
    a=validate(queue,labels);ag=agreement(a)
    # Only unanimous labels or a single independently reviewed label;
    # conflicting duplicate labels remain excluded pending reconciliation.
    rows=[]
    for i,q in a.groupby("annotation_id"):
        if q.primary_set.nunique()==q.scheme_completed.nunique()==1:rows.append(q.iloc[0])
    c=pd.DataFrame(rows,columns=a.columns)
    c=c.merge(key,on="annotation_id",validate="one_to_one")
    summary={};comparisons=[]
    for (t,coach),q in c.groupby(["team","coach"]):
        team={}
        for condition,z in q.groupby("condition"):
            known=z[z.primary_set!="unknown"]
            team[condition]={"reviewed":len(z),"unknown":len(z)-len(known),
               "schemes":{k:stats(v,len(known)) for k,v in known.groupby("primary_set")}}
        summary[t+" / "+coach]=team
        for k,z in q[q.primary_set!="unknown"].groupby("primary_set"):
            for ref,comp in [("on","bench"),("on","absent")]:
                x=z[z.condition==ref];y=z[z.condition==comp]
                if not x.empty and not y.empty:
                    comparisons.append(dict(team=t,coach=coach,scheme=k,reference=ref,comparison=comp,n_ref=len(x),n_comp=len(y),
                         delta_ppp=float(y.pts_poss.mean()-x.pts_poss.mean()),ci95_game_cluster=difference(x,y)))
    return {"scope":"Observed labels only; unweighted quota sample, not population play-type prevalence. Unknown excluded from scheme frequency denominator; conflicting labels excluded, agreement reported. PPP includes score from source. Exploratory, multiplicity unadjusted; no causal claims.",
      "queue_n":len(queue),"reviewed_unique":int(a.annotation_id.nunique()),"consensus_n":len(c),"conflicts":int(a.annotation_id.nunique()-len(c)),"agreement":ag,"profiles":summary,"comparisons":comparisons}
def main():
    p=argparse.ArgumentParser();p.add_argument("--queue",required=True);p.add_argument("--labels",required=True);p.add_argument("--key",required=True);p.add_argument("--output",required=True);a=p.parse_args()
    q=pd.read_csv(a.queue,dtype={"annotation_id":str});l=pd.read_csv(a.labels,dtype=str);k=pd.read_parquet(a.key)
    Path(a.output).write_text(json.dumps(evaluate(q,l,k),indent=2,allow_nan=False))
if __name__=="__main__":main()
