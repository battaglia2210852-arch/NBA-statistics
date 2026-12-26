"""Exploratory follow-up on the already used holdout; not independent validation.
High dependency: exactly one listed key out on a side, fixed role score >= .90.
Test a narrower mean adjustment and an uncertainty-only layer.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from key_impact.study import CORE_M, CORE_T, ABS, EPS, CUTOFF, cols, losses, metrics, paired, pred_fit

def load():
    f=Path("prior_impact/pregame_features.csv")
    if not f.exists():
        xs=list(Path("prior_impact").rglob("pregame_features.csv"))
        if len(xs)!=1:raise FileNotFoundError(f)
        f=xs[0]
    d=pd.read_csv(f,dtype={"game_id":str},low_memory=False)
    d["date"]=pd.to_datetime(d.date);d=d[d.known_report.astype(str).str.lower().isin(["true","1"])].copy()
    for side in ("h","a"):
        d[side+"_high"]=((d[side+"_out_key_count"]==1)&(d[side+"_out_key_score"]>=.90)).astype(float)
    d["group"]=np.where((d.h_high+d.a_high)>0,"high",np.where((d.h_out_key_count+d.a_out_key_count)>0,"other","no_key"))
    d["margin_live"]=d.home_live_pts-d.away_live_pts;d["total_live"]=d.home_live_pts+d.away_live_pts
    d["margin"]=d.home_pts-d.away_pts;d["total"]=d.home_pts+d.away_pts;d["month"]=d.date.dt.strftime("%Y-%m")
    return d

def grouped_sigma(train,resid,test):
    base=max(1.,float(np.mean(resid**2)))
    scales={}
    for s in ("high","other","no_key"):
        v=resid[train.group.to_numpy()==s]
        # Variance shrinkage with prior weight equivalent to 100 games.
        scales[s]=float(np.sqrt((np.sum(v*v)+100*base)/(len(v)+100)))
    return test.group.map(scales).to_numpy(),scales

def walk(d):
    ret=[]
    for month in sorted(d.loc[d.season>=2026,"month"].unique()):
        test=d[(d.month==month)&(d.season>=2026)&(d.date<CUTOFF)].copy()
        if test.empty:continue
        train=d[(d.date<test.date.min())&(d.date<CUTOFF)&(d.season>=2024)]
        if len(train)<1500:continue
        x=cols(CORE_M,ABS);y=train.margin_live
        model=make_pipeline(StandardScaler(),Ridge(alpha=20.)).fit(train[x],y)
        pred=model.predict(test[x]);resid=y.to_numpy()-model.predict(train[x]);sd=max(1.,float(np.std(resid,ddof=1)))
        pm,sd2=pred_fit(train,test,x+["h_high","a_high"],"margin_live")
        pt,_=pred_fit(train,test,cols(CORE_T,ABS),"total_live")
        sig,scales=grouped_sigma(train,resid,test)
        o=test[["game_id","date","season","home","away","margin","total","group","h_high","a_high","h_out_key_count","a_out_key_count"]].copy()
        for name,m,s in [("B_POINTS",pred,sd),("E_HIGH_MEAN",pm,sd2),("F_UNCERTAINTY",pred,sig)]:
            o[name+"_m"]=m;o[name+"_t"]=pt;o[name+"_p"]=np.clip(norm.cdf(m/s),EPS,1-EPS)
        o["base_sd"]=sd;o["risk_sd"]=sig
        ret.append(o)
    return pd.concat(ret,ignore_index=True)

def main():
    d=load();p=walk(d)
    f=Path("prior_impact/predictions.csv")
    if not f.exists():f=next(Path("prior_impact").rglob("predictions.csv"))
    old=pd.read_csv(f,dtype={"game_id":str})
    z=p.merge(old[["game_id","B_POINTS_p","C_ROLE_p","D_CONTEXT_p","C_ROLE_m","D_CONTEXT_m","C_ROLE_t","D_CONTEXT_t"]],on="game_id",validate="one_to_one",suffixes=("","_prev"))
    if len(z)!=len(p):raise ValueError("unmatched prior predictions")
    np.testing.assert_allclose(z.B_POINTS_p,z.B_POINTS_p_prev,atol=1e-8,rtol=1e-8)
    r={}
    for se,g in [("pooled",z),*[(str(se),g) for se,g in z.groupby("season")]]:
        rows={}
        high=(g.h_high+g.a_high)>0
        for label,s in [("all",g),("high",g[high]),("only_high_one_side",g[high&((g.h_out_key_count+g.a_out_key_count)==1)]),("other_keys",g[g.group=="other"]),("no_key",g[g.group=="no_key"])]:
            if len(s)==0:continue
            ms=("B_POINTS","C_ROLE","D_CONTEXT","E_HIGH_MEAN","F_UNCERTAINTY")
            rows[label]={"models":{m:metrics(s,m) for m in ms},"paired_vs_points":{m:paired(s,m) for m in ms[1:]},
                         "mean_base_sd":float(s.base_sd.mean()),"mean_risk_sd":float(s.risk_sd.mean()),
                         "observed_abs_margin_resid":float(np.abs(s.margin-s.B_POINTS_m).mean())}
        r[se]=rows
    root=Path("key_risk/results");root.mkdir(parents=True,exist_ok=True)
    (root/"risk_report.json").write_text(json.dumps(r,indent=2,allow_nan=False))
    z.to_csv(root/"risk_predictions.csv",index=False)
    print("RISK_REPORT_BEGIN",flush=True);print(json.dumps(r,allow_nan=False),flush=True);print("RISK_REPORT_END",flush=True)

if __name__=="__main__":main()
