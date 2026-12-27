"""Small outcome-blind first batch from the previously frozen annotation queue."""
import json
from pathlib import Path
import pandas as pd
def main():
    q=pd.read_csv(next(Path("prior_queue").rglob("annotation_queue.csv")),dtype={"nba_game":str})
    k=pd.read_parquet(next(Path("prior_queue").rglob("evaluation_key.parquet")))
    x=q.merge(k[["annotation_id","condition"]],on="annotation_id",validate="one_to_one")
    # For the practice batch only, select >= 6 game-clock seconds to avoid
    # zero-duration administrative possessions. Keep the 519-possession research queue unchanged.
    def seconds(v):
        m,s=str(v).split(":");return 60*int(m)+float(s)
    duration=x.start_time.map(seconds)-x.end_time.map(seconds)
    sample=[]
    for _,g in x[(x.team=="LAL")&duration.between(6,35)].groupby("condition"):
        # distinct games where possible; no scoring or shot type used in selection
        sample.append(g.sample(frac=1,random_state=426).drop_duplicates("nba_game").head(4))
    a=pd.concat(sample).sample(frac=1,random_state=427).drop(columns="condition")
    assert len(a)==12 and a.annotation_id.nunique()==12
    out=Path("execution_impact/pilot");out.mkdir(parents=True,exist_ok=True)
    a.to_csv(out/"lakers_pilot_12.csv",index=False)
    cols=["annotation_id","nba_game","date","team","opponent","period","start_time","end_time","game_page"]
    print("PILOT_QUEUE_BEGIN",flush=True);print(a[cols].to_json(orient="records"),flush=True);print("PILOT_QUEUE_END",flush=True)
if __name__=="__main__":main()
