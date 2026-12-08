"""Materialize the newly measured k-grid scores and verify their recorded metrics."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from .common import Study,operator
from scasan.extra.measurements.metrics import ranking
from scasan.extra.measurements.runner import arrays,filehash
from scasan.extra.measurements.walks import represent,iterate


def save(st):
    import fcntl
    with (st.out/".grid_scores.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        index=st.out/"audit/grid_score_index.csv"
        digest=st.out/"audit/grid_score_input.sha256"
        source=filehash(st.out/"summary/vua_k_repeats.csv")
        if index.exists() and digest.exists() and digest.read_text().strip()==source:return
        materialize(st)
        digest.write_text(source+"\n")


def materialize(st):
    grid=pd.read_csv(st.out/"summary/vua_k_repeats.csv")
    outputs=[]
    for (sc,r),rows in grid.groupby(["scenario","repeat"]):
        g,s,meta,_=st.replay(sc,r)
        mask=~np.isin(np.arange(g.n_users),s);labels=np.arange(g.n_users)>=g.n_honest
        reps={b:represent(g,b) for b in (False,True)}
        for row in rows.itertuples():
            if row.origin=="measurement_reused":
                record=st.runs[st.runs.run_key==row.parent_run_key].iloc[0]
                if not pd.isna(record.scores_path):
                    outputs.append(dict(run_key=row.parent_run_key,origin="measurements",path=str(st.measurements/record.scores_path)));continue
            run_key=row.run_key if row.origin=="analysis_measured" else row.parent_run_key
            path=st.out/"private/grid_scores"/(run_key+".npz")
            if path.exists():
                with np.load(path) as z:trust=z["scores"]
            else:
                op=operator(reps[row.method.startswith("agg")],s,row.method,int(row.k))
                x,tr=iterate(op); trust=x[:g.n_users]/op.divisor
                assert len(tr)==row.iterations
                arrays(path,user_ids=g.user_ids,labels=labels,scores=trust,seed_mask=~mask,eval_mask=mask,score_direction="higher_is_honest")
            metrics,_=ranking(labels,trust,mask)
            err=max(abs(metrics["roc_auc"]-row.roc_auc),abs(metrics["ap"]-row.ap))
            assert err<=1e-10
            outputs.append(dict(run_key=run_key,origin="analysis_materialized",path=str(path.relative_to(st.out)),metric_error=err,sha256=filehash(path)))
        print("grid score verification",sc,r,flush=True)
    st.table("audit/grid_score_index.csv",outputs)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--output",type=Path)
    save(Study(p.parse_args().output))

