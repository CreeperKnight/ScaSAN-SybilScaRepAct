"""Within-instance paired inference, separate from variability across user blocks."""
import pandas as pd
import numpy as np
from scipy.stats import t


def describe(x,planned=None,attempted=None):
    x=pd.Series(x).dropna().astype(float); n=len(x)
    sd=x.std() if n>1 else np.nan
    half=t.ppf(.975,n-1)*sd/np.sqrt(n) if n>1 else np.nan
    return dict(n_planned=n if planned is None else planned,n_attempted=n if attempted is None else attempted,n_valid=n,
        n_failed=(n if attempted is None else attempted)-n,mean=x.mean(),std=sd,median=x.median(),min=x.min(),max=x.max(),
        ci_low=x.mean()-half,ci_high=x.mean()+half)


def statistics(st):
    core=st.core.copy()
    r=pd.read_csv(st.out/"summary/recall_at_fpr.csv"); r=r[r.study=="core"]
    wide=r.pivot(index="parent_run_key",columns="fpr_limit",values="recall").add_prefix("recall_fpr_")
    core=core.join(wide,on="run_key",validate="one_to_one")
    keys=["graph_id","seed_set_id","eval_mask_hash","protocol","label_track","data_hash"]
    core=core.merge(r[["parent_run_key","eval_mask_hash"]].drop_duplicates(),left_on="run_key",right_on="parent_run_key",validate="one_to_one")
    metrics=["roc_auc","ap","pr_auc_trapezoid","precision_at_100","precision_at_500","precision_at_1000",*wide.columns]
    rows=[]; pairs=[]
    for (sc,method),group in core.groupby(["scenario","method"]):
        assert len(group)==5 and group.graph_id.nunique()==5
        target=core[(core.scenario==sc)&(core.method=="agg_sra")]
        pair=target.merge(group,on=keys,validate="one_to_one",suffixes=("_a","_b"))
        assert len(pair)==5
        for col in metrics:
            rows.append(dict(scenario=sc,method=method,metric=col,representation=group.representation.iloc[0],weight_mode=group.weight_mode.iloc[0],
                label_track=group.label_track.iloc[0],protocol=group.protocol.iloc[0],**describe(group[col],5,5)))
            if method!="agg_sra":
                pairs.append(dict(scenario=sc,comparison="agg_sra minus "+method,metric=col,positive="higher is better",
                    parent_run_keys="|".join(pair.run_key_a+"-"+pair.run_key_b),**describe(pair[col+"_a"]-pair[col+"_b"],5,5)))
    frame=pd.DataFrame(rows)
    st.table("summary/main_comparison.csv",frame); st.table("summary/paired_deltas.csv",pairs)
    st.table("summary/ablation_main.csv",frame[frame.method.str.match("^(raw|agg)_")])
    blocks=[]
    for study in ("sampled_community","blocks"):
        data=st.runs[st.runs.study==study]
        for (sc,m),v in data.groupby(["scenario","method"]):
            for col in ("roc_auc","ap","precision_at_100"):
                values=v.groupby("block")[col].mean()
                blocks.append(dict(study=study,unit="equally weighted block means",scenario=sc,method=m,metric=col,records=len(v),**describe(values)))
    st.table("summary/block_variability.csv",blocks)
    c=pd.read_csv(st.measurements/"summary/component_ablation.csv"); c["source"]="measurement verified"
    st.table("summary/component_ablation.csv",c)

