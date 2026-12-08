"""Publication figures from the measured CSV tables, retaining all scenarios."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np


def figures(st):
    out=st.out/"figures";out.mkdir(exist_ok=True)
    def save(name,fig):
        fig.tight_layout()
        for ext in ("pdf","png"):fig.savefig(out/(name+"."+ext),dpi=155,bbox_inches="tight")
        plt.close(fig)
    def read(name):return pd.read_csv(st.out/"summary"/(name+".csv"))
    def plot(grid,x,y,name,xlabel,ylabel,log=False):
        fig,axs=plt.subplots(1,3,figsize=(11.8,3.8),sharey=True)
        for ax,sc in zip(axs,("D","F","I")):
            data=grid[grid.scenario==sc]
            for method,v in data.groupby("method"):
                s=v.groupby(x)[y].agg(["mean","std"]).sort_index()
                ax.plot(s.index,s["mean"],label=method,lw=1.5)
                if len(s)<=16: ax.fill_between(s.index,s["mean"]-s["std"],s["mean"]+s["std"],alpha=.12)
            ax.set(title=sc,xlabel=xlabel);ax.grid(alpha=.2)
            if log:ax.set_xscale("log")
        axs[0].set_ylabel(ylabel);axs[-1].legend(loc="upper left",bbox_to_anchor=(1,.98),fontsize=8);save(name,fig)
    names=["raw_san","raw_vua","raw_sra","agg_sra","friendship"]
    d=read("pr_roc_common_grid");plot(d[d.method.isin(names)],"recall_grid","precision","pr_core","Recall","Interpolated precision")
    d=read("review_budget_metrics");plot(d[d.method.isin(names)&d.budget.str.startswith("K")],"k","recall","review_budget_core","Accounts reviewed","Recall",True)
    d=read("vua_k_repeats");plot(d,"k","roc_auc","vua_k_sensitivity","Alternations k","ROC-AUC")
    d=read("vua_mass_degree_diagnostics")
    d=d[(d.field=="score")&(d.method=="raw_vua")].copy();d["group"]=d.sybil.astype(str)+"/"+d.active.astype(str)
    fig,ax=plt.subplots(figsize=(6,3.5));tab=d.groupby(["scenario","group"])["median"].mean().unstack();tab.plot.bar(ax=ax,logy=True)
    ax.set_ylabel("Median trust (mean across draws)");ax.legend(title="Sybil / active",fontsize=8);save("vua_score_distribution",fig)
    d=read("topk_group_diagnostics");d=d[(d.field=="inactive")&d.group.isin(["fp_at_100","fp_at_500","all_honest","all_sybil"])]
    fig,ax=plt.subplots(figsize=(6,3.5));d.groupby(["scenario","group"])["mean"].mean().unstack().plot.bar(ax=ax)
    ax.set_ylabel("Inactive user fraction");ax.legend(fontsize=8);save("fp_profile_inactivity",fig)
    d=read("incoming_stress");d=d[d.method.isin(names)]
    fig,axs=plt.subplots(2,2,sharex=True,sharey=True,figsize=(8,5.8))
    for ax,((sc,strategy),v) in zip(axs.flat,d.groupby(["scenario","strategy"])):
        v.groupby(["xi","method"]).roc_auc.mean().unstack().plot(ax=ax,marker=".",legend=False)
        ax.set_xscale("log");ax.set(title=sc+" / "+strategy,xlabel="Incoming ratio",ylabel="ROC-AUC")
    axs[0,1].legend(loc="upper left",bbox_to_anchor=(1,.98),fontsize=8);save("incoming_stress_grid",fig)
    d=read("scale_activity");d=d[d.criterion=="residual"]
    fig,axs=plt.subplots(1,2,figsize=(8,3.4),sharey=True)
    for ax,(mech,v) in zip(axs,d.groupby("mechanism")):
        v.pivot(index="factor",columns="method",values="propagation_seconds_median").plot(ax=ax,marker=".")
        ax.set(title=mech,xlabel="Event multiplier",ylabel="Median propagation (seconds)");ax.set_yscale("log")
    save("runtime_activity_scale",fig)
    fig,axs=plt.subplots(1,2,figsize=(8,3.4),sharey=True)
    for ax,(mech,v) in zip(axs,d.groupby("mechanism")):
        memory=v.pivot(index="factor",columns="method",values="peak_rss_bytes_median")/2**30
        memory.plot(ax=ax,marker=".")
        ax.set(title=mech,xlabel="Event multiplier",ylabel="Median peak worker RSS (GiB)")
    save("memory_activity_scale",fig)

