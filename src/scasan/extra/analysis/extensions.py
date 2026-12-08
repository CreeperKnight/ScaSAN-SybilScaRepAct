"""Offline sensitivity and common-label comparisons on frozen synthetic instances."""
from dataclasses import replace
from pathlib import Path
from time import perf_counter
import json
import resource
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.special import expit
from scipy.stats import spearmanr
from .common import operator
from .statistics import describe
from scasan.extra.measurements.baselines import FriendshipWalk
from scasan.extra.measurements.data import digest,derive,aggregate_likes
from scasan.extra.measurements.metrics import ranking
from scasan.extra.measurements.runner import arrays,key
from scasan.extra.measurements.walks import represent,iterate,incidence
from .mechanism import expected_selection


def score(rep,seeds,name):
    base,_,component=name.partition(".")
    op=(FriendshipWalk(rep.graph,seeds,base) if base=="friendship" else
        operator(rep,seeds,base,**({"component":component} if component else {})))
    x,tr=iterate(op,maximum=10000)
    if tr[-1][1]>.001: raise RuntimeError("nonconverged walk")
    return x[:rep.graph.n_users]/op.divisor,x,len(tr),tr[-1][1]


def stress(st):
    rows=[]; typed=[]; loss=[]; intervals=[]
    for sc in ("D","F"):
        for strategy in ("low_activity","uniform"):
            for xi in (.00128,.00256,.00512,.01024):
                for r in range(5):
                    g,seeds,meta,d=st.replay(sc,r,xi=xi,strategy=strategy)
                    truth=np.arange(g.n_users)>=g.n_honest;mask=~np.isin(np.arange(g.n_users),seeds)
                    ag=represent(g,True);raw=represent(g,False)
                    base=dict(scenario=sc,repeat=r,xi=xi,strategy=strategy,graph_id=meta["graph_id"],seed_set_id=meta["seed_set_id"],eval_mask_hash=digest(mask))
                    scores={}; flows={}
                    for name in ("raw_san","raw_vua","friendship","raw_sra","agg_sra"):
                        rep=ag if name=="agg_sra" else raw
                        v,x,n,res=score(rep,seeds,name); scores[name]=v
                        if name in ("agg_sra","raw_sra"):
                            honest_state=np.r_[~truth,rep.graph.creators<g.n_honest]
                            op=operator(rep,seeds,name)
                            crossed=op.step(x*honest_state)
                            flows[name]=crossed[~honest_state].sum()
                        run_id=key([st.task_hash,"stress",base,name])
                        path=f"private/stress_scores/{run_id}.npz"
                        arrays(st.out/path,trust=v,labels=truth,eval_mask=mask)
                        rows.append(dict(**base,method=name,iterations=n,residual=res,xi_actual=meta["xi_actual"],incoming_realized=meta["v_iaa"],
                            run_key=run_id,scores_path=path,incoming_share=meta["v_iaa"]/sum(meta[k] for k in ("v_iaa","v_oaa","v_hh","v_ss")),**ranking(truth,v,mask)[0]))
                    # Group heterogeneity uses event rows and counts before any normalization.
                    count=np.bincount(ag.raw_to_group); present=(np.diff(g.mentions.indptr)>0).astype(int)
                    hits=np.bincount(ag.raw_to_group,weights=present,minlength=len(count))
                    near=np.unique(np.r_[d["incoming_mention"][1],g.creators[d["incoming_follow"][1]]])
                    senders=np.unique(g.creators[np.r_[d["incoming_mention"][0],d["incoming_follow"][0]]])
                    selection=np.zeros(len(mask));selection[mask]=expected_selection(scores["agg_sra"][mask],1000)
                    loss.append(dict(**base,group_count=len(count),events=g.n_activities,mixed_mention_availability=sum((hits>0)&(hits<count)),
                        mention_nnz_raw=g.mentions.nnz,mention_nnz_agg=ag.graph.mentions.nnz,source_nnz_raw=g.follows.nnz,
                        source_nnz_agg=ag.graph.follows.nnz,rank_correlation=spearmanr(scores["raw_sra"][mask],scores["agg_sra"][mask]).statistic,
                        incident_sybil_users=len(near),incoming_endpoint_mean_trust=scores["agg_sra"][near].mean(),
                        raw_honest_to_sybil_one_step_mass=flows["raw_sra"],agg_honest_to_sybil_one_step_mass=flows["agg_sra"],
                        endpoint_sybil_miss_rate_at_1000=1-selection[near].mean(),
                        sender_honest_fp_rate_at_1000=selection[senders[mask[senders]]].mean()))
                    if strategy=="low_activity" and xi in (.00128,.00512):
                        for c in ("no_mention","no_source","equal_weights","no_degree_norm"):
                            name="agg_sra."+c
                            v,x,n,res=score(ag,seeds,name)
                            run_id=key([st.task_hash,"stress",base,name]);path=f"private/stress_scores/{run_id}.npz"
                            arrays(st.out/path,trust=v,labels=truth,eval_mask=mask)
                            rows.append(dict(**base,method=name,run_key=run_id,scores_path=path,iterations=n,residual=res,xi_actual=meta["xi_actual"],incoming_realized=meta["v_iaa"],**ranking(truth,v,mask)[0]))
                    if strategy!="low_activity" or xi!=.00128: continue
                    zero,_,m0,zero_ledger=st.replay(sc,r,xi=0.)
                    N=int(meta["v_iaa"]); h=g.n_honest
                    rng=np.random.default_rng(derive(2025,24,r))
                    # Identical paired endpoints for all types, independent of model scores and labels used for evaluation.
                    a=rng.choice(np.flatnonzero((g.creators<h)&(g.kinds==1)),N)
                    b=rng.choice(np.flatnonzero(g.creators>=h),N)
                    for kind in ("mention","forward","equal_mix","like"):
                        idx=np.arange(N)
                        m=idx if kind=="mention" else (idx[::2] if kind=="equal_mix" else idx[:0])
                        f=idx if kind=="forward" else (idx[1::2] if kind=="equal_mix" else idx[:0])
                        start=zero;l=zero_ledger
                        if kind=="like":
                            start,_,m0full,l=st.replay(sc,r,xi=0.,protocol="full_relations")
                            l=dict(l,incoming_like=np.stack((g.creators[a],b)))
                        g2=replace(start,mentions=start.mentions+incidence(a[m],g.creators[b[m]],np.ones(len(m)),start.mentions.shape),
                            follows=start.follows+incidence(a[f],b[f],np.ones(len(f)),start.follows.shape))
                        for name in (("agg_sra",) if kind=="like" else ("raw_san","raw_vua","raw_sra","agg_sra")):
                            rep=represent(g2,name.startswith("agg"))
                            if kind=="like":rep.likes=aggregate_likes(rep,st._inputs.natural,l)
                            v,x,n,res=score(rep,seeds,name)
                            typed.append(dict(**{k:v for k,v in base.items() if k!="graph_id"},graph_id=key([m0full["graph_id"] if kind=="like" else m0["graph_id"],kind,digest(a),digest(b)]),
                                method=name,type=kind,protocol="full_relations" if kind=="like" else "shared_relations",events=N,
                                user_sybil_mass=x[h:g.n_users].sum(),activity_sybil_mass=x[g.n_users:][rep.graph.creators>=h].sum(),**ranking(truth,v,mask)[0]))
                print("stress",sc,strategy,xi,flush=True)
    frame=pd.DataFrame(rows)
    for (sc,strategy),data in frame.groupby(["scenario","strategy"]):
        for baseline in ("raw_san","friendship"):
            prev=None
            for xi,v in data.groupby("xi"):
                p=v.pivot(index="repeat",columns="method",values="roc_auc")
                diff=describe(p.agg_sra-p[baseline])
                intervals.append(dict(scenario=sc,strategy=strategy,baseline=baseline,xi=xi,**diff,previous_xi=prev[0] if prev else None,
                    mean_sign_crossing=bool(prev and np.sign(prev[1])!=np.sign(diff["mean"]))))
                prev=(xi,diff["mean"])
    for name,values in (("incoming_stress",frame),("attack_type_isolation",typed),("aggregation_loss_diagnostics",loss),("crossover_intervals",intervals)):
        st.table("summary/"+name+".csv",values)


def belief(friend,good,bad,weight=.9,maximum=100,epsilon=.001):
    edges=sparse.triu(friend,k=1,format="coo")
    u=np.r_[edges.row,edges.col]; v=np.r_[edges.col,edges.row]; half=len(edges.row);n=friend.shape[0]
    evidence=np.zeros(n); evidence[good]=np.inf;evidence[bad]=-np.inf
    msg=np.zeros(len(u)); prob=np.full(len(u),.5)
    for step in range(1,maximum+1):
        total=evidence+np.bincount(v,weights=msg,minlength=n)
        cavity=total[u]-np.r_[msg[half:],msg[:half]]
        new=2*np.arctanh((2*weight-1)*np.tanh(cavity/2))
        new_prob=expit(new); residual=2*np.abs(new_prob-prob).sum()
        msg,prob=new,new_prob
        if residual<=epsilon:break
    # Log posterior odds preserve ordering when probabilities round to one.
    result=evidence+np.bincount(v,weights=msg,minlength=n)
    result[good]=np.finfo(float).max;result[bad]=-np.finfo(float).max
    return result,step,residual


def dual(rep,h,b):
    start=perf_counter()
    ht,_,a,res1=score(rep,h,"agg_sra");bt,_,z,res2=score(rep,b,"agg_sra")
    ht/=ht.sum();bt/=bt.sum()
    denom=ht+bt
    return np.divide(bt,denom,out=np.full_like(bt,.5),where=denom>0),a,z,max(res1,res2),perf_counter()-start


def labels(st):
    rows=[]
    for sc in ("D","F","I"):
        for r in range(5):
            g,good,meta,_=st.replay(sc,r);y=np.arange(g.n_users)>=g.n_honest
            bad=np.random.default_rng(derive(2025,8,r)).choice(np.flatnonzero(y),len(good),False)
            both=~np.isin(np.arange(g.n_users),np.r_[good,bad]);hmask=~np.isin(np.arange(g.n_users),good)
            for track,mask in (("H10",hmask),("B20",both)):
                parent=st.runs[(st.runs.scenario==sc)&(st.runs.repeat==r)]
                parent=parent[parent.study.eq("core")] if track=="H10" else parent[parent.study.eq("gnn")&parent.method.isin(["gcn","balanced_scar"])]
                def add(name,v,**kw):
                    idents=dict(track=track,scenario=sc,repeat=r,method=name,graph_id=meta["graph_id"],seed_set_id=meta["seed_set_id"],
                        bad_seed_hash=digest(np.sort(bad)) if track=="B20" else "",eval_mask_hash=digest(mask),common_mask_hash=digest(both))
                    a,_=ranking(y,v,mask);b,_=ranking(y,v,both)
                    rows.append(dict(**idents,**a,common_auc=b["roc_auc"],common_ap=b["ap"],**kw))
                for rec in parent.itertuples():
                    with np.load(st.measurements/rec.scores_path) as z:
                        np.testing.assert_array_equal(mask,z["eval_mask"]);add(rec.method,z["scores"],parent_run_key=rec.run_key,origin="measurement_verified")
                start=perf_counter();v,step,res=belief(g.friendship,good,bad if track=="B20" else np.array([],dtype=int))
                add("sybilbelief",v,iterations=step,residual=res,converged=res<=.001,elapsed=perf_counter()-start,origin="analysis")
                arrays(st.out/f"private/label_scores/{sc}_{r}_{track}_belief.npz",trust=v,mask=mask,labels=y)
                if track=="B20":
                    s,a,z,res,t=dual(represent(g,True),good,bad)
                    add("sra_dual_seed_same_operator",-s,honest_iterations=a,sybil_iterations=z,residual=res,converged=True,elapsed=t,origin="analysis")
                    arrays(st.out/f"private/label_scores/{sc}_{r}_dual.npz",suspicion=s,mask=mask,labels=y)
            print("label budgets",sc,r,flush=True)
    df=pd.DataFrame(rows);st.table("summary/label_budget_comparison.csv",df)
    st.table("summary/classical_baselines.csv",df[df.method.isin(["sybilrank","sybilscar_c","balanced_scar","sybilbelief","friendship"])])
    st.table("summary/gnn_phase_timing.csv",pd.read_csv(st.measurements/"summary/gnn_phase_timing.csv"))


def external(st):
    from .external_data import evaluate_external
    evaluate_external(st)

