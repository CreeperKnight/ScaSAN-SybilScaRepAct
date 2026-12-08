"""Compare successive residuals with each operator's own stationary reference."""
import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score, average_precision_score
from time import perf_counter
from .common import operator
from .reference import random_graph
from scasan.extra.measurements.walks import represent


def strict_sra(alpha=.1,beta=.04,gamma=.425,lambda1=2.,lambda2=3.):
    if not (min(alpha,beta,gamma,lambda1,lambda2)>0 and alpha+beta<1 and alpha+gamma<1):
        raise ValueError("outside the full-model theorem")
    return dict(alpha=alpha,beta=beta,gamma=gamma,lambda1=lambda1,lambda2=lambda2)


def stationary(op,tol=1e-12,initial=None,maximum=10000):
    x=op.initial() if initial is None else initial
    loose=None
    for t in range(1,maximum+1):
        y=op.step(x); residual=np.linalg.norm(y-x,1)
        if loose is None and residual<=1e-10: loose=y
        if residual<=tol: return y,t,np.linalg.norm(y-loose,1)
        x=y
    raise RuntimeError("reference did not converge")


def accuracy(st):
    rng=np.random.default_rng(713)
    fixture=random_graph(rng,16); seeds=np.unique(fixture.creators)[:2]
    op=operator(represent(fixture,True),seeds,"agg_sra",**strict_sra())
    eye=np.eye(len(op.initial())); P=np.stack([op.step(row) for row in eye])
    A=P.T-eye; A[-1]=1; b=eye[-1]
    sol=np.linalg.solve(A,b); uniform=eye.sum(axis=0)/len(eye)
    ref,_,_=stationary(op,initial=uniform)
    error=np.linalg.norm(ref-sol,1)
    np.testing.assert_allclose(P.sum(axis=1),1,atol=1e-13)
    assert P.min()>=0 and error<1e-9
    delta=min(.14,.475)*.1/len(seeds)
    assert np.min((P@P)[:,seeds[0]])>=delta-1e-14
    st.table("summary/boundary_cases.csv",[dict(fixture="weighted_sparse_inactive_missing_source",row_sum_error=max(abs(P.sum(axis=1)-1)),
            min_entry=P.min(),common_mass=(P@P)[:,seeds[0]].min(),delta=delta,dense_stationary_l1=error)])
    assumptions=[]; matches=[]; summaries=[]; overlap=[]
    for sc in ("D","F","I"):
        for r in range(5):
            g,seeds,meta,_=st.replay(sc,r)
            agg=represent(g,True)
            assumptions.append(dict(scenario=sc,repeat=r,graph_id=meta["graph_id"],components=connected_components(g.friendship,directed=False,return_labels=False),
                zero_degree=int(sum(np.diff(g.friendship.indptr)==0)),seed_activities=meta["seed_activity_count"],
                missing_source=int(sum((g.kinds==1)&(np.diff(g.follows.indptr)==0))),dummy_slots=2*g.n_users-agg.graph.n_activities,
                active_state_dim=g.n_users+agg.graph.n_activities,min_ownership=agg.ownership.min()))
            if r: continue
            mask=~np.isin(np.arange(g.n_users),seeds); truth=(np.arange(g.n_users)>=g.n_honest)[mask]
            for name in ("raw_san","raw_vua","agg_vua_weighted","raw_sra","agg_sra"):
                rep=agg if name.startswith("agg") else represent(g,False)
                op=operator(rep,seeds,name,**(strict_sra() if "sra" in name else {}))
                ident=dict(scenario=sc,repeat=r,method=name,graph_id=meta["graph_id"],seed_set_id=meta["seed_set_id"])
                ref,end,tighten=stationary(op)
                target=(ref[:g.n_users]/op.divisor)[mask]; ref_rank=rankdata(target)
                ref_top=np.argsort(target,kind="stable")[:1000]
                rows=[]; x=op.initial(); elapsed=0; delta=min(.14,.475)*.1/len(seeds)
                for t in range(1,end+1):
                    start=perf_counter(); z=op.step(x); elapsed+=perf_counter()-start
                    diff=z-x; err=z-ref; x=z; scores=(z[:g.n_users]/op.divisor)[mask]
                    rank=rankdata(scores); order=np.argsort(scores,kind="stable")[:1000]
                    row=dict(t=t,residual_l1=np.linalg.norm(diff,1),residual_l2=np.linalg.norm(diff),reference_l1=np.linalg.norm(err,1),
                        reference_l2=np.linalg.norm(err),spearman=np.corrcoef(rank,ref_rank)[0,1],auc=roc_auc_score(truth,-scores),
                        ap=average_precision_score(truth,-scores),propagation_seconds=elapsed,stop_reason="strict_reference" if t==end else "continue")
                    for k in (100,500,1000):
                        shared=len(np.intersect1d(order[:k],ref_top[:k],assume_unique=True))
                        row[f"jaccard_{k}"]=shared/(2*k-shared)
                    rows.append(row)
                st.table(f"raw/convergence_trace/{sc}_{name}.csv",rows)
                for norm in ("residual_l1","residual_l2"):
                    for eps in st.cfg["epsilons"]:
                        a=next(v for v in rows if v[norm]<=eps)
                        summaries.append(dict(**ident,norm=norm,epsilon=eps,**a,tighten_reference_l1=tighten,reference_iterations=end,
                            theory_sufficient_t=int(2*np.ceil(np.log(eps/2)/np.log1p(-delta))) if "sra" in name else None,
                            theory_bound_at_stop=2*(1-delta)**(a["t"]//2) if "sra" in name else None))
                        overlap.append(dict(**ident,norm=norm,epsilon=eps,**{k:v for k,v in a.items() if k.startswith("jaccard") or k in ("t","spearman","auc","ap")}))
                for eps in st.cfg["matched"]:
                    a=next(v for v in rows if v["reference_l1"]<=eps)
                    matches.append(dict(**ident,epsilon=eps,**a))
                print("stationary",sc,name,end,flush=True)
    for name,rows in [("assumption_audit",assumptions),("stationary_accuracy",summaries),("matched_accuracy_iterations",matches),("score_convergence_topk",overlap)]:
        st.table("summary/"+name+".csv",rows)

