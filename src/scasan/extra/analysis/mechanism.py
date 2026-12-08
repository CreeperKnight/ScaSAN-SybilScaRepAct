"""Paired VUA parameter grid and structural diagnosis of the ranking tails."""
from dataclasses import replace
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse.csgraph import dijkstra,connected_components
from scipy.stats import rankdata,spearmanr
from sklearn.metrics import roc_auc_score,average_precision_score
from .common import operator
from .reference import medium
from scasan.extra.measurements.runner import arrays
from scasan.extra.measurements.walks import represent,iterate,totals
from scasan.extra.measurements.data import digest


def grid(st):
    if not (st.out/"summary/baseline_reference_equivalence.csv").is_file(): raise ValueError("run reference-walks first")
    rows=[]; orig=st.runs[st.runs.study.isin(["core","k"])]
    for scenario in ("D","F","I"):
        for r in range(5):
            g,seeds,meta,_=st.replay(scenario,r)
            mask=np.ones(g.n_users,bool); mask[seeds]=False
            labels=np.arange(g.n_users)>=g.n_honest
            for agg,methods,ks in [(False,("raw_san","raw_vua","raw_vau"),range(6)),(True,("agg_san_weighted","agg_vua_weighted"),(0,1,3,5))]:
                rep=represent(g,agg)
                for method in methods:
                    for k in ks:
                        ident=dict(study="k_sensitivity",scenario=scenario,repeat=r,method=method,k=k,graph_id=meta["graph_id"],
                                   seed_set_id=meta["seed_set_id"],eval_mask_hash=digest(mask))
                        old=orig[(orig.method==method)&(orig.graph_id==meta["graph_id"])&(orig.seed_set_id==meta["seed_set_id"])&(orig.k==k)]
                        if len(old):
                            v=old.iloc[0]; rows.append({**ident,"roc_auc":v.roc_auc,"ap":v.ap,"iterations":int(v.iterations),
                                                       "parent_run_key":v.run_key,"origin":"measurement_reused","status":"ok"})
                            continue
                        def run():
                            op=operator(rep,seeds,method,k)
                            s,t=iterate(op)
                            if t[-1][1]>.001: raise ValueError("residual")
                            trust=s[:g.n_users]/op.divisor
                            return dict(roc_auc=roc_auc_score(labels[mask],-trust[mask]),ap=average_precision_score(labels[mask],-trust[mask]),
                                        iterations=len(t),origin="analysis_measured",final_residual=t[-1][1])
                        rows.append(st.record("virtual-edge-grid",ident,run))
            print("parameter grid",scenario,r,flush=True)
    st.table("summary/vua_k_repeats.csv",rows)
    inactive=[]
    g,_,_,_=st.replay("D")
    for i,size in enumerate((1000,2000,5000)):
        raw=medium(g,size,i+102)
        counts=np.bincount(raw.creators,minlength=size)
        seeds=np.flatnonzero((counts>0)&(np.arange(size)<raw.n_honest))[:10]
        order=np.random.default_rng(90+i).permutation(np.setdiff1d(np.arange(size),seeds))
        for frac in (0,.1,.25,.5):
            keep=~np.isin(raw.creators,order[:int(frac*len(order))])
            sub=replace(raw,creators=raw.creators[keep],kinds=raw.kinds[keep],mentions=raw.mentions[keep],follows=raw.follows[keep][:,keep])
            y=np.arange(size)>=raw.n_honest; mask=~np.isin(np.arange(size),seeds)
            for method in ("raw_san","raw_vua","agg_sra"):
                op=operator(represent(sub,method.startswith("agg")),seeds,method)
                x,t=iterate(op); score=x[:size]/op.divisor
                inactive.append(dict(users=size,removed_fraction=frac,removed_events=int((~keep).sum()),
                                     removed_relations=raw.mentions.nnz+raw.follows.nnz-sub.mentions.nnz-sub.follows.nnz,
                                     inactive_true=np.mean(~np.isin(np.arange(raw.n_honest),sub.creators)),
                                     inactive_sybil=np.mean(~np.isin(np.arange(raw.n_honest,size),sub.creators)),
                                     method=method,roc_auc=roc_auc_score(y[mask],-score[mask]),ap=average_precision_score(y[mask],-score[mask])))
    st.table("summary/vua_inactive_sensitivity.csv",inactive)


def expected_selection(score,k):
    threshold=np.partition(score,k-1)[k-1]
    before=score<threshold; tied=score==threshold
    return before.astype(float)+tied*((k-before.sum())/tied.sum())


def diagnostics(st):
    masses=[]; shifts=[]; fps=[]; slices=[]
    for sc in ("D","F","I"):
        for repeat in range(5):
            g,seeds,meta,ledger=st.replay(sc,repeat)
            n=g.n_users; y=np.arange(n)>=g.n_honest; mask=~np.isin(np.arange(n),seeds)
            owner=g.creators
            count=np.bincount(owner,minlength=n); active=count>0; degree=totals(g.friendship)
            distances=dijkstra(g.friendship,directed=False,indices=seeds,min_only=True,unweighted=True)
            # User-level directed activity graph, owner->mentioned user / source owner.
            import scipy.sparse as sp
            P=sp.csr_matrix((np.ones(len(owner)),(owner,np.arange(len(owner)))),shape=(n,len(owner)))
            activity_links=(P@g.mentions+P@g.follows@P.T).tocsr()
            _,component=connected_components(g.friendship,directed=False)
            reach=np.isfinite(dijkstra(activity_links,directed=True,indices=seeds,min_only=True,unweighted=True))
            synth=np.zeros(n)
            for name,ends in ledger.items():
                if name=="friend" or not ends.shape[1]: continue
                np.add.at(synth,owner[ends[0]],1)
            features=dict(degree=degree,events=count,originals=np.bincount(owner[g.kinds==0],minlength=n),
                          forwards=np.bincount(owner[g.kinds==1],minlength=n),mentions_received=totals(g.mentions,0),
                          mentions_sent=P@totals(g.mentions),sources_out=P@totals(g.follows),sources_in=P@totals(g.follows,0),
                          missing_source=P@((g.kinds==1)&(np.diff(g.follows.indptr)==0)).astype(float),
                          synthetic_relations_sent=synth,inactive=(~active).astype(float),seed_distance=distances,
                          activity_reachable=reach.astype(float),in_first_seed_component=(component==component[seeds[0]]).astype(float))
            for method in ("raw_san","raw_vua","agg_vua_weighted","raw_sra","agg_sra"):
                old=st.core[(st.core.scenario==sc)&(st.core.repeat==repeat)&(st.core.method==method)].iloc[0]
                rep=represent(g,method.startswith("agg")); op=operator(rep,seeds,method)
                state,t=iterate(op); score=state[:n]/op.divisor
                with np.load(st.measurements/old.scores_path) as z:
                    np.testing.assert_allclose(score,z["scores"],rtol=1e-12,atol=1e-16)
                ident=dict(scenario=sc,repeat=repeat,method=method,parent_run_key=old.run_key,graph_id=meta["graph_id"])
                rank=rankdata(score[mask]); rawrank=rankdata(state[:n][mask]); order=np.zeros(n)
                order[mask]=rank
                arrays(st.out/"private/diagnostics"/(old.run_key+".npz"),user_mass=state[:n],divisor=op.divisor,
                       seed_indices=seeds,score=score,eval_mask=mask)
                shift=dict(**ident,raw_auc=roc_auc_score(y[mask],-state[:n][mask]),raw_ap=average_precision_score(y[mask],-state[:n][mask]),
                           normalized_auc=old.roc_auc,normalized_ap=old.ap,spearman=spearmanr(rawrank,rank).statistic,
                           mean_absolute_rank_shift=np.mean(abs(rawrank-rank)),zeros=int((score[mask]==0).sum()),
                           distinct_scores=np.unique(score[mask]).size,n_eval=int(mask.sum()),user_mass=state[:n].sum(),
                           trusted_activity_mass=state[n:][op.trusted].sum(),iterations=len(t),virtual_edges=op.virtual_edges)
                if getattr(op,"virtual",None)=="vua":
                    cross=state*(1-op.layer)
                    shift["virtual_u_to_a_mass"]=cross[:n][op.inactive].sum()
                    shift["virtual_a_to_u_mass"]=np.sum(cross[n:][op.trusted]*op.inverse[op.trusted])*len(op.inactive)
                shifts.append(shift)
                for pos in (0,1):
                    for act in (0,1):
                        sel=mask&(y==pos)&(active==act)
                        for field,vals in dict(score=score,user_mass=state[:n],divisor=op.divisor,degree=degree,events=count).items():
                            q=np.quantile(vals[sel],[.1,.5,.9])
                            masses.append(dict(**ident,sybil=pos,active=act,field=field,n=sel.sum(),mean=vals[sel].mean(),
                                               q10=q[0],median=q[1],q90=q[2],zero_share=np.mean(vals[sel]==0)))
                if method!="agg_sra": continue
                groups={"all_honest":(mask&~y).astype(float),"all_sybil":(mask&y).astype(float),
                        "middle_honest":(mask&~y&(order>.45*mask.sum())&(order<=.55*mask.sum())).astype(float)}
                for k in (100,500,1000,int(np.ceil(.05*mask.sum()))):
                    weights=np.zeros(n); weights[mask]=expected_selection(score[mask],k)
                    groups[f"fp_at_{k}"]=weights*(~y)
                for label,w in groups.items():
                    for field,v in features.items():
                        fps.append(dict(**ident,group=label,field=field,n=w.sum(),mean=np.average(v,weights=w) if w.sum() else None))
                top=groups["fp_at_100"]
                for field,v in (("degree",degree),("events",count)):
                    bins=np.unique(np.quantile(v[mask],[0,.25,.5,.75,1]))
                    for index in range(len(bins)-1):
                        sel=mask&(v>=bins[index])&((v<=bins[index+1]) if index==len(bins)-2 else (v<bins[index+1]))
                        if not sel.any(): continue
                        share=top[sel].sum()/max(top.sum(),1); base=(sel&~y).sum()/(mask&~y).sum()
                        slices.append(dict(**ident,feature=field,lower=bins[index],upper=bins[index+1],n=sel.sum(),prevalence=y[sel].mean(),
                            fp_share=share,fp_enrichment=share/base if base else None,
                            auc=roc_auc_score(y[sel],-score[sel]) if len(np.unique(y[sel]))==2 else None,
                            ap=average_precision_score(y[sel],-score[sel]) if y[sel].any() else None))
    for f,data in (("vua_mass_degree_diagnostics",masses),("rank_shift_and_ties",shifts),("topk_group_diagnostics",fps),("topk_bins",slices)):
        st.table("summary/"+f+".csv",data)

