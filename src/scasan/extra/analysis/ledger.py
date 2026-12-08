"""Reconstruct both stored graphs from gzip and audit each typed ledger."""
from dataclasses import fields
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy import sparse
from scasan.preprocess import preprocess_facebook, select_sybil_window, duplicate_sybil_region, read_edge_rows, read_wall_rows
from scasan.graph import ActivityGraph, ScaSANGraph
from scasan.extra.measurements.data import digest,cut_stats,volumes,aggregate_likes
from scasan.extra.measurements.walks import represent


def ledger(st):
    root=Path("data/raw"); links=root/"facebook-links.txt.gz"; wall=root/"facebook-wall.txt.gz"
    edges=read_edge_rows(links); walls=read_wall_rows(wall)
    ordered=walls[np.lexsort((walls[:,2],walls[:,0]))]
    wall_start=np.r_[True,np.diff(ordered[:,0])!=0]
    starts=np.flatnonzero(wall_start|np.r_[True,np.diff(ordered[:,1])!=0])
    sizes=np.diff(np.r_[starts,len(walls)]); first=wall_start[starts]
    block=np.arange(len(starts))-np.maximum.accumulate(np.where(first,np.arange(len(starts)),0))
    rows=dict(wall_posts=len(walls),duplicate_post_triplets=len(walls)-len(np.unique(walls,axis=0)),
        wall_tied_timestamp_adjacent=np.sum(~wall_start[1:]&(np.diff(ordered[:,2])==0)),
        singleton_blocks=sum(sizes==1),blocks=len(starts),walls=first.sum(),same_user_wall_posts=sum(walls[:,0]==walls[:,1]),
        first_block_mentions_skipped=np.sum(first&(sizes>=2)),likes_beyond_block_history=np.maximum(sizes-2-block,0).sum(),
        links_rows=len(edges),self_links=sum(edges[:,0]==edges[:,1]),duplicate_directions=len(edges)-len(np.unique(edges,axis=0)),
        union_pairs=len(np.unique(np.sort(edges,axis=1),axis=0)),wall_users_absent_links=len(np.setdiff1d(np.unique(walls[:,:2]),np.unique(edges))))
    rows["reciprocal_pairs"]=len(edges)-rows["duplicate_directions"]-rows["union_pairs"]
    del walls,ordered,edges
    honest,hact=preprocess_facebook(links,wall,rng_seed=2025)
    window=select_sybil_window(hact); np.testing.assert_array_equal(window,np.load(Path(st.data)/"sybil_window.npy"))
    agg,raw=duplicate_sybil_region(honest,hact,window,rng_seed=2025)
    mapping=[]
    for new,old in [(raw,ActivityGraph.load(st.data)),(agg,ScaSANGraph.load(st.data))]:
        for field in fields(new):
            a,b=getattr(new,field.name),getattr(old,field.name)
            mismatch=(a!=b).nnz if sparse.issparse(a) else np.count_nonzero(np.asarray(a)!=b)
            mapping.append(dict(scope="rebuild_"+type(old).__name__,relation=field.name,mismatch=mismatch))
            assert mismatch==0
    rows.update(users=honest.n_users,originals=int(honest.create_count.sum()),forwards=int(honest.forward_count.sum()),
        mentions=hact.mentions.sum(),sources=hact.follows.sum(),likes=honest.like_created.sum()+honest.like_forwarded.sum(),
        honest_internal_edges=honest.friendship.nnz//2,repair_honest=honest.friendship.nnz//2-rows["union_pairs"],
        sybil_internal_pre_repair=hact.friendship[window][:,window].nnz//2,sybil_internal_post_repair=raw.friendship[raw.n_honest:,raw.n_honest:].nnz//2)
    st.table("audit/preprocess_stage_counts.csv",[dict(stage=k,count=v) for k,v in rows.items()])
    selected=[]
    for p in sorted((st.measurements/"raw/blocks").glob("0_*.json")):
        a=json.loads(p.read_text()); w=np.searchsorted(hact.user_ids,a["user_ids"])
        _,r=duplicate_sybil_region(honest,hact,w,rng_seed=a["block_seed"]); e=cut_stats(r)["internal_s"]
        selected.append(dict(block=p.stem,window_hash=digest(hact.user_ids[w]),start=int(w[0]),n=len(w),events=np.isin(hact.creators,w).sum(),
            before_repair=a["induced_friend_edges"],after_repair=e,repair=e-a["induced_friend_edges"],strong_cut=12800,
            strong_cut_to_internal=12800/e,strong_sybil_volume=12800+2*e,strong_conductance=12800/(12800+2*e)))
    st.table("audit/sybil_window_comparison.csv",selected)
    ledger_rows=[]
    for sc in ("D","F","I"):
        for r in range(5):
            for protocol in ("shared_relations","full_relations"):
                g,seeds,m,d=st.replay(sc,r,protocol=protocol); rep=represent(g,True); a=rep.graph
                R=sparse.csr_matrix((np.ones(g.n_activities),(np.arange(g.n_activities),rep.raw_to_group)),shape=(g.n_activities,a.n_activities))
                diffs=dict(ownership=np.count_nonzero(np.ravel(R.sum(axis=0))!=rep.ownership),
                    mentions=(R.T@g.mentions-a.mentions).nnz,sources=(R.T@g.follows@R-a.follows).nnz,
                    owners=np.count_nonzero(g.creators!=a.creators[rep.raw_to_group]),kinds=np.count_nonzero(g.kinds!=a.kinds[rep.raw_to_group]))
                if protocol=="full_relations":
                    likes=aggregate_likes(rep,st._inputs.natural,d); exp=sum(x.sum() for x in st._inputs.natural)+sum(d[t+"_like"].shape[1] for t in ("incoming","outgoing"))
                    diffs["like_weight_abs_difference"]=abs(likes.sum()-exp)
                assert not any(diffs.values())
                mapping.extend(dict(scope=protocol,scenario=sc,repeat=r,relation=k,mismatch=v,graph_id=m["graph_id"]) for k,v in diffs.items())
                vfa,xi,zeta=st.old["config"]["scenarios"][sc]
                assert m["v_iaa"]==np.ceil(xi*m["v_hh"]) and m["v_oaa"]==np.ceil(zeta*m["v_ss"])
                for name,ends in d.items():
                    ledger_rows.append(dict(protocol=protocol,scenario=sc,repeat=r,graph_id=m["graph_id"],type=name,
                        event_count=ends.shape[1],unique_pairs=np.unique(ends,axis=1).shape[1],vfa_requested=vfa,xi_requested=xi,zeta_requested=zeta,
                        **cut_stats(g),**{k:m[k] for k in ("v_hh","v_ss","v_iaa","v_oaa","xi_actual","zeta_actual")}))
    st.table("audit/attack_ledger_audit.csv",ledger_rows); st.table("audit/raw_agg_mapping.csv",mapping)
    v=volumes(raw)
    targets=[("wall_posts",876993,rows["wall_posts"]),("honest_users",63891,honest.n_users),("sybil_users",1000,len(window)),
        ("honest_events",590262,hact.n_activities),("sybil_events",6187,raw.n_activities-hact.n_activities),
        ("v_hh",429547,v[0]),("v_ss",318,v[1]),("high_cut_to_internal_approx",3,12800/rows["sybil_internal_post_repair"])]
    st.table("summary/reproduction_delta.csv",[dict(metric=k,paper=p,reconstructed=q,delta=q-p,status="explained" if q==p else "historical_source_unavailable") for k,p,q in targets])

