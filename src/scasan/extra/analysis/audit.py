"""Independently re-evaluate archived scores, including boundary ties."""
from collections import Counter
from pathlib import Path
import json
import subprocess
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve, auc
from scipy.stats import rankdata

from .common import filehash, jsonfile, key
from scasan.extra.measurements.data import digest


def review(labels, trust, budgets, caps):
    y=np.asarray(labels,dtype=int)
    score=-np.asarray(trust,dtype=float)
    if set(np.unique(y))!={0,1} or not np.isfinite(score).all():
        raise ValueError("two known classes and finite scores required")
    p,r,_=precision_recall_curve(y,score)
    fpr,tpr,threshold=roc_curve(y,score,drop_intermediate=False)
    order=np.argsort(-score,kind="stable")
    s=score[order]; cumulative=np.r_[0,y[order].cumsum()]
    metrics=dict(roc_auc=roc_auc_score(y,score),ap=average_precision_score(y,score),pr_auc_trapezoid=auc(r,p))
    pos=int(y.sum()); neg=y.size-pos
    rows=[]
    for label,k in budgets:
        if k>len(y):
            rows.append(dict(budget=label,k=k,valid=False))
            continue
        a,b=np.searchsorted(-s,-s[k-1],side="left"),np.searchsorted(-s,-s[k-1],side="right")
        group=cumulative[b]-cumulative[a]; take=k-a
        tp=cumulative[a]+take*group/(b-a); fp=k-tp
        rows.append(dict(budget=label,k=k,valid=True,n_eval=len(y),n_positive=pos,prevalence=pos/len(y),
                         tp=tp,fp=fp,fn=pos-tp,tn=neg-fp,precision=tp/k,recall=tp/pos,f1=2*tp/(k+pos),
                         fpr=fp/neg,lift=(tp/k)/(pos/len(y)),tie_size=b-a,
                         min_tp=cumulative[a]+max(0,take-(b-a-group)),max_tp=cumulative[a]+min(take,group)))
    limits=[]
    for cap in caps:
        i=np.flatnonzero(fpr<=cap)[-1]
        limits.append(dict(fpr_limit=cap,realized_fpr=fpr[i],recall=tpr[i],threshold=threshold[i]))
    grid=np.linspace(0,1,201)
    return metrics,rows,limits,(grid,np.interp(grid,r[::-1],p[::-1]),np.interp(grid*.1,fpr,tpr))


def groups_auc(y,s,active):
    # P(positive trust < negative trust) + half credit for tied pairs.
    out=[]
    for pos in (False,True):
        a=s[y & (active==pos)]
        for neg in (False,True):
            b=np.sort(s[~y & (active==neg)])
            pairs=len(a)*len(b)
            if pairs:
                right=np.searchsorted(b,a,side="right")
                left=np.searchsorted(b,a,side="left")
                val=float((len(b)-(left+right)/2).mean()/len(b))
                weight=pairs/(y.sum()*(~y).sum())
                out.append(dict(positive_active=pos,negative_active=neg,pair_auc=val,pair_weight=weight,contribution=weight*val))
    return out


def audit(st):
    root=st.source_root
    drivers=json.loads((st.measurements/"driver_versions.json").read_text())
    sources={f:filehash(root/f) for f in drivers if (root/f).is_file()}
    numerical={f:filehash(root/f) for f in st.old["source_files"]}
    community, = (name for name in drivers if Path(name).name == "community.py")
    base=key(numerical); sampled=key([base,filehash(root/community)])
    checks={f:filehash(Path(st.data)/f)==d for f,d in st.old["input_files"].items()}
    expected=np.where(st.runs.study=="sampled_community",sampled,base)
    if numerical != st.old["source_files"] or sources != drivers:
        raise ValueError("Source hashes differ from the recorded measurement snapshot. Check --source-root.")
    assert np.all(expected==st.runs.code_hash) and all(checks.values())
    git = subprocess.run(["git", "rev-parse", "--verify", "HEAD"], capture_output=True, text=True)
    provenance=dict(numerical_code_hash=base,sampled_code_hash=sampled,source_matches=sources,
                    data_matches=checks,code_hash_counts=dict(Counter(st.runs.code_hash)),historical_commit=None,
                    measurement_archive="local measurement records",local_git=git.stdout.strip() or None,
                    missing=["submission main.pdf","separate supplement","original reviewer attachments","historical source"],
                    input_sha256={str(p):filehash(p) for p in [*Path("data/raw").glob("*.gz"),*Path(".").glob("*.pdf"),*Path(".").glob("*Checklist.md")]})
    jsonfile(st.out/"audit/source_provenance.json",provenance)
    inventory=[dict(path=str(p.relative_to(st.measurements)),size=p.stat().st_size,sha256=filehash(p)) for p in sorted(st.measurements.rglob("*")) if p.is_file()]
    st.table("audit/measurement_file_inventory.csv",inventory)
    checks=[]; reuse=[]; integrity=[]; budget=[]; fpr=[]; curves=[]; pairs=[]
    meta=np.load(Path(st.data)/"activity_metadata.npz")
    users=meta["user_ids"]; honest=int(meta["n_honest"])
    active=np.bincount(meta["creators"],minlength=len(users))>0
    dimensions=[]
    for row in st.runs.itertuples():
        identity=dict(parent_run_key=row.run_key,method=row.method,scenario=row.scenario,repeat=row.repeat,study=row.study,
                      graph_id=row.graph_id,seed_set_id=row.seed_set_id)
        source=st.measurements/"raw/runs"/(row.run_key+".json")
        j=json.loads(source.read_text()); assert j["run_key"]==row.run_key and row.status=="ok"
        trace=st.measurements/"raw/trace"/(row.run_key+".npz")
        has_trace=trace.is_file()
        assert has_trace or row.method=="gcn"
        event=(st.measurements/"raw/events"/(row.graph_id+".npz")).is_file()
        assert event or row.study=="smoke"
        if pd.notna(row.iterations) and row.method!="sybilrank": assert j["converged"]
        score_path=st.measurements/str(row.scores_path)
        saved=pd.notna(row.scores_path); assert not saved or score_path.is_file()
        fingerprint=filehash(source)
        integrity.append({**identity,"source_sha256":fingerprint,"trace_present":has_trace,"event_present":event,
                          "saved_scores":saved,"stop_reason":row.stop_reason,"status":row.status})
        reuse.append({**identity,"source_path":str(source),"sha256":fingerprint,"code_hash":row.code_hash,
                      "decision":"recompute_metrics" if saved else "reuse_record","data_hash":row.data_hash,
                      "scope":"archived prediction" if saved else "original logged measurements only"})
        activity_method=row.method.startswith(("raw_","agg_","legacy_"))
        dimensions.append({**identity,"input_graph_nodes":row.n_users+row.represented_activities,
                           "algorithm_state_dim":row.state_dim if activity_method else (None if row.method=="gcn" else row.n_users),
                           "represented_activities":row.represented_activities,"operator_nnz":row.operator_nnz,
                           "logical_virtual_edges":row.virtual_edges_logical})
        if not saved: continue
        with np.load(score_path,allow_pickle=False) as z:
            y=z["labels"].astype(bool); scores=z["scores"]; mask=z["eval_mask"]; trained=z["seed_mask"]
            assert np.array_equal(mask,~trained) and str(z["score_direction"])=="higher_is_honest"
            if row.study!="smoke":
                assert np.array_equal(users,z["user_ids"]) and np.array_equal(y,np.arange(len(y))>=honest)
            choices=[(f"K{k}",k) for k in st.cfg["budgets"]]+[(f"{v:.1%}",max(1,int(np.ceil(v*mask.sum())))) for v in st.cfg["fractions"]]
            m,b,l,curve=review(y[mask],scores[mask],choices,st.cfg["fpr_limits"])
            for k in (100,500,1000):
                v=next(x for x in b if x["budget"]==f"K{k}")
                if v["valid"]:
                    for name in ("recall","precision","f1"): m[f"{name}_at_{k}"]=v[name]
            err=max(abs(v-getattr(row,k)) for k,v in m.items())
            assert err<=1e-10
            tag={**identity,"eval_mask_hash":digest(mask)}
            checks.append({**tag,**m,"n_eval":mask.sum(),"max_error":err,"score_sha256":filehash(score_path)})
            if row.study!="core": continue
            budget.extend([{**tag,**v} for v in b]); fpr.extend([{**tag,**v} for v in l])
            dec=groups_auc(y[mask],scores[mask],active[mask])
            assert abs(sum(v["contribution"] for v in dec)-m["roc_auc"])<1e-10
            pairs.extend([{**tag,**v} for v in dec])
            for x,p,r in zip(*curve): curves.append({**identity,"recall_grid":x,"precision":p,"fpr_grid":x*.1,"tpr":r})
    assert st.runs.run_key.is_unique and len(checks)==len(list((st.measurements/"raw/scores").glob("*.npz")))
    mp=pd.DataFrame(checks).query("study=='core'")
    assert (mp.groupby(["scenario","repeat"])[["eval_mask_hash","graph_id","seed_set_id"]].nunique()==1).all().all()
    for name,rows in (("audit/measurement_integrity",integrity),("audit/reuse_plan",reuse),("audit/metric_recheck",checks),
                      ("audit/state_dimensions",dimensions),("summary/review_budget_metrics",budget),("summary/recall_at_fpr",fpr),
                      ("summary/vua_group_pair_auc",pairs),("summary/pr_roc_common_grid",curves)):
        st.table(name+".csv",rows)
    st.table("audit/measurement_dependency_map.csv",pd.DataFrame(reuse).groupby(["study","method","decision","code_hash"]).size().reset_index(name="records"))
    st.note("measurement_audit.md",f"Verified {len(integrity)} unique records, {len(checks)} available score archives and {len(mp)} core masks. Maximum independent metric discrepancy {max(v['max_error'] for v in checks):.3g}. No numerical measurement code change was required by the score audit. The second hash adds sampled-community generation to the base hash. GCN fixed epochs and SybilRank fixed steps are classified separately. Historical source and review attachments remain unavailable.")
