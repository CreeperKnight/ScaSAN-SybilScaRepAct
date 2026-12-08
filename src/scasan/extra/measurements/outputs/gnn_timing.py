"""Separate build, training and inference timings, validated against saved GCN logits."""
from dataclasses import asdict
from time import perf_counter
import json
import numpy as np
from scipy import sparse

from ..data import derive
from ..plan import scenes
from ..runner import Inputs,csvfile,key
from ..walks import totals


def run(args,config,man):
    inputs=Inputs(args.data,config)
    meta={k:man[k] for k in ("code_hash","config_hash","data_hash","git_commit")}
    rows=[]
    for idx,(scene,_) in enumerate(scenes(config,"graph-learning"),1):
        if args.limit_scenes and idx>args.limit_scenes: break
        ident=key([meta,asdict(scene),"gcn"])
        path=args.output/"raw"/"runs"/(ident+".json")
        if not path.exists(): continue
        record=json.loads(path.read_text())
        if record["status"]!="ok": continue
        raw,good,_,_,_=inputs.prepare(scene,args.output)
        rng=np.random.default_rng(derive(config["seed"],8,scene.repeat))
        bad=rng.choice(np.arange(raw.n_honest,raw.n_users),size=len(good),replace=False)
        start=perf_counter()
        design=np.log1p(np.column_stack((totals(raw.friendship),np.bincount(raw.creators,minlength=raw.n_users),
                                         totals(raw.mentions,0)))).astype(float)
        design=(design-design.mean(axis=0))/np.maximum(design.std(axis=0),1e-9)
        adj=raw.friendship+sparse.eye(raw.n_users,format="csr")
        norm=sparse.diags(1/np.sqrt(totals(adj)))
        adj=(norm@adj@norm).tocsr()
        first=adj@design
        labeled=adj[np.r_[good,bad]]
        y=np.r_[np.ones(len(good)),np.zeros(len(bad))]
        w1=rng.normal(0,.2,(3,16))
        w2=rng.normal(0,.2,16)
        ready=perf_counter()
        for _ in range(100):
            linear=first@w1
            pooled=labeled@np.maximum(linear,0)
            pred=1/(1+np.exp(-np.clip(pooled@w2,-35,35)))
            delta=(pred-y)/len(y)
            g2=pooled.T@delta
            g1=first.T@((labeled.T@delta)[:,None]*w2*(linear>0))
            w1-=.05*g1
            w2-=.05*g2
        trained=perf_counter()
        logits=(adj@np.maximum(first@w1,0))@w2
        finished=perf_counter()
        with np.load(args.output/record["scores_path"]) as z:
            diff=float(np.max(np.abs(z["scores"]-logits)))
        if diff>1e-11: raise ValueError("Instrumented GCN differs from recorded prediction")
        rows.append(dict(run_key=ident,scenario=scene.scenario,repeat=scene.repeat,hardware="CPU",epochs=100,
                         trainable_parameters=64,prepare_seconds=ready-start,train_seconds=trained-ready,
                         inference_seconds=finished-trained,logit_max_error=diff))
    csvfile(args.output/"summary/gnn_phase_timing.csv",rows)

