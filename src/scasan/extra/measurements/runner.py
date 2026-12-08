"""Replayable, process-isolated measurements on the prepared Facebook event graph."""
import csv
import hashlib
import json
import multiprocessing as mp
import os
import platform
import resource
import sys
import tempfile
import time
import traceback
from dataclasses import asdict
from pathlib import Path

import numpy as np
import scipy
import yaml
from scipy import sparse

from scasan.algorithms import SybilSocActOperator
from scasan.graph import ActivityGraph, ScaSANGraph
from scasan.metrics import auc_from_scores
from scasan.preprocess import select_sybil_window
from .baselines import FriendshipWalk, train_gcn
from .data import (aggregate_likes, attacked, blocks, copy_block, derive, digest, expand,
                            graph_stats, subset, volumes)
from .metrics import ranking
from .walks import SAN, SRA, iterate, represent, totals
from scasan.synthetic import toy_graphs


def plain(obj):
    if isinstance(obj,np.generic): return obj.item()
    if isinstance(obj,Path): return str(obj)
    raise TypeError(type(obj).__name__)


def key(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,default=plain).encode()).hexdigest()


def atomic(path, writer):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as out:
        temp=Path(out.name)
        try:
            writer(out)
            out.flush()
            os.fsync(out.fileno())
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    os.replace(temp,path)


def jsonfile(path,value):
    atomic(path,lambda f:f.write(json.dumps(value,default=plain,indent=2,allow_nan=False).encode()))


def csvfile(path,rows):
    import io
    if not rows: return
    out=io.StringIO()
    writer=csv.DictWriter(out,fieldnames=sorted(set().union(*(r.keys() for r in rows))))
    writer.writeheader()
    writer.writerows(rows)
    atomic(path,lambda f:f.write(out.getvalue().encode()))


def arrays(path,**values):
    atomic(path,lambda f:np.savez_compressed(f,**values))


def filehash(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for chunk in iter(lambda:f.read(2**20),b""): h.update(chunk)
    return h.hexdigest()


def manifest(config,data):
    from threadpoolctl import threadpool_info
    package = Path(__file__).resolve().parent
    root = package.parents[1]
    files = [*root.glob("*.py"), *package.glob("*.py"), package.parent / "tasks.py"]
    paths = sorted(Path(data).glob("*.np*"))
    checksums = {p.name: filehash(p) for p in paths}
    source = {str(p.relative_to(root)): filehash(p) for p in files
              if p.parent == root or p.stem not in {"report", "checks", "cli", "external", "cold_worker"}}
    return dict(config=config,config_hash=key(config),data_hash=key(checksums),input_files=checksums,
                code_hash=key(source),source_files=source,git_commit=None,
                os=platform.platform(),cpu=next((s.split(":",1)[-1].strip() for s in Path("/proc/cpuinfo").read_text().splitlines() if s.startswith("model name")),"unknown"),
                memory=Path("/proc/meminfo").read_text().splitlines()[0],
                python=sys.version,numpy=np.__version__,scipy=scipy.__version__,blas=threadpool_info(),
                threads={v:os.environ.get(v) for v in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS")},
                data=str(data))


def array_bytes(obj):
    seen={}
    def visit(x):
        if isinstance(x,np.ndarray):
            while isinstance(x.base,np.ndarray): x=x.base
            seen[id(x)]=x.nbytes
        elif sparse.issparse(x):
            for a in (x.data,x.indices,x.indptr): visit(a)
        elif hasattr(x,"__dict__"):
            for a in vars(x).values(): visit(a)
    visit(obj)
    return sum(seen.values())


class Inputs:
    def __init__(self, data, config, toy=False):
        self.config=config
        self.raw=toy_graphs()[1] if toy else ActivityGraph.load(data)
        self.data=Path(data)
        self.honest=None
        self.windows=None
        self.toy=toy
        self.natural=None

    def base(self,scene,output):
        if not (scene.block or scene.users or scene.study=="blocks"):
            return self.raw
        if self.honest is None:
            self.honest=subset(self.raw,np.arange(self.raw.n_honest))
            original=np.load(self.data/"sybil_window.npy")
            self.windows=blocks(self.honest,original,self.config["seed"],self.config["extra_blocks"])
        honest=self.honest
        if scene.users:
            selected=np.sort(np.random.default_rng(self.config["seed"]).permutation(honest.n_users)[:scene.users])
            honest=subset(honest,selected,repair=True,rng=np.random.default_rng(self.config["seed"]))
            window=select_sybil_window(honest,round(honest.n_users*1000/self.raw.n_honest))
        else:
            window=self.windows[scene.block]
        seed=self.config["seed"] if not scene.block else derive(self.config["seed"],1,scene.block)
        ids=honest.user_ids[window]
        jsonfile(output/"raw"/"blocks"/f"{scene.users}_{scene.block}.json",
                 dict(user_ids=ids.tolist(),start=int(window[0]),width=window.size,hash=digest(ids),block_seed=seed,
                      activity_mean=float(np.isin(honest.creators,window).sum()/window.size),
                      induced_friend_edges=honest.friendship[window][:,window].nnz//2))
        return copy_block(honest,window,seed)

    def prepare(self,scene,output):
        base=self.base(scene,output)
        c=self.config
        seed_index=0 if scene.variation=="events_only" else scene.repeat
        event_index=0 if scene.variation=="seeds_only" else scene.repeat
        selection=derive(c["seed"],2,seed_index)
        streams=[derive(c["seed"],s,event_index) for s in (3,4,5)]
        counts=np.bincount(base.creators,minlength=base.n_users)[:base.n_honest]
        valid=np.flatnonzero(counts>0)
        n=1 if self.toy else c["seed_count"]
        distance=np.abs(counts[valid]-c["target_activity_count"])
        limit=np.partition(distance,n-1)[n-1]
        seeds=np.sort(np.random.default_rng(selection).choice(valid[distance<=limit],n,replace=False))
        if self.toy: seeds=np.array([2])
        natural=None
        if scene.protocol=="full_relations":
            if self.natural is None:
                graph=ScaSANGraph.load(self.data)
                self.natural=graph.like_created,graph.like_forwarded
            natural=self.natural
        started=time.perf_counter()
        if self.toy:
            raw,ledger,v=base,{},volumes(base)
        else:
            raw,ledger,v=attacked(base,round(scene.vfa*(base.n_users-base.n_honest)/1000),
                                 scene.xi,scene.zeta,streams,uniform=scene.strategy=="uniform",natural_likes=natural)
        attack_time=time.perf_counter()-started
        graph_id=key(dict(users=digest(raw.user_ids),base_creators=digest(base.creators),block=scene.block,
                          ledger={k:digest(v) for k,v in ledger.items()},protocol=scene.protocol,
                          mechanism=scene.mechanism,m=scene.m,expansion_seed=c["seed"],source=str(self.data)))
        ledger_path=output/"raw"/"events"/(graph_id+".npz")
        if ledger and not ledger_path.exists(): arrays(ledger_path,**ledger)
        before=time.perf_counter()
        raw=expand(raw,scene.m,scene.mechanism,c["seed"])
        build=time.perf_counter()-before
        vh,vs,vi,vo=volumes(raw)
        if natural is not None:
            vh,vs=v[:2]
            vi+=ledger["incoming_like"].shape[1]
            vo+=ledger["outgoing_like"].shape[1]
        meta=dict(graph_id=graph_id,seed_set_id=digest(seeds),seed_selection_seed=selection,
                  friend_attack_seed=streams[0],incoming_attack_seed=streams[1],outgoing_attack_seed=streams[2],
                  v_hh=vh,v_ss=vs,v_iaa=vi,v_oaa=vo,xi_actual=vi/vh if vh else None,
                  zeta_actual=vo/vs if vs else None,attack_seconds=attack_time,event_expansion_seconds=build,
                  seed_count=seeds.size,seed_activity_count=int(np.isin(raw.creators,seeds).sum()))
        return raw,seeds,meta,natural,ledger


def measure(folder,run_key,scene,method,c,bundle,metadata):
    start=time.perf_counter()
    initial_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    raw,seeds,graph_meta,natural,ledger=bundle
    rep=represent(raw,method.startswith("agg_"))
    if natural is not None and method.startswith("agg_"):
        rep.likes=aggregate_likes(rep,natural,ledger)
    graph_build=time.perf_counter()-start
    g=rep.graph
    labels=np.arange(g.n_users)>=g.n_honest
    mask=np.ones(g.n_users,dtype=bool)
    mask[seeds]=False
    seed_mask=~mask.copy()
    build_start=time.perf_counter()
    component=method.partition(".")[-1] or "all"
    norm=scene.norm
    maximum=c["maximum"]
    epsilon=scene.epsilon
    fixed=False
    if "sra" in method:
        op=SRA(rep,seeds,alpha=c["alpha"],beta=scene.beta,gamma=c["gamma"],lambda1=c["lambda1"],lambda2=c["lambda2"],component=component)
    elif method=="legacy_san":
        op=SybilSocActOperator(g,seeds,k=scene.k)
        op.divisor=totals(g.friendship>0,0)+totals(g.mentions>0,0)+np.bincount(
            g.creators,weights=totals(g.follows>0,0),minlength=g.n_users)
        op.virtual_edges=0
    elif method.startswith(("agg_","raw_")):
        virtual="vua" if "vua" in method else ("vau" if "vau" in method else "none")
        op=SAN(rep,seeds,virtual=virtual,weighted="weighted" in method,k=scene.k,
               jump=c["jump"],activity_steps=c["activity_steps"])
    else:
        op=FriendshipWalk(g,seeds,method)
        if method=="sybilrank":
            maximum=int(np.ceil(np.log2(g.n_users)))
            epsilon=np.finfo(float).tiny
            fixed=True
    rng=np.random.default_rng(derive(c["seed"],8,scene.repeat))
    if method in {"gcn","balanced_scar"}:
        bad=rng.choice(np.flatnonzero(labels),size=len(seeds),replace=False)
        mask[bad]=False
        seed_mask[bad]=True
        if method=="balanced_scar": op.seed[bad]=-.4
    op_build=time.perf_counter()-build_start
    prop_start=time.perf_counter()
    if method=="gcn":
        scores=train_gcn(g,seeds,bad,rng)
        state=None
        trace=[]
        converged=None
        reason="fixed_100_training_epochs"
    else:
        state,trace=iterate(op,epsilon,maximum,norm)
        scores=state[:g.n_users]/op.divisor
        converged=None if fixed else trace[-1][1]<=epsilon
        reason="fixed_log2_rounds" if fixed else ("residual" if converged else "max_iterations")
    prop=time.perf_counter()-prop_start
    evalu=time.perf_counter()
    metrics,curve=ranking(labels,scores,mask)
    eval_time=time.perf_counter()-evalu
    path=folder/"raw"/"scores"/(run_key+".npz")
    save=scene.study in {"core","smoke","reference","gnn"}
    if save:
        extra={"state":state} if scene.study=="reference" else {}
        arrays(path,user_ids=g.user_ids,labels=labels,scores=scores,seed_mask=seed_mask,eval_mask=mask,
               score_direction="higher_is_honest",**extra)
    if scene.study=="core" and scene.repeat==0 or scene.study=="smoke":
        arrays(folder/"raw"/"pr"/(run_key+".npz"),**curve)
    if trace: arrays(folder/"raw"/"trace"/(run_key+".npz"),trace=np.asarray(trace))
    stats=graph_stats(rep)
    op_nnz=sum(v.nnz for v in vars(op).values() if sparse.issparse(v))
    row={**metadata,**asdict(scene),**graph_meta,**stats,**metrics,"run_key":run_key,"method":method,
         "status":"nonconverged" if converged is False else "ok","stop_reason":reason,"converged":converged,
         "iterations":len(trace) if trace else None,"final_residual":trace[-1][1] if trace else None,
         "virtual_edges_logical":op.virtual_edges,"operator_nnz":op_nnz,"operator_bytes":array_bytes(op),
         "graph_bytes":array_bytes(rep),"start_peak_rss_bytes":initial_rss,"graph_build_seconds":graph_build,
         "operator_build_seconds":op_build,"propagation_seconds":prop,"evaluation_seconds":eval_time,
         "prepared_events_to_score_seconds":graph_build+op_build+prop+eval_time,
         "peak_rss_bytes":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,"legacy_auc_all":auc_from_scores(scores,g.n_honest),
         "eval_scope":"unknown_only","label_track":"balanced" if method in {"gcn","balanced_scar"} else "honest_only",
         "scores_path":str(path.relative_to(folder)) if save else None,"alpha":c["alpha"],"gamma":c["gamma"],
         "lambda1":c["lambda1"],"lambda2":c["lambda2"],"jump":c["jump"],"activity_steps":c["activity_steps"],
         "sample_unit":"graph_seed_pair","dataset":"paper_toy" if scene.study=="smoke" else "facebook_wosn_2009"}
    if state is not None and method not in {"balanced_scar","sybilscar_c"}:
        row.update(honest_user_mass=float(state[:g.n_honest].sum()),sybil_user_mass=float(state[g.n_honest:g.n_users].sum()))
        if len(state)>g.n_users:
            row["sybil_activity_mass"]=float(state[g.n_users:][g.creators>=g.n_honest].sum())
            row["honest_activity_mass"]=float(state[g.n_users:][g.creators<g.n_honest].sum())
    jsonfile(folder/"raw"/"runs"/(run_key+".json"),row)


def launch(folder,scene,methods,c,man,bundle,workers):
    from concurrent.futures import ThreadPoolExecutor
    # Fork only from the single-threaded scheduler. Each child measures one method.
    import psutil
    meta={k:man[k] for k in ("code_hash","config_hash","data_hash","git_commit")}
    tasks=[]
    run_dir=folder/"raw"/"runs"
    order=np.random.default_rng(derive(c["seed"],17,scene.repeat+scene.timing)).permutation(methods)
    for method in order.tolist():
        ident=key([meta,asdict(scene),method])
        dest=run_dir/(ident+".json")
        if dest.exists():
            if json.loads(dest.read_text()).get("status") in {"ok","nonconverged"}: continue
            archive=folder/"raw"/"failed_attempts"/(ident+f"-{time.time_ns()}.json")
            archive.parent.mkdir(parents=True,exist_ok=True)
            os.replace(dest,archive)
        tasks.append((method,ident))
    if not tasks: return
    def child(method,ident):
        try: measure(folder,ident,scene,method,c,bundle,meta)
        except Exception:
            jsonfile(run_dir/(ident+".json"),{**meta,**asdict(scene),"run_key":ident,"method":method,
                     "status":"failed","error_message":traceback.format_exc()})
    ctx=mp.get_context("fork")
    active=[]
    while active or tasks:
        while tasks and len(active)<workers:
            method,ident=tasks.pop(0)
            proc=ctx.Process(target=child,args=(method,ident))
            proc.start()
            active.append((proc,method,ident,time.monotonic()))
        for item in active.copy():
            proc,method,ident,started=item
            status=None
            if proc.is_alive():
                try: rss=psutil.Process(proc.pid).memory_info().rss
                except psutil.NoSuchProcess: rss=0
                if rss>c["max_rss_gib"]*2**30: status="oom_limit"
                elif time.monotonic()-started>c["timeout_seconds"]: status="timeout"
                else: continue
                proc.kill()
            proc.join()
            dest=run_dir/(ident+".json")
            if status or not dest.exists():
                jsonfile(dest,{**meta,**asdict(scene),"method":method,"run_key":ident,
                               "status":status or "failed","error_message":f"exit {proc.exitcode}"})
            active.remove(item)
        if active: time.sleep(.04)

