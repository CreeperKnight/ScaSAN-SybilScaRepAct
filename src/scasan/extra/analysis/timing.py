"""Pinned, sequential timing in separate Linux worker processes with warmups."""
import gc
import itertools
import json
import multiprocessing
import os
import platform
from pathlib import Path
import resource
from time import perf_counter
import traceback
import numpy as np
import pandas as pd
from scipy import sparse
from .accuracy import stationary
from .common import operator,limit_memory
from scasan.algorithms import SybilSocActOperator
from scasan.preprocess import preprocess_facebook,select_sybil_window,duplicate_sybil_region
from scasan.extra.measurements.data import attacked,derive,expand,graph_stats
from scasan.extra.measurements.walks import represent,totals,iterate
from scasan.extra.measurements.runner import array_bytes,jsonfile,key
from scasan.extra.measurements.metrics import ranking


def setup(rep,seeds,method,beta):
    if method!="legacy_san":
        return operator(rep,seeds,method,**({"beta":beta} if method=="agg_sra" else {}))
    g=rep.graph
    op=SybilSocActOperator(g,seeds,k=0)
    op.divisor=totals(g.friendship>0,0)+totals(g.mentions>0,0)+np.bincount(g.creators,weights=totals(g.follows>0,0),minlength=g.n_users)
    op.virtual_edges=0
    return op


def worker(path,cap,bundle,ident,steps,cpu):
    try:
        os.sched_setaffinity(0,{cpu}); limit_memory(cap)
        rss=int(Path("/proc/self/statm").read_text().split()[1])*os.sysconf("SC_PAGE_SIZE")
        begin=perf_counter(); parse=seed_time=expansion=0.
        if ident["track"]=="T5":
            a,g=preprocess_facebook("data/raw/facebook-links.txt.gz","data/raw/facebook-wall.txt.gz")
            _,g=duplicate_sybil_region(a,g,select_sybil_window(g))
            parsed=perf_counter(); parse=parsed-begin
            counts=np.bincount(g.creators,minlength=g.n_users)[:g.n_honest]
            seeds=np.sort(np.random.default_rng(derive(2025,2,0)).choice(np.flatnonzero(counts==9),10,False))
            g,_,_=attacked(g,3200,.00002,.27,[derive(2025,k,0) for k in (3,4,5)])
            built=perf_counter(); seed_time=built-parsed
            g=expand(g,ident["factor"],ident["mechanism"],2025)
            expansion=perf_counter()-built
        else: g,seeds=bundle
        method=ident["method"]; now=perf_counter()
        rep=represent(g,method=="agg_sra")
        prepared=perf_counter()
        op=setup(rep,seeds,method,ident["beta"])
        ready=perf_counter()
        if steps=="calibrate":
            ref,_,_=stationary(op); x=op.initial()
            for i in range(1,10001):
                x=op.step(x)
                err=np.linalg.norm(x-ref,1)
                if err<=.001: break
            assert err<=.001
            jsonfile(path,dict(steps=i,reference_l1=err,status="ok"));return
        if steps:
            x=op.initial()
            for i in range(steps):
                y=op.step(x)
                if i==steps-1: residual=np.linalg.norm(y-x)
                x=y
            iterations=steps
        else:
            x,trace=iterate(op,ident["epsilon"],10000)
            iterations=len(trace); residual=trace[-1][1]
            if residual>ident["epsilon"]: raise RuntimeError("nonconverged")
        done=perf_counter(); mask=~np.isin(np.arange(g.n_users),seeds)
        metrics,_=ranking(np.arange(g.n_users)>=g.n_honest,x[:g.n_users]/op.divisor,mask)
        end=perf_counter(); stats=graph_stats(rep)
        row=dict(**ident,**metrics,**stats,algorithm_state_dim=len(x),input_graph_nodes=g.n_users+g.n_activities,
            operator_nnz=sum(v.nnz for v in vars(op).values() if sparse.issparse(v)),virtual_nnz=op.virtual_edges,
            graph_bytes=array_bytes(rep),operator_bytes=array_bytes(op),start_rss_bytes=rss,
            peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,cpu=cpu,load_1m=os.getloadavg()[0],
            parse_duplicate_seconds=parse,seed_attack_seconds=seed_time,expansion_seconds=expansion,graph_build_seconds=prepared-now,
            operator_build_seconds=ready-prepared,propagation_seconds=done-ready,evaluation_seconds=end-done,
            prepared_to_metrics_seconds=end-now,raw_to_metrics_seconds=end-begin if ident["track"]=="T5" else None,
            iterations=iterations,residual_l2=residual,status="ok")
        jsonfile(path,row)
    except BaseException:
        jsonfile(path,dict(**ident,status="failed",error=traceback.format_exc()))


def timing(st):
    rng=np.random.default_rng(2025); cpu=min(os.sched_getaffinity(0)); ctx=multiprocessing.get_context("fork")
    mats=pd.read_csv(st.out/"summary/matched_accuracy_iterations.csv")
    jobs=[]; core=["raw_san","raw_vua","agg_sra"]; rows=[]; roots=st.out/"raw/timing_jobs"
    def group(track,methods,criteria,factor=1,mechanism="repeat_existing",users=0,beta=.04,epsilon=.001,reps=5):
        jobs.append((track,methods,criteria,factor,mechanism,users,beta,epsilon,reps))
    group("T1",["legacy_san",*core],["residual","matched"])
    group("T5",core,["residual"])
    for b,e in itertools.product((.3,.4),(.002,.001,.0005)): group("T2",["legacy_san","raw_san","agg_sra"],["residual"],beta=b,epsilon=e)
    for factor in (1,2,4,8):
        for mech in (("repeat_existing",) if factor==1 else ("repeat_existing","new_relations")):
            group("T3",core,["residual","matched"] if factor in (1,8) else ["residual"],factor,mech)
    for n in (5000,10000,20000,40000,63891): group("T4",core,["residual"],users=n,reps=3)
    for mech in ("repeat_existing","new_relations"): group("T5",core,["residual"],8,mech)
    env=dict(platform=platform.platform(),cpu=cpu,allowed=sorted(os.sched_getaffinity(0)),shared_host=True,
        os_cache="uncontrolled warm filesystem cache; new forked worker per measurement",cpu_model=next(x for x in Path("/proc/cpuinfo").read_text().splitlines() if x.startswith("model name")),
        ram=Path("/proc/meminfo").read_text().splitlines()[0],libraries=dict(np=np.__version__,pandas=pd.__version__),
        threads={v:os.getenv(v) for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS")})
    jsonfile(st.out/"audit/timing_environment.json",env)
    def invoke(ident,bundle,steps):
        token=key([st.task_hash,ident,steps]); path=roots/(token+".json")
        if not path.exists():
            process=ctx.Process(target=worker,args=(path,st.cfg["rss_gib"],bundle,ident,steps,cpu))
            process.start();process.join(st.cfg["timeout_seconds_per_job"])
            if process.is_alive(): process.kill();process.join()
            if not path.exists():jsonfile(path,dict(**ident,status="failed",error=f"worker exit {process.exitcode}"))
        row=json.loads(path.read_text());row["run_key"]=token
        return row
    for track,methods,criteria,factor,mech,users,b,e,reps in jobs:
        if track=="T5":bundle=None; gid="raw-gzip-D-0"
        else:
            g,seeds,meta,_=st.replay("D",m=factor,mechanism=mech,users=users if users!=63891 else 0)
            bundle=(g,seeds);gid=meta["graph_id"]
        cache={}
        base=dict(track=track,factor=factor,mechanism=mech,users=users,beta=b,epsilon=e,graph_id=gid)
        for repeat in range(-1,reps):
            for idx in rng.permutation(len(methods)*len(criteria)):
                method,criterion=list(itertools.product(methods,criteria))[idx]
                ident=dict(**base,method=method,criterion=criterion,repeat=repeat)
                steps=None
                if criterion=="matched":
                    if factor==1:
                        row=mats[(mats.scenario=="D")&(mats.method==("raw_san" if method=="legacy_san" else method))&(mats.epsilon==.001)].iloc[0]
                        steps=int(row.t)
                    else:
                        if method not in cache: cache[method]=invoke(dict(**base,method=method,criterion="reference",repeat=-1),bundle,"calibrate")
                        if cache[method]["status"]!="ok":
                            rows.append(dict(**ident,status="failed",error="reference failed"));continue
                        steps=cache[method]["steps"]
                row=invoke(ident,bundle,steps); rows.append(row)
        st.table("raw/timing.csv",rows)
        print("timing",track,factor,mech,users,b,e,flush=True)
        del bundle
        if track!="T5": del g
        gc.collect()
    df=pd.DataFrame(rows); good=df[(df.status=="ok")&(df.repeat>=0)]
    keys=["track","method","criterion","factor","mechanism","users","beta","epsilon"]
    times=["propagation_seconds","prepared_to_metrics_seconds","raw_to_metrics_seconds","peak_rss_bytes","iterations"]
    summary=good.groupby(keys)[times].agg(["median","min","max","count",lambda x:x.quantile(.75)-x.quantile(.25)])
    summary.columns=[a+"_"+("iqr" if b.startswith("<") else b) for a,b in summary.columns]
    frame=summary.reset_index(); st.table("summary/runtime_breakdown.csv",frame)
    for track,name in (("T3","scale_activity"),("T4","scale_users")):
        st.table("summary/"+name+".csv",frame[frame.track==track])
    keys.remove("method"); keys.append("repeat")
    match=good.merge(good[good.method=="agg_sra"],on=keys,suffixes=("","_agg"),validate="many_to_one")
    match["propagation_ratio"]=match.propagation_seconds/match.propagation_seconds_agg
    match["end_to_end_ratio"]=match.raw_to_metrics_seconds/match.raw_to_metrics_seconds_agg
    st.table("summary/timing_paired.csv",match[keys+["method","run_key","run_key_agg","propagation_ratio","end_to_end_ratio"]])

