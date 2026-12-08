"""Fresh-process raw-file to score benchmark; invoked by the measurement runner."""
import argparse
import json
from pathlib import Path
import resource
from time import perf_counter

import numpy as np

from scasan.preprocess import preprocess_facebook,select_sybil_window,duplicate_sybil_region
from scasan.extra.measurements.data import attacked,derive
from scasan.extra.measurements.metrics import ranking
from scasan.extra.measurements.runner import jsonfile
from scasan.extra.measurements.walks import represent,SAN,SRA,iterate


def main():
    p=argparse.ArgumentParser()
    p.add_argument("method")
    p.add_argument("repeat",type=int)
    p.add_argument("out",type=Path)
    p.add_argument("config",type=Path)
    p.add_argument("raw",type=Path)
    a=p.parse_args()
    import yaml
    c=yaml.safe_load(a.config.read_text())
    start=perf_counter()
    honest,act=preprocess_facebook(a.raw/"facebook-links.txt.gz",a.raw/"facebook-wall.txt.gz",rng_seed=c["seed"])
    users=select_sybil_window(act,1000)
    _,raw=duplicate_sybil_region(honest,act,users,rng_seed=c["seed"])
    parsed=perf_counter()
    counts=np.bincount(raw.creators,minlength=raw.n_users)[:raw.n_honest]
    candidates=np.flatnonzero(counts==c["target_activity_count"])
    seeds=np.sort(np.random.default_rng(derive(c["seed"],2,0)).choice(candidates,c["seed_count"],replace=False))
    g,_,_=attacked(raw,*c["scenarios"]["D"],[derive(c["seed"],s,0) for s in (3,4,5)])
    built=perf_counter()
    r=represent(g,a.method.startswith("agg"))
    op=(SRA(r,seeds,**{k:c[k] for k in ("alpha","beta","gamma","lambda1","lambda2")}) if a.method=="agg_sra"
        else SAN(r,seeds,virtual="vua" if "vua" in a.method else "none",jump=c["jump"]))
    ready=perf_counter()
    state,tr=iterate(op,c["epsilon"],c["maximum"])
    scored=perf_counter()
    mask=np.ones(g.n_users,bool); mask[seeds]=False
    metrics,_=ranking(np.arange(g.n_users)>=g.n_honest,state[:g.n_users]/op.divisor,mask)
    end=perf_counter()
    jsonfile(a.out,dict(method=a.method,timing_repeat=a.repeat,status="ok" if tr[-1][1]<=c["epsilon"] else "nonconverged",
                        raw_to_metrics_seconds=end-start,raw_parse_transform_duplicate_seconds=parsed-start,
                        attack_and_seed_seconds=built-parsed,representation_and_operator_seconds=ready-built,
                        propagation_seconds=scored-ready,evaluation_seconds=end-scored,peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                        iterations=len(tr),**metrics))


if __name__=="__main__": main()

