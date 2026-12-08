"""Predeclared non-window Sybil sample on the same honest Facebook graph."""
from dataclasses import asdict
from pathlib import Path
import json
import numpy as np

from ..data import subset,copy_block,derive
from ..plan import Scene
from ..runner import Inputs,filehash,jsonfile,key,launch


class SampledInputs(Inputs):
    def base(self,scene,output):
        if self.honest is None:
            self.honest=subset(self.raw,np.arange(self.raw.n_honest))
        h=self.honest
        sample_seed=derive(self.config["seed"],29,scene.repeat)
        selected=np.sort(np.random.default_rng(sample_seed).choice(h.n_users,1000,replace=False))
        graph=copy_block(h,selected,sample_seed)
        jsonfile(output/"raw/blocks"/f"sampled-{scene.repeat}.json",
                 dict(user_ids=h.user_ids[selected].tolist(),selection_seed=sample_seed,graph_seed=sample_seed,
                      original_induced_edges=h.friendship[selected][:,selected].nnz//2,
                      repaired_internal_edges=graph.friendship[h.n_users:,h.n_users:].nnz//2))
        return graph


def run_community(args,config,man):
    inputs=SampledInputs(args.data,config)
    man={**man,"code_hash":key([man["code_hash"],filehash(Path(__file__))])}
    from ..cli import verified
    meta={k:man[k] for k in ("code_hash","config_hash","data_hash","git_commit")}
    cases=0
    for name,params in config["scenarios"].items():
        for r in range(config["core_repeats"]):
            cases+=1
            if args.limit_scenes and cases>args.limit_scenes: return
            scene=Scene("sampled_community",name,*params,repeat=r,strategy="sampled_users",block=r)
            methods=[m for m in ("raw_san","raw_vua","agg_vua","agg_sra","friendship") if
                     not verified(args.output,key([meta,asdict(scene),m]))]
            if not methods: continue
            bundle=inputs.prepare(scene,args.output)
            launch(args.output,scene,methods,config,man,bundle,args.workers)

