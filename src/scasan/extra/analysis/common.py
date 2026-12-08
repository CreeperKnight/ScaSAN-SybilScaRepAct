"""Shared deterministic graph replay, measurement references, and analysis artifacts."""
from pathlib import Path
import json
import os
import resource
from time import perf_counter

import numpy as np
import pandas as pd
import yaml

from scasan.extra.measurements.runner import Inputs, atomic, csvfile, filehash, jsonfile, key
from scasan.extra.measurements.plan import Scene
from scasan.extra.measurements.walks import SAN, SRA, represent

CFG = Path("configs/extra_analysis.yaml")


class Study:
    def __init__(self, output=None, *, measurements=None, source_root=None):
        self.cfg = yaml.safe_load(CFG.read_text())
        self.measurements = Path(measurements or self.cfg["measurements"])
        self.source_root = Path(source_root or "src/scasan")
        self.out = Path(output or self.cfg["out"])
        self.data = self.cfg["data"]
        self.out.mkdir(parents=True, exist_ok=True)
        if self.out.resolve().is_relative_to(self.measurements.resolve()):
            raise ValueError("analysis requires a separate directory")
        self.old = json.loads((self.measurements/"manifest.json").read_text())
        self.runs = pd.read_csv(self.measurements/"raw/runs.csv")
        self.core = self.runs[self.runs.study.eq("core")].copy()
        self._inputs = None
        self.version = key([self.old["code_hash"],self.old["data_hash"],filehash(CFG)])
        self.task_hash = self.version

    def replay(self, scenario, repeat=0, **scene_params):
        if self._inputs is None:
            self._inputs = Inputs(self.data,self.old["config"])
        scene = Scene("core", scenario, *self.old["config"]["scenarios"][scenario], repeat=repeat)
        from dataclasses import replace
        scene = replace(scene, **scene_params)
        raw,seeds,meta,_,ledger = self._inputs.prepare(scene,self.out)
        if not scene_params:
            record=self.core[(self.core.scenario==scenario)&(self.core.repeat==repeat)].iloc[0]
            if meta["graph_id"]!=record.graph_id or meta["seed_set_id"]!=record.seed_set_id:
                raise RuntimeError("measurement graph or seed replay failed")
        return raw,seeds,meta,ledger

    def table(self, name, rows):
        path=self.out/name
        if isinstance(rows,pd.DataFrame):
            atomic(path, lambda f: f.write(rows.to_csv(index=False).encode()))
        else:
            csvfile(path,rows)
        return path

    def note(self, name, body):
        atomic(self.out/"reports"/name, lambda f:f.write((body.strip()+"\n").encode()))

    def record(self, task, identity, fn):
        run_key=key([self.task_hash,self.version,task,identity])
        path=self.out/"raw/runs"/(run_key+".json")
        if path.exists():
            row=json.loads(path.read_text())
            if row.get("status")=="ok": return row
        start=perf_counter()
        try:
            data=fn()
            row={**identity,**data,"status":"ok"}
        except Exception as err:
            row={**identity,"status":"failed","error":repr(err)}
            jsonfile(self.out/"raw/failures"/f"{run_key}-{os.getpid()}.json",row)
            raise
        finally:
            if "row" in locals():
                row.update(run_key=run_key,task_id=task,code_hash=self.task_hash,config_hash=self.version,
                           data_hash=self.old["data_hash"],elapsed_seconds=perf_counter()-start)
                jsonfile(path,row)
        return row


def operator(rep, seeds, method, k=0, **params):
    if "sra" in method:
        return SRA(rep,seeds,**params)
    mode="vua" if "vua" in method else ("vau" if "vau" in method else "none")
    return SAN(rep,seeds,k=k,weighted=method.endswith("weighted"),virtual=mode,**params)


def limit_memory(gib):
    # Address-space limit for the single-thread CPU workers.
    cap=int(gib*2**30)
    _,hard=resource.getrlimit(resource.RLIMIT_AS)
    resource.setrlimit(resource.RLIMIT_AS,(min(cap,hard) if hard>0 else cap,hard))

