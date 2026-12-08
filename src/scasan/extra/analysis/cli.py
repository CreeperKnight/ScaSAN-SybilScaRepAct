"""Dispatch and journal each independently replayable analysis stage."""
import argparse
import fcntl
import importlib
import json
import os
import platform
import shlex
import sys
import time
from pathlib import Path

import yaml
from ..tasks import ANALYSIS_GROUPS, ANALYSIS_TASKS
from .common import Study, CFG, filehash, jsonfile, key
from .lineage import signature

TASKS = [
    ("audit","audit"),("ledger","ledger"),("reference","validate"),("mechanism","grid"),
    ("accuracy","accuracy"),("mechanism","diagnostics"),("statistics","statistics"),
    ("timing","timing"),("extensions","stress"),("extensions","labels"),
    ("extensions","external"),("report","report"),
]


def main(argv=None):
    p = argparse.ArgumentParser(prog="scasan-extra")
    p.add_argument("stage", choices=(*ANALYSIS_GROUPS, *ANALYSIS_TASKS))
    p.add_argument("--measurements", type=Path, help="completed measurement run directory")
    p.add_argument("--source-root", type=Path, help="scasan source snapshot for the measurement audit")
    p.add_argument("--output",type=Path)
    p.add_argument("--resume",action="store_true",help="successful compatible stages are reused by default")
    p.add_argument("--force",action="store_true",help="rerun stage assembly; compatible measured records are retained")
    args=p.parse_args(argv)
    config = yaml.safe_load(CFG.read_text())
    measurements = args.measurements or Path(config["measurements"])
    output = args.output or Path(config["out"])
    if output.resolve().is_relative_to(measurements.resolve()):
        p.error("analysis requires an output directory outside the measurement results")
    if args.stage=="test-analysis":
        import subprocess
        result=subprocess.run([sys.executable,"-m","pytest","-o","addopts=","-q","tests/test_extra_analysis.py"],stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        path = output / "tests/smoke.log"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(result.stdout); print(result.stdout.decode(),end="")
        result.check_returncode()
        return
    if not all((measurements / name).is_file() for name in ("manifest.json", "raw/runs.csv")):
        p.error(f"missing measurement results in {measurements}. Run the measurement stages in extra/measurements.md first.")
    st=Study(output, measurements=measurements, source_root=args.source_root)
    stages = ANALYSIS_GROUPS[args.stage] if args.stage in ANALYSIS_GROUPS else [ANALYSIS_TASKS.index(args.stage)]
    with (st.out/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for i in stages:
            module,fn=TASKS[i]; mod=importlib.import_module("."+module,__package__)
            files=[Path(mod.__file__),Path(__file__).with_name("common.py")]
            st.task_hash=key([st.version,*[filehash(f) for f in files]])
            stamp=st.out/"audit/stages"/f"{ANALYSIS_TASKS[i]}.json"
            guard=st.out/"audit/stage_inputs"/f"{ANALYSIS_TASKS[i]}.json"
            sig=signature(st,i,module)
            if guard.exists() or not stamp.exists():
                if guard.exists() and json.loads(guard.read_text())["signature"]==sig and stamp.exists():
                    st.task_hash=json.loads(stamp.read_text())["fingerprint"]
                else: st.task_hash=key([st.task_hash,sig])
            if not args.force and i!=11 and stamp.exists() and json.loads(stamp.read_text())["fingerprint"]==st.task_hash: continue
            print(f"{ANALYSIS_TASKS[i]} {fn}",flush=True)
            start=time.time(); success=False
            try:
                getattr(mod,fn)(st); success=True
            except BaseException as e:
                jsonfile(st.out/"raw/failures"/f"stage-{i}-{int(start)}.json",{"stage":i,"error":repr(e)})
                raise
            finally:
                with (st.out/"commands.log").open("a") as f:
                    f.write(json.dumps(dict(command=shlex.join(["scasan-extra", *(sys.argv[1:] if argv is None else argv)]),start=start,elapsed=time.time()-start,
                                            stage=i,success=success,fingerprint=st.task_hash))+"\n")
            jsonfile(stamp,dict(stage=i,success=True,fingerprint=st.task_hash,elapsed=time.time()-start))
            jsonfile(guard,dict(signature=sig,fingerprint=st.task_hash))
            if i==11: mod.bundle(st)


if __name__=="__main__": main()
