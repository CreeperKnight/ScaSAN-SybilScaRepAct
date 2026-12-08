"""Build local and distributable evidence bundles without individual records."""
import io
import json
import os
import platform
from pathlib import Path
import shutil
import subprocess
import sys
import time
import zipfile
import numpy as np
import pandas as pd
import scipy
import sklearn
import yaml
from ..tasks import ANALYSIS_TASKS, MEASUREMENT_TASKS
from .common import CFG
from .figures import figures
from .writeups import writeups
from scasan.extra.measurements.runner import filehash,key,jsonfile,atomic


def inventory(st):
    old=pd.read_csv(st.out/"audit/measurement_file_inventory.csv",keep_default_na=False)
    before=set(old.path); now={str(p.relative_to(st.measurements)) for p in st.measurements.rglob("*") if p.is_file()}
    if before!=now:raise ValueError("measurement file list changed")
    for row in old.itertuples():
        if filehash(st.measurements/row.path)!=row.sha256:raise ValueError("measurement changed: "+row.path)
    hashes={}
    for folder,suffixes in [("src",(".py",)),("tests",(".py",)),("scripts",(".py",".sh")),("configs",(".yaml",))]:
        for p in sorted(Path(folder).rglob("*")):
            if p.suffix in suffixes:hashes[str(p)]=filehash(p)
    for p in ["pyproject.toml","requirements.txt","README.md","extra/README.md","extra/measurements.md","src/scasan/extra/figures.py"]:
        hashes[p]=filehash(Path(p))
    for fname in hashes:
        dst=st.out/"source_snapshot"/fname;dst.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(fname,dst)
    jsonfile(st.out/"source_snapshot/checksums.json",hashes)
    return hashes,len(old)


def runs(st):
    stages={i:json.loads((st.out/"audit/stages"/f"{ANALYSIS_TASKS[i]}.json").read_text()) for i in range(11)}
    measurements=st.runs.copy();measurements["origin"]="measurement_verified";measurements["parent_run_key"]=measurements.run_key;measurements["task_id"]="score-audit"
    tables=[measurements]; lookup=st.core.drop_duplicates(["scenario","repeat"])[["scenario","repeat","graph_id","seed_set_id"]]
    for task,table in [(3,"vua_k_repeats"),(4,"stationary_accuracy"),(7,"raw/timing"),(8,"incoming_stress"),
                       (8,"attack_type_isolation"),(9,"label_budget_comparison"),(10,"external_dataset_metrics")]:
        path=st.out/((table if table.startswith("raw/") else "summary/"+table)+".csv")
        frame=pd.read_csv(path)
        if table=="vua_k_repeats":frame=frame[frame.origin=="analysis_measured"].copy()
        elif table=="label_budget_comparison":frame=frame[frame.origin=="analysis"].copy()
        elif table=="stationary_accuracy":
            # Multiple thresholds summarize one shared strict trace.
            cols=["scenario","method","repeat","graph_id","seed_set_id","reference_iterations","tighten_reference_l1"]
            frame=frame[cols].drop_duplicates().reset_index(drop=True)
            frame["trace_path"]="raw/convergence_trace/"+frame.scenario+"_"+frame.method+".csv"
            final=pd.DataFrame([pd.read_csv(st.out/path).iloc[-1].to_dict() for path in frame.trace_path])
            frame=frame.join(final.rename(columns={"auc":"roc_auc","t":"iterations"}))
            assert (frame.iterations==frame.reference_iterations).all()
        if "study" not in frame:frame["study"]=table
        frame["task_id"]=ANALYSIS_TASKS[task];frame["source_table"]=str(path.relative_to(st.out));frame["code_hash"]=stages[task]["fingerprint"]
        if "origin" not in frame:frame["origin"]="analysis_measured"
        if table=="external_dataset_metrics":frame.loc[frame.dataset.eq("MGTAB"),"origin"]="measurement_external_verified"
        if "status" not in frame:frame["status"]="ok"
        if "converged" in frame:frame.loc[frame.converged.eq(False),"status"]="nonconverged"
        if "run_key" not in frame:
            identity=["study","method","scenario","repeat","graph_id","dataset","graph","strategy","xi","track","type","protocol"]
            frame["run_key"]=[key([stages[task]["fingerprint"],table,*[str(row[k]) for k in identity if k in row]]) for _,row in frame.iterrows()]
        frame["config_hash"]=st.version
        if table=="external_dataset_metrics":
            sources=pd.read_csv(st.out/"audit/dataset_schema_coverage.csv").set_index("dataset").sha256
            frame["data_hash"]=frame.dataset.map(sources)
        else:
            frame["dataset"]="facebook_wosn_2009";frame["data_hash"]=st.old["data_hash"]
            if "protocol" not in frame:frame["protocol"]="shared_relations"
            if "label_track" not in frame:
                frame["label_track"]=np.where(frame.track=="B20","balanced","honest_only") if table=="label_budget_comparison" else "honest_only"
            frame["eval_scope"]="unknown_only"
        if table=="vua_k_repeats":
            index=pd.read_csv(st.out/"audit/grid_score_index.csv").set_index("run_key")
            frame["scores_path"]=frame.run_key.map(index.path)
        if table=="label_budget_comparison":
            frame["scores_path"]=[f"private/label_scores/{r.scenario}_{r.repeat}_dual.npz" if r.method=="sra_dual_seed_same_operator" else
                                  f"private/label_scores/{r.scenario}_{r.repeat}_{r.track}_belief.npz" for r in frame.itertuples()]
        tables.append(frame)
    combined=pd.concat(tables,ignore_index=True)
    if combined.run_key.isna().any() or combined.run_key.duplicated().any():raise ValueError("registry keys must be unique")
    st.table("raw/runs.csv",combined)
    return combined


def report(st):
    from .grid_scores import save
    save(st)
    release=Path("data/extra_external/cresci-2015.csv.tar.gz")
    if release.exists() and not (st.out/"audit/cresci_source_field_check.csv").is_file():
        import tarfile
        from .external_data import chunks
        coverage=[]
        with tarfile.open(release) as archive:
            for entry in archive:
                if not entry.name.endswith(".zip"):continue
                total=positive=unusual=missing=0
                with zipfile.ZipFile(io.BytesIO(archive.extractfile(entry).read())) as part:
                    for df in chunks(part,"tweets",["retweeted_status_id"]):
                        column=df.retweeted_status_id.str.strip(); numeric=pd.to_numeric(column,errors="coerce")
                        total+=len(column);positive+=(numeric>0).sum();unusual+=((numeric>0)&~column.str.isdigit()).sum()
                        missing+=(numeric.isna()|numeric.eq(0)).sum()
                coverage.append(dict(partition=entry.name,rows=total,positive_numeric_source=positive,positive_noninteger_format=unusual,missing_or_zero=missing))
        st.table("audit/cresci_source_field_check.csv",coverage)
    hashes,n=inventory(st);allruns=runs(st);stats=writeups(st);figures(st)
    measured=pd.read_csv(st.out/"raw/timing.csv")
    paired=measured[(measured.track=="T1")&(measured.status=="ok")&(measured.repeat>=0)]
    references=pd.read_csv(st.out/"summary/matched_accuracy_iterations.csv")
    refs=references[(references.scenario=="D")&(references.epsilon==.001)].set_index("method")
    checks=[]
    for row in paired[paired.criterion=="matched"].itertuples():
        ref=refs.loc["raw_san" if row.method=="legacy_san" else row.method]
        error=abs(row.roc_auc-ref.auc)
        checks.append(dict(method=row.method,repeat=row.repeat,iterations=row.iterations,calibrated_iterations=ref.t,
                           reference_l1=ref.reference_l1,auc_difference=error,ap_difference=abs(row.ap-ref.ap)))
        assert row.iterations==ref.t and ref.reference_l1<=.001 and error<=1e-9
    st.table("audit/timing_accuracy_check.csv",checks)
    from .cli import TASKS
    from .lineage import signature
    for i,(module,_) in enumerate(TASKS[:11]):
        guard=st.out/"audit/stage_inputs"/f"{ANALYSIS_TASKS[i]}.json"
        sig=signature(st,i,module)
        if guard.exists() and json.loads(guard.read_text())["signature"]!=sig:raise ValueError(f"rerun {ANALYSIS_TASKS[i]}: input fingerprint changed")
        stamp=json.loads((st.out/"audit/stages"/f"{ANALYSIS_TASKS[i]}.json").read_text())
        jsonfile(guard,dict(signature=sig,fingerprint=stamp["fingerprint"]))
    # Include the extra source aggregates used for the evidence, without private records.
    for f in ("legacy_reproduction","block_summary","gnn_phase_timing","component_ablation","vua_validation","mapping_audit",
              "ablation_main","block_variance","joint_attack_grid","scale_activity_summary","active_vs_inactive","convergence_validation","stationary_reference","summary"):
        p=st.out/"measurement_references/summary"/(f+".csv");p.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(st.measurements/"summary"/(f+".csv"),p)
    shutil.copyfile(st.out/"reports/runtime.md",st.out/"reports/runtime_fairness.md")
    if (st.out/"audit/public_repository.json").exists():
        public=json.loads((st.out/"audit/public_repository.json").read_text())
        diff=pd.read_csv(st.out/"audit/public_upstream_comparison.csv")
        changed=", ".join(diff.loc[diff.status=="different","path"])
        st.note("public_repository_comparison.md",f"Public HEAD {public['head']}. Of the {sum(diff.upstream_sha256.notna())} tracked files, {sum(diff.status=='equal')} match byte for byte. Changed common files: {changed}. Local additions include the measurement and analysis experiment drivers, tests and configs. The public tree has {len(public['history'])} reachable commits and the tags {', '.join(public['tags'])}. No public commit is identified as the submitted experiment version. See audit/public_upstream_comparison.csv and audit/public_repository.json.")
    st.note("reproducibility.md","""# Reproducing the measurements

Run from the source tree with the measurement directory and processed Facebook input paths in configs/extra_analysis.yaml. Activate a Python environment with the recorded NumPy, SciPy, scikit-learn, pandas, Matplotlib, PyYAML and pytest versions. The script accepts PYTHON_BIN.

    ./scripts/extra_experiments.sh score-audit
    ./scripts/extra_experiments.sh test-analysis
    ./scripts/extra_experiments.sh analysis-core
    ./scripts/extra_experiments.sh timing
    ./scripts/extra_experiments.sh analysis-extensions
    ./scripts/extra_experiments.sh report

Run individual tasks by the names listed in extra/README.md. Compatible successful stages resume automatically. A fresh independent output can be selected via --output. A changed input should use a fresh directory. Actual timings and executable commands are recorded in commands.log and task_status.csv. Measurement identities resolve against the relative raw/scores and raw/runs paths in the measurement directory. Locally generated individual data are in private/ and raw/events/. Public evidence includes source and aggregate data, plus hashes of withheld records.""")
    resolved={**st.cfg,"out":str(st.out),"measurements":str(st.measurements),"source_root":str(st.source_root),"measurement_defaults":st.old["config"]};(st.out/"config_resolved.yaml").write_text(yaml.safe_dump(resolved,sort_keys=False))
    env=dict(python=sys.version,interpreter=sys.executable,platform=platform.platform(),versions={"numpy":np.__version__,"scipy":scipy.__version__,"sklearn":sklearn.__version__,"pandas":pd.__version__})
    (st.out/"environment.txt").write_text(json.dumps(env,indent=2)+"\n"+(st.out/"audit/timing_environment.json").read_text())
    old_status=pd.read_csv(st.measurements/"task_status.csv"); states=[]
    archived_names = {f"E{i:02}": name for i, name in enumerate(MEASUREMENT_TASKS)}
    for v in old_status.itertuples():
        name = archived_names.get(v.task_id, v.task_id)
        status="partial" if name in ("paper-reproduction","account-labels") else "reused_verified"
        states.append(dict(task_id=name,status=status,runtime_seconds=None,detail="Tasks can reuse method runs from the same measurement set."))
    detail=["Original commit, measurement ZIP and submission attachments unavailable; unpacked artifacts verified.",
            "Both stored graphs rebuilt from gzip; historical count differences unresolved.",
            "Independent sparse and optimized SAN/VUA/VAU checks on both toy graphs, random, medium and full D.",
            "390 parameter cells; includes verified measurement cells and newly measured missing pairs.",
            "15 model-specific strict traces and 15 graph/seed assumption audits.",
            "Tied budgets, PR, group-pair AUC and reconstructed ranking-tail features.",
            "14 methods, 3 scenarios, 5 paired draws. Inference conditional on one network.",
            "T1–T5 timings; warmups stored separately. The timing tables record which measurements were reused.",
            "Stress grid, predeclared relation-type comparisons, heterogeneity and sampled endpoints. Exact causal attribution unavailable.",
            "Matched H10/B20 training/test masks, belief and dual-seed measurements. No specialist GNN evaluated.",
            stats["external"],"Aggregate benchmark tables, figures and run metadata generated."]
    for i,message in enumerate(detail):
        p=st.out/"audit/stages"/f"{ANALYSIS_TASKS[i]}.json"
        seconds=json.loads(p.read_text())["elapsed"] if i<11 else None
        partial=i in (0,1,10)
        if i==7 and (allruns[allruns.task_id=="timing"].status!="ok").any():partial=True
        if i==9 and (allruns[allruns.task_id=="label-budgets"].status!="ok").any():partial=True
        states.append(dict(task_id=ANALYSIS_TASKS[i],status="partial" if partial else ("validated" if i in (2,4,6) else "measured"),
            runtime_seconds=seconds,detail=message,command=f"./scripts/extra_experiments.sh {ANALYSIS_TASKS[i]}"))
    st.table("task_status.csv",states)
    launches=pd.DataFrame(states).loc[lambda f:f.task_id.isin(ANALYSIS_TASKS),["task_id","command","runtime_seconds"]].copy()
    launches["basis"]="successful invocation on this host; compatible cached records can shorten replay"
    measurements=pd.read_csv(st.out/"raw/timing.csv")
    serial_cost=measurements.raw_to_metrics_seconds.fillna(measurements.prepared_to_metrics_seconds).sum()
    launches.loc[launches.task_id=="timing","basis"]=f"resumed after interruption; total measured timed work across warmups and repeats {serial_cost/60:.1f} min, plus calibration, worker startup and graph preparation"
    launches.loc[launches.task_id=="external-data","basis"]="cached Cresci graph; excludes the separate archive download, parsing and source coverage check"
    launches.loc[launches.task_id=="virtual-edge-grid","basis"]="parameter grid; subsequent materialization and verification of individual score files excluded"
    st.table("reports/launch_and_runtime.csv",launches)
    failures=[dict(type="unavailable_input",detail=v) for v in json.loads((st.out/"audit/source_provenance.json").read_text())["missing"]]
    for p in sorted((st.out/"raw/failures").glob("*.json")):failures.append(dict(type="prior_attempt",**json.loads(p.read_text())))
    for r in allruns[allruns.status!="ok"].itertuples():failures.append(dict(type="method_outcome",status=r.status,run_key=r.run_key))
    (st.out/"failures.jsonl").write_text("".join(json.dumps(f)+"\n" for f in failures))
    testdir=st.out/"tests";testdir.mkdir(exist_ok=True)
    for cmd,f in [([sys.executable,"-m","pytest","-o","addopts=","-q"],"pytest.log"),(["bash","scripts/extra_experiments.sh","test-analysis","--output",str(st.out)],"smoke_command.log")]:
        proc=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,env={**os.environ,"PYTHON_BIN":sys.executable})
        (testdir/f).write_bytes(proc.stdout);proc.check_returncode()
    jsonfile(st.out/"manifest.json",dict(measurement_data_hash=st.old["data_hash"],measurement_verified_files=n,measurement_reuse_map="audit/reuse_plan.csv",
        analysis_source_hash=key(hashes),source_checksums="source_snapshot/checksums.json",config_sha256=filehash(CFG),metric_sha256=hashes["src/scasan/extra/analysis/audit.py"],
        local_registry_records=len(allruns),external_accounts_withheld=True,submission_commit=None))
    private_index=[dict(path=str(p.relative_to(st.out)),bytes=p.stat().st_size,sha256=filehash(p)) for sub in ("private","raw/events","raw/blocks") for p in sorted((st.out/sub).rglob("*")) if p.is_file()]
    st.table("audit/withheld_file_index.csv",private_index)


def bundle(st):
    dest=st.out.parent/("extra_experiments.zip" if st.out.name=="analysis" else st.out.name+".zip")
    tmp=dest.with_suffix(".zip.part")
    frame=pd.read_csv(st.out/"task_status.csv"); stamp=json.loads((st.out/"audit/stages/report.json").read_text())
    frame.loc[frame.task_id=="report","runtime_seconds"]=stamp["elapsed"];st.table("task_status.csv",frame)
    launch=pd.read_csv(st.out/"reports/launch_and_runtime.csv")
    launch.loc[launch.task_id=="report","runtime_seconds"]=stamp["elapsed"];st.table("reports/launch_and_runtime.csv",launch)
    payload=[]
    for p in sorted(st.out.rglob("*")):
        if not p.is_file():continue
        rel=p.relative_to(st.out)
        if rel.parts[0] in ("summary","reports","figures","tests","source_snapshot","measurement_references","audit") or (len(rel.parts)==1 and not p.name.startswith(".")) or str(rel) in ("raw/runs.csv","raw/timing.csv") or rel.parts[:2]==("raw","convergence_trace"):payload.append((p,rel))
    checks={str(rel):filehash(p) for p,rel in payload}
    with zipfile.ZipFile(tmp,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=4) as z:
        for p,rel in payload:z.write(p,"extra/"+str(rel))
        z.writestr("extra/artifact_checksums.json",json.dumps(checks,indent=2))
    with zipfile.ZipFile(tmp) as z:
        if z.testzip() is not None:raise RuntimeError("archive CRC mismatch")
    tmp.replace(dest);dest.with_suffix(".zip.sha256").write_text(filehash(dest)+"  "+dest.name+"\n")
