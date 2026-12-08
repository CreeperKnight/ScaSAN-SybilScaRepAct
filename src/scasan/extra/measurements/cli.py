"""Entry point for the extra experiments (Linux CPU)."""

import argparse
import fcntl
import json
from pathlib import Path
import shlex
import subprocess
import sys
import time

import yaml

from ..tasks import MEASUREMENT_TASKS, MEASUREMENT_GROUPS
from .checks import audit, validate
from .plan import STUDIES, scenes
from .runner import Inputs, csvfile, filehash, jsonfile, key, launch, manifest
from dataclasses import asdict


def main(argv=None):
    p = argparse.ArgumentParser(prog="scasan-extra")
    p.add_argument(
        "part",
        choices=(*MEASUREMENT_GROUPS, *MEASUREMENT_TASKS),
    )
    p.add_argument("--config", default="configs/extra_measurements.yaml")
    p.add_argument("--data", default="data/processed/facebook")
    p.add_argument("--output", type=Path)
    p.add_argument("--external-data", type=Path, default=Path("data/mgtab"))
    p.add_argument(
        "--workers",
        type=int,
        default=1,
        help="parallel accuracy replicates; timing studies always serial",
    )
    p.add_argument(
        "--limit-scenes", type=int, help="pilot; report only measured instances"
    )
    args = p.parse_args(argv)
    if args.workers < 1 or args.limit_scenes is not None and args.limit_scenes < 1:
        p.error("workers and limit-scenes must be positive")
    if args.output is None:
        args.output = Path("results/extra") / ("pilot" if args.part == "smoke" else "measurements")
    args.command = ["scasan-extra", *(sys.argv[1:] if argv is None else argv)]
    folder = args.output
    folder.mkdir(parents=True, exist_ok=True)
    # Disallow concurrent writers to the same run directory, including reports.
    with (folder / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            p.error(f"another study is writing {folder}")
        run(args)


def run(args):
    from .report import summarize

    folder = args.output
    config = yaml.safe_load(Path(args.config).read_text())
    man = manifest(config, args.data)
    meta = {k: man[k] for k in ("code_hash", "config_hash", "data_hash", "git_commit")}
    manifest_path = folder / "manifest.json"
    if manifest_path.exists():
        saved = json.loads(manifest_path.read_text())
        if any(saved[k] != meta[k] for k in meta):
            raise SystemExit(
                "Input/configuration/source fingerprint changed. Use --output with a new run ID."
            )
    else:
        jsonfile(manifest_path, man)
        (folder / "config_resolved.yaml").write_text(
            yaml.safe_dump(config, sort_keys=False)
        )
        (folder / "environment.txt").write_text(
            json.dumps(
                {
                    k: man[k]
                    for k in (
                        "cpu",
                        "os",
                        "memory",
                        "python",
                        "numpy",
                        "scipy",
                        "blas",
                        "threads",
                    )
                },
                indent=2,
            )
        )
    with (folder / "commands.log").open("a") as f:
        print(
            time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            shlex.join(args.command),
            file=f,
        )
    package = Path(__file__).resolve().parent
    drivers = [
        *package.glob("*.py"),
        *(package / "outputs").glob("*.py"),
    ]
    jsonfile(
        folder / "driver_versions.json",
        {str(p.relative_to(package.parents[1])): filehash(p) for p in sorted(drivers)},
    )
    part = args.part
    if part == "paper-reproduction":
        target = folder / "legacy"
        target.mkdir(exist_ok=True)
        if not (target / "success.json").exists():
            for step, params in (
                ("toy", ["toy", "--output", str(target / "toy")]),
                ("inspect", ["inspect", "--data", args.data]),
                (
                    "paper",
                    ["run", "--data", args.data, "--output", str(target / "paper")],
                ),
            ):
                with (target / (step + ".log")).open("w") as f:
                    subprocess.run(
                        [sys.executable, "-m", "scasan.cli", *params],
                        stdout=f,
                        stderr=subprocess.STDOUT,
                        check=True,
                    )
            jsonfile(target / "success.json", meta)
        audit(args.data, folder)
    elif part == "account-labels":
        from .external import external

        external(args.external_data, folder, config)
    elif part != "measurement-report":
        if part in {"walk-validation", "smoke", "virtual-relations", "restart-protocol", "components", "core"}:
            validate(folder)
        if part in {"walk-validation", "smoke", "restart-protocol", "graph-size", "core"}:
            audit(args.data, folder)
        if part in STUDIES:
            items = list(scenes(config, part))
            inputs = Inputs(args.data, config, toy=part == "smoke")
            for index, (scene, methods) in enumerate(items, 1):
                if args.limit_scenes and index > args.limit_scenes:
                    break
                identifiers = {m: key([meta, asdict(scene), m]) for m in methods}
                missing = [
                    m for m, id_ in identifiers.items() if not verified(folder, id_)
                ]
                if not missing:
                    continue
                print(
                    f"[{index}/{len(items)}] {scene.study} {scene.scenario} repeat={scene.repeat} block={scene.block} m={scene.m} methods={len(missing)}",
                    flush=True,
                )
                try:
                    bundle = inputs.prepare(scene, folder)
                except (ValueError, MemoryError, OSError) as exc:
                    for m in missing:
                        id_ = identifiers[m]
                        jsonfile(
                            folder / "raw" / "runs" / (id_ + ".json"),
                            {
                                **meta,
                                **asdict(scene),
                                "method": m,
                                "run_key": id_,
                                "status": "failed",
                                "error_message": repr(exc),
                            },
                        )
                    continue
                serial = scene.study in {
                    "activity",
                    "users",
                    "timing",
                    "reference",
                    "legacy_timing",
                }
                launch(
                    folder,
                    scene,
                    missing,
                    config,
                    man,
                    bundle,
                    1 if serial else args.workers,
                )
                del bundle
            if part in {"scale", "stopping-rules"}:
                cold_timing(args, config, meta)
            if part in {"extended", "community-sampling"}:
                from .outputs.community import run_community

                run_community(args, config, man)
            if part in {"extended", "graph-learning"}:
                from .outputs.gnn_timing import run as time_gcn

                time_gcn(args, config, man)
    summarize(folder, config, final=part == "measurement-report")
    print(folder.resolve(), flush=True)


def verified(folder, id_):
    p = folder / "raw" / "runs" / (id_ + ".json")
    if not p.exists():
        return False
    row = json.loads(p.read_text())
    if row["status"] not in {"ok", "nonconverged"}:
        return False
    required = []
    if row.get("scores_path"):
        required.append(folder / row["scores_path"])
    if row.get("iterations"):
        required.append(folder / "raw/trace" / (id_ + ".npz"))
    if row["study"] == "smoke" or (row["study"] == "core" and not row["repeat"]):
        required.append(folder / "raw/pr" / (id_ + ".npz"))
    if all(path.is_file() for path in required):
        return True
    archive = folder / "raw/failed_attempts" / (id_ + f"-{time.time_ns()}.json")
    jsonfile(
        archive,
        {**row, "status": "incomplete", "error_message": "Missing checkpoint artifact"},
    )
    p.unlink()
    return False


def cold_timing(args, c, meta):
    import numpy as np

    script = Path(__file__).with_name("cold_worker.py")
    raw = Path(args.data).parent.parent / "raw"
    fingerprint = key(
        [
            meta,
            filehash(script),
            {p.name: filehash(p) for p in sorted(raw.glob("*.gz"))},
        ]
    )
    dest = args.output / "raw/cold" / fingerprint
    dest.mkdir(parents=True, exist_ok=True)
    rows = []
    for r in range(c["timing_repeats"] if not args.limit_scenes else 1):
        order = np.random.default_rng([c["seed"], r]).permutation(
            ["raw_san", "raw_vua", "agg_vua", "agg_sra"]
        )
        for method in order:
            path = dest / f"{method}-{r}.json"
            if not path.is_file() or json.loads(path.read_text())["status"] != "ok":
                if path.exists():
                    path.rename(path.with_suffix(f".{time.time_ns()}.failed"))
                cmd = [
                    sys.executable,
                    str(script),
                    str(method),
                    str(r),
                    str(path),
                    args.config,
                    str(raw),
                ]
                try:
                    subprocess.run(cmd, check=True, timeout=c["timeout_seconds"])
                except (subprocess.SubprocessError, OSError) as exc:
                    jsonfile(
                        path,
                        dict(
                            method=method,
                            timing_repeat=r,
                            status="failed",
                            error_message=str(exc),
                        ),
                    )
            rows.append({**json.loads(path.read_text()), "fingerprint": fingerprint})
    csvfile(args.output / "summary/cold_timing.csv", rows)


if __name__ == "__main__":
    main()
