"""Aggregate measured instances only; preserve incomplete and failed groups."""

from collections import Counter, defaultdict
from dataclasses import asdict
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t

from ..tasks import MEASUREMENT_TASKS
from .plan import scenes, STUDIES, Scene
from .runner import csvfile, key


AXES = (
    "study",
    "scenario",
    "method",
    "protocol",
    "block",
    "variation",
    "m",
    "mechanism",
    "users",
    "strategy",
    "beta",
    "epsilon",
    "norm",
    "k",
)
METRICS = (
    "roc_auc",
    "ap",
    "pr_auc_trapezoid",
    "precision_at_100",
    "precision_at_500",
    "recall_at_1000",
    "propagation_seconds",
    "operator_build_seconds",
    "prepared_events_to_score_seconds",
    "peak_rss_bytes",
    "state_dim",
    "operator_nnz",
    "graph_build_seconds",
    "iterations",
    "conductance",
)
PROFILES = ("core", "robustness", "scale", "extended", "smoke")


def aggregate(rows, planned):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[x] for x in AXES)].append(row)
    out = []
    for group, items in sorted(groups.items()):
        base = dict(zip(AXES, group))
        for metric in METRICS:
            data = np.array(
                [
                    r[metric]
                    for r in items
                    if r["status"] == "ok" and r.get(metric) is not None
                ],
                float,
            )
            n = len(data)
            mean = float(data.mean()) if n else None
            std = float(data.std(ddof=1)) if n > 1 else None
            half = t.ppf(0.975, n - 1) * std / np.sqrt(n) if n > 1 else None
            out.append(
                dict(
                    **base,
                    metric=metric,
                    n_planned=planned[group],
                    n_attempted=len(items),
                    n_valid=n,
                    n_failed=sum(r["status"] != "ok" for r in items),
                    mean=mean,
                    std=std,
                    median=float(np.median(data)) if n else None,
                    min=float(min(data)) if n else None,
                    max=float(max(data)) if n else None,
                    ci_low=mean - half if half is not None else None,
                    ci_high=mean + half if half is not None else None,
                    ci_method="two-sided Student t",
                    unit="timing repeat on fixed graph"
                    if base["study"] in {"activity", "timing", "users", "legacy_timing"}
                    else "within-block paired replicate",
                )
            )
    return out


def plot(folder, name, draw):
    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    draw(ax)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=7)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(folder / (name + "." + ext), dpi=150)
    plt.close(fig)


def charts(folder, summary, rows):
    folder.mkdir(parents=True, exist_ok=True)
    for study, metric, x, label, filename in (
        ("core", "roc_auc", "scenario", "ROC-AUC", "ablation_accuracy"),
        ("core", "propagation_seconds", "scenario", "Propagation (s)", "ablation_cost"),
        ("activity", "state_dim", "m", "Represented states", "activity_states"),
        ("activity", "operator_nnz", "m", "Stored operator nonzeros", "activity_edges"),
        (
            "activity",
            "graph_build_seconds",
            "m",
            "Representation construction (s)",
            "activity_build",
        ),
        (
            "activity",
            "propagation_seconds",
            "m",
            "Propagation (s)",
            "activity_propagation",
        ),
        (
            "activity",
            "prepared_events_to_score_seconds",
            "m",
            "Prepared events to scores (s)",
            "activity_total",
        ),
        ("activity", "peak_rss_bytes", "m", "Peak RSS (bytes)", "activity_rss"),
        ("users", "propagation_seconds", "users", "Propagation (s)", "scale_users"),
        ("blocks", "ap", "block", "Average precision", "block_variation"),
        ("components", "ap", "scenario", "Average precision", "component_ablation"),
    ):
        chosen = [
            r
            for r in summary
            if r["study"] == study and r["metric"] == metric and r["n_valid"]
        ]
        for mech in sorted({r["mechanism"] for r in chosen}):
            for sc in (
                sorted({r["scenario"] for r in chosen}) if x == "block" else [None]
            ):
                group = [
                    r
                    for r in chosen
                    if r["mechanism"] == mech and (sc is None or r["scenario"] == sc)
                ]

                def draw(ax):
                    for method in sorted({r["method"] for r in group}):
                        if study == "core" and method not in {
                            "raw_san",
                            "agg_san",
                            "raw_vua",
                            "agg_vua",
                            "raw_sra",
                            "agg_sra",
                        }:
                            continue
                        rs = sorted(
                            (r for r in group if r["method"] == method),
                            key=lambda r: r[x],
                        )
                        ax.errorbar(
                            [r[x] for r in rs],
                            [r["mean"] for r in rs],
                            yerr=[r["std"] or 0 for r in rs],
                            marker=".",
                            label=method,
                            capsize=2,
                        )
                    ax.set(
                        xlabel=x,
                        ylabel=label,
                        title=f"Shared relations · sample SD · {study}",
                    )

                suffix = ("_" + mech if study == "activity" else "") + (
                    "_" + sc if sc else ""
                )
                plot(folder, filename + suffix, draw)
    for scenario in ("D", "F", "I"):
        chosen = [
            r
            for r in rows
            if r["study"] == "core"
            and r["scenario"] == scenario
            and r["status"] == "ok"
            and r["repeat"] == 0
            and r["method"] in {"raw_san", "raw_vua", "agg_sra", "friendship"}
        ]
        if chosen:

            def draw(ax):
                for r in chosen:
                    with np.load(
                        folder.parent / "raw/pr" / (r["run_key"] + ".npz")
                    ) as z:
                        ax.step(
                            np.r_[0, z["recall"]],
                            np.r_[1, z["precision"]],
                            where="pre",
                            label=r["method"],
                        )
                ax.axhline(
                    chosen[0]["prevalence"], ls="--", color="grey", label="Prevalence"
                )
                ax.set(
                    xlabel="Recall",
                    ylabel="Precision",
                    title=f"Shared relations · {scenario} · replicate 0",
                )

            plot(folder, "pr_" + scenario, draw)


def summarize(folder, c, final=False):
    folder = Path(folder)
    rows = [
        json.loads(p.read_text()) for p in sorted((folder / "raw/runs").glob("*.json"))
    ]
    for row in rows:
        method = row["method"]
        row["representation"] = (
            "aggregate"
            if method.startswith("agg_")
            else "event"
            if method.startswith("raw_") or method == "legacy_san"
            else "user"
        )
        row["implementation"] = (
            "legacy_explicit" if method == "legacy_san" else "controlled"
        )
        row["virtual_edge_mode"] = (
            "vua" if "vua" in method else ("vau" if "vau" in method else "none")
        )
        row["weight_mode"] = (
            "event_count" if "weighted" in method or "sra" in method else "binary"
        )
        row["v_fa_actual"] = row.get("cut")
        if row["study"] != "smoke" and "n_sybil" in row:
            row["v_fa_requested"] = round(row["vfa"] * row["n_sybil"] / 1000)
        row["residual_norm"] = (
            row["norm"] if method not in {"gcn", "sybilrank"} else None
        )
    summary_dir = folder / "summary"
    reports = folder / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    planned = Counter()
    plan = {}
    for profile in PROFILES:
        for s, methods in scenes(c, profile):
            for method in methods:
                spec = dict(**asdict(s), method=method)
                plan[key(spec)] = spec
                planned[tuple(spec[x] for x in AXES)] += 1
    for name, params in c["scenarios"].items():
        for r in range(c["core_repeats"]):
            scene = Scene(
                "sampled_community",
                name,
                *params,
                repeat=r,
                strategy="sampled_users",
                block=r,
            )
            for method in ("raw_san", "raw_vua", "agg_vua", "agg_sra", "friendship"):
                spec = dict(**asdict(scene), method=method)
                plan[key(spec)] = spec
                planned[tuple(spec[x] for x in AXES)] += 1
    counts = Counter(r["study"] for r in rows if r["status"] == "ok")
    attempted = Counter(r["study"] for r in rows)
    summary = aggregate(rows, planned)
    csvfile(folder / "raw/runs.csv", rows)
    csvfile(summary_dir / "summary.csv", summary)
    csvfile(
        summary_dir / "measurement_comparison.csv",
        [r for r in summary if r["study"] == "core"],
    )
    for filename, group in {
        "ablation_main": {"core"},
        "repeat_summary": {"isolate", "core"},
        "block_summary": {"blocks"},
        "scale_activity_summary": {"activity"},
        "runtime_summary": {"timing", "legacy_timing"},
        "incoming_failure": {"incoming_full", "sweep"},
        "classical_baselines": {"core"},
        "component_ablation": {"components"},
        "scale_users_summary": {"users"},
        "joint_attack_grid": {"joint"},
        "gnn_baselines": {"gnn"},
    }.items():
        selection = [r for r in summary if r["study"] in group]
        if filename == "classical_baselines":
            selection = [
                r for r in selection if r["method"] in {"sybilrank", "sybilscar_c"}
            ]
        csvfile(summary_dir / (filename + ".csv"), selection)
    core = [r for r in rows if r["study"] == "core" and r["status"] == "ok"]
    pair = []
    for sc in ("D", "F", "I"):
        for left, right in (
            ("raw_san", "agg_san"),
            ("raw_vua", "agg_vua"),
            ("raw_sra", "agg_sra"),
            ("raw_san", "raw_sra"),
            ("agg_san_weighted", "agg_sra"),
            ("agg_vua_weighted", "agg_sra"),
            ("raw_vua", "raw_sra"),
            ("agg_san", "agg_vua"),
        ):
            a = {
                r["repeat"]: r
                for r in core
                if r["scenario"] == sc and r["method"] == left
            }
            b = {
                r["repeat"]: r
                for r in core
                if r["scenario"] == sc and r["method"] == right
            }
            for metric in ("roc_auc", "ap"):
                d = [
                    b[i][metric] - a[i][metric]
                    for i in sorted(a.keys() & b.keys())
                    if a[i]["graph_id"] == b[i]["graph_id"]
                    and a[i]["seed_set_id"] == b[i]["seed_set_id"]
                ]
                if d:
                    sd = np.std(d, ddof=1) if len(d) > 1 else None
                    half = (
                        t.ppf(0.975, len(d) - 1) * sd / np.sqrt(len(d))
                        if sd is not None
                        else None
                    )
                    pair.append(
                        dict(
                            scenario=sc,
                            baseline=left,
                            comparison=right,
                            metric=metric,
                            n=len(d),
                            mean_delta=np.mean(d),
                            std_delta=sd,
                            ci_low=np.mean(d) - half if half is not None else None,
                            ci_high=np.mean(d) + half if half is not None else None,
                        )
                    )
    csvfile(summary_dir / "paired_deltas.csv", pair)
    good = [r for r in rows if r["status"] == "ok"]
    for name, fields in (
        (
            "graph_stats",
            (
                "state_dim",
                "raw_activities",
                "active_created",
                "active_forwarded",
                "graph_bytes",
                "friendship_components",
                "inactive_users",
                "missing_source",
            ),
        ),
        (
            "relation_stats",
            (
                "friendship_undirected",
                "friendship_csr_nnz",
                "creation_nnz",
                "creation_weight",
                "mention_nnz",
                "mention_weight",
                "follow_nnz",
                "follow_weight",
                "like_nnz",
                "like_weight",
                "virtual_edges_logical",
            ),
        ),
        (
            "cut_stats",
            (
                "cut",
                "internal_s",
                "internal_h",
                "vol_s",
                "vol_h",
                "conductance",
                "roc_auc",
                "ap",
            ),
        ),
        (
            "memory_stats",
            ("graph_bytes", "operator_bytes", "peak_rss_bytes", "start_peak_rss_bytes"),
        ),
    ):
        csvfile(
            folder / "raw" / (name + ".csv"),
            [
                {
                    k: r[k]
                    for k in (
                        "run_key",
                        "graph_id",
                        "study",
                        "scenario",
                        "method",
                        "repeat",
                        *fields,
                    )
                }
                for r in good
            ],
        )
    (folder / "failures.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows if r["status"] != "ok")
    )
    charts(folder / "figures", summary, rows)
    statuses = []
    for i in range(20):
        task = MEASUREMENT_TASKS[i]
        studies = list(STUDIES.get(task, []))
        if task == "community-sampling":
            studies.append("sampled_community")
        expected = sum(s["study"] in studies for s in plan.values())
        done = sum(counts[s] for s in studies)
        measured = sum(attempted[s] for s in studies)
        state = (
            "completed"
            if expected and expected == done
            else ("running" if done else "pending")
        )
        note = ""
        if expected and expected == measured and measured != done:
            state = "failed"
            note = f"{measured - done} methods failed or did not converge. See failures.jsonl."
        if task == "paper-reproduction":
            state = (
                "completed"
                if (folder / "legacy/success.json").exists()
                and (folder / "data_audit.json").exists()
                else "pending"
            )
        if task == "walk-validation":
            state = (
                "completed"
                if (summary_dir / "convergence_validation.csv").exists()
                else "pending"
            )
        if task == "paper-reproduction" and state == "completed":
            with (folder / "legacy/paper/metrics.csv").open() as handle:
                done = sum(1 for _ in handle) - 1
        if task == "walk-validation" and state == "completed":
            with (summary_dir / "convergence_validation.csv").open() as handle:
                done = sum(1 for _ in handle) - 1
        if task == "account-labels":
            external = folder / "external_status.json"
            state = (
                json.loads(external.read_text())["status"]
                if external.exists()
                else "pending"
            )
            if state == "blocked":
                note = json.loads(external.read_text())["reason"]
            if state == "completed":
                external_meta = json.loads(external.read_text())
                done = external_meta.get("runs", 0)
                expected = done
                note = external_meta.get("scope", "")
        if task == "measurement-report":
            state = (
                "completed" if final and rows else ("running" if rows else "pending")
            )
        if task == "virtual-relations" and not (summary_dir / "vua_validation.csv").exists() and done:
            state = "running"
            note = "Reference figure check pending."
        if (
            task == "stopping-rules"
            and expected == done
            and not (summary_dir / "cold_timing.csv").exists()
        ):
            state = "running"
            note = "Raw-input timing pending."
        if task == "paper-reproduction" and state == "completed":
            note = "Historical submission commit and separate short-paper/extra PDFs unavailable."
        statuses.append(
            dict(
                task_id=task,
                priority="P0" if i <= 11 or i == 19 else ("P1" if i <= 16 else "P2"),
                status=state,
                run_count=done,
                planned_method_runs=expected,
                tests="tests/test_extra_measurements.py",
                result_paths="summary/; raw/runs.csv",
                blockers=note,
                next_action="./scripts/extra_experiments.sh " + task,
            )
        )
    csvfile(folder / "task_status.csv", statuses)
    notes = [
        "# Extra experiment results",
        "",
        f"Measured records: {len(rows)}. Successful: {len(good)}. Failure/nonconvergence records: {len(rows) - len(good)}.",
        "",
        "The Facebook benchmark contains synthetic Sybil labels. Unknown-only metrics exclude labeled seeds. Each core standard deviation is across independently paired seed sets and event draws within the original block.",
        "",
        "| Scenario | Method | n | ROC-AUC (sample SD) | AP (sample SD) |",
        "|---|---|---:|---:|---:|",
    ]
    for sc in ("D", "F", "I"):
        for method in (
            "raw_san",
            "raw_vua",
            "agg_vua_weighted",
            "agg_sra",
            "friendship",
        ):
            rs = [r for r in core if r["scenario"] == sc and r["method"] == method]
            if not rs:
                continue

            def score(metric):
                vals = [r[metric] for r in rs]
                return (
                    f"{np.mean(vals):.4f} ({np.std(vals, ddof=1):.4f})"
                    if len(vals) > 1
                    else f"{vals[0]:.4f} (n=1)"
                )

            notes.append(
                f"| {sc} | {method} | {len(rs)} | {score('roc_auc')} | {score('ap')} |"
            )
    (reports / "experiment_report.md").write_text("\n".join(notes) + "\n")
    from .outputs.analysis import (
        block_analysis,
        legacy_report,
        pr_export,
        references,
        sweeps,
        timing,
    )

    block_analysis(folder, good)
    references(folder, good)
    timing(folder, good)
    sweeps(folder, good)
    legacy_report(folder, folder / "legacy")
    if final:
        pr_export(folder, good)
        from .outputs.analysis import inactivity_by_user

        inactivity_by_user(folder, good)
    from .outputs.evidence import human_reports

    human_reports(folder, rows)
    if final:
        from .outputs.author import author_report

        author_report(folder, rows)
