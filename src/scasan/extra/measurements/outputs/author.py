"""Assemble a summary of the measured benchmark results."""

import csv
import json
from collections import Counter
from statistics import mean, median

from .analysis import write_report


def table(path):
    if not path.is_file():
        return []
    with path.open() as f:
        return list(csv.DictReader(f))


def author_report(folder, rows):
    counts = Counter(r["status"] for r in rows)
    legacy = table(folder / "legacy/paper/metrics.csv")
    external = table(folder / "summary/external_dataset_metrics.csv")
    text = [
        "# Extra experiment results",
        "",
        f"{len(rows)} method runs, including {counts['ok']} successful runs. The paper reproduction has {len(legacy)} rows and the external benchmark has {len(external)} method runs. Several tasks share measurements.",
        "",
        "## Reproduction",
        "",
        "See extra/measurements.md for commands and configs/extra_measurements.yaml for parameters. The run manifest stores source, configuration and input fingerprints. Actual commands are in commands.log.",
        "",
        "## Core comparison",
        "",
        "Each scenario uses five paired event and seed draws from the same Facebook block. Metrics exclude seeds. See summary/measurement_comparison.csv for sample sizes and standard deviations.",
        "",
        "| Scenario | Method | ROC-AUC | AP |",
        "|---|---|---:|---:|",
    ]
    for sc in ("D", "F", "I"):
        for m in ("agg_sra", "raw_san", "raw_vua", "friendship"):
            selected = [
                r
                for r in rows
                if r["status"] == "ok"
                and (r["study"], r["scenario"], r["method"]) == ("core", sc, m)
            ]
            if selected:
                text.append(
                    f"| {sc} | {m} | {mean(r['roc_auc'] for r in selected):.4f} | {mean(r['ap'] for r in selected):.4f} |"
                )
    timing = table(folder / "summary/timing_paired.csv")
    cold = table(folder / "summary/cold_timing.csv")
    text += [
        "",
        "## Efficiency",
        "",
        "| Method | Median propagation (s) | Median raw input to metrics (s) |",
        "|---|---:|---:|",
    ]
    for m in ("raw_san", "raw_vua", "agg_vua", "agg_sra"):
        hot = [r for r in timing if r["study"] == "legacy_timing" and r["method"] == m]
        cold_m = [
            float(r["raw_to_metrics_seconds"])
            for r in cold
            if r["status"] == "ok" and r["method"] == m
        ]
        if hot and cold_m:
            text.append(
                f"| {m} | {float(hot[0]['propagation_median']):.3f} | {median(cold_m):.3f} |"
            )
    text += [
        "",
        "End-to-end timing includes preprocessing and copying the user block. Each cold run starts a new interpreter and may benefit from the operating system file cache.",
        "",
        "## External data",
        "",
    ]
    if external and external[0].get("dataset") == "MGTAB":
        stat = json.loads((folder / "external_status.json").read_text())
        text.append(
            f"MGTAB contains {stat['n_users']} labeled accounts. The held-out evaluation covers {stat['tested_users']} accounts with observed follow relations, including {stat['tested_bots']} bots. The available data supports user-graph baselines."
        )
        for m in ("sybilrank", "sybilscar_c"):
            selected = [
                r for r in external if r["method"] == m and r["graph"] == "follow_union"
            ]
            text.append(
                f"- {m} on the follow graph: mean ROC-AUC {mean(float(r['roc_auc']) for r in selected):.4f}, mean AP {mean(float(r['ap']) for r in selected):.4f}."
            )
    else:
        text.append("See external_status.json for dataset availability.")
    text += [
        "",
        "## Interpretation",
        "",
        "See reports/metric_summary.md for ranking metrics under increased incoming activity.",
        "The available paper is the full version. Comparisons include a generic GCN, SybilRank and SybilSCAR-C.",
    ]
    write_report(folder, "experiment_summary.md", "\n".join(text) + "\n")
