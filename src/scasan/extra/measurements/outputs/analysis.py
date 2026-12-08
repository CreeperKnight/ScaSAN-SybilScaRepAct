"""Additional experiment tables derived from stored results."""

import csv
import gzip
import json
from collections import defaultdict

import numpy as np
from scipy.stats import spearmanr

from ..report import plot
from ..runner import csvfile, atomic


def write_report(folder, name, text):
    atomic(folder / "reports" / name, lambda f: f.write(text.encode()))


def references(folder, rows):
    strict = {
        r["method"]: r
        for r in rows
        if r["study"] == "reference" and r["norm"] == 1 and r["epsilon"] == 1e-10
    }
    outputs = []
    for r in rows:
        if r["study"] != "reference" or r["method"] not in strict:
            continue
        ref = strict[r["method"]]
        with (
            np.load(folder / ref["scores_path"]) as a,
            np.load(folder / r["scores_path"]) as b,
        ):
            delta = a["state"] - b["state"]
            mask = a["eval_mask"]
            outputs.append(
                dict(
                    method=r["method"],
                    epsilon=r["epsilon"],
                    norm=r["norm"],
                    reference_l1_residual=ref["final_residual"],
                    error_l1=np.linalg.norm(delta, 1),
                    error_l2=np.linalg.norm(delta),
                    rank_correlation=spearmanr(
                        a["scores"][mask], b["scores"][mask]
                    ).statistic,
                    auc_delta=r["roc_auc"] - ref["roc_auc"],
                    ap_delta=r["ap"] - ref["ap"],
                )
            )
    csvfile(folder / "summary/stationary_reference.csv", outputs)
    if strict:

        def draw(ax):
            for method, r in strict.items():
                with np.load(folder / "raw/trace" / (r["run_key"] + ".npz")) as z:
                    trace = z["trace"]
                    ax.semilogy(trace[:, 0], trace[:, 1], label=method)
            ax.set(
                xlabel="Iteration",
                ylabel="Adjacent-state L1 residual",
                title="Shared D · strict reference",
            )

        plot(folder / "figures", "convergence_curves", draw)


def timing(folder, rows):
    runs = [
        r
        for r in rows
        if r["study"] in {"legacy_timing", "timing", "activity", "users"}
    ]
    csvfile(folder / "raw/timing_runs.csv", runs)
    groups = defaultdict(list)
    for r in runs:
        groups[
            (
                r["study"],
                r["m"],
                r["mechanism"],
                r["users"],
                r["beta"],
                r["epsilon"],
                r["method"],
            )
        ].append(r)
    table = []
    for (study, m, mech, n, beta, eps, method), rs in sorted(groups.items()):
        values = np.array([r["propagation_seconds"] for r in rs])
        base = groups.get((study, m, mech, n, beta, eps, "agg_sra"), [])
        by_repeat = {r["timing"]: r for r in base}
        speed = [
            r["propagation_seconds"] / by_repeat[r["timing"]]["propagation_seconds"]
            for r in rs
            if r["timing"] in by_repeat
        ]
        elapsed = [
            r["prepared_events_to_score_seconds"]
            + r["event_expansion_seconds"]
            + r["attack_seconds"]
            for r in rs
        ]
        table.append(
            dict(
                study=study,
                m=m,
                mechanism=mech,
                n_users=n,
                beta=beta,
                epsilon=eps,
                method=method,
                n=len(rs),
                propagation_median=np.median(values),
                propagation_iqr=np.ptp(np.percentile(values, [25, 75])),
                step_median=np.median(
                    [r["propagation_seconds"] / r["iterations"] for r in rs]
                ),
                prepared_input_to_metrics_median=np.median(elapsed),
                paired_prop_speedup_vs_agg_sra=np.median(speed) if speed else None,
            )
        )
    csvfile(folder / "summary/timing_paired.csv", table)
    ref = [r for r in runs if r["study"] == "legacy_timing"]
    if ref:

        def draw(ax):
            methods = sorted({r["method"] for r in ref})
            bottom = np.zeros(len(methods))
            for field in (
                "graph_build_seconds",
                "operator_build_seconds",
                "propagation_seconds",
                "evaluation_seconds",
            ):
                vals = [
                    np.median([r[field] for r in ref if r["method"] == m])
                    for m in methods
                ]
                ax.bar(
                    methods, vals, bottom=bottom, label=field.removesuffix("_seconds")
                )
                bottom += vals
            ax.set(
                ylabel="Median stage time (s)",
                title="Prepared event graph · single-process CPU timings",
            )

        plot(folder / "figures", "runtime_breakdown", draw)
        matched = []
        for m in ("raw_san", "raw_vua", "agg_sra"):
            for a in (r for r in ref if r["method"] == m):
                old = next(
                    (
                        r
                        for r in ref
                        if r["method"] == "legacy_san" and r["timing"] == a["timing"]
                    ),
                    None,
                )
                if old:
                    matched.append(
                        dict(
                            method=m,
                            reference="legacy_san",
                            timing_repeat=a["timing"],
                            auc_delta=a["roc_auc"] - old["roc_auc"],
                            ap_delta=a["ap"] - old["ap"],
                            iteration_delta=a["iterations"] - old["iterations"],
                            prop_speedup=old["propagation_seconds"]
                            / a["propagation_seconds"],
                            peak_rss_ratio=old["peak_rss_bytes"] / a["peak_rss_bytes"],
                        )
                    )
        csvfile(folder / "summary/runtime_legacy_vs_optimized.csv", matched)


def sweeps(folder, rows):
    data = [r for r in rows if r["study"] in {"sweep", "incoming_full"}]
    if not data:
        return
    groups = defaultdict(list)
    for r in data:
        groups[(r["protocol"], r["scenario"].split("_")[0], r["method"])].append(r)
    crossovers = []
    for protocol, axis in sorted({(p, a) for p, a, _ in groups}):
        field = {"vfa": "vfa", "xi": "xi", "zeta": "zeta"}[axis]
        relevant = {
            m: rs for (p, a, m), rs in groups.items() if (p, a) == (protocol, axis)
        }
        for metric in ("ap", "roc_auc"):

            def draw(ax):
                for m, rs in sorted(relevant.items()):
                    values = sorted({r[field] for r in rs})
                    groups_at = [
                        [r[metric] for r in rs if r[field] == x] for x in values
                    ]
                    ax.errorbar(
                        values,
                        [np.mean(x) for x in groups_at],
                        yerr=[
                            np.std(x, ddof=1) if len(x) > 1 else 0 for x in groups_at
                        ],
                        label=m,
                        marker=".",
                        capsize=2,
                    )
                if axis != "vfa":
                    ax.set_xscale("log", base=2)
                ax.set(
                    xlabel=field,
                    ylabel=metric,
                    title=f"{protocol} · sample SD across paired draws",
                )

            plot(folder / "figures", f"sweep_{protocol}_{axis}_{metric}", draw)
            if axis == "xi" and all(m in relevant for m in ("friendship", "agg_sra")):
                values = sorted({r[field] for r in relevant["agg_sra"]})
                for x in values:
                    av = {
                        m: np.mean([r[metric] for r in relevant[m] if r[field] == x])
                        for m in ("agg_sra", "friendship")
                    }
                    crossovers.append(
                        dict(
                            protocol=protocol,
                            metric=metric,
                            xi=x,
                            **av,
                            below_friendship=av["agg_sra"] < av["friendship"],
                        )
                    )
        if axis == "vfa":

            def cuts(ax):
                for m, rs in sorted(relevant.items()):
                    values = sorted({r["vfa"] for r in rs})
                    ax.plot(
                        [
                            np.mean([r["conductance"] for r in rs if r["vfa"] == v])
                            for v in values
                        ],
                        [
                            np.mean([r["roc_auc"] for r in rs if r["vfa"] == v])
                            for v in values
                        ],
                        marker=".",
                        label=m,
                    )
                ax.set(xlabel="Conductance of synthetic region", ylabel="Mean ROC-AUC")

            plot(folder / "figures", "auc_vs_conductance", cuts)
    csvfile(folder / "summary/incoming_crossover.csv", crossovers)
    csvfile(
        folder / "raw/trust_mass_by_region.csv",
        [
            {
                k: r.get(k)
                for k in (
                    "run_key",
                    "protocol",
                    "xi",
                    "repeat",
                    "method",
                    "honest_user_mass",
                    "sybil_user_mass",
                    "honest_activity_mass",
                    "sybil_activity_mass",
                )
            }
            for r in data
            if r["scenario"].startswith("xi_")
        ],
    )
    joint = [
        r
        for r in rows
        if r["study"] == "joint" and r["method"] == "agg_sra" and r["zeta"] == 0.27
    ]
    for strategy in sorted({r["strategy"] for r in joint}):
        rs = [r for r in joint if r["strategy"] == strategy]
        for metric in ("ap", "roc_auc"):

            def draw(ax):
                x = sorted({r["xi"] for r in rs})
                y = sorted({r["vfa"] for r in rs})
                vals = np.full((len(y), len(x)), np.nan)
                for i, f in enumerate(y):
                    for j, v in enumerate(x):
                        points = [
                            r[metric] for r in rs if r["vfa"] == f and r["xi"] == v
                        ]
                        if points:
                            vals[i, j] = np.mean(points)
                im = ax.imshow(vals, aspect="auto")
                ax.set_xticks(np.arange(len(x)), [str(v) for v in x])
                ax.set_yticks(np.arange(len(y)), y)
                ax.set(
                    xlabel="Incoming ratio",
                    ylabel="Cross-region friendships",
                    title=f"agg_sra · {strategy} · {metric}",
                )
                ax.figure.colorbar(im, ax=ax)

            plot(folder / "figures", f"joint_{strategy}_{metric}", draw)


def block_analysis(folder, rows):
    groups = defaultdict(list)
    for r in rows:
        if r["study"] == "blocks":
            groups[(r["scenario"], r["method"])].append(r)
    out = []
    for (sc, m), rs in groups.items():
        for metric in ("roc_auc", "ap"):
            values = [
                [r[metric] for r in rs if r["block"] == b]
                for b in sorted({r["block"] for r in rs})
            ]
            means = [np.mean(v) for v in values]
            var = [np.var(v, ddof=1) for v in values if len(v) > 1]
            out.append(
                dict(
                    scenario=sc,
                    method=m,
                    metric=metric,
                    n_blocks=len(means),
                    mean_of_blocks=np.mean(means),
                    between_block_sample_variance=np.var(means, ddof=1)
                    if len(means) > 1
                    else None,
                    mean_within_block_variance=np.mean(var) if var else None,
                )
            )
    csvfile(folder / "summary/block_variance.csv", out)


def legacy_report(folder, source):
    path = source / "paper/metrics.csv"
    if not path.exists():
        return
    with path.open() as f:
        rows = list(csv.DictReader(f))
    csvfile(folder / "summary/legacy_reproduction.csv", rows)
    audit = json.loads((folder / "data_audit.json").read_text())
    stat = {
        "honest users": (63891, audit["n_honest"]),
        "Sybil users": (1000, audit["n_sybil"]),
        "raw wall posts": (876993, audit["raw_counts"]["facebook-wall.txt.gz"]),
        "honest activities": (590262, audit["activities_honest"]),
        "Sybil activities": (6187, audit["activities_sybil"]),
        "shared honest volume": (429547, audit["shared_volumes"][0]),
        "shared Sybil volume": (318, audit["shared_volumes"][1]),
    }
    text = [
        "# Legacy reproduction",
        "",
        f"The current source produced {len(rows)} measurements across toy and Facebook sweeps.",
        "The submission commit is unknown. The separate short and extra PDFs were unavailable in this workspace.",
        "",
        "| Count | Full manuscript | Measured |",
        "|---|---:|---:|",
    ]
    for label, (paper, measured) in stat.items():
        text.append(f"| {label} | {paper} | {measured} |")
    text += [
        "",
        f"Honest undirected friendships after component repair: {audit['honest_undirected_post_repair']}. The manuscript gives 817090 reciprocal edges before the benchmark transformation. The code symmetrizes the input records.",
        "",
        "| Sweep | Method | First x, observed AUC | Last x, observed AUC |",
        "|---|---|---|---|",
    ]
    for exp in (
        "toy_k",
        "friendship_attack",
        "incoming_activity_attack",
        "alpha",
        "beta",
        "outgoing_activity_attack",
        "seed_count",
        "lambda1",
        "lambda2",
    ):
        for method in sorted({r["method"] for r in rows if r["experiment"] == exp}):
            group = sorted(
                [r for r in rows if r["method"] == method and r["experiment"] == exp],
                key=lambda r: float(r["x"]),
            )
            text.append(
                f"| {exp} | {method} | {group[0]['x']}, {float(group[0]['auc']):.4f} | {group[-1]['x']}, {float(group[-1]['auc']):.4f} |"
            )
    text += [
        "",
        "The manuscript describes an approximate high-incoming AUC of 0.55. The table lists measured endpoints separately. Propagation times in legacy Fig. 8 include the explicit activity restart implementation and depend on hardware.",
    ]
    write_report(folder, "reproduction_report.md", "\n".join(text) + "\n")


def pr_export(folder, rows):
    # Compressed CSV for the fixed representative core draw, once per immutable run.
    for r in rows:
        if r["study"] != "core" or r["repeat"] != 0:
            continue
        path = folder / "raw/pr_csv" / (r["run_key"] + ".csv.gz")
        if path.exists():
            continue

        def write(f):
            with (
                np.load(folder / "raw/pr" / (r["run_key"] + ".npz")) as z,
                gzip.GzipFile(fileobj=f, mode="wb", compresslevel=1) as out,
            ):
                data = np.column_stack([z["threshold"], z["precision"], z["recall"]])
                np.savetxt(
                    out,
                    data,
                    fmt="%.12g",
                    delimiter=",",
                    header="sybil_score_threshold,precision,recall",
                    comments="",
                )

        atomic(path, write)


def inactivity_by_user(folder, rows):
    from scasan.graph import ActivityGraph
    from ..metrics import ranking

    data = json.loads((folder / "manifest.json").read_text())["data"]
    g = ActivityGraph.load(data)
    active = np.bincount(g.creators, minlength=g.n_users) > 0
    out = []
    for r in rows:
        if r["study"] != "core" or r["method"] not in {
            "agg_sra",
            "raw_san",
            "raw_vua",
            "friendship",
        }:
            continue
        with np.load(folder / r["scores_path"]) as z:
            for group, selected in (("active", active), ("inactive", ~active)):
                mask = z["eval_mask"] & selected
                if np.unique(z["labels"][mask]).size != 2:
                    continue
                metrics, _ = ranking(z["labels"], z["scores"], mask)
                out.append(
                    dict(
                        scenario=r["scenario"],
                        method=r["method"],
                        repeat=r["repeat"],
                        group=group,
                        **metrics,
                    )
                )
    csvfile(folder / "summary/active_vs_inactive.csv", out)
