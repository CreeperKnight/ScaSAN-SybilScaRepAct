"""Summarize benchmark results and evaluation protocols."""

import json
import numpy as np
from .analysis import write_report


def human_reports(folder, rows):
    good = [r for r in rows if r["status"] == "ok"]
    base = folder / "data_audit.json"
    if base.exists():
        a = json.loads(base.read_text())
        desc = f"Honest/Sybil activities: {a['activities_honest']} / {a['activities_sybil']}. Shared internal interaction volumes: {a['shared_volumes'][:2]}. Raw input counts: {a['raw_counts']}.\n"
        desc += (
            "The audit reprojects event owners separately for originals and forwards, then compares integer ownership, mention and source counts with the saved aggregates. Mismatching cells: "
            + str(sum(r["mismatch"] for r in a["mapping"]))
            + ". The processed files preserve counts of likes by owner and target type. Their raw activity IDs are unavailable. The copied region retains only induced source relations.\n"
        )
        write_report(folder, "data_audit.md", "# Data audit\n\n" + desc)
    theory = """# Probability and convergence

Let P be the row transition on real user and activity states. Remove dummy aggregates. Require positive friendship degree and an active trusted seed. At a user, a missing activity row sends the activity budget to trusted activities. At a forward with no available source, its source budget also restarts there. Positive ownership guarantees a return-to-user denominator.

Fix a seed s. From a user, at least alpha+beta reaches some user after one step, followed by probability alpha/|S| of a restart to s. From an activity the corresponding first-step lower bound is 1-alpha-gamma. Therefore every row of P² has mass at least delta=min(alpha+beta,1-alpha-gamma)*alpha/|S| at s. Removing that shared mass leaves a stochastic remainder with coefficient 1-delta. Iterating the two-step L1 contraction yields a stationary-error bound of 2(1-delta)^floor(t/2). The validation evaluates the iteration budget with log1p(-delta). Rows and both initial distributions are checked on small finite matrices.

The legacy zero-friend row has zero outgoing friendship mass; the controlled operator rejects such an input. A residual between consecutive states in L2 and distance to the stationary distribution in L1 are separate measurements. The no-restart ablation does not inherit this contraction result. No ranking guarantee follows from a probability-mass bound.
"""
    write_report(folder, "theory_clarifications.md", theory)
    write_report(
        folder,
        "fairness_audit.md",
        """# Paired graph protocol

Source events, seed IDs and their independent streams are shared within each scene. Both representations use one directed mention/follow ledger and the same friendship matrix. Aggregation groups by (kind, owner). The binary adapters binarize each relation separately. Weighted SAN counts include both owner and mention contributions and source-path counts. VUA recalculates coupling on the extended creation set and includes incoming follow paths through virtual creators in the score denominator. VAU adds seed-user endpoints for each mentionless activity as in §7.2. A dangling follow row sends its whole mass to trusted activities at every follow substep. All new propagation uses float64.

Legacy includes injected likes and maintains the explicit restart matrix. Full-relations SRA includes stored natural and synthetic like counts; the friendship control uses friendship only. See raw/events, summary/mapping_audit.csv, summary/implementation_equivalence.csv and summary/runtime_legacy_vs_optimized.csv.

Rank-budget ties use expected positive counts. Core scores use the unknown-only population. ROC-AUC including seeds is explicitly labeled legacy_auc_all. The current benchmark runs on a shared CPU host. Hot timing excludes transformations already done in the parent, with event-expansion and attack time in separate columns. Cold timing parses raw files for each method run. Peak RSS includes the interpreter and inherited graph pages. Independent repeats do not imply independent real Sybil populations.
""",
    )
    write_report(
        folder,
        "baseline_sources.md",
        """# Implemented comparisons

- SAN, VUA and VAU were independently implemented from Zhang et al., Algorithms 1–5. Creation and mention contribute independently to the return transition; normalization includes incoming follow paths ending through creation. The four-activity Figure 2(b) and the ScaSAN seven-activity toy have separate IDs. [Paper](https://www.cse.cuhk.edu.hk/~cslui/PUBLICATION/TDSC-23a.pdf)
- SybilRank uses uniform seed mass, an early-stopped friendship walk for ceil(log2 N) steps and degree normalization. [Cao et al.](https://www.usenix.org/conference/nsdi12/technical-sessions/presentation/cao)
- SybilSCAR-C uses linearized residual propagation with constant residual weight 1/(4 maximum degree) and signed priors. Honest-only and balanced-label rows are separate. Additional SybilBelief and model-specific Transformers were outside the implemented baseline set. [SybilSCAR paper](https://people.duke.edu/~zg70/papers/SybilSCAR.pdf)
- The supervised comparison is a generic two-layer GCN independently implemented using NumPy and SciPy. It uses no imported model weights. [GCN paper](https://arxiv.org/abs/1609.02907)
""",
    )
    write_report(
        folder,
        "gnn_protocol.md",
        """# Supervised comparison

For each D/F/I realization, a generic CPU GCN uses three observable structural features (log1p of degree, owned activity count, incoming mention weight), standardized on the unlabeled graph. Each of the two layers uses symmetric adjacency normalization with self-loops. There are 3×16+16=64 trainable weights, one ReLU, and 100 full-batch updates with learning rate 0.05 and logistic loss on training users only. GCN and balanced SybilSCAR-C use identical training and evaluation masks, ten known humans and ten known synthetic Sybils on Facebook. User IDs and labels are excluded from the features. The propagation_seconds field for GCN includes its training and inference; it cannot be compared as a graph-walk iteration. The GCN uses a fixed epoch budget and has no stationary convergence test.
""",
    )
    dataset_status = folder / "external_status.json"
    if dataset_status.exists():
        d = json.loads(dataset_status.read_text())
        details = (
            "The adapter uses the official contiguous 70/20/10 split. Ten seeds are sampled from known training humans per repeat. "
            f"The active test set contains {d['tested_users']} accounts, including {d['tested_bots']} bots. "
            "Two undirected binary graphs use follow only or follow plus mention, reply and quote. "
            "Original data license: CC BY-NC-ND 4.0. [Source and annotation](https://github.com/GraphDetec/MGTAB)"
            if d.get("dataset") == "MGTAB" and d["status"] == "completed"
            else "The TwiBot adapter uses the official test split on reciprocal links. [Dataset access](https://github.com/LuoUndergradXJTU/TwiBot-22)"
        )
        if d["status"] == "blocked":
            details = "Dataset access or missing file details are recorded in external_status.json."
        write_report(
            folder,
            "datasets.md",
            "# External data\n\n"
            + d.get("reason", d.get("scope", ""))
            + "\n\n"
            + details
            + "\n",
        )
    core = [r for r in good if r["study"] == "core"]
    lines = []

    def quantities(method, scenario, metric):
        a = [
            r[metric]
            for r in core
            if r["method"] == method and r["scenario"] == scenario
        ]
        if not a:
            return "unmeasured"
        sd = f" ± {np.std(a, ddof=1):.4f}" if len(a) > 1 else ""
        return f"{np.mean(a):.4f}{sd} (n={len(a)})"

    if core:
        lines += [
            "On the original semi-synthetic Facebook block, all methods within a replicate used the same graph and trusted seeds. ROC-AUC and average precision exclude the labeled seeds.",
            f"Under default shared relations, SybilScaRepAct obtained ROC-AUC {quantities('agg_sra', 'D', 'roc_auc')} and AP {quantities('agg_sra', 'D', 'ap')}. The event-level VUA obtained ROC-AUC {quantities('raw_vua', 'D', 'roc_auc')} and AP {quantities('raw_vua', 'D', 'ap')}.",
            f"The strong incoming condition reduced the mean SybilScaRepAct ROC-AUC to {quantities('agg_sra', 'I', 'roc_auc')}; its AP was {quantities('agg_sra', 'I', 'ap')}.",
            "The AUC and AP comparisons above summarize variation within one synthetic block. Multi-block results are reported separately.",
        ]
    cuts = [
        r
        for r in good
        if r["study"] == "sweep"
        and r["scenario"].startswith("vfa_")
        and r["method"] == "agg_sra"
    ]
    if cuts:
        ordered = sorted(cuts, key=lambda r: r["vfa"])
        lo, hi = ordered[0], ordered[-1]
        lines.append(
            f"The observed friendship cut grew from {lo['cut']:.0f} to {hi['cut']:.0f} between the two endpoint settings, with conductance increasing from {lo['conductance']:.3f} to {hi['conductance']:.3f}."
        )
    if dataset_status.exists() and d["status"] == "blocked":
        lines.append(
            "The Facebook findings establish performance on semi-synthetic labels. Evaluation on an independently labeled OSN remains open."
        )
    elif dataset_status.exists() and d.get("dataset") == "MGTAB":
        lines.append(
            f"We also evaluated user-graph baselines on the MGTAB real bot labels ({d['tested_users']} held-out active test accounts). Per-tweet ownership and source identities are unavailable in this release, limiting what this result establishes about ScaSAN."
        )
    write_report(
        folder,
        "metric_summary.md",
        "# Benchmark measurements\n\n" + "\n\n".join(lines) + "\n",
    )
