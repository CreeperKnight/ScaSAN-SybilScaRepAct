# Extra experiment measurements

Run `./scripts/extra_experiments.sh TASK [options]` from the repository root. Each name below selects a task. Several tasks reuse the same method runs on paired graphs and seeds.

| Task | What it measures |
| --- | --- |
| `paper-reproduction` | Rebuild the toy and Facebook benchmarks, then check event and aggregate counts. |
| `walk-validation` | Validate stochastic transitions, stationary solutions and two-step bounds against dense reference graphs. |
| `virtual-relations` | Compare virtual user-to-activity and activity-to-user transitions, including a parameter sweep. |
| `representation` | Compare event-level and aggregated SAN, VUA and SRA under varied activity. |
| `restart-protocol` | Compare shared relations, likes, and explicit and implicit restarts. |
| `ranking` | Measure ROC, average precision and inspection budgets after excluding seeds. |
| `randomness` | Separate seed variation from event variation and compare paired draws. |
| `network-blocks` | Repeat on the original block and three disjoint blocks. |
| `graph-size` | Measure typed edges, array sizes and peak process memory. |
| `activity-scaling` | Scale activity by 1, 2, 4 and 8 at fixed user count under two growth mechanisms. |
| `conductance` | Compare cross-region friendships, internal edge weight, conductance and ranking. |
| `stopping-rules` | Compare stopping conditions, reference error and cold execution time. |
| `classical-baselines` | Compare SybilRank, SybilSCAR-C and the friendship-only baseline. |
| `components` | Ablate restart, fallback, relation types, weights and degree normalization. |
| `user-scaling` | Measure time and memory at five nested user counts. |
| `community-sampling` | Compare sampled friendship endpoints, noncontiguous blocks and joint conditions. |
| `incoming-crossover` | Compare incoming activity, partition quality and crossover with the friendship baseline. |
| `account-labels` | Evaluate user-graph baselines on held-out labeled accounts. |
| `graph-learning` | Compare a two-layer GCN with SybilSCAR-C at the same label budget. |
| `measurement-report` | Assemble measured tables, charts, operating points and the experiment summary. |

## Run the full measurement sequence

```bash
./scripts/extra_experiments.sh paper-reproduction
./scripts/extra_experiments.sh walk-validation
./scripts/extra_experiments.sh core --workers 4
./scripts/extra_experiments.sh robustness --workers 4
./scripts/extra_experiments.sh scale
./scripts/extra_experiments.sh extended --workers 4
./scripts/extra_experiments.sh account-labels --external-data data/mgtab
./scripts/extra_experiments.sh measurement-report
```

The default measurement directory is `results/extra/measurements/`. For an independent run, pass the same `--output DIR` to each command. For a quick check, run `./scripts/extra_experiments.sh smoke`. Its default destination is `results/extra/pilot/`. Timing trials run serially; `--workers` controls independent accuracy trials. Set `PYTHON_BIN` to choose the interpreter.

## Outputs and protocols

- `manifest.json` records input, configuration and numerical source hashes. Compatible runs reuse finished method records and retry failed or incomplete work.
- `raw/runs.csv` indexes method runs. Run JSON, event endpoints, trust scores, labels, evaluation masks, traces and precision–recall curves are under `raw/`. Graph and seed identifiers allow paired comparisons. Individual records stay local.
- `summary/measurement_comparison.csv`, `paired_deltas.csv`, `block_variance.csv`, `stationary_reference.csv` and `cold_timing.csv` contain the main metrics. `task_status.csv` records completion and blockers.
- Sybils are the positive class. Lower trust scores receive higher review priority. Unknown-only metrics exclude trusted seeds. Average precision uses step integration. Trapezoidal PR area is recorded separately. At a tied inspection boundary, true positives use expected membership within the tie group.
- Warm timing starts from the prepared event graph. Cold timing starts a new interpreter and reads both raw gzip files. The operating system file cache may carry over. Peak RSS is the process high-water mark.
- MGTAB uses the released account split and a common held-out set for its two user graphs. The Tensor reader uses CPU PyTorch. The optional TwiBot adapter accepts `label.csv`, `split.csv` and `edge.csv` in the directory passed to `--external-data`.

The [extra experiment guide](README.md) contains input locations, analysis commands, recorded timings and published figures.
