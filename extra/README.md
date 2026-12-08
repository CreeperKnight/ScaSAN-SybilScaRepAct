# Extra experiments

Run the commands below from the repository root on Linux with Python 3.10 or newer. The main-paper pipeline uses `scripts/reproduce.sh`. All extra experiments and their figures use `scripts/extra_experiments.sh`.

```bash
python -m pip install -e '.[test,extra]'
./scripts/extra_experiments.sh --help
```

Use an activated environment or set `PYTHON_BIN` to the desired interpreter. The recorded runs used Python 3.10, NumPy 2.2.6, SciPy 1.14.1, scikit-learn 1.7.2 and pandas 2.3.3.

## Figures and published results

The [measurement comparison](results/measurement_comparison.csv) and [related tables](results/) cover the main comparison, block variance, ablations and timing. The [analysis tables](results/) include the paired comparisons, label budgets, external benchmarks and all measured scenarios for the three figures. These are measurements from the recorded runs. The plotting command reads the checked-in tables and works in a fresh clone.

```bash
./scripts/extra_experiments.sh figures
# Use the full summary tables produced by a local run
./scripts/extra_experiments.sh figures --summary-dir results/extra/analysis/summary
```

| PDF | Source table | Values shown |
| --- | --- | --- |
| [activity_scaling.pdf](../figure/extra/activity_scaling.pdf) | `scale_activity.csv` | Median propagation time and peak RSS across five timings at each activity scale. Both growth mechanisms share the 1× baseline. |
| [incoming_stress.pdf](../figure/extra/incoming_stress.pdf) | `incoming_stress.csv` | Mean AUC across five paired draws for the low-activity endpoint strategy in scenarios D and F. |
| [review_budget.pdf](../figure/extra/review_budget.pdf) | `review_budget_metrics.csv` | Mean precision and recall across five paired draws in scenario D. All measured budgets and scenarios are in the table. |

PDF labels use Helvetica and Times with Computer Modern for the math symbol. The incoming-strength axis uses Arial Bold when installed, with a sans-serif fallback. The plotting code accepts `--output DIR` to change the PDF destination.

## Measurements

The [measurement stage guide](measurements.md) lists each of the 20 commands, the group order for a full rerun, the metrics and the external-data protocol. The default [measurement configuration](../configs/extra_measurements.yaml) uses the Facebook inputs tracked in this repository. A smoke run writes its own pilot output.

```bash
./scripts/extra_experiments.sh smoke --output results/extra/pilot
./scripts/extra_experiments.sh virtual-relations --workers 4
```

A full run writes the method records, paired scores, summaries and report to `results/extra/measurements/`. For the account-label and external-data tasks, install the optional tensor reader with `python -m pip install -e '.[mgtab]'` and place the authors’ archive at `data/mgtab/MGTAB.zip`. The Cresci measurements use `data/extra_external/cresci-2015.csv.tar.gz`. Obtain the external data from the original distributors. [MGTAB](https://github.com/GraphDetec/MGTAB) and [Cresci-2015](https://botometer.osome.iu.edu/bot-repository/datasets/cresci-2015/cresci-2015.csv.tar.gz)

## Analysis

The analysis smoke test runs independently. To reproduce the measurements, first finish the measurement sequence, including `account-labels` and `measurement-report`. The analysis reads the measurement manifest, per-run scores and graph identities from the path in the [analysis configuration](../configs/extra_analysis.yaml). Run these groups in order.

```bash
./scripts/extra_experiments.sh test-analysis
./scripts/extra_experiments.sh analysis-core
./scripts/extra_experiments.sh timing
./scripts/extra_experiments.sh analysis-extensions
./scripts/extra_experiments.sh report
```

Each task can also be launched by name, for example `./scripts/extra_experiments.sh incoming-stress` after the core stages. Times below are observed durations of the recorded successful invocations on the original host. Some stages reused cached work.

| Stage | Measurement | Recorded time |
| --- | --- | ---: |
| score-audit | measurement data integrity, score audit and inspection budgets | 17 s |
| event-ledger | Rebuild graph and event ledger | 26 s |
| reference-walks | Validate SAN, VUA and VAU against a sparse reference | 33 s |
| virtual-edge-grid | VUA parameter grid, excluding later score export | 2 min 34 s |
| stationary-accuracy | Stationary accuracy and stopping criteria | 1 min 50 s |
| rank-diagnostics | Ranking, ties and group diagnostics | 39 s |
| paired-statistics | Paired statistics | 1 s |
| timing | Time and memory scaling | 9 min 14 s on resume. Recorded timed work across warmups and repeats was 14.3 min, plus setup. |
| incoming-stress | Incoming activity and relation-type comparisons | 3 min 53 s |
| label-budgets | Label-budget comparisons | 51 s |
| external-data | External labeled datasets | 13 s with a cached Cresci graph, excluding download and parsing |
| report | Assemble tables, reports, figures and checksums | 50 s |

The default output is `results/extra/analysis/`. The report task also writes `results/extra/extra_experiments.zip`. Its `summary/` contains the complete tables and `task_status.csv` records stage outcomes, including partial results. `commands.log` stores execution times. Use the same `--output DIR` across analysis stages for an independent run. The release tables contain aggregate and per-repeat metrics. On the original machine, `results/extra/recorded/` also contains the full set of recorded summary tables, arranged by measurement and analysis. Full working directories, account-level scores and external archives stay on the machine that runs the experiments.

To analyze an existing measurement run, pass `--measurements DIR` to each analysis command. For a historical run, pass its matching source snapshot with `--source-root DIR`. The score audit verifies recorded source and input hashes before reusing the scores. Use a separate analysis output directory for each measurement run.
