"""Stable command names in experiment execution order."""

MEASUREMENT_TASKS = (
    "paper-reproduction",
    "walk-validation",
    "virtual-relations",
    "representation",
    "restart-protocol",
    "ranking",
    "randomness",
    "network-blocks",
    "graph-size",
    "activity-scaling",
    "conductance",
    "stopping-rules",
    "classical-baselines",
    "components",
    "user-scaling",
    "community-sampling",
    "incoming-crossover",
    "account-labels",
    "graph-learning",
    "measurement-report",
)

ANALYSIS_TASKS = (
    "score-audit",
    "event-ledger",
    "reference-walks",
    "virtual-edge-grid",
    "stationary-accuracy",
    "rank-diagnostics",
    "paired-statistics",
    "timing",
    "incoming-stress",
    "label-budgets",
    "external-data",
    "report",
)

MEASUREMENT_GROUPS = ("smoke", "core", "robustness", "scale", "extended")
ANALYSIS_GROUPS = {
    "test-analysis": (),
    "analysis-core": tuple(range(7)),
    "analysis-extensions": (8, 9, 10),
}
