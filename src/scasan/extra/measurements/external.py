"""TwiBot-22-format adapter for the limited friendship-only external track."""

import csv
from pathlib import Path
from time import perf_counter

import numpy as np

from .metrics import ranking
from .runner import csvfile, filehash, jsonfile
from .walks import incidence, _row_normalize, totals


def read_rows(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as f:
        yield from csv.DictReader(f)


def external(directory, folder, config):
    directory = Path(directory)
    archive = directory / "MGTAB.zip" if directory.is_dir() else directory
    if archive.is_file() and archive.suffix == ".zip":
        from .outputs.mgtab import evaluate

        return evaluate(archive, folder, config)
    if directory.name.lower() in {"mgtab", "mgtab.zip"}:
        jsonfile(
            folder / "external_status.json",
            dict(
                status="blocked",
                dataset="MGTAB",
                reason="Place the official MGTAB.zip in data/mgtab or pass its archive path via --external-data.",
                source="https://github.com/GraphDetec/MGTAB",
            ),
        )
        return
    required = [directory / n for n in ("split.csv", "label.csv", "edge.csv")]
    if not all(p.is_file() for p in required):
        jsonfile(
            folder / "external_status.json",
            dict(
                status="blocked",
                missing=[str(p) for p in required if not p.is_file()],
                reason="The official labeled TwiBot release requires institutional access. The public TwiBot-20 sample omits labels. Supply the released CSVs with --external-data.",
                source="https://github.com/LuoUndergradXJTU/TwiBot-22",
                scope="reciprocal friendship-only",
            ),
        )
        return
    labels = {r["id"]: r["label"] for r in read_rows(required[1])}
    split = {r["id"]: r["split"] for r in read_rows(required[0])}
    ids = sorted(set(labels) & set(split))
    index = {v: i for i, v in enumerate(ids)}
    left, right = [], []
    for r in read_rows(required[2]):
        a, b = r["source_id"], r["target_id"]
        if (
            r["relation"] not in {"follow", "friend", "follower", "following"}
            or a not in index
            or b not in index
            or a == b
        ):
            continue
        if r["relation"] == "follower":
            a, b = b, a
        left.append(index[a])
        right.append(index[b])
    matrix = incidence(left, right, np.ones(len(left)), (len(ids), len(ids)))
    matrix = (matrix.minimum(matrix.T) > 0).astype(float)
    degree = totals(matrix)
    active = degree > 0
    y = np.array([int(labels[u] == "bot") for u in ids])
    known = np.array([labels[u] in {"bot", "human"} for u in ids])
    train = np.array([split[u] == "train" for u in ids]) & known & active & (y == 0)
    test = np.array([split[u] == "test" for u in ids]) & known & active
    if train.sum() < config["seed_count"] or len(np.unique(y[test])) != 2:
        raise ValueError(
            "insufficient labeled training humans or test classes on the reciprocal graph"
        )
    trans = _row_normalize(matrix)
    rows = []
    for r in range(config["core_repeats"]):
        rng = np.random.default_rng([config["seed"], r])
        seeds = rng.choice(np.flatnonzero(train), config["seed_count"], replace=False)
        init = np.zeros(len(ids))
        init[seeds] = 1 / len(seeds)
        for method in ("sybilrank", "friendship"):
            start = perf_counter()
            state = init.copy()
            limit = (
                int(np.ceil(np.log2(active.sum())))
                if method == "sybilrank"
                else config["maximum"]
            )
            for it in range(1, limit + 1):
                updated = state @ trans
                if method == "friendship":
                    updated = 0.9 * updated + 0.1 * init
                residual = np.linalg.norm(updated - state)
                state = updated
                if method == "friendship" and residual <= config["epsilon"]:
                    break
            score = np.divide(state, degree, out=np.zeros(len(ids)), where=active)
            m, _ = ranking(y, score, test)
            rows.append(
                dict(
                    method=method,
                    repeat=r,
                    eval_scope="official_test_active_reciprocal",
                    iterations=it,
                    propagation_and_score_seconds=perf_counter() - start,
                    **m,
                )
            )
    csvfile(folder / "summary" / "external_dataset_metrics.csv", rows)
    jsonfile(
        folder / "external_status.json",
        dict(
            status="completed",
            scope="friendship-only; active reciprocal subset",
            tested_users=int(test.sum()),
            n_labeled_users=len(ids),
            n_active=int(active.sum()),
            files={p.name: filehash(p) for p in required},
        ),
    )
