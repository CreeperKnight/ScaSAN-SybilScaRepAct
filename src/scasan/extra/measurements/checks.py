"""Auditable fixtures from the two distinct papers and independent dense references."""

from pathlib import Path

import numpy as np
from scipy import sparse

from scasan.algorithms import ScaSANOperator, SybilSocActOperator
from scasan.attacks import without_natural_likes
from scasan.graph import ActivityGraph, ScaSANGraph
from scasan.metrics import auc_from_scores
from .data import volumes
from .runner import csvfile, jsonfile
from .walks import SAN, SRA, incidence, iterate, represent
from scasan.synthetic import toy_graphs


def reference_figure():
    _, g = toy_graphs()
    creator = np.array([0, 2, 3, 4])
    return ActivityGraph(
        g.user_ids,
        g.friendship,
        creator,
        np.array([0, 1, 0, 1]),
        incidence([0, 1], [1, 0], np.ones(2), (4, 5)),
        incidence([1, 3, 3], [0, 1, 2], np.ones(3), (4, 4)),
        3,
    )


def dense_cross(g, seeds, virtual):
    # TDSC Algorithm 1 counts both edge types if creator and mention coincide.
    n, a = g.n_users, g.n_activities
    C = np.zeros((n, a))
    C[g.creators, np.arange(a)] = 1
    M = np.asarray(g.mentions.toarray() > 0, dtype=float)
    if virtual == "vua":
        C[np.ix_(C.sum(axis=1) == 0, np.isin(g.creators, seeds))] = 1
    if virtual == "vau":
        M[np.ix_(M.sum(axis=1) == 0, seeds)] = 1
    cross = np.block(
        [[np.diag((C.sum(axis=1) == 0).astype(float)), C], [C.T + M, np.zeros((a, a))]]
    )
    return cross / cross.sum(axis=1)[:, None]


def validate(folder):
    params = dict(alpha=0.1, beta=0.04, gamma=0.425, lambda1=2.0, lambda2=3.0)
    records = []
    validation = []
    converg = []
    for label, raw in (
        ("tdsc_fig2b", reference_figure()),
        ("scasan_toy", toy_graphs()[1]),
    ):
        seeds = np.array([2])
        n = raw.n_users
        for virtual in ("none", "vua", "vau"):
            for k in range(6):
                op = SAN(represent(raw), seeds, virtual=virtual, k=k)
                eye = np.eye(n + raw.n_activities)
                matrix = np.stack([op.step(x) for x in eye])
                dense = dense_cross(raw, seeds, virtual)
                cross = np.stack([np.concatenate(op.cross(x[:n], x[n:])) for x in eye])
                np.testing.assert_allclose(cross, dense, atol=1e-13, rtol=0)
                np.testing.assert_allclose(matrix.sum(axis=1), 1, atol=1e-12, rtol=0)
                assert matrix.min() >= -1e-14
                state, trace = iterate(op)
                auc = auc_from_scores(state[:n] / op.divisor, raw.n_honest)
                if label == "tdsc_fig2b" and virtual == "vua":
                    assert auc == 1
                validation.append(
                    dict(
                        graph=label,
                        virtual=virtual,
                        k=k,
                        auc=auc,
                        iterations=len(trace),
                        cross_error=float(np.abs(dense - cross).max()),
                        virtual_edges=op.virtual_edges,
                    )
                )
                if virtual == "none":
                    legacy = SybilSocActOperator(raw, seeds, k=k)
                    err = np.abs(matrix - np.stack([legacy.step(x) for x in eye])).max()
                    assert err < 1e-12
                    records.append(
                        dict(graph=label, method="SAN", k=k, one_hot_error=err)
                    )
        op = SRA(represent(raw, True), seeds, **params)
        eye = np.eye(op.initial().size)
        p = np.stack([op.step(x) for x in eye])
        np.testing.assert_allclose(p.sum(axis=1), 1, atol=1e-12, rtol=0)
        delta = min(1 - 0.1 - 0.425, 0.1 + 0.04) * 0.1
        two = p @ p
        common = float(two.min(axis=0).sum())
        assert common + 1e-12 >= delta
        a = p.T - np.eye(len(p))
        a[-1] = 1
        rhs = np.zeros(len(p))
        rhs[-1] = 1
        stationary = np.linalg.solve(a, rhs)
        np.testing.assert_allclose(stationary @ p, stationary, atol=1e-12)
        for name, x in (
            ("seed", op.initial()),
            ("uniform", np.full(len(p), 1 / len(p))),
        ):
            eps = 0.001
            bound = 2 * int(np.ceil(np.log(eps / 2) / np.log1p(-delta)))
            diff = np.linalg.norm(x @ np.linalg.matrix_power(p, bound) - stationary, 1)
            assert diff <= eps
            converg.append(
                dict(
                    graph=label,
                    initial=name,
                    delta=delta,
                    two_step_common=common,
                    bound=bound,
                    stationary_error_l1=diff,
                    stationary_residual_l1=np.linalg.norm(
                        stationary @ p - stationary, 1
                    ),
                )
            )
    g, raw = toy_graphs()
    # Old toy uses weighted friendship, raw SAN toy stores only its support.
    from dataclasses import replace

    raw = replace(raw, friendship=g.friendship)
    old = ScaSANOperator(without_natural_likes(g), np.array([2]), **params)
    op = SRA(represent(raw, True), np.array([2]), **params)
    eye = np.eye(old.size)
    error = max(np.max(np.abs(old.step(x) - op.step(x))) for x in eye)
    assert error < 1e-12
    records.append(dict(graph="scasan_toy", method="SRA", one_hot_error=error))
    csvfile(folder / "summary" / "implementation_equivalence.csv", records)
    csvfile(folder / "summary" / "vua_validation.csv", validation)
    csvfile(folder / "summary" / "convergence_validation.csv", converg)
    toy_sensitivity(folder)


def toy_sensitivity(folder):
    """100 copies with linked seeds and Sybils, following §7.3 of [5]."""
    rows = []
    for name, g in (("tdsc", reference_figure()), ("scasan", toy_graphs()[1])):
        copies = 100
        friends = sparse.block_diag([g.friendship] * copies, format="csr")
        inter = np.arange(copies - 1) * g.n_users
        left = np.r_[inter + 2, inter + 3]
        right = left + g.n_users
        friends += incidence(
            np.r_[left, right],
            np.r_[right, left],
            np.ones(2 * left.size),
            friends.shape,
        )
        owners = np.concatenate([g.creators + i * g.n_users for i in range(copies)])
        kinds = np.tile(g.kinds, copies)
        mentions = sparse.block_diag([g.mentions] * copies, format="csr")
        follows = sparse.block_diag([g.follows] * copies, format="csr")
        n = friends.shape[0]
        seeds = np.arange(copies) * g.n_users + 2
        labels = np.tile(np.arange(g.n_users) >= g.n_honest, copies)
        from .metrics import ranking

        for fraction in (0.0, 0.1, 0.3, 0.5, 1.0):
            # Extend a fixed prefix, adding a real activity owned by formerly inactive analysis.
            extra = int(copies * fraction)
            grid = np.arange(extra)
            graph = ActivityGraph(
                np.arange(n),
                friends,
                np.r_[owners, grid * g.n_users + 1],
                np.r_[kinds, np.zeros(extra)],
                sparse.vstack(
                    [
                        mentions,
                        incidence(
                            grid, grid * g.n_users + 2, np.ones(extra), (extra, n)
                        ),
                    ]
                ),
                sparse.block_diag([follows, sparse.csr_matrix((extra, extra))]),
                n,
            )
            for method in ("san", "vua", "vau", "sra"):
                r = represent(graph, method == "sra")
                op = (
                    SRA(r, seeds)
                    if method == "sra"
                    else SAN(r, seeds, virtual="none" if method == "san" else method)
                )
                state, tr = iterate(op)
                scores = state[:n] / op.divisor
                known = np.ones(n, bool)
                known[seeds] = False
                m, _ = ranking(labels, scores, known)
                rows.append(
                    dict(
                        graph=name,
                        copies=copies,
                        extended_fraction=fraction,
                        inactive_rate=float(1 - np.unique(graph.creators).size / n),
                        method=method,
                        iterations=len(tr),
                        eval_scope="unknown_only",
                        **m,
                    )
                )
    csvfile(folder / "summary" / "inactive_sensitivity.csv", rows)


def audit(data, folder):
    import gzip

    raw = ActivityGraph.load(data)
    original = ScaSANGraph.load(data)
    g = without_natural_likes(original)
    rep = represent(raw, True)
    agg = rep.graph
    from .data import graph_stats
    from .runner import array_bytes

    base_rows = []
    for label, r in (("raw", represent(raw)), ("aggregate", rep)):
        base_rows.append(
            dict(representation=label, graph_bytes=array_bytes(r), **graph_stats(r))
        )
    csvfile(folder / "summary/base_graph_stats.csv", base_rows)
    # Audit the actual sparse weights before testing stochasticity on sampled states.
    boundary = []
    seeds = np.flatnonzero(g.activity_count[: raw.n_honest] == 9)[:10]
    for method, r in (
        ("raw_san", represent(raw)),
        ("raw_vua", represent(raw)),
        ("agg_sra", rep),
    ):
        matrices = (r.graph.friendship, r.graph.follows, r.graph.mentions)
        if any(np.any(m.data < 0) or not np.isfinite(m.data).all() for m in matrices):
            raise ValueError("negative or nonfinite input event weights")
        op = (
            SRA(r, seeds)
            if method == "agg_sra"
            else SAN(r, seeds, virtual="vua" if method == "raw_vua" else "none")
        )
        state = np.random.default_rng(2025).random(op.initial().size)
        state /= state.sum()
        for t in range(1, 4):
            state = op.step(state)
            err = abs(state.sum() - 1)
            if err > 1e-10 or state.min() < -1e-12:
                raise AssertionError(method)
            boundary.append(
                dict(
                    method=method,
                    step=t,
                    state_dim=len(state),
                    min_mass=float(state.min()),
                    mass_error=err,
                    graph="before_cross_region_edges",
                )
            )
    csvfile(folder / "summary/transition_diagnostics.csv", boundary)
    h = raw.n_honest
    rows = []
    for k, start in enumerate(("created", "forwarded")):
        mask = agg.kinds == k
        owners = agg.creators[mask]
        proj = incidence(
            owners,
            np.arange(owners.size),
            np.ones(owners.size),
            (raw.n_users, owners.size),
        )
        count = np.bincount(owners, weights=rep.ownership[mask], minlength=raw.n_users)
        ref = (g.create_count, g.forward_count)[k]
        rows.append(
            dict(
                relation="ownership_" + start,
                mismatch=int(np.count_nonzero(count - ref)),
            )
        )
        rows.append(
            dict(
                relation="mention_" + start,
                mismatch=(
                    proj @ agg.mentions[mask] - getattr(g, "mention_" + start)
                ).nnz,
            )
        )
        fmask = agg.kinds == 1
        left = incidence(
            agg.creators[fmask],
            np.arange(fmask.sum()),
            np.ones(fmask.sum()),
            (raw.n_users, fmask.sum()),
        )
        rows.append(
            dict(
                relation="source_" + start,
                mismatch=(
                    left @ agg.follows[fmask][:, mask] @ proj.T
                    - getattr(g, "forward_to_" + start)
                ).nnz,
            )
        )
    rawdir = Path(data).parent.parent / "raw"
    raw_counts = {}
    for path in rawdir.glob("*.gz"):
        with gzip.open(path, "rb") as f:
            raw_counts[path.name] = sum(bool(line.strip()) for line in f)
    from scasan.preprocess import read_edge_rows

    pairs = read_edge_rows(rawdir / "facebook-links.txt.gz")
    u, v = np.searchsorted(raw.user_ids[:h], pairs.T)
    directed = incidence(u, v, np.ones(u.size), (h, h))
    directed.setdiag(0)
    directed.eliminate_zeros()
    directed = (directed > 0).astype(float)
    undirected = (directed + directed.T) > 0
    report = dict(
        raw_counts=raw_counts,
        original_submission_commit=None,
        n_honest=h,
        n_sybil=raw.n_users - h,
        unique_input_directions=directed.nnz,
        mutual_input_pairs=directed.minimum(directed.T).nnz // 2,
        symmetrized_pairs_before_repair=undirected.nnz // 2,
        activities_honest=int((raw.creators < h).sum()),
        activities_sybil=int((raw.creators >= h).sum()),
        shared_volumes=volumes(raw).tolist(),
        legacy_volumes_no_natural_likes=g.interaction_volumes(),
        aggregate_dummy_slots=2 * raw.n_users - agg.n_activities,
        measured_compression=(raw.n_users + raw.n_activities)
        / (agg.n_users + agg.n_activities),
        honest_undirected_post_repair=raw.friendship[:h, :h].nnz // 2,
        raw_likes="natural likes stored by owner/kind only; individual liked event IDs are unavailable",
        source_type="Injected forward adds a relation between existing activities.",
        mapping=rows,
    )
    jsonfile(folder / "data_audit.json", report)
    csvfile(folder / "summary" / "mapping_audit.csv", rows)
    return report
