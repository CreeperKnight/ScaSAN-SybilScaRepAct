from dataclasses import replace

import numpy as np
import pytest
from scipy import sparse

from scasan.extra.measurements.checks import reference_figure, validate
from scasan.extra.measurements.data import cut_stats, expand, volumes
from scasan.extra.measurements.metrics import ranking
from scasan.extra.measurements.walks import SAN, SRA, represent


def test_published_figures_and_dense_transitions(tmp_path):
    validate(tmp_path)


def test_virtual_degeneracy_multiple_steps():
    g = reference_figure()
    g = replace(
        g,
        creators=np.r_[g.creators, 1],
        kinds=np.r_[g.kinds, 0],
        mentions=sparse.vstack((g.mentions, sparse.csr_matrix((1, 5)))),
        follows=sparse.block_diag((g.follows, sparse.csr_matrix((1, 1)))),
    )
    left = SAN(represent(g), [2], virtual="none", k=2, activity_steps=3)
    right = SAN(represent(g), [2], virtual="vua", k=2, activity_steps=3)
    rng = np.random.default_rng(25)
    x = rng.dirichlet(np.ones(10))
    np.testing.assert_allclose(left.step(x), right.step(x), atol=1e-13)
    from scasan.algorithms import SybilSocActOperator

    explicit = SybilSocActOperator(g, np.array([2]), k=2, activity_steps=3)
    np.testing.assert_allclose(left.step(x), explicit.step(x), atol=1e-13)


def test_boundaries():
    g = reference_figure()
    for seeds in ([], [1], [-1], [5]):
        with pytest.raises(ValueError):
            SRA(represent(g), seeds)
    one = replace(g, friendship=sparse.csr_matrix(g.friendship.shape))
    with pytest.raises(ValueError, match="positive"):
        SAN(represent(one), [2])
    with pytest.raises(ValueError):
        SRA(represent(g), [2], gamma=-1)
    missing = replace(g, follows=sparse.csr_matrix(g.follows.shape))
    op = SRA(represent(missing), [2])
    for state in np.eye(op.initial().size):
        assert op.step(state).min() >= 0
        assert op.step(state).sum() == pytest.approx(1.0)


@pytest.mark.parametrize("trust", [[0, 0, 0, 0], [3, 2, 1, 0], [0, 1, 2, 3]])
def test_ranking(trust):
    y = np.array([0, 0, 1, 1])
    m, _ = ranking(y, trust, np.ones(4, bool), budgets=(1, 8))
    from sklearn.metrics import average_precision_score, roc_auc_score

    assert m["roc_auc"] == pytest.approx(roc_auc_score(y, -np.array(trust)))
    assert m["ap"] == pytest.approx(average_precision_score(y, -np.array(trust)))
    assert m["precision_at_8"] is None
    if not any(trust):
        assert m["precision_at_1"] == 0.5
    m, _ = ranking(y, trust, np.array([0, 1, 1, 1], bool))
    assert m["n_eval"] == 3


def test_invalid_scores():
    for y, s in (([0, 0], [0, 1]), ([0, 1], [1, np.nan])):
        with pytest.raises(ValueError):
            ranking(y, s, np.ones(2, bool))


def test_cut_and_expansion():
    g = reference_figure()
    cut = cut_stats(g)
    assert cut["cut"] == 4
    assert cut["conductance"] == pytest.approx(4 / 6)
    for variant in ("repeat_existing", "new_relations"):
        bigger = expand(g, 3, variant, 17)
        assert bigger.n_activities == 3 * g.n_activities
        np.testing.assert_equal(volumes(bigger), 3 * volumes(g))
        for k in ("mentions", "follows"):
            assert (
                getattr(represent(bigger, True).graph, k).sum()
                == getattr(bigger, k).sum()
            )


def test_cli_resumes_and_scores_recompute(tmp_path):
    from scasan.extra.cli import main
    from pathlib import Path
    import json, yaml

    cfg = yaml.safe_load(Path("configs/extra_measurements.yaml").read_text())
    cfg["core_methods"] = ["raw_vua", "agg_sra"]
    config = tmp_path / "study.yaml"
    config.write_text(yaml.safe_dump(cfg))
    output = tmp_path / "run"
    args = ["smoke", "--config", str(config), "--output", str(output)]
    main(args)
    checkpoints = sorted((output / "raw/runs").glob("*.json"))
    assert len(checkpoints) == 2
    versions = [p.stat().st_mtime_ns for p in checkpoints]
    main(args)
    assert [p.stat().st_mtime_ns for p in checkpoints] == versions
    row = json.loads(checkpoints[0].read_text())
    scores = output / row["scores_path"]
    with np.load(scores) as raw:
        computed, _ = ranking(raw["labels"], raw["scores"], raw["eval_mask"])
    assert computed["ap"] == row["ap"]
    scores.unlink()
    main(args)
    assert scores.is_file() and checkpoints[0].stat().st_mtime_ns != versions[0]
    cfg["seed"] += 1
    config.write_text(yaml.safe_dump(cfg))
    with pytest.raises(SystemExit, match="fingerprint"):
        main(args)


def test_external_labels_and_split_are_explicit(tmp_path):
    from scasan.extra.measurements.external import external
    import csv

    data = tmp_path / "dataset"
    data.mkdir()
    (data / "label.csv").write_text("id,label\nu0,bot\nu1,human\nu2,bot\nu3,human\n")
    (data / "split.csv").write_text("id,split\nu0,test\nu1,train\nu2,valid\nu3,test\n")
    (data / "edge.csv").write_text(
        "source_id,target_id,relation\n"
        + "".join(f"u{i},u{j},follow\n" for i in range(4) for j in range(4) if i != j)
    )
    out = tmp_path / "result"
    external(
        data,
        out,
        dict(seed_count=1, core_repeats=1, seed=23, epsilon=0.001, maximum=1000),
    )
    with (out / "summary/external_dataset_metrics.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert {r["method"] for r in rows} == {"sybilrank", "friendship"}
    assert all(r["n_eval"] == "2" and r["n_positive"] == "1" for r in rows)


def test_mgtab_uses_held_out_real_labels(tmp_path):
    import csv
    from io import BytesIO
    from zipfile import ZipFile
    from scasan.extra.measurements.external import external

    torch = pytest.importorskip("torch")
    n = 30
    ids = torch.arange(n)
    archive = tmp_path / "MGTAB.zip"
    tensors = dict(
        labels_bot=ids % 2,
        edge_index=torch.stack((ids, (ids + 1) % n)),
        edge_type=torch.zeros(n, dtype=torch.int64),
    )
    with ZipFile(archive, "w") as z:
        for name, value in tensors.items():
            buf = BytesIO()
            torch.save(value, buf)
            z.writestr(f"MGTAB/{name}.pt", buf.getvalue())
    out = tmp_path / "output"
    external(
        archive,
        out,
        dict(seed=10, seed_count=2, core_repeats=1, maximum=1000, epsilon=0.001),
    )
    with (out / "summary/external_dataset_metrics.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 6
    for row in rows:
        with np.load(out / row["scores_path"]) as z:
            assert np.flatnonzero(z["eval_mask"]).tolist() == [27, 28, 29]
            assert np.flatnonzero(z["seed_mask"]).max() < 21
            assert not z["labels"][z["seed_mask"]].any()
