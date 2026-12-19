import json
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
import requests

import geneleak
from geneleak.cli import main
from geneleak.sources._http import download_file


def test_top_level_public_api_exports():
    for name in geneleak.__all__:
        assert hasattr(geneleak, name), f"missing export: {name}"
    assert geneleak.__version__ == "0.1.0"


def test_classify_outcome_rules():
    assert geneleak.classify_outcome(0.01, 0.001, 0.9, 1.0) == "reordered"
    assert geneleak.classify_outcome(0.20, 0.10, 0.3, 0.2) == "dissolved"
    assert geneleak.classify_outcome(0.50, 0.30, 0.85, 0.9) == "stable"
    assert geneleak.classify_outcome(0.10, 0.02, 0.85, 0.9) == "within noise"
    assert geneleak.classify_outcome(0.50, 0.50, 0.55, 0.9) == "within noise"


def test_compare_rankings_and_cli_test_ranking(tmp_path):
    rng = np.random.default_rng(7)
    models = [f"M{i}" for i in range(12)]
    truth = np.linspace(0.60, 0.90, len(models))
    shifted = truth.copy()
    shifted[-4:] -= 0.20

    usual = pd.DataFrame(
        np.clip(truth + rng.normal(0, 0.02, (50, len(models))), 0.05, 0.99), columns=models
    )
    ctrl_same = pd.DataFrame(
        np.clip(truth + rng.normal(0, 0.02, (50, len(models))), 0.05, 0.99), columns=models
    )
    ctrl_reordered = pd.DataFrame(
        np.clip(shifted + rng.normal(0, 0.02, (50, len(models))), 0.05, 0.99), columns=models
    )

    r_stable = geneleak.compare_rankings(usual, ctrl_same, n_boot=200, seed=0)
    assert r_stable["outcome"] == "stable"
    assert r_stable["tau"] > 0.85

    r_reord = geneleak.compare_rankings(usual, ctrl_reordered, n_boot=200, seed=0)
    assert r_reord["outcome"] == "reordered"
    assert r_reord["p_two"] < 0.05

    # Test CLI with per-unit tables and JSON output.
    usual_with_id = usual.copy()
    usual_with_id.insert(0, "term", [f"T{i}" for i in range(len(usual))])
    ctrl_with_id = ctrl_reordered.copy()
    ctrl_with_id.insert(0, "term", [f"T{i}" for i in range(len(ctrl_reordered))])
    usual_with_id.to_csv(tmp_path / "u.tsv", sep="\t", index=False)
    ctrl_with_id.to_csv(tmp_path / "c.tsv", sep="\t", index=False)

    main(
        [
            "test-ranking",
            "--usual",
            str(tmp_path / "u.tsv"),
            "--controlled",
            str(tmp_path / "c.tsv"),
            "--n-boot",
            "200",
            "--format",
            "json",
            "-o",
            str(tmp_path / "out.json"),
        ]
    )
    parsed = {
        row["metric"]: row["value"] for row in json.loads((tmp_path / "out.json").read_text())
    }
    assert parsed["outcome"] == "reordered"
    assert int(parsed["n_models"]) == len(models)

    # Test CLI --replicates mode with explicit 'point' row and table formatting.
    rep_u = pd.DataFrame(
        np.vstack([truth, truth + rng.normal(0, 0.005, (60, len(models)))]), columns=models
    )
    rep_u.insert(0, "rep", ["point"] + [f"r{i}" for i in range(60)])
    rep_c = pd.DataFrame(
        np.vstack([shifted, shifted + rng.normal(0, 0.005, (60, len(models)))]), columns=models
    )
    rep_c.insert(0, "rep", ["point"] + [f"r{i}" for i in range(60)])
    rep_u.to_csv(tmp_path / "ru.tsv", sep="\t", index=False)
    rep_c.to_csv(tmp_path / "rc.tsv", sep="\t", index=False)

    main(
        [
            "test-ranking",
            "--usual",
            str(tmp_path / "ru.tsv"),
            "--controlled",
            str(tmp_path / "rc.tsv"),
            "--replicates",
            "--format",
            "table",
            "-o",
            str(tmp_path / "out.txt"),
        ]
    )
    text = (tmp_path / "out.txt").read_text()
    assert "reordered" in text and "reproducibility" in text


def test_eval_per_query_python_and_cli(tmp_path):
    rows = []
    # Query 'hub' has 6 positive partners with high scores and 10 negative partners with low scores.
    for i in range(6):
        rows.append(("hub", f"p{i}", 1, 0.9 - 0.01 * i))
    for i in range(10):
        rows.append(("hub", f"n{i}", 0, 0.1 + 0.01 * i))
    df = pd.DataFrame(rows, columns=["gene_a", "gene_b", "label", "score"])
    df.to_csv(tmp_path / "scored.tsv", sep="\t", index=False)

    res = geneleak.per_query_auroc_from_scored(
        list(zip(df["gene_a"], df["gene_b"], strict=True)), df["label"], df["score"], min_pos=5
    )
    assert res["query"].tolist() == ["hub"]
    assert res["auroc"].item() == pytest.approx(1.0)

    main(
        [
            "eval-per-query",
            "--pairs",
            str(tmp_path / "scored.tsv"),
            "--min-pos",
            "5",
            "--directed",
            "--format",
            "json",
            "-o",
            str(tmp_path / "pq.json"),
        ]
    )
    data = json.loads((tmp_path / "pq.json").read_text())
    assert len(data) == 1 and data[0]["query"] == "hub" and data[0]["auroc"] == pytest.approx(1.0)


def test_download_file_retries_and_writes_atomically(tmp_path, monkeypatch):
    dest = tmp_path / "sub" / "file.txt"
    calls = {"n": 0}

    class FakeResp:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def raise_for_status(self):
            return None

        def iter_content(self, chunk_size=1024):
            yield b"hello "
            yield b"geneleak"

    def fake_get(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise requests.ConnectionError("transient")
        return FakeResp()

    monkeypatch.setattr(requests, "get", fake_get)
    monkeypatch.setattr("geneleak.sources._http.time.sleep", MagicMock())

    got = download_file("https://example.invalid/file.txt", dest, attempts=3)
    assert got == dest
    assert dest.read_text() == "hello geneleak"
    assert calls["n"] == 2
    assert not list(dest.parent.glob("*.part"))
