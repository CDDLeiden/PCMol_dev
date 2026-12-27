"""Evaluator behaviour and similarity computation."""

import pandas as pd
import pytest
from rdkit import DataStructs

from pcmol.config import EvaluatorConfig, RunnerConfig
from pcmol.utils.evaluate import Evaluator, bulk_similarity
from pcmol.utils.fingerprints import fingerprints_for

SMILES = ["CCO", "c1ccccc1", "CC(=O)O"]


class _StubRunner:
    def __init__(self, tmp_path):
        self.config = RunnerConfig()
        self.config.model_dir = str(tmp_path)


@pytest.fixture
def evaluator(tmp_path):
    return Evaluator(_StubRunner(tmp_path), EvaluatorConfig(), use_wandb=False)


def test_load_set_returns_none_when_eval_is_off(evaluator):
    """1.0 had an unconditional `return None` on the first line of load_set,
    so the evaluation set was never loaded even when run_eval was True."""
    assert evaluator.dataset is None


def test_load_set_reads_the_file_when_enabled(tmp_path):
    path = tmp_path / "eval.tsv"
    pd.DataFrame({"canonical": SMILES, "SMILES": SMILES, "target_id": ["P1"] * 3}).to_csv(
        path, sep="\t", index=False
    )
    config = EvaluatorConfig(eval_dataset_path=str(path), run_eval=True)
    evaluator = Evaluator(_StubRunner(tmp_path), config, use_wandb=False)
    assert evaluator.dataset is not None and len(evaluator.dataset) == 3


def test_evaluate_produces_expected_columns(evaluator):
    df = evaluator.evaluate(SMILES, target="P29275", calc_molprops=True, verbose=False)
    assert len(df) == 3
    for column in ("target", "generated", "valid", "unique", "qed", "MW"):
        assert column in df.columns
    assert df["valid"].all()


def test_evaluate_keeps_invalid_molecules_as_rows(evaluator):
    df = evaluator.evaluate(["CCO", "not-a-molecule"], target="P1", verbose=False)
    assert len(df) == 2
    assert list(df["valid"]) == [True, False]
    # The generator's raw output is preserved even when canonicalisation fails.
    assert "not-a-molecule" in list(df["generated"])


def test_uniqueness_marks_only_the_first_occurrence(evaluator):
    df = evaluator.evaluate(["CCO", "CCO", "c1ccccc1"], target="P1", verbose=False)
    assert list(df["unique"]) == [True, False, True]


def test_bulk_similarity_matches_pairwise_tanimoto():
    """1.0 looped in Python and, in its fallback branch, indexed the target
    list with the query index."""
    queries, targets = ["CCO", "CC(=O)O"], ["CCO", "c1ccccc1", "CCN"]
    matrix = bulk_similarity(queries, targets)
    assert matrix.shape == (2, 3)

    q_fps, t_fps = fingerprints_for(queries), fingerprints_for(targets)
    for i, qfp in enumerate(q_fps):
        for j, tfp in enumerate(t_fps):
            assert matrix[i, j] == pytest.approx(DataStructs.TanimotoSimilarity(qfp, tfp))


def test_identical_molecule_has_similarity_one():
    assert bulk_similarity(["CCO"], ["CCO"])[0, 0] == pytest.approx(1.0)


def test_bulk_similarity_tolerates_invalid_input():
    matrix = bulk_similarity(["not-a-molecule", "CCO"], ["CCO"])
    assert matrix[0, 0] == 0.0
    assert matrix[1, 0] == pytest.approx(1.0)


def test_invalid_metric_raises():
    with pytest.raises(ValueError, match="Invalid metric"):
        bulk_similarity(["CCO"], ["CCO"], metric="euclidean")
