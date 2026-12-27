"""End-to-end test against a synthetic model directory.

This is the test that would have caught the 1.0 defects where a code path
raised on its first line: it actually constructs a Runner, loads weights and
generates molecules.
"""


import numpy as np
import pandas as pd
import pytest
import torch

from pcmol import config as config_module
from pcmol.config import ModelConfig, RunnerConfig

TOKENS = [*list("CcNO=()1"), "EOS"]
D_EMB = 8
EMB_LEN = 12
RESIDUES = 6


@pytest.fixture
def fake_install(tmp_path, monkeypatch):
    """Build a minimal data/ tree and point `dirs` at it."""
    data = tmp_path / "data"
    voc_dir = data / "training" / "final_dataset"
    model_dir = data / "models" / "TEST"
    af_dir = data / "alphafold"
    for path in (voc_dir, model_dir, af_dir / "P29275", data / "results"):
        path.mkdir(parents=True, exist_ok=True)

    (voc_dir / "voc_smiles.txt").write_text("\n".join(TOKENS))

    rng = np.random.default_rng(0)
    np.save(af_dir / "P29275" / "structure.npy", rng.normal(size=(RESIDUES, D_EMB)).astype(np.float32))
    np.save(af_dir / "emb_min.npy", np.full(D_EMB, -3.0, dtype=np.float32))
    np.save(af_dir / "emb_max.npy", np.full(D_EMB, 3.0, dtype=np.float32))

    monkeypatch.setattr(config_module.dirs, "DATA_DIR", str(data))
    monkeypatch.setattr(config_module.dirs, "MODEL_DIR", str(data / "models"))
    monkeypatch.setattr(config_module.dirs, "ALPHAFOLD_DIR", str(af_dir))
    monkeypatch.setattr(config_module.dirs, "RESULTS_DIR", str(data / "results"))

    cfg = RunnerConfig()
    cfg.model = ModelConfig(
        d_emb=D_EMB, d_model=16, d_feedforward=16, n_heads=4, n_layers=2, dropout=0.1
    )
    cfg.dataset.dataset_prefix = "final_dataset"
    cfg.dataset.embedding_size = EMB_LEN
    cfg.dataset.max_smiles_len = 20
    cfg.trainer.device = "cpu"
    cfg.save(str(model_dir / "config.yaml"))

    # A checkpoint with the right shapes, saved the way Runner expects.
    from pcmol.models.transformer import AF2SmilesTransformer
    from pcmol.utils.dataset import load_voc

    torch.manual_seed(0)
    model = AF2SmilesTransformer(load_voc(cfg.dataset), **cfg.model.__dict__, dev="cpu")
    torch.save(model.state_dict(), model_dir / "model_0.pkg")
    return data


def test_runner_loads_and_generates(fake_install):
    from pcmol.models.runner import Runner

    runner = Runner(model_id="TEST", checkpoint=0, device="cpu", inference=True, quiet=True)
    assert not runner.model.training, "inference Runner must be in eval mode"

    df = runner.targetted_generation("P29275", repeat=2, batch_size=3, verbose=False, seed=11)
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 6
    for column in ("target", "generated", "valid", "unique", "qed", "MW", "logP"):
        assert column in df.columns
    assert (df["target"] == "P29275").all()

    written = fake_install / "results" / "TEST" / "results_P29275.csv"
    assert written.is_file()


def test_generation_is_reproducible_with_a_seed(fake_install):
    from pcmol.models.runner import Runner

    runner = Runner(model_id="TEST", checkpoint=0, device="cpu", inference=True, quiet=True)
    a = runner.targetted_generation("P29275", repeat=1, batch_size=4, verbose=False, seed=5, save=False)
    b = runner.targetted_generation("P29275", repeat=1, batch_size=4, verbose=False, seed=5, save=False)
    assert list(a["generated"]) == list(b["generated"])


def test_cached_and_uncached_runner_paths_agree(fake_install):
    from pcmol.models.runner import Runner

    runner = Runner(model_id="TEST", checkpoint=0, device="cpu", inference=True, quiet=True)
    cached = runner.targetted_generation(
        "P29275", repeat=1, batch_size=4, verbose=False, seed=3, save=False, use_cache=True
    )
    uncached = runner.targetted_generation(
        "P29275", repeat=1, batch_size=4, verbose=False, seed=3, save=False, use_cache=False
    )
    assert list(cached["generated"]) == list(uncached["generated"])


def test_batch_size_is_honoured(fake_install):
    """1.0 parsed --batch_size and then passed a literal 1."""
    from pcmol.models.runner import Runner

    runner = Runner(model_id="TEST", checkpoint=0, device="cpu", inference=True, quiet=True)
    df = runner.targetted_generation("P29275", repeat=2, batch_size=5, verbose=False, save=False)
    assert len(df) == 10


def test_missing_target_returns_none_without_raising(fake_install, monkeypatch):
    """No network: the download is stubbed, so this test is hermetic."""
    from pcmol.models import runner as runner_module

    monkeypatch.setattr(runner_module, "download_protein_data", lambda *a, **k: False)
    runner = runner_module.Runner(model_id="TEST", checkpoint=0, device="cpu", inference=True, quiet=True)
    assert runner.targetted_generation("Q00000", repeat=1, batch_size=1, verbose=False) is None


def test_download_is_not_attempted_when_disabled(fake_install, monkeypatch):
    """get_embedding(download=False) must not reach for the network."""
    from pcmol.models import runner as runner_module

    def _fail(*a, **k):
        raise AssertionError("download_protein_data must not be called")

    monkeypatch.setattr(runner_module, "download_protein_data", _fail)
    runner = runner_module.Runner(model_id="TEST", checkpoint=0, device="cpu", inference=True, quiet=True)
    assert runner.get_embedding("Q00000", download=False) is None


def test_invalid_accession_is_rejected(fake_install):
    from pcmol.models.runner import Runner

    runner = Runner(model_id="TEST", checkpoint=0, device="cpu", inference=True, quiet=True)
    with pytest.raises(ValueError):
        runner.targetted_generation("P29275; rm -rf /", repeat=1, batch_size=1, verbose=False)


def test_missing_checkpoint_raises_a_useful_error(fake_install):
    from pcmol.models.runner import Runner

    with pytest.raises(FileNotFoundError, match="Available"):
        Runner(model_id="TEST", checkpoint=99, device="cpu", inference=True, quiet=True)


def test_embedding_is_not_reloaded_per_call(fake_install, monkeypatch):
    """1.0 called load_dataset(pre_load=True) inside targetted_generation,
    re-reading the whole embedding corpus once per target."""
    from pcmol.models import runner as runner_module

    calls = []
    original = runner_module.load_dataset

    def counting_load_dataset(*args, **kwargs):
        calls.append(kwargs)
        return original(*args, **kwargs)

    monkeypatch.setattr(runner_module, "load_dataset", counting_load_dataset)

    r = runner_module.Runner(model_id="TEST", checkpoint=0, device="cpu", inference=True, quiet=True)
    for _ in range(3):
        r.targetted_generation("P29275", repeat=1, batch_size=1, verbose=False, save=False)
    assert calls == [], "generation must not call load_dataset"
