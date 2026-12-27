"""Embedding loading, scaling and on-demand fetch."""

import numpy as np
import pytest
import torch

from pcmol import config as config_module
from pcmol.utils.dataset import ProteinDataset

D_EMB = 8
MAX_LEN = 12


@pytest.fixture
def af_dir(tmp_path, monkeypatch):
    directory = tmp_path / "alphafold"
    (directory / "P29275").mkdir(parents=True)
    (directory / "Q9BXC1").mkdir(parents=True)

    rng = np.random.default_rng(0)
    np.save(directory / "P29275" / "structure.npy", rng.normal(size=(5, D_EMB)).astype(np.float32))
    np.save(directory / "Q9BXC1" / "structure.npy", rng.normal(size=(7, D_EMB)).astype(np.float32))
    np.save(directory / "emb_min.npy", np.full(D_EMB, -3.0, dtype=np.float32))
    np.save(directory / "emb_max.npy", np.full(D_EMB, 3.0, dtype=np.float32))

    monkeypatch.setattr(config_module.dirs, "ALPHAFOLD_DIR", str(directory))
    return directory


def test_fetch_loads_one_protein(af_dir):
    proteins = ProteinDataset(str(af_dir), embedding_size=MAX_LEN)
    emb = proteins.fetch("P29275")
    assert emb.shape == (MAX_LEN, D_EMB)
    assert proteins.lengths["P29275"] == 5


def test_fetch_does_not_load_the_whole_corpus(af_dir):
    """The point of fetch: generation needs one embedding, not all of them."""
    proteins = ProteinDataset(str(af_dir), embedding_size=MAX_LEN)
    proteins.fetch("P29275")
    assert set(proteins.embeddings) == {"P29275"}


def test_fetch_caches(af_dir):
    proteins = ProteinDataset(str(af_dir), embedding_size=MAX_LEN)
    assert proteins.fetch("P29275") is proteins.fetch("P29275")


def test_padding_rows_are_zero_after_scaling(af_dir):
    proteins = ProteinDataset(str(af_dir), embedding_size=MAX_LEN)
    emb = proteins.fetch("P29275")
    assert torch.all(emb[5:] == 0)
    assert not torch.all(emb[:5] == 0)


def test_scaled_values_are_within_range(af_dir):
    proteins = ProteinDataset(str(af_dir), embedding_size=MAX_LEN)
    emb = proteins.fetch("P29275")
    assert emb.min() >= -1.0001 and emb.max() <= 1.0001


def test_missing_protein_raises_filenotfound(af_dir):
    proteins = ProteinDataset(str(af_dir), embedding_size=MAX_LEN)
    with pytest.raises(FileNotFoundError):
        proteins.fetch("Q00000")


def test_oversized_protein_is_rejected(af_dir):
    proteins = ProteinDataset(str(af_dir), embedding_size=3)
    with pytest.raises(ValueError, match="longer than"):
        proteins.fetch("P29275")


def test_bulk_load_matches_fetch(af_dir):
    """The eager path and the on-demand path must agree."""
    eager = ProteinDataset(str(af_dir), embedding_size=MAX_LEN, pre_load=True)
    lazy = ProteinDataset(str(af_dir), embedding_size=MAX_LEN)
    for pid in ("P29275", "Q9BXC1"):
        assert torch.allclose(eager.embeddings[pid], lazy.fetch(pid))
