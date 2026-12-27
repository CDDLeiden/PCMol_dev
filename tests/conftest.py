"""Shared fixtures.

The tests run against a tiny randomly-initialised model: they check that the
code paths work and agree with each other, not that the science is right.
"""

import pytest
import torch


class TinyVoc:
    """Stand-in for VocSmiles with a small alphabet."""

    def __init__(self, max_len=16):
        self.control = ["_", "GO"]
        self.words = ["_", "GO", "EOS", "C", "c", "1", "(", ")", "N", "O", "="]
        self.size = len(self.words)
        self.tk2ix = {w: i for i, w in enumerate(self.words)}
        self.ix2tk = {i: w for w, i in self.tk2ix.items()}
        self.max_len = max_len

    def decode(self, tensor, is_tk=True):
        tokens = []
        for token in tensor:
            if not is_tk:
                token = self.ix2tk[int(token)]
            if token == "EOS":
                break
            if token in self.control:
                continue
            tokens.append(token)
        return "".join(tokens)


@pytest.fixture
def voc():
    return TinyVoc()


@pytest.fixture
def tiny_model(voc):
    from pcmol.models.transformer import AF2SmilesTransformer

    torch.manual_seed(0)
    model = AF2SmilesTransformer(
        voc, d_emb=16, d_model=32, n_heads=4, d_feedforward=32,
        n_layers=2, dropout=0.1, dev="cpu", legacy_arch=True,
    )
    model.eval()
    return model


@pytest.fixture
def af_embedding():
    """A (batch, mem, d_emb) memory with trailing padding rows."""
    torch.manual_seed(1)
    emb = torch.randn(2, 20, 16)
    emb[:, 14:, :] = 0.0
    return emb


@pytest.fixture(autouse=True)
def _no_network(monkeypatch, request):
    """Fail loudly if a test opens a socket.

    The suite must be hermetic: CI runners are often sandboxed, and a test that
    quietly reaches SURFdrive turns into a flake that looks like a code bug.
    Opt out with @pytest.mark.network.
    """
    if request.node.get_closest_marker("network"):
        return

    import socket

    def _blocked(*args, **kwargs):
        raise AssertionError(
            "This test tried to open a network connection. Stub the download, "
            "or mark the test with @pytest.mark.network."
        )

    monkeypatch.setattr(socket.socket, "connect", _blocked)
    monkeypatch.setattr(socket, "create_connection", _blocked)
