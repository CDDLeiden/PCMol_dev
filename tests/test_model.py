"""Model behaviour: cache equivalence, eval mode, loss shape, architecture flags."""

import pytest
import torch

from pcmol.models.transformer import AF2SmilesTransformer, count_parameters


def _model(voc, legacy, masked_loss=False, dropout=0.1):
    torch.manual_seed(0)
    model = AF2SmilesTransformer(
        voc, d_emb=16, d_model=32, n_heads=4, d_feedforward=32, n_layers=2,
        dropout=dropout, dev="cpu", legacy_arch=legacy, masked_loss=masked_loss,
    )
    model.eval()
    return model


@pytest.mark.parametrize("legacy", [True, False])
def test_kv_cache_matches_uncached_generation(voc, af_embedding, legacy):
    """The cached decoder must produce the same tokens as the 1.0 loop.

    Both paths draw from an identically seeded generator, so identical token
    sequences mean the logits agreed at every step.
    """
    model = _model(voc, legacy)
    x = torch.full((af_embedding.size(0), 1), voc.tk2ix["GO"], dtype=torch.long)

    uncached = model.generate(
        x, af_embedding, use_cache=False, generator=torch.Generator().manual_seed(1234)
    )
    cached = model.generate(
        x, af_embedding, use_cache=True, generator=torch.Generator().manual_seed(1234)
    )
    assert torch.equal(uncached, cached)


def test_generation_is_deterministic_under_a_seed(voc, af_embedding):
    model = _model(voc, legacy=True)
    x = torch.full((2, 1), voc.tk2ix["GO"], dtype=torch.long)
    a = model.generate(x, af_embedding, generator=torch.Generator().manual_seed(7))
    b = model.generate(x, af_embedding, generator=torch.Generator().manual_seed(7))
    assert torch.equal(a, b)


def test_dropout_is_off_in_eval_mode(voc, af_embedding):
    """1.0 never called .eval(), so generation ran with dropout active."""
    model = _model(voc, legacy=True)
    assert not model.training
    assert all(not m.training for m in model.modules())


def test_dropout_perturbs_logits_in_train_mode_only(voc, af_embedding):
    """Sanity check that the eval-mode test above is meaningful.

    Compares logits directly: sampled tokens can coincide by chance even when
    the underlying distribution has been perturbed.
    """
    model = _model(voc, legacy=True, dropout=0.5)
    tokens = torch.randint(0, voc.size, (2, voc.max_len))

    model.train()
    with torch.no_grad():
        a, _ = model(tokens, af_embedding, train=True)
        b, _ = model(tokens, af_embedding, train=True)
    assert not torch.allclose(a, b), "dropout should perturb logits in train mode"

    model.eval()
    with torch.no_grad():
        c, _ = model(tokens, af_embedding, train=True)
        d, _ = model(tokens, af_embedding, train=True)
    assert torch.allclose(c, d), "eval mode must be deterministic"


def test_output_shape_and_dtype(voc, af_embedding):
    model = _model(voc, legacy=True)
    x = torch.full((2, 1), voc.tk2ix["GO"], dtype=torch.long)
    out = model.generate(x, af_embedding)
    assert out.shape == (2, voc.max_len)
    assert out.dtype == torch.long
    assert int(out.max()) < voc.size


def test_tokens_after_eos_are_padding(voc, af_embedding):
    model = _model(voc, legacy=True)
    x = torch.full((2, 1), voc.tk2ix["GO"], dtype=torch.long)
    out = model.generate(x, af_embedding, generator=torch.Generator().manual_seed(5))
    eos, pad = voc.tk2ix["EOS"], voc.tk2ix["_"]
    for row in out:
        hits = (row == eos).nonzero()
        if len(hits):
            after = row[int(hits[0]) + 1 :]
            assert torch.all(after == pad)


@pytest.mark.parametrize("legacy", [True, False])
def test_training_forward_produces_a_scalar_loss(voc, af_embedding, legacy):
    model = _model(voc, legacy, masked_loss=not legacy)
    model.train()
    tokens = torch.randint(0, voc.size, (2, voc.max_len))
    out, loss = model(tokens, af_embedding, train=True)
    assert out.shape == (2, voc.max_len, voc.size)
    assert loss.ndim == 0 and torch.isfinite(loss)
    loss.backward()
    assert any(p.grad is not None for p in model.parameters())


def test_masked_loss_is_invariant_to_batch_size(voc):
    """The property the mask buys: gradient scale decoupled from batch_size.

    1.0 summed per-sample means, so doubling the batch doubled the loss and
    effectively doubled the learning rate.
    """
    model = _model(voc, legacy=False, masked_loss=True, dropout=0.0)
    torch.manual_seed(0)
    tokens = torch.randint(3, voc.size, (1, voc.max_len))
    tokens[:, 8:] = 0  # padded tail
    emb = torch.randn(1, 20, 16)

    with torch.no_grad():
        _, single = model(tokens, emb, train=True)
        _, quadruple = model(tokens.repeat(4, 1), emb.repeat(4, 1, 1), train=True)
    assert torch.allclose(single, quadruple, atol=1e-5)


def test_unmasked_loss_scales_with_batch_size(voc):
    """Documents the 1.0 behaviour that masked_loss=True fixes."""
    model = _model(voc, legacy=True, masked_loss=False, dropout=0.0)
    torch.manual_seed(0)
    tokens = torch.randint(0, voc.size, (1, voc.max_len))
    emb = torch.randn(1, 20, 16)

    with torch.no_grad():
        _, small = model(tokens, emb, train=True)
        _, large = model(tokens.repeat(4, 1), emb.repeat(4, 1, 1), train=True)
    assert large > small * 3  # roughly 4x, because it sums per-sample means


def test_legacy_and_modern_architectures_have_identical_parameters(voc):
    """The 1.0 defects change computation, not parameter shapes.

    This is what lets legacy_arch default to True and still load the released
    checkpoint, while legacy_arch=False is available for new training runs.
    """
    legacy, modern = _model(voc, True), _model(voc, False)
    assert count_parameters(legacy) == count_parameters(modern)
    assert {k: v.shape for k, v in legacy.state_dict().items()} == {
        k: v.shape for k, v in modern.state_dict().items()
    }
    modern.load_state_dict(legacy.state_dict())  # must not raise


def test_modern_architecture_actually_differs(voc, af_embedding):
    """A guard against legacy_arch=False silently doing nothing."""
    legacy, modern = _model(voc, True), _model(voc, False)
    modern.load_state_dict(legacy.state_dict())
    tokens = torch.randint(0, voc.size, (2, voc.max_len))
    with torch.no_grad():
        a, _ = legacy(tokens, af_embedding, train=True)
        b, _ = modern(tokens, af_embedding, train=True)
    assert not torch.allclose(a, b)


def test_positional_embedding_is_used_by_position_when_modern(voc):
    """1.0 indexed the positional table with token IDs, carrying no position."""
    modern = _model(voc, legacy=False)
    tokens = torch.full((1, 4), voc.tk2ix["C"], dtype=torch.long).transpose(0, 1)
    embedded = modern.decoder.embed(tokens)
    # Identical tokens at different positions must embed differently.
    assert not torch.allclose(embedded[0], embedded[1])

    legacy = _model(voc, legacy=True)
    embedded_legacy = legacy.decoder.embed(tokens)
    assert torch.allclose(embedded_legacy[0], embedded_legacy[1])


def test_legacy_mode_rejects_a_vocabulary_larger_than_max_len(voc):
    """legacy_arch indexes the positional table by token ID, so it needs
    max_len >= vocab.size. The released config satisfies this by accident;
    a smaller max_smiles_len used to fail with an opaque IndexError from
    deep inside nn.Embedding."""
    from pcmol.models.transformer import AF2SmilesTransformer

    voc.max_len = 4  # fewer rows than the 11-token vocabulary
    with pytest.raises(ValueError, match="max_smiles_len"):
        AF2SmilesTransformer(voc, d_emb=16, d_model=32, n_heads=4, n_layers=1,
                             dev="cpu", legacy_arch=True)


def test_modern_mode_allows_a_large_vocabulary(voc):
    """Indexing by position removes the coupling entirely."""
    from pcmol.models.transformer import AF2SmilesTransformer

    voc.max_len = 4
    AF2SmilesTransformer(voc, d_emb=16, d_model=32, n_heads=4, n_layers=1,
                         dev="cpu", legacy_arch=False)
