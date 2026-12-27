"""Building blocks for the AF2-conditioned SMILES decoder.

Changes in 1.1
--------------
* ``PreNorm`` can now actually apply its LayerNorm, and no longer indexes
  ``[0]`` into a feed-forward output.  Both old behaviours are preserved under
  ``legacy=True`` (the default) so 1.0 checkpoints reproduce exactly.
* Attention sub-layers no longer request attention weights unless asked.
  ``need_weights=True`` (the PyTorch default) blocks the fused attention
  kernels, so this alone is a large speed-up in training and in the
  uncached generation path.
* ``CustomDecoderBlock.step`` runs one decoding step against cached keys and
  values, so generation is O(L) rather than O(L^2) in self-attention and the
  cross-attention projection over the (long) protein memory happens once per
  sequence instead of once per token.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn import MultiheadAttention

__all__ = [
    "MLP",
    "CustomDecoderBlock",
    "MeanPooling",
    "PositionwiseFeedForward",
    "PreNorm",
    "padding_mask",
    "triangular_mask",
]


# --------------------------------------------------------------------------
# Masking
# --------------------------------------------------------------------------
def padding_mask(seq: torch.Tensor, pad_idx: int = 0, two_dim: bool = False) -> torch.Tensor:
    """Mask padding positions.  ``True`` marks a position to be ignored.

    ``two_dim=True`` is for the AlphaFold memory, which is padded with exact
    zero rows; a row is padding when its mean over the feature axis is zero.
    """
    if two_dim:
        return seq.mean(dim=2) == pad_idx
    return seq == pad_idx


_TRIU_CACHE: dict[tuple[int, torch.device, int], torch.Tensor] = {}


def triangular_mask(seq: torch.Tensor, diag: int = 1, max_len: int | None = None) -> torch.Tensor:
    """Causal mask of shape ``(len_s, len_s)``; ``True`` marks a blocked position.

    1.0 allocated a fresh matrix on the CPU and copied it to the device at every
    decoding step.  Here one ``max_len``-sized mask is built per (device, diag)
    and sliced, which removes an allocation and a host-to-device copy from the
    inner loop.
    """
    len_s = seq.size(1)
    want = max(len_s, max_len or 0)
    key = (want, seq.device, diag)
    cached = _TRIU_CACHE.get(key)
    if cached is None:
        cached = torch.ones((want, want), device=seq.device, dtype=torch.bool).triu(diagonal=diag)
        _TRIU_CACHE[key] = cached
    return cached[:len_s, :len_s]


# --------------------------------------------------------------------------
# Cached multi-head attention
#
# These helpers drive an existing ``nn.MultiheadAttention`` module using its own
# parameters, so a checkpoint saved by 1.0 loads unchanged.  They exist only to
# make the keys and values cacheable, which ``nn.MultiheadAttention`` does not
# expose.
# --------------------------------------------------------------------------
def _in_proj(mha: MultiheadAttention, x: torch.Tensor, part: str) -> torch.Tensor:
    """Apply the q, k or v slice of the packed input projection."""
    d = mha.embed_dim
    idx = {"q": 0, "k": 1, "v": 2}[part]
    weight = mha.in_proj_weight[idx * d : (idx + 1) * d]
    bias = None if mha.in_proj_bias is None else mha.in_proj_bias[idx * d : (idx + 1) * d]
    return F.linear(x, weight, bias)


def _split_heads(x: torch.Tensor, batch: int, heads: int) -> torch.Tensor:
    """(L, B, D) -> (B*H, L, head_dim), matching PyTorch's internal layout."""
    length, _, dim = x.shape
    return x.reshape(length, batch * heads, dim // heads).transpose(0, 1)


def project_memory(mha: MultiheadAttention, memory: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Project the cross-attention memory to keys and values, once per sequence."""
    batch = memory.size(1)
    k = _split_heads(_in_proj(mha, memory, "k"), batch, mha.num_heads)
    v = _split_heads(_in_proj(mha, memory, "v"), batch, mha.num_heads)
    return k, v


def attend(
    mha: MultiheadAttention,
    query: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    key_padding_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Scaled dot-product attention for ``query`` against precomputed ``k``/``v``.

    Args:
        query: ``(Lq, B, D)``
        k, v:  ``(B*H, S, head_dim)`` from :func:`project_memory` or a step cache
        key_padding_mask: ``(B, S)``; ``True`` marks a key to ignore
    Returns:
        ``(Lq, B, D)``
    """
    length, batch, dim = query.shape
    heads = mha.num_heads
    q = _split_heads(_in_proj(mha, query, "q"), batch, heads)  # (B*H, Lq, hd)

    attn_mask = None
    if key_padding_mask is not None:
        # F.scaled_dot_product_attention takes True = "attend to this", the
        # opposite of nn.MultiheadAttention's key_padding_mask convention.
        keep = ~key_padding_mask
        attn_mask = (
            keep.view(batch, 1, 1, -1).expand(batch, heads, 1, keep.size(-1)).reshape(batch * heads, 1, -1)
        )

    out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)  # (B*H, Lq, hd)
    out = out.transpose(0, 1).reshape(length, batch, dim)
    return mha.out_proj(out)


# --------------------------------------------------------------------------
# Layers
# --------------------------------------------------------------------------
class MeanPooling(nn.Module):
    """Masked mean over the sequence axis, for the regression head."""

    def forward(self, last_hidden_state: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        expanded = attn_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
        summed = torch.sum(last_hidden_state * expanded, 1)
        denom = torch.clamp(expanded.sum(1), min=1e-9)
        return summed / denom


class PositionwiseFeedForward(nn.Module):
    """Two-layer feed-forward sub-layer."""

    def __init__(self, d_input: int, d_hidden: int, regression: bool = False):
        super().__init__()
        outgoing_nodes = 1 if regression else d_input
        self.linear1 = nn.Linear(d_input, d_hidden)
        self.linear2 = nn.Linear(d_hidden, outgoing_nodes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear2(self.linear1(x).relu())


class MLP(nn.Module):
    """Multi-layer perceptron used by the pChEMBL auxiliary head."""

    def __init__(self, layer_sizes, activation=None, dropout: float = 0.1):
        super().__init__()
        activation = activation if activation is not None else nn.ReLU()
        layers = []
        for i in range(len(layer_sizes) - 1):
            layers.append(nn.Linear(layer_sizes[i], layer_sizes[i + 1]))
            if i < len(layer_sizes) - 2:
                layers.append(activation)
                layers.append(nn.Dropout(dropout))
        self.layers = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class PreNorm(nn.Module):
    """Residual wrapper around a sub-layer.

    ``legacy=True`` reproduces PCMol 1.0, where the LayerNorm was computed and
    then discarded, and where the sub-layer output was unconditionally indexed
    with ``[0]`` -- correct for attention, which returns a tuple, but not for
    the feed-forward sub-layer, whose position 0 was broadcast over the whole
    sequence.  ``legacy=False`` is pre-norm as the docstring always described.
    """

    def __init__(self, size: int, dropout: float = 0.1, legacy: bool = True):
        super().__init__()
        self.norm = nn.LayerNorm(size)
        self.dropout = nn.Dropout(dropout)
        self.legacy = legacy

    def forward(self, x: torch.Tensor, layer, save: bool = False, **kwargs) -> torch.Tensor:
        inp = x if self.legacy else self.norm(x)
        y = layer(inp, **kwargs)

        if isinstance(y, tuple):
            if save:
                layer.attention_weights = y[1]
            y = y[0]
        elif self.legacy:
            y = y[0]  # reproduces the 1.0 feed-forward broadcast

        return x + self.dropout(y)

    def residual(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Residual add used by the cached decoding path."""
        return x + self.dropout(y)

    def pre(self, x: torch.Tensor) -> torch.Tensor:
        """Input transform used by the cached decoding path."""
        return x if self.legacy else self.norm(x)


class CustomDecoderBlock(nn.Module):
    """Decoder block with self-attention over SMILES and cross-attention over AF2."""

    def __init__(
        self,
        d_model: int,
        d_emb: int,
        n_heads: int,
        d_feedforward: int,
        dropout: float = 0.1,
        legacy_arch: bool = True,
        save_attention: bool = False,
        **kwargs,
    ):
        super().__init__()
        self.smiles_attention = MultiheadAttention(d_model, n_heads, dropout=dropout)
        self.alphafold_attention = MultiheadAttention(d_model, n_heads, dropout=dropout)
        self.pos_ffn = PositionwiseFeedForward(d_model, d_feedforward)
        self.norm = nn.ModuleList(
            [PreNorm(d_model, dropout, legacy=legacy_arch) for _ in range(3)]
        )
        self.save_attention = save_attention
        self.attention_weights = []

    def forward(self, x, mem, key_padding_mask=None, encoder_mask=None, attn_mask=None):
        """Full-sequence forward (training, and the uncached generation path)."""
        x = self.norm[0](
            x,
            self.smiles_attention,
            key=x,
            value=x,
            key_padding_mask=key_padding_mask,
            attn_mask=attn_mask,
            need_weights=False,
        )
        x = self.norm[1](
            x,
            self.alphafold_attention,
            self.save_attention,
            key=mem,
            value=mem,
            key_padding_mask=encoder_mask,
            need_weights=self.save_attention,
        )
        x = self.norm[2](x, self.pos_ffn)
        return x

    # ---------------- cached decoding ----------------
    def init_cache(self, mem: torch.Tensor) -> dict[str, torch.Tensor | None]:
        """Project the protein memory to keys and values once for this sequence."""
        cross_k, cross_v = project_memory(self.alphafold_attention, mem)
        return {
            "cross_k": cross_k,
            "cross_v": cross_v,
            "self_k": None,
            "self_v": None,
            "ffn_const": None,
        }

    def step(self, x, cache, self_key_padding_mask=None, encoder_mask=None):
        """Advance one position.  ``x`` is ``(1, B, D)``; the cache is updated in place."""
        # --- self-attention over everything generated so far
        inp = self.norm[0].pre(x)
        batch, heads = inp.size(1), self.smiles_attention.num_heads
        new_k = _split_heads(_in_proj(self.smiles_attention, inp, "k"), batch, heads)
        new_v = _split_heads(_in_proj(self.smiles_attention, inp, "v"), batch, heads)
        cache["self_k"] = new_k if cache["self_k"] is None else torch.cat([cache["self_k"], new_k], dim=1)
        cache["self_v"] = new_v if cache["self_v"] is None else torch.cat([cache["self_v"], new_v], dim=1)
        y = attend(
            self.smiles_attention,
            inp,
            cache["self_k"],
            cache["self_v"],
            key_padding_mask=self_key_padding_mask,
        )
        x = self.norm[0].residual(x, y)

        # --- cross-attention over the (cached) protein memory
        inp = self.norm[1].pre(x)
        y = attend(
            self.alphafold_attention,
            inp,
            cache["cross_k"],
            cache["cross_v"],
            key_padding_mask=encoder_mask,
        )
        x = self.norm[1].residual(x, y)

        # --- feed-forward
        inp = self.norm[2].pre(x)
        if self.norm[2].legacy:
            # 1.0 broadcasts the feed-forward output of sequence position 0
            # across every position.  The feed-forward is position-wise and
            # position 0 is fixed once generated, so that value is computed on
            # the first step and reused -- which is what makes the cached path
            # equivalent to the uncached one in legacy mode.
            if cache.get("ffn_const") is None:
                cache["ffn_const"] = self.pos_ffn(inp)[0]
            y = cache["ffn_const"]
        else:
            y = self.pos_ffn(inp)
        x = self.norm[2].residual(x, y)
        return x
