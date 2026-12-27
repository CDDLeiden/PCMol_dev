"""AF2-conditioned SMILES decoder.

Changes in 1.1
--------------
* ``generate`` decodes with a key/value cache: self-attention keys and values
  accumulate instead of being recomputed, and the cross-attention projection
  over the protein memory happens once per sequence rather than once per token.
  ``use_cache=False`` restores the 1.0 loop and is used by the test suite to
  check the two agree.
* The positional embedding is indexed by position rather than by token ID when
  ``legacy_arch=False``.
* The generative loss can mask padding (``masked_loss=True``).
* ``init_states`` moves the model to its device once rather than once per
  parameter.
"""

from __future__ import annotations

import torch
from torch import nn

from .components import (
    MLP,
    CustomDecoderBlock,
    MeanPooling,
    padding_mask,
    triangular_mask,
)

__all__ = ["AF2SmilesTransformer", "TransformerDecoder", "count_parameters"]


def count_parameters(model: nn.Module) -> int:
    """Number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class TransformerDecoder(nn.Module):
    """Stack of :class:`CustomDecoderBlock` layers.

    Args:
        vocab: ``VocSmiles`` instance
        d_model: model width
        d_emb: width of the incoming AlphaFold2 embeddings
        n_heads: attention heads
        d_feedforward: feed-forward width
        n_layers: number of blocks
        legacy_arch: reproduce PCMol 1.0 (see ``ModelConfig.legacy_arch``)
    """

    def __init__(
        self,
        vocab,
        d_model: int = 1024,
        d_emb: int = 384,
        n_heads: int = 16,
        d_feedforward: int = 2048,
        n_layers: int = 12,
        legacy_arch: bool = True,
        **kwargs,
    ):
        super().__init__()
        self.n_layers = n_layers
        self.d_emb = d_emb
        self.d_model = d_model
        self.vocab = vocab
        self.legacy_arch = legacy_arch

        if d_emb != d_model:
            self.af_emb_projection = nn.Linear(d_emb, d_model)

        self.token_embedding = nn.Embedding(vocab.size, d_model)
        self.posit_embedding = nn.Embedding(vocab.max_len, d_model)

        if legacy_arch and vocab.size > vocab.max_len:
            # In legacy mode posit_embedding is indexed by token ID (see
            # docs/ARCHITECTURE_NOTES.md), so it needs at least as many rows as
            # there are tokens. The released config satisfies this by accident
            # (max_len=102 > ~64 tokens); a smaller max_smiles_len would raise
            # an opaque IndexError deep inside nn.Embedding instead.
            raise ValueError(
                f"legacy_arch=True indexes the positional embedding by token ID, so "
                f"max_smiles_len ({vocab.max_len}) must be at least the vocabulary size "
                f"({vocab.size}). Either raise max_smiles_len or set legacy_arch=False."
            )
        self.blocks = nn.ModuleList(
            [
                CustomDecoderBlock(
                    d_model,
                    d_emb,
                    n_heads,
                    d_feedforward=d_feedforward,
                    legacy_arch=legacy_arch,
                    **kwargs,
                )
                for _ in range(n_layers)
            ]
        )
        self.token_projection = nn.Linear(d_model, self.vocab.size)

    # -- embedding ---------------------------------------------------------
    def embed(self, x: torch.Tensor, offset: int = 0) -> torch.Tensor:
        """Embed token IDs ``x`` of shape ``(seq, batch)``.

        PCMol 1.0 wrote ``posit_embedding(x) + token_embedding(x)``, indexing
        the positional table with token IDs.  The vocabulary is smaller than
        ``max_len`` so this never raised, but it meant the decoder received no
        positional signal at all.  ``legacy_arch=False`` indexes by position.
        """
        if self.legacy_arch:
            return self.posit_embedding(x) + self.token_embedding(x)
        positions = torch.arange(offset, offset + x.size(0), device=x.device).unsqueeze(1)
        return self.token_embedding(x) + self.posit_embedding(positions)

    def project_memory(self, af_emb: torch.Tensor) -> torch.Tensor:
        """Project the AF2 memory to ``d_model`` if the widths differ."""
        if self.d_emb != self.d_model:
            return self.af_emb_projection(af_emb)
        return af_emb

    # -- full-sequence forward --------------------------------------------
    def forward(self, x, af_emb, key_padding_mask=None, attn_mask=None, encoder_mask=None):
        """Args ``x`` ``(seq, batch)`` and ``af_emb`` ``(mem, batch, d_emb)``."""
        x = self.embed(x)
        af_emb = self.project_memory(af_emb)
        for block in self.blocks:
            x = block(
                x,
                mem=af_emb,
                key_padding_mask=key_padding_mask,
                attn_mask=attn_mask,
                encoder_mask=encoder_mask,
            )
        return self.token_projection(x), x

    # -- cached decoding ---------------------------------------------------
    def init_caches(self, af_emb: torch.Tensor) -> list[dict]:
        """One cache per block, holding the projected protein memory."""
        af_emb = self.project_memory(af_emb)
        return [block.init_cache(af_emb) for block in self.blocks]

    def step(self, token, caches, position, self_key_padding_mask=None, encoder_mask=None):
        """Advance one position.  ``token`` is ``(1, batch)`` of token IDs."""
        x = self.embed(token, offset=position)
        for block, cache in zip(self.blocks, caches, strict=False):
            x = block.step(
                x,
                cache,
                self_key_padding_mask=self_key_padding_mask,
                encoder_mask=encoder_mask,
            )
        return self.token_projection(x), x


class AF2SmilesTransformer(nn.Module):
    """Generative decoder conditioned on AlphaFold2 embeddings.

    Optionally carries a pChEMBL regression head for proteochemometric models.
    """

    def __init__(
        self,
        vocab,
        d_emb: int = 384,
        d_model: int = 1024,
        n_heads: int = 16,
        d_feedforward: int = 2048,
        n_layers: int = 16,
        dropout: float = 0.1,
        padding_idx: int = 0,
        dev: str = "cuda",
        loss_coefficients: dict[str, float] | None = None,
        use_pooling: bool = False,
        pcm: bool = False,
        pchembl_arch: list[int] | None = None,
        legacy_arch: bool = True,
        masked_loss: bool = False,
        **kwargs,
    ):
        super().__init__()
        self.dev = dev
        self.vocab = vocab
        self.padding_idx = padding_idx
        self.legacy_arch = legacy_arch
        self.masked_loss = masked_loss
        self.decoder = TransformerDecoder(
            self.vocab,
            d_emb=d_emb,
            d_model=d_model,
            dropout=dropout,
            n_heads=n_heads,
            d_feedforward=d_feedforward,
            n_layers=n_layers,
            legacy_arch=legacy_arch,
            **kwargs,
        )

        self.pooler = None
        if pcm:
            pchembl_arch = list(pchembl_arch or [])
            if use_pooling:
                self.pooler = MeanPooling()
                n_input = d_model
            else:
                n_input = d_model * self.vocab.max_len
            self.pchembl_projection = MLP(layer_sizes=[n_input, *pchembl_arch, 1], dropout=dropout)
            self.pchembl_proj_loss = torch.nn.MSELoss()

        self.loss_coefficients = loss_coefficients or {"generative": 1.0, "pchembl": 0.5}
        self.init_states()

    def init_states(self) -> None:
        """Xavier-initialise multi-dimensional parameters, then move to device.

        1.0 called ``self.to(self.dev)`` inside the parameter loop, moving the
        whole model once per parameter.
        """
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p, gain=0.01)
        self.to(self.dev)

    # -- generation --------------------------------------------------------
    @torch.no_grad()
    def generate(
        self,
        x: torch.Tensor,
        af_emb: torch.Tensor,
        use_cache: bool = True,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Sample token sequences.

        Args:
            x: ``(batch, seq0)`` prompt, normally a single ``GO`` token
            af_emb: ``(batch, mem, d_emb)`` protein memory
            use_cache: use the key/value cache.  ``False`` runs the 1.0 loop,
                which recomputes the whole prefix at every step; the two agree
                to floating-point tolerance and the test suite checks this.
            generator: optional RNG for reproducible sampling
        Returns:
            ``(batch, vocab.max_len)`` of token IDs
        """
        if use_cache:
            return self._generate_cached(x, af_emb, generator=generator)
        return self._generate_uncached(x, af_emb, generator=generator)

    def _sample(self, logits: torch.Tensor, generator: torch.Generator | None) -> torch.Tensor:
        """Multinomial sample from ``(batch, vocab)`` logits."""
        probs = logits.softmax(dim=-1)
        return probs.multinomial(1, generator=generator).view(-1)

    def _decode_one(self, out, pos, caches, self_mask, encoder_mask):
        """Run the decoder over position ``pos`` only, extending the caches."""
        token = out[:, pos : pos + 1]  # (batch, 1)
        self_mask = torch.cat([self_mask, token == self.padding_idx], dim=1)
        logits, _ = self.decoder.step(
            token.transpose(0, 1),
            caches,
            position=pos,
            self_key_padding_mask=self_mask,
            encoder_mask=encoder_mask,
        )
        return logits, self_mask

    def _generate_cached(self, x, af_emb, generator=None):
        batch, prompt_len = x.shape
        max_len = self.vocab.max_len
        device = x.device
        pad_token = self.vocab.tk2ix["_"]
        eos_token = self.vocab.tk2ix["EOS"]

        # Loop-invariants, hoisted out: 1.0 recomputed both at every step, and
        # the encoder mask means a reduction over the full protein memory.
        encoder_mask = padding_mask(af_emb, self.padding_idx, two_dim=True)
        memory = af_emb.transpose(0, 1)
        caches = self.decoder.init_caches(memory)

        out = torch.zeros(batch, max_len, dtype=torch.long, device=device)
        out[:, :prompt_len] = x
        is_end = torch.zeros(batch, dtype=torch.bool, device=device)
        self_mask = torch.zeros(batch, 0, dtype=torch.bool, device=device)

        # Prime the caches with the prompt, keeping the last position's logits.
        logits = None
        for pos in range(prompt_len):
            logits, self_mask = self._decode_one(out, pos, caches, self_mask, encoder_mask)

        for step in range(max_len - prompt_len):
            next_token = self._sample(logits[-1], generator)
            next_token[is_end] = pad_token
            is_end |= next_token == eos_token
            out[:, prompt_len + step] = next_token
            if bool(is_end.all()) or prompt_len + step >= max_len - 1:
                break
            logits, self_mask = self._decode_one(
                out, prompt_len + step, caches, self_mask, encoder_mask
            )
        return out

    def _generate_uncached(self, x, af_emb, generator=None):
        """The PCMol 1.0 decoding loop, kept so the cache can be checked against it."""
        batch, prompt_len = x.shape
        max_len = self.vocab.max_len
        pad_token = self.vocab.tk2ix["_"]
        eos_token = self.vocab.tk2ix["EOS"]

        encoder_mask = padding_mask(af_emb, self.padding_idx, two_dim=True)
        memory = af_emb.transpose(0, 1)

        out = torch.zeros(batch, max_len, dtype=torch.long, device=x.device)
        out[:, :prompt_len] = x
        is_end = torch.zeros(batch, dtype=torch.bool, device=x.device)

        for step in range(max_len - prompt_len):
            decoder_input = out[:, : prompt_len + step]
            dec, _ = self.decoder(
                decoder_input.transpose(0, 1),
                af_emb=memory,
                key_padding_mask=padding_mask(decoder_input, self.padding_idx),
                attn_mask=triangular_mask(decoder_input, max_len=max_len),
                encoder_mask=encoder_mask,
            )
            next_token = self._sample(dec[-1], generator)
            next_token[is_end] = pad_token
            is_end |= next_token == eos_token
            out[:, prompt_len + step] = next_token
            if bool(is_end.all()) or prompt_len + step >= max_len - 1:
                break
        return out

    # -- forward -----------------------------------------------------------
    def forward(self, x, af_emb, train=False, pchembl_targets=None, calc_pchembl=False, use_cache=True):
        """Training step when ``train=True``, otherwise sampling.

        Returns ``(output, loss)``: log-probabilities in training, sampled token
        IDs in generation.  The signature matches 1.0.
        """
        losses: dict[str, torch.Tensor] = {}

        if not train:
            tokens = self.generate(x, af_emb, use_cache=use_cache)
            if not calc_pchembl:
                return tokens, torch.zeros((), device=tokens.device)
            decoder_output, z = tokens, None
            key_padding_mask = padding_mask(tokens, self.padding_idx)
        else:
            batch_size = x.size(0)
            bos = torch.full((batch_size, 1), self.vocab.tk2ix["GO"], dtype=torch.long, device=x.device)
            decoder_input = torch.cat([bos, x[:, :-1]], dim=1)
            target = x

            key_padding_mask = padding_mask(decoder_input, self.padding_idx)
            encoder_mask = padding_mask(af_emb, self.padding_idx, two_dim=True)
            attn_mask = triangular_mask(decoder_input, max_len=self.vocab.max_len)

            proj, z = self.decoder(
                decoder_input.transpose(0, 1),
                af_emb=af_emb.transpose(0, 1),
                key_padding_mask=key_padding_mask,
                attn_mask=attn_mask,
                encoder_mask=encoder_mask,
            )

            log_probs = proj.transpose(0, 1).log_softmax(dim=-1)
            if self.masked_loss:
                # Mean over real tokens only: independent of batch size, and no
                # capacity spent predicting padding.
                loss = torch.nn.functional.nll_loss(
                    log_probs.reshape(-1, log_probs.size(-1)),
                    target.reshape(-1),
                    ignore_index=self.padding_idx,
                )
            else:
                picked = log_probs.gather(2, target.unsqueeze(2)).squeeze(2)
                loss = sum(-row.mean() for row in picked)
            losses["generative"] = loss
            decoder_output = log_probs

        if calc_pchembl:
            if z is None:
                raise ValueError("calc_pchembl requires train=True (no hidden states in generation)")
            z = z.transpose(0, 1)
            if self.pooler is not None:
                z = self.pooler(z, attn_mask=key_padding_mask)
            else:
                mask = key_padding_mask.unsqueeze(-1).expand(z.size()).float()
                z = (z * mask).reshape(z.shape[0], -1)

            pchembl_pred = self.pchembl_projection(z).squeeze()
            if pchembl_targets is not None:
                p_loss = self.pchembl_proj_loss(pchembl_pred, pchembl_targets)
                p_loss = p_loss * self.loss_coefficients["pchembl"]
                # 1.0 added ``p_loss.item()``, a Python float, which detached
                # the auxiliary head from the graph -- it never trained.
                loss = loss + p_loss
                losses["pchembl"] = p_loss

        losses["total"] = loss
        return decoder_output, loss
