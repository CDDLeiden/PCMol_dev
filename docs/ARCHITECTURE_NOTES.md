# Architecture notes: the `legacy_arch` flag

PCMol 1.0 shipped three defects that change what the network computes but not the
shape of any parameter. A 1.0 checkpoint therefore loads under either setting;
only the arithmetic differs.

`ModelConfig.legacy_arch` defaults to `True`, reproducing 1.0 exactly, so the
released XL checkpoint keeps generating what it generated before. Set it to
`False` for a new training run (`pcmol-train --modern-arch`) to get the intended
architecture.

## 1. The LayerNorm was computed and discarded

```python
# pcmol/models/components.py, 1.0
def forward(self, x, layer, save=False, **kwargs):
    y = self.norm(x)         # computed
    y = layer(x, **kwargs)   # ...and overwritten; the sub-layer sees un-normalised x
```

The class is named `PreNorm` and its docstring describes "norm -> dropout -> layer",
but the normalised tensor is never used. All 12 blocks ran without pre-normalisation
while still carrying and evaluating their `LayerNorm` parameters.

## 2. The feed-forward output was broadcast from position 0

The `[0]` in `y = self.dropout(y[0])` exists to unpack the `(output, weights)` tuple
that `nn.MultiheadAttention` returns. The same `PreNorm` wraps the feed-forward
sub-layer, which returns a plain tensor of shape `(seq, batch, d_model)` — so `y[0]`
selected **sequence position 0**, and the residual add broadcast it across every
position.

Every token's feed-forward contribution was therefore the GO token's. Because the
feed-forward is position-wise and position 0 is fixed once generated, this value is
constant for a sequence, which is why the 1.1 decoder can cache it and still
reproduce 1.0 token-for-token.

## 3. The positional embedding was indexed by token ID

```python
x = self.posit_embedding(x) + self.token_embedding(x)   # both indexed by token IDs
```

`posit_embedding` has `vocab.max_len` (102) rows and the vocabulary holds about 60
tokens, so this never raised an index error. It acted as a second token embedding,
and the decoder received no positional signal at all — only the implicit ordering
that causal masking provides.

## A fourth item: the loss

`TrainerConfig.masked_loss` is separate, because it affects training only and not
the checkpoint. 1.0 computed:

```python
loss = decoder_output.gather(2, target.unsqueeze(2)).squeeze(2)
loss = sum([-l.mean() for l in loss])
```

which iterates the batch dimension and sums per-sample means. Two consequences:
the loss, and therefore the gradient, scales linearly with `batch_size` (so the
effective learning rate is coupled to it), and padding positions are included in
each mean, so a large share of the objective is "predict `_`" on a 102-token window
holding much shorter SMILES. `masked_loss=True` uses a mean over real tokens only.

## What this means for the paper

The published results were produced with all four in place, and the model still
generates target-relevant molecules — which is a point in favour of the
AlphaFold-conditioning idea rather than against it.

What is not known is how much the architecture was leaving on the table. If a
retraining run is planned, running it with `--modern-arch` and comparing against a
`legacy_arch=True` baseline on the same data would answer that, and the two
checkpoints are directly comparable because the parameter count is identical.

`tests/test_model.py::test_legacy_and_modern_architectures_have_identical_parameters`
asserts the shapes match, and
`test_modern_architecture_actually_differs` asserts the flag is not a no-op.
