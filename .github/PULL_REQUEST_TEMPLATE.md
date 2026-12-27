## What this changes

<!-- One or two sentences. If it fixes an issue, write "Fixes #123". -->

## Why

<!-- The problem being solved, not the diff. -->

## Checklist

- [ ] `pytest` passes
- [ ] `ruff check pcmol tests scripts` passes
- [ ] New or changed behaviour is covered by a test
- [ ] No new network calls in tests (or marked `@pytest.mark.network`)

## Does this change what the model computes?

- [ ] No — tooling, docs, packaging or performance only
- [ ] Yes — and it is behind `ModelConfig.legacy_arch`, which still defaults to the 1.0 behaviour
- [ ] Yes — and it changes the default (explain below why the released XL checkpoint is unaffected, or why breaking it is warranted)

## Performance

<!-- If you touched the decoder, paste before/after from:
     python scripts/benchmark_generation.py --batch-size 8 -->
