#!/usr/bin/env python3
"""Measure the generation speed-up from the key/value cache.

Runs the real XL geometry with randomly initialised weights, so it measures
the decoding loop rather than the quality of the model.

    python scripts/benchmark_generation.py --batch-size 8
"""

from __future__ import annotations

import argparse
import time

import torch


class _Voc:
    def __init__(self, size=64, max_len=102):
        self.words = ["_", "GO", "EOS"] + [f"t{i}" for i in range(size - 3)]
        self.size = len(self.words)
        self.tk2ix = {w: i for i, w in enumerate(self.words)}
        self.ix2tk = {i: w for w, i in self.tk2ix.items()}
        self.max_len = max_len


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--memory-length", type=int, default=1536)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--threads", type=int, default=None)
    args = parser.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)

    from pcmol.models.transformer import AF2SmilesTransformer

    torch.manual_seed(0)
    voc = _Voc()
    model = AF2SmilesTransformer(
        voc, d_emb=384, d_model=512, n_heads=32, d_feedforward=512,
        n_layers=12, dropout=0.1, dev=args.device, legacy_arch=True,
    )
    model.eval()

    af = torch.randn(args.batch_size, args.memory_length, 384, device=args.device)
    af[:, 450:, :] = 0.0
    x = torch.full((args.batch_size, 1), voc.tk2ix["GO"], dtype=torch.long, device=args.device)

    timings = {}
    outputs = {}
    for use_cache in (True, False):
        generator = torch.Generator(device=args.device).manual_seed(7)
        start = time.perf_counter()
        outputs[use_cache] = model.generate(x, af, use_cache=use_cache, generator=generator)
        timings[use_cache] = time.perf_counter() - start

    identical = torch.equal(outputs[True], outputs[False])
    print(f"device={args.device} batch={args.batch_size} memory={args.memory_length}")
    print(f"  uncached (1.0 loop): {timings[False]:8.2f} s")
    print(f"  cached   (1.1)     : {timings[True]:8.2f} s")
    print(f"  speed-up           : {timings[False] / timings[True]:8.1f}x")
    print(f"  identical output   : {identical}")
    return 0 if identical else 1


if __name__ == "__main__":
    raise SystemExit(main())
