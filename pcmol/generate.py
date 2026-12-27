"""Command-line entry point for generating molecules for one or more targets.

Changes in 1.1
--------------
* ``CUDA_VISIBLE_DEVICES`` is set before torch is imported.  In 1.0 ``config.py``
  probed ``torch.cuda.is_available()`` at import time, which initialised CUDA
  before this assignment, so ``--device_id`` silently did nothing.
* ``--targets`` and ``--file`` no longer overlap.  In 1.0, passing ``--file``
  without ``--targets`` dereferenced ``None``.
* ``--batch_size`` is honoured; 1.0 parsed it and then passed a literal 1.
"""

from __future__ import annotations

import argparse
import os
import sys

__all__ = ["main"]


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate SMILES for protein targets using a pretrained PCMol model."
    )
    parser.add_argument("--model", type=str, default="XL", help="Model directory under data/models")
    parser.add_argument("--target", "--targets", dest="target", type=str, default=None,
                        help="A single UniProt accession, e.g. P29275")
    parser.add_argument("--file", type=str, default=None,
                        help="File of accessions: one per line, or a TSV with a 'target_id' column")
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--device_id", type=int, default=0, help="CUDA device index")
    parser.add_argument("--checkpoint", type=int, default=7, help="Checkpoint number to load")
    parser.add_argument("--batch_size", type=int, default=1, help="Molecules generated per forward pass")
    parser.add_argument("--repeat", type=int, default=10,
                        help="Forward passes per target; total molecules = repeat * batch_size")
    parser.add_argument("--start", type=int, default=0, help="First target index when using --file")
    parser.add_argument("--end", type=int, default=None, help="Last target index (exclusive) when using --file")
    parser.add_argument("--seed", type=int, default=None, help="Seed for reproducible sampling")
    parser.add_argument("--no-cache", dest="use_cache", action="store_false",
                        help="Disable the key/value cache (slower; for debugging)")
    return parser


def _read_targets(path: str) -> list[str]:
    """Read accessions from a plain list or a TSV with a 'target_id' column."""
    if path.endswith((".tsv", ".csv")):
        import pandas as pd

        sep = "\t" if path.endswith(".tsv") else ","
        frame = pd.read_csv(path, sep=sep)
        if "target_id" not in frame.columns:
            raise SystemExit(f"{path} has no 'target_id' column (found: {list(frame.columns)})")
        return list(dict.fromkeys(frame["target_id"].astype(str)))

    with open(path) as handle:
        return [line.strip() for line in handle if line.strip() and not line.startswith("#")]


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    if args.target is None and args.file is None:
        raise SystemExit("Pass --target <accession> or --file <path>. See --help.")

    # Must happen before torch is imported anywhere in the process.
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device_id) if args.device == "cuda" else ""

    from rdkit import RDLogger

    RDLogger.logger().setLevel(RDLogger.CRITICAL)

    from pcmol.models.runner import Runner

    targets = [args.target] if args.target else _read_targets(args.file)
    if args.file:
        targets = targets[args.start : args.end]
    if not targets:
        raise SystemExit("No targets to process.")

    runner = Runner(
        model_id=args.model, checkpoint=args.checkpoint, device=args.device, inference=True
    )

    failed = []
    for i, pid in enumerate(targets):
        print(f"\n[{i + 1}/{len(targets)}] {pid}")
        try:
            result = runner.targetted_generation(
                protein_id=pid,
                batch_size=args.batch_size,
                repeat=args.repeat,
                dev=args.device,
                seed=args.seed,
                use_cache=args.use_cache,
            )
        except ValueError as exc:  # rejected accession
            print(exc)
            result = None
        if result is None:
            failed.append(pid)

    if failed:
        print(f"\nNo embeddings available for {len(failed)} target(s): {', '.join(failed)}")
    return 0 if len(failed) < len(targets) else 1


if __name__ == "__main__":
    sys.exit(main())
