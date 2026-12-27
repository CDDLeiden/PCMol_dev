"""Command-line entry point for training."""

from __future__ import annotations

import argparse
import sys

from pcmol.config import RunnerConfig

__all__ = ["main"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train a PCMol model.")
    parser.add_argument("--model_id", "-n", type=str, default=None)
    parser.add_argument("--checkpoint", "-c", type=int, default=0)
    parser.add_argument("--use_wandb", "-w", action="store_true")
    parser.add_argument("--project", "-p", type=str, default="pcmol")
    parser.add_argument("--entity", type=str, default=None, help="wandb entity (team)")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument(
        "--modern-arch",
        dest="legacy_arch",
        action="store_false",
        help="Train with the corrected architecture (pre-norm applied, positional "
             "embedding indexed by position, padding-masked loss). Incompatible with "
             "PCMol 1.0 checkpoints; see docs/ARCHITECTURE_NOTES.md.",
    )
    args = parser.parse_args(argv)

    from pcmol.models.runner import Runner

    config = RunnerConfig()
    config.use_wandb = args.use_wandb
    config.model.legacy_arch = args.legacy_arch
    config.trainer.masked_loss = not args.legacy_arch
    if args.device:
        config.trainer.device = args.device

    runner = Runner(config, model_id=args.model_id, checkpoint=args.checkpoint)

    if args.use_wandb:
        import wandb

        wandb.init(project=args.project, entity=args.entity)
        wandb.watch(runner.model)
        wandb.config.update(runner.config.to_dict())

    runner.train()
    return 0


if __name__ == "__main__":
    sys.exit(main())
