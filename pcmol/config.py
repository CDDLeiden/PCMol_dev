"""Configuration objects for the model, dataset, trainer and evaluator.

``RunnerConfig`` aggregates the other configs and can round-trip to a YAML file.

Changes in 1.1
--------------
* Every field is annotated and uses ``field(default_factory=...)`` where the
  default is mutable.  In 1.0 the nested configs were shared class-level
  instances, so mutating one ``RunnerConfig`` mutated every other one, and on
  Python 3.11+ the module failed to import at all with
  ``ValueError: mutable default ... use default_factory``.
* ``yaml.safe_load`` replaces ``yaml.FullLoader``.  Config files travel inside
  downloaded model archives, and ``FullLoader`` can instantiate arbitrary
  Python objects (CVE-2020-14343).
* ``TrainerConfig.dev`` is resolved lazily.  In 1.0 it called
  ``torch.cuda.is_available()`` at import time, which initialised CUDA before
  ``generate.py`` had a chance to set ``CUDA_VISIBLE_DEVICES``, silently
  breaking ``--device_id``.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any

import yaml

if TYPE_CHECKING:  # pragma: no cover
    import torch

__all__ = [
    "DatasetConfig",
    "EvaluatorConfig",
    "ModelConfig",
    "RunnerConfig",
    "TrainerConfig",
    "dirs",
    "resolve_device",
]


class dirs:
    """Paths to the data directories, relative to the installed package."""

    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    DATA_DIR = os.path.join(BASE_DIR, "data")
    PAPYRUS_DIR = os.path.join(DATA_DIR, "papyrus")
    MODEL_DIR = os.path.join(DATA_DIR, "models")
    ALPHAFOLD_DIR = os.path.join(DATA_DIR, "alphafold")
    RESULTS_DIR = os.path.join(DATA_DIR, "results")


def resolve_device(preference: str | None = None) -> torch.device:
    """Return a ``torch.device``, deferring the CUDA probe until first call.

    Importing torch at call time rather than module scope keeps
    ``CUDA_VISIBLE_DEVICES`` changes made by callers effective.
    """
    import torch

    if preference is not None:
        return torch.device(preference)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@dataclass
class ModelConfig:
    d_emb: int = 384
    d_model: int = 512
    d_feedforward: int = 512
    n_heads: int = 32
    n_layers: int = 12
    dropout: float = 0.1

    # Auxiliary pChEMBL regression head.
    pcm: bool = False
    use_pooling: bool = False
    pchembl_arch: list[int] = field(default_factory=lambda: [1024, 1024, 256, 1])
    loss_coefficients: dict[str, float] = field(
        default_factory=lambda: {"generative": 1.0, "pchembl": 0.0}
    )

    # --- Architecture compatibility -------------------------------------
    # PCMol 1.0 shipped three defects that change what the network computes
    # but not the shape of any parameter, so a 1.0 checkpoint loads either
    # way.  They are documented in docs/ARCHITECTURE_NOTES.md:
    #
    #   1. PreNorm computed a LayerNorm and then discarded it, passing the
    #      un-normalised tensor to the sub-layer.
    #   2. The same unpacking (`y[0]`) was applied to the feed-forward
    #      sub-layer, whose output is a tensor rather than an (output,
    #      weights) tuple, so position 0's FFN output was broadcast across
    #      the whole sequence.
    #   3. The positional embedding was indexed by token ID instead of by
    #      position, so it carried no positional information.
    #
    # ``legacy_arch=True`` reproduces 1.0 exactly and is the default, so the
    # released XL checkpoint keeps working.  Set it to False for new training
    # runs to get the intended architecture.
    legacy_arch: bool = True

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
            )


@dataclass
class TrainerConfig:
    epochs: int = 10
    batch_size: int = 96
    eval_every_n_batches: int = 1000
    save_every_n_batches: int = 100
    backup_every_n_batches: int = 10000
    lr: float = 9e-5
    warmup_steps: int = 100
    devices: list[int] = field(default_factory=lambda: [0])
    device: str | None = None  # None -> auto-detect at runtime
    trained_for: int = 0  # Total number of samples seen
    parameter_count: int = 0  # Total number of parameters in the model

    # Mask padding positions out of the generative loss and average over real
    # tokens.  1.0 summed per-sample means over padded sequences, which made
    # the gradient scale with batch_size and spent capacity predicting '_'.
    masked_loss: bool = False

    @property
    def dev(self) -> torch.device:
        return resolve_device(self.device)


@dataclass
class DatasetConfig:
    dataset_dir: str = os.path.join(dirs.DATA_DIR, "training")
    dataset_prefix: str = "aug_10_no_orphans"
    alphafold_dir: str = os.path.join(dirs.DATA_DIR, "alphafold")
    max_smiles_len: int = 102
    embedding_size: int = 1536
    embedding_type: str = "structure"


@dataclass
class EvaluatorConfig:
    eval_dataset_path: str = os.path.join(dirs.PAPYRUS_DIR, "filtered_w_features.tsv")
    train_ids: list[str] = field(default_factory=lambda: ["Q99685", "P29274", "P41597"])
    test_ids: list[str] = field(default_factory=lambda: ["Q9BXC1", "Q13304", "Q5U431"])
    wandb_logging: bool = True
    batch_size: int = 16
    budget: int = 5
    canonize: bool = False
    run_eval: bool = False


@dataclass
class RunnerConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    trainer: TrainerConfig = field(default_factory=TrainerConfig)
    evaluator: EvaluatorConfig = field(default_factory=EvaluatorConfig)
    model_dir: str = "trained_models"
    model_id: str = ""
    use_wandb: bool = False

    @staticmethod
    def load(config_file_path: str) -> RunnerConfig:
        """Load a config from a YAML file.

        Unknown keys are dropped with a warning rather than raising, so that a
        config written by a newer version still loads here.
        """
        if not os.path.exists(config_file_path):
            raise FileNotFoundError(f"Config file {config_file_path} not found")

        with open(config_file_path) as f:
            config_dict = yaml.safe_load(f) or {}

        if not isinstance(config_dict, dict):
            raise TypeError(f"{config_file_path} does not contain a YAML mapping")

        return RunnerConfig(
            model=_build(ModelConfig, config_dict.get("model"), "model"),
            dataset=_build(DatasetConfig, config_dict.get("dataset"), "dataset"),
            trainer=_build(TrainerConfig, config_dict.get("trainer"), "trainer"),
            evaluator=_build(EvaluatorConfig, config_dict.get("evaluator"), "evaluator"),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": asdict(self.model),
            "dataset": asdict(self.dataset),
            "trainer": asdict(self.trainer),
            "evaluator": asdict(self.evaluator),
        }

    def save(self, path: str | None = None) -> dict[str, Any]:
        """Write the config to ``<model_dir>/config.yaml`` (or ``path``)."""
        config_dict = self.to_dict()
        target = path or os.path.join(self.model_dir, "config.yaml")
        os.makedirs(os.path.dirname(target) or ".", exist_ok=True)
        with open(target, "w") as f:
            yaml.safe_dump(config_dict, f, sort_keys=False)
        return config_dict


def _build(cls, payload: dict[str, Any] | None, name: str):
    """Instantiate ``cls`` from ``payload``, ignoring unknown keys."""
    if payload is None:
        return cls()
    if not isinstance(payload, dict):
        raise TypeError(f"Config section '{name}' must be a mapping, got {type(payload).__name__}")

    known = {f.name for f in cls.__dataclass_fields__.values()}
    unknown = set(payload) - known
    if unknown:
        import warnings

        warnings.warn(
            f"Ignoring unknown key(s) in config section '{name}': {sorted(unknown)}",
            stacklevel=2,
        )
    return cls(**{k: v for k, v in payload.items() if k in known})
