"""Configuration defaults, isolation and round-tripping."""

import os

import pytest

from pcmol.config import EvaluatorConfig, ModelConfig, RunnerConfig, TrainerConfig


def test_nested_configs_are_not_shared():
    """1.0 used class-level instances as defaults, so all configs aliased one object."""
    a, b = RunnerConfig(), RunnerConfig()
    a.model.n_layers = 99
    a.trainer.devices.append(7)
    assert b.model.n_layers == 12
    assert b.trainer.devices == [0]


def test_mutable_field_defaults_are_per_instance():
    one, two = ModelConfig(), ModelConfig()
    one.pchembl_arch.append(42)
    assert two.pchembl_arch == [1024, 1024, 256, 1]

    first, second = EvaluatorConfig(), EvaluatorConfig()
    first.train_ids.append("XXXXXX")
    assert "XXXXXX" not in second.train_ids


def test_round_trip(tmp_path):
    config = RunnerConfig()
    config.model.n_layers = 3
    config.model.legacy_arch = False
    path = os.path.join(tmp_path, "config.yaml")
    config.save(path)

    loaded = RunnerConfig.load(path)
    assert loaded.model.n_layers == 3
    assert loaded.model.legacy_arch is False


def test_unknown_keys_warn_but_load(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("model:\n  n_layers: 4\n  invented_key: 1\n")
    with pytest.warns(UserWarning, match="invented_key"):
        loaded = RunnerConfig.load(str(path))
    assert loaded.model.n_layers == 4


def test_safe_load_refuses_python_objects(tmp_path):
    """FullLoader could build arbitrary objects; safe_load must not."""
    path = tmp_path / "config.yaml"
    path.write_text("model: !!python/object/apply:os.system ['echo pwned']\n")
    import yaml

    with pytest.raises((yaml.YAMLError, TypeError, ValueError)):
        RunnerConfig.load(str(path))


def test_head_divisibility_is_validated():
    with pytest.raises(ValueError, match="divisible"):
        ModelConfig(d_model=512, n_heads=7)


def test_device_is_resolved_lazily():
    """TrainerConfig.dev must be a property, not an import-time CUDA probe."""
    assert isinstance(TrainerConfig.dev, property)
