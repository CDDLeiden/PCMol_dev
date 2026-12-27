"""PyTorch version guard.

PCMol calls ``torch.amp.GradScaler(device, ...)``, which is PyTorch 2.3+. On
1.13-2.2 that attribute does not exist and Runner fails with an AttributeError
once training or generation starts, long after install. The guard turns that
into a clear message at import time.
"""

import pytest

from pcmol._compat import MIN_TORCH, check_torch_version, parse_version


@pytest.mark.parametrize(
    "version,expected",
    [
        ("2.3.0", (2, 3)),
        ("2.9.0+cu130", (2, 9)),      # DGX Spark / CUDA 13 build
        ("2.5.1.post1", (2, 5)),
        ("2.6.0a0+git1234", (2, 6)),
        ("1.13.1", (1, 13)),
        ("2.16.0+cu132", (2, 16)),
    ],
)
def test_parse_version(version, expected):
    assert parse_version(version) == expected


def test_minor_versions_compare_numerically():
    """String comparison would put '2.16' below '2.3'."""
    assert parse_version("2.16.0") > parse_version("2.3.0")
    check_torch_version("2.16.0")  # must not raise


@pytest.mark.parametrize("version", ["1.13.1", "2.0.0", "2.2.2"])
def test_old_torch_is_rejected(version):
    with pytest.raises(RuntimeError, match="requires PyTorch"):
        check_torch_version(version)


@pytest.mark.parametrize("version", ["2.3.0", "2.7.1", "2.9.0+cu130", "3.0.0"])
def test_supported_torch_is_accepted(version):
    assert check_torch_version(version) >= MIN_TORCH


def test_error_message_is_actionable():
    with pytest.raises(RuntimeError) as excinfo:
        check_torch_version("2.2.0")
    message = str(excinfo.value)
    assert "pip install" in message
    assert "cu130" in message, "should point DGX Spark users at a CUDA 13 build"


def test_unparseable_version_does_not_block():
    """A custom build string should not stop a working install."""
    check_torch_version("not-a-version")


def test_installed_torch_satisfies_the_floor():
    assert check_torch_version() >= MIN_TORCH


def test_declared_pin_matches_the_guard():
    """pyproject.toml and _compat.py must not drift apart."""
    import pathlib
    import re

    pyproject = (pathlib.Path(__file__).resolve().parent.parent / "pyproject.toml").read_text()
    match = re.search(r'"torch>=(\d+)\.(\d+)', pyproject)
    assert match, "no torch pin found in pyproject.toml"
    assert (int(match.group(1)), int(match.group(2))) == MIN_TORCH
