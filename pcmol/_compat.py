"""Runtime environment checks.

PCMol uses ``torch.amp.GradScaler(device, ...)``, which became public in
PyTorch 2.3. On older releases the equivalent lived at
``torch.cuda.amp.GradScaler`` and the call here fails with an ``AttributeError``
partway through building a Runner. The dependency pin in ``pyproject.toml``
states the requirement, but conda environments and cluster module systems
routinely sidestep pip's resolver, so it is also checked at import time where
the message can say what to do.
"""

from __future__ import annotations

import re

__all__ = ["MIN_TORCH", "check_torch_version", "parse_version"]

#: Minimum supported PyTorch, as (major, minor).
MIN_TORCH = (2, 3)


def parse_version(version: str) -> tuple[int, int]:
    """Return ``(major, minor)`` from a torch version string.

    Handles local and pre-release suffixes such as ``2.9.0+cu130``,
    ``2.5.1.post1`` and ``2.6.0a0+git1234``.
    """
    match = re.match(r"^\s*(\d+)\.(\d+)", version)
    if not match:
        raise ValueError(f"Could not parse a torch version from {version!r}")
    return int(match.group(1)), int(match.group(2))


def check_torch_version(version: str | None = None) -> tuple[int, int]:
    """Raise ``RuntimeError`` if the installed PyTorch is too old."""
    if version is None:
        import torch

        version = torch.__version__

    try:
        parsed = parse_version(version)
    except ValueError:
        # An unparseable version is almost certainly a development build;
        # warning on it would be noise, so let it through.
        return MIN_TORCH

    if parsed < MIN_TORCH:
        required = ".".join(str(part) for part in MIN_TORCH)
        raise RuntimeError(
            f"PCMol requires PyTorch >= {required}, but found {version}. "
            f"torch.amp.GradScaler became available in {required}; on older releases "
            "Runner fails with an AttributeError once training or generation starts.\n"
            "  pip install 'torch>=2.3'\n"
            "On an NVIDIA DGX Spark (GB10, sm_121) install a CUDA 13 build instead:\n"
            "  pip install torch --index-url https://download.pytorch.org/whl/cu130"
        )
    return parsed
