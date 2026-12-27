"""PCMol: multi-target de novo molecule generation from AlphaFold2 embeddings.

``Runner`` is exposed lazily so that ``import pcmol`` does not pull in torch,
pandas and the optional training dependencies before they are needed.
"""

__version__ = "1.1.0"

__all__ = ["Runner", "__version__"]


def __getattr__(name):
    if name == "Runner":
        from .models.runner import Runner

        return Runner
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(__all__)
