"""Utility subpackage.

Names are resolved lazily so that importing ``pcmol.utils`` does not require
the optional standardisation dependencies (``papyrus-structure-pipeline``).
"""

__all__ = ["PapyrusStandardizer", "generate_alternative_smiles", "parallel_apply"]

_LAZY = {
    "generate_alternative_smiles": (".smiles", "generate_alternative_smiles"),
    "PapyrusStandardizer": (".standardizers", "PapyrusStandardizer"),
    "parallel_apply": (".parallel", "parallel_apply"),
}


def __getattr__(name):
    try:
        module_name, attr = _LAZY[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    from importlib import import_module

    return getattr(import_module(module_name, __name__), attr)


def __dir__():
    return sorted(__all__)
