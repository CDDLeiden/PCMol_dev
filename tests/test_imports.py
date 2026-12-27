"""Every module must import.

Five code paths in PCMol 1.0 raised on their first line (an unassigned
attribute, a bad tuple unpack, a dereferenced None) because nothing ever ran
them.  Importing every module is the cheapest guard against that class of bug,
and it is what catches the dataclass default error on Python 3.11+.
"""

import importlib

import pytest

import pcmol

MODULES = [
    "pcmol",
    "pcmol.config",
    "pcmol.generate",
    "pcmol.train",
    "pcmol.models",
    "pcmol.models.components",
    "pcmol.models.transformer",
    "pcmol.models.runner",
    "pcmol.utils",
    "pcmol.utils.dataset",
    "pcmol.utils.downloader",
    "pcmol.utils.evaluate",
    "pcmol.utils.fingerprints",
    "pcmol.utils.metrics",
    "pcmol.utils.parallel",
    "pcmol.utils.proteins",
    "pcmol.utils.smiles",
    "pcmol.utils.smiles_enumerator",
    "pcmol.alphafold.batch_process",
    "pcmol.alphafold.papyrus",
]


@pytest.mark.parametrize("name", MODULES)
def test_module_imports(name):
    importlib.import_module(name)


def test_version_exposed():
    assert pcmol.__version__


def test_runner_is_lazy_but_reachable():
    assert pcmol.Runner.__name__ == "Runner"
