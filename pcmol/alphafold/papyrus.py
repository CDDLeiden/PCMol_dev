"""Backwards-compatible shim.

PCMol 1.0 carried a near-identical copy of ``pcmol/utils/proteins.py`` here;
the two drifted apart and only this copy was imported by ``batch_process``.
The implementation now lives in :mod:`pcmol.utils.proteins`.
"""

from pcmol.utils.proteins import (
    ProteinSequence,
    download_fasta,
    get_names,
    get_papyrus_proteins,
    get_proteins,
    load_protein_sequence,
    read_fasta,
)

__all__ = [
    "ProteinSequence",
    "download_fasta",
    "get_names",
    "get_papyrus_proteins",
    "get_proteins",
    "load_protein_sequence",
    "read_fasta",
]
