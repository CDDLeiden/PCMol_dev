"""Morgan fingerprint helpers.

Wraps RDKit's generator API where available and falls back to the older
``rdMolDescriptors`` functions, which emit deprecation warnings on recent
RDKit builds.  Both produce identical bits for the same radius and size.
"""

from __future__ import annotations

from rdkit import Chem

__all__ = ["fingerprints_for", "morgan_bitvect", "morgan_sparse_counts"]

try:  # RDKit >= 2022.09
    from rdkit.Chem import rdFingerprintGenerator as _rfg

    def _generator(radius: int, n_bits: int | None = None):
        if n_bits is None:
            return _rfg.GetMorganGenerator(radius=radius)
        return _rfg.GetMorganGenerator(radius=radius, fpSize=n_bits)

    def morgan_bitvect(mol, radius: int = 2, n_bits: int = 2048):
        return _generator(radius, n_bits).GetFingerprint(mol)

    def morgan_sparse_counts(mol, radius: int = 2):
        return _generator(radius).GetSparseCountFingerprint(mol)

except ImportError:  # pragma: no cover - very old RDKit
    from rdkit.Chem import rdMolDescriptors as _rmd

    def morgan_bitvect(mol, radius: int = 2, n_bits: int = 2048):
        return _rmd.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)

    def morgan_sparse_counts(mol, radius: int = 2):
        return _rmd.GetMorganFingerprint(mol, radius)


def fingerprints_for(smiles, radius: int = 2, n_bits: int = 2048) -> list:
    """Fingerprint a list of SMILES, returning ``None`` for unparseable entries."""
    out = []
    for smi in smiles:
        mol = Chem.MolFromSmiles(smi) if smi else None
        out.append(morgan_bitvect(mol, radius, n_bits) if mol is not None else None)
    return out
