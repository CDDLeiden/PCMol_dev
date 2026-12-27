"""Molecular property calculators.

Synthetic accessibility is the Ertl & Schuffenhauer score
(J. Cheminformatics 1:8, 2009), as implemented by Peter Ertl and Greg Landrum,
with the usual modifications to the macrocycle penalty and a fingerprint-density
correction.

Changes in 1.1
--------------
* The module-level helpers no longer shadow the RDKit functions they wrap.
  1.0 defined ``def qed(smiles)`` after ``from rdkit.Chem.QED import qed``, so
  ``calculate_property`` resolved ``qed`` to its own wrapper and recursed; the
  bare ``except`` then turned every QED value into ``None``.
* ``calculate_properties`` parses each SMILES once for all requested
  properties.  1.0 re-parsed the whole list once per property.
* ``readFragmentScores`` falls back to the ``fpscores.pkl.gz`` shipped with
  RDKit, so SAScore works without an extra data file.
"""

from __future__ import annotations

import gzip
import math
import os.path as op
import pickle
from collections.abc import Sequence

from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.Crippen import MolLogP
from rdkit.Chem.QED import qed as rdkit_qed
from rdkit.Chem.rdMolDescriptors import (
    CalcNumAromaticRings,
    CalcNumHBA,
    CalcNumHBD,
    CalcNumHeavyAtoms,
    CalcNumRings,
    CalcNumRotatableBonds,
    CalcTPSA,
)

from pcmol.utils.fingerprints import morgan_sparse_counts

__all__ = [
    "PROPERTY_FUNCTIONS",
    "SAScore",
    "add_mol_properties",
    "calculate_properties",
    "calculate_property",
]

_fscores: dict[int, float] | None = None


def _fpscores_path(name: str = "fpscores") -> str:
    """Locate ``fpscores.pkl.gz``, preferring a local copy then RDKit's."""
    local = op.join(op.dirname(__file__), f"{name}.pkl.gz")
    if op.isfile(local):
        return local
    from rdkit.Chem import RDConfig

    contrib = op.join(RDConfig.RDContribDir, "SA_Score", f"{name}.pkl.gz")
    if op.isfile(contrib):
        return contrib
    raise FileNotFoundError(
        f"{name}.pkl.gz not found next to {__file__} or in RDKit's Contrib/SA_Score directory."
    )


def readFragmentScores(name: str = "fpscores") -> None:
    """Load the fragment-score table used by :func:`SAScore`."""
    global _fscores
    with gzip.open(_fpscores_path(name)) as handle:
        data = pickle.load(handle)
    out: dict[int, float] = {}
    for entry in data:
        for bit in entry[1:]:
            out[bit] = float(entry[0])
    _fscores = out


def numBridgeheadsAndSpiro(mol, ri=None):
    return rdMolDescriptors.CalcNumBridgeheadAtoms(mol), rdMolDescriptors.CalcNumSpiroAtoms(mol)


def SAScore(m) -> float:
    """Synthetic accessibility score in [1, 10]; lower is easier to make."""
    if _fscores is None:
        readFragmentScores()

    fp = morgan_sparse_counts(m, radius=2)
    fps = fp.GetNonzeroElements()
    score1, nf = 0.0, 0
    for bit_id, count in fps.items():
        nf += count
        score1 += _fscores.get(bit_id, -4) * count
    score1 /= max(nf, 1)

    n_atoms = m.GetNumAtoms()
    n_chiral = len(Chem.FindMolChiralCenters(m, includeUnassigned=True))
    ri = m.GetRingInfo()
    n_bridgeheads, n_spiro = numBridgeheadsAndSpiro(m, ri)
    n_macrocycles = sum(1 for ring in ri.AtomRings() if len(ring) > 8)

    size_penalty = n_atoms ** 1.005 - n_atoms
    stereo_penalty = math.log10(n_chiral + 1)
    spiro_penalty = math.log10(n_spiro + 1)
    bridge_penalty = math.log10(n_bridgeheads + 1)
    # The paper uses log10(n_macrocycles + 1); a constant works better when
    # two or more macrocycles are present.
    macrocycle_penalty = math.log10(2) if n_macrocycles > 0 else 0.0

    score2 = -(size_penalty + stereo_penalty + spiro_penalty + bridge_penalty + macrocycle_penalty)

    # Fingerprint-density correction (added in v1.1 of the original script):
    # highly symmetrical molecules are easier to synthesise.
    score3 = math.log(float(n_atoms) / len(fps)) * 0.5 if n_atoms > len(fps) else 0.0

    sascore = score1 + score2 + score3

    # Rescale the raw value onto [1, 10].
    lo, hi = -4.0, 2.5
    sascore = 11.0 - (sascore - lo + 1) / (hi - lo) * 9.0
    if sascore > 8.0:
        sascore = 8.0 + math.log(sascore + 1.0 - 9.0)
    return min(max(sascore, 1.0), 10.0)


#: Property name -> callable taking an RDKit Mol.
PROPERTY_FUNCTIONS = {
    "logP": MolLogP,
    "MW": rdMolDescriptors.CalcExactMolWt,
    "HBA": CalcNumHBA,
    "HBD": CalcNumHBD,
    "qed": rdkit_qed,
    "tpsa": CalcTPSA,
    "rotatable_bonds": CalcNumRotatableBonds,
    "aromatic_rings": CalcNumAromaticRings,
    "num_rings": CalcNumRings,
    "heavy_atoms": CalcNumHeavyAtoms,
    "sa": SAScore,
}

_INVALID = {"---", "-----", "", None}


def calculate_properties(
    smiles: Sequence[str | None], props: Sequence[str]
) -> dict[str, list[float | None]]:
    """Compute several properties, parsing each SMILES exactly once."""
    unknown = set(props) - set(PROPERTY_FUNCTIONS)
    if unknown:
        raise KeyError(f"Unknown propert{'y' if len(unknown) == 1 else 'ies'}: {sorted(unknown)}")

    out: dict[str, list[float | None]] = {p: [None] * len(smiles) for p in props}
    for i, smi in enumerate(smiles):
        if smi in _INVALID:
            continue
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        for prop in props:
            try:
                out[prop][i] = PROPERTY_FUNCTIONS[prop](mol)
            except (ValueError, RuntimeError, ZeroDivisionError, FileNotFoundError):
                out[prop][i] = None
    return out


def calculate_property(smiles: Sequence[str | None], prop: str) -> list[float | None]:
    """Compute one property for a list of SMILES."""
    return calculate_properties(smiles, [prop])[prop]


def add_mol_properties(df, column: str = "SMILES", props: Sequence[str] | None = None):
    """Add property columns to a dataframe, parsing each SMILES once."""
    props = list(props or [p for p in PROPERTY_FUNCTIONS if p != "sa"])
    computed = calculate_properties(df[column].tolist(), props)
    for prop, values in computed.items():
        df[prop] = values
    return df
