"""Evaluation of generated molecules: validity, uniqueness, novelty, similarity.

Changes in 1.1
--------------
* ``load_set`` actually loads the evaluation set.  1.0 had an unconditional
  ``return None`` on its first line, so ``self.dataset`` was always ``None``.
* ``test_model`` unpacks ``targetted_generation``'s single return value
  correctly; in 1.0 it destructured a DataFrame into two names and raised.
* ``bulk_similarity`` uses RDKit's Bulk* routines rather than a Python double
  loop, and no longer indexes the target list with the query index.
* Novelty lookups use a set instead of rebuilding a list per molecule.
* Molecular properties are computed in one pass over the SMILES.
"""

from __future__ import annotations

import datetime
import os
from collections.abc import Sequence

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs

from pcmol.config import EvaluatorConfig
from pcmol.utils.fingerprints import fingerprints_for
from pcmol.utils.metrics import calculate_properties

__all__ = ["DEFAULT_PROPERTIES", "Evaluator", "add_property", "bulk_similarity"]

DEFAULT_PROPERTIES = [
    "logP", "MW", "HBA", "HBD", "qed", "tpsa",
    "rotatable_bonds", "aromatic_rings", "num_rings", "heavy_atoms",
]

_INVALID = {"---", "-----", "", None}


def add_property(df: pd.DataFrame, smiles: Sequence[str], prop: str) -> pd.DataFrame:
    """Add a single property column to ``df``."""
    df[prop] = calculate_properties(smiles, [prop])[prop]
    return df


def bulk_similarity(
    smiles: Sequence[str],
    target_smiles: Sequence[str],
    target_fps: Sequence | None = None,
    metric: str = "tanimoto",
) -> np.ndarray:
    """Pairwise similarity matrix of shape ``(len(smiles), len(target_fps))``.

    Uses RDKit's bulk routines, which run the inner loop in C++.
    """
    bulk = {
        "tanimoto": DataStructs.BulkTanimotoSimilarity,
        "dice": DataStructs.BulkDiceSimilarity,
    }.get(metric)
    if bulk is None:
        raise ValueError(f"Invalid metric {metric!r}; expected 'tanimoto' or 'dice'")

    query_fps = fingerprints_for([s for s in smiles])

    if target_fps is None:
        target_fps = [fp for fp in fingerprints_for(target_smiles) if fp is not None]
    else:
        target_fps = [fp for fp in target_fps if fp is not None]

    similarity = np.zeros((len(smiles), len(target_fps)))
    if not target_fps:
        return similarity

    for i, fp in enumerate(query_fps):
        if fp is not None:
            similarity[i] = bulk(fp, list(target_fps))
    return similarity


class Evaluator:
    """Scores generated SMILES against the training set."""

    def __init__(self, model_runner, config: EvaluatorConfig, use_wandb: bool = False):
        self.config = config
        self.model_runner = model_runner
        self.use_wandb = use_wandb
        self.log: pd.DataFrame | None = None
        self.eval_counter = 0
        self._standardizer = None
        self._known_smiles: set | None = None

        model_dir = getattr(model_runner.config, "model_dir", ".")
        self.eval_dir = os.path.join(model_dir, "evals")
        self.dataset = self.load_set(config.eval_dataset_path)

    @property
    def standardizer(self):
        """The Papyrus standardizer, imported on first use (optional dependency)."""
        if self._standardizer is None:
            from pcmol.utils.standardizers import PapyrusStandardizer

            self._standardizer = PapyrusStandardizer()
        return self._standardizer

    def load_set(self, path: str) -> pd.DataFrame | None:
        """Load the reference set used for novelty and similarity.

        Returns ``None`` when evaluation is switched off or the file is absent,
        which is the normal case for inference-only installs.
        """
        if not self.config.run_eval:
            return None
        if not os.path.isfile(path):
            print(f"Evaluation dataset not found at {path}; novelty and similarity are disabled.")
            return None

        print(f"Loading evaluation dataset from {path}...")
        df = pd.read_csv(path, sep="\t")
        if "canonical" in df.columns:
            df.index = df.canonical
        df["train"] = 1
        return df

    # -- per-molecule helpers ---------------------------------------------
    def valid(self, smiles: str | None) -> bool:
        """True when RDKit can parse ``smiles``."""
        if smiles in _INVALID:
            return False
        return Chem.MolFromSmiles(smiles) is not None

    def to_canonical(self, smiles: str | None) -> str | None:
        """Standardise and canonicalise, or ``None`` if that fails."""
        if smiles in _INVALID:
            return None
        try:
            standardized = self.standardizer(smiles)[0]
        except ImportError:
            # No standardizer installed: fall back to plain RDKit canonicalisation.
            mol = Chem.MolFromSmiles(smiles)
            return Chem.MolToSmiles(mol) if mol is not None else None
        except (ValueError, RuntimeError, TypeError):
            return None
        if standardized is None:
            return None
        try:
            return Chem.CanonSmiles(standardized)
        except (ValueError, RuntimeError):
            return None

    def _known(self, df: pd.DataFrame) -> set:
        """Set of reference SMILES for O(1) novelty lookups."""
        if self.config.canonize:
            return set(df.index.astype(str))
        return set(df["SMILES"].astype(str))

    def contained_in(self, smiles: str | None, df: pd.DataFrame | None) -> bool:
        if df is None or smiles is None:
            return False
        return smiles in self._known(df)

    # -- main entry point --------------------------------------------------
    def evaluate(
        self,
        list_of_smiles: list[str],
        target: str,
        superset: Sequence[str] | None = None,
        calc_similarity: bool = False,
        metric: str = "tanimoto",
        calc_molprops: bool = False,
        train_mode: bool = False,
        verbose: bool = True,
    ) -> pd.DataFrame:
        """Score ``list_of_smiles`` generated for ``target``."""
        if train_mode:
            os.makedirs(self.eval_dir, exist_ok=True)
        if verbose:
            print(f"    Evaluating {len(list_of_smiles)} SMILES strings...")

        raw = list(list_of_smiles)
        canonical = [self.to_canonical(s) for s in raw]
        # Keep the generator's own output: 1.0 overwrote the input list in
        # place, so a failed canonicalisation lost the molecule entirely.
        index = [c if c is not None else r for c, r in zip(canonical, raw, strict=False)]

        result_df = pd.DataFrame(index=index)
        result_df["target"] = target
        result_df["generated"] = raw
        result_df["train"] = int(target in self.config.train_ids)
        result_df["valid"] = [c is not None and self.valid(c) for c in canonical]
        result_df["unique"] = ~pd.Index(index).duplicated()

        if superset is not None:
            known = set(superset)
            result_df["unique_overall"] = [s not in known for s in index]

        if calc_molprops:
            for prop, values in calculate_properties(canonical, DEFAULT_PROPERTIES).items():
                result_df[prop] = values

        dataset = self.dataset
        if self.config.run_eval and dataset is not None:
            result_df["novel_overall"] = [not self.contained_in(s, dataset) for s in canonical]
            if target is not None and "target_id" in dataset.columns:
                subset = dataset[dataset.target_id == target]
                result_df["novel"] = [not self.contained_in(s, subset) for s in canonical]

                if calc_similarity:
                    similarity = bulk_similarity(
                        [s for s in canonical],
                        target_smiles=subset.SMILES.tolist(),
                        target_fps=subset.ECFP6.tolist() if "ECFP6" in subset.columns else None,
                        metric=metric,
                    )
                    if similarity.size:
                        result_df["similarity_mean"] = similarity.mean(axis=1)
                        result_df["similarity_std"] = similarity.std(axis=1)
                        result_df["similarity_max"] = similarity.max(axis=1)
                        result_df["similarity_min"] = similarity.min(axis=1)

        return result_df

    def test_model(self, save: bool = True, eval_index: int = 0) -> pd.DataFrame:
        """Generate for each train and test target, then score the results."""
        master_df = pd.DataFrame()

        for target in list(self.config.test_ids) + list(self.config.train_ids):
            print(f'Target: {target} {" " * 60}')
            # targetted_generation returns a single DataFrame; 1.0 unpacked two.
            result_df = self.model_runner.targetted_generation(
                target,
                repeat=self.config.budget,
                batch_size=self.config.batch_size,
                verbose=False,
                save=False,
                evaluate=True,
                calc_similarity=True,
            )
            if result_df is None:
                continue
            master_df = pd.concat([master_df, result_df])

        if master_df.empty:
            return master_df

        if self.use_wandb:
            import wandb

            numeric = master_df.select_dtypes(include=[np.number, bool])
            meaned = numeric.groupby(master_df["target"]).mean().reset_index()
            meaned["eval_index"] = self.eval_counter
            self.log = meaned if self.log is None else pd.concat([self.log, meaned])
            wandb.log({"Evals": wandb.Table(dataframe=self.log)})

        if save:
            os.makedirs(self.eval_dir, exist_ok=True)
            timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
            master_df.to_csv(os.path.join(self.eval_dir, f"eval_{timestamp}.csv"), index=False)

        self.eval_counter += 1
        return master_df
