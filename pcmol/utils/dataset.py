"""Dataset classes for AlphaFold2 embeddings and Papyrus SMILES.

Changes in 1.1
--------------
* ``ProteinDataset.fetch`` loads, scales and caches a single protein on demand.
  Generation needs one embedding; 1.0 loaded the entire corpus (~9.5 GiB for
  4,331 proteins, and it did so again for every target).
* ``load_protein_embeddings`` no longer builds an unconditional
  ``torch.cat`` of every embedding -- a second full-size copy that was only
  read when ``recalc=True``.  Peak memory for a full load drops from roughly
  three copies to one.
* ``__getitem__`` no longer recurses on error.
* ``matplotlib`` is imported lazily so that the core package does not depend on it.
"""

from __future__ import annotations

import os
import pickle
import random
import shutil

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset as TorchDataset
from tqdm import tqdm

from pcmol.config import DatasetConfig, dirs
from pcmol.utils.smiles import VocSmiles, generate_alternative_smiles

__all__ = [
    "Ligand",
    "ProteinDataset",
    "ProteinSmilesDataset",
    "augment_ligands",
    "clean_dataset",
    "create_dataset",
    "get_coefficients",
    "load_dataset",
    "load_voc",
]


def load_voc(dataset_config: DatasetConfig) -> VocSmiles:
    """Load the SMILES vocabulary named by ``dataset_config``."""
    voc_file = os.path.join(
        dirs.DATA_DIR, "training", dataset_config.dataset_prefix, "voc_smiles.txt"
    )
    if not os.path.isfile(voc_file):
        # 1.0 shipped the vocabulary under 'final_dataset' but defaulted the
        # prefix to 'aug_10_no_orphans'.  Fall back rather than fail obscurely.
        fallback = os.path.join(dirs.DATA_DIR, "training", "final_dataset", "voc_smiles.txt")
        if os.path.isfile(fallback):
            voc_file = fallback
        else:
            raise FileNotFoundError(
                f"SMILES vocabulary not found at {voc_file} (or {fallback}). "
                "Check that the model archive was extracted into data/."
            )
    return VocSmiles(voc_file, max_len=dataset_config.max_smiles_len)


def load_dataset(
    config: DatasetConfig | None = None,
    pre_load: bool = False,
    load_all: bool = True,
    train: bool = False,
) -> ProteinSmilesDataset:
    """Build a :class:`ProteinSmilesDataset` from ``config``."""
    config = config or DatasetConfig()
    dataset_dir = os.path.join(dirs.DATA_DIR, "training", config.dataset_prefix)
    protein_list = None if load_all else os.path.join(dataset_dir, f"{config.dataset_prefix}.txt")

    return ProteinSmilesDataset(
        dirs.ALPHAFOLD_DIR,
        dataset_file=os.path.join(dataset_dir, "train.tsv"),
        voc_smiles=load_voc(config),
        protein_set=protein_list,
        embedding_type=config.embedding_type,
        embedding_size=config.embedding_size,
        pre_load=pre_load,
        train=train,
    )


class ProteinDataset:
    """AlphaFold2 embeddings, loaded eagerly or on demand.

    Args:
        alphafold_embedding_dir: directory of ``<accession>/<type>.npy`` files
        embedding_type: ``'structure'`` or ``'single'``
        embedding_size: sequence length each embedding is padded to
        protein_set: optional file listing the accessions to load
        pre_load: load every embedding up front (needed for training)
    """

    def __init__(
        self,
        alphafold_embedding_dir: str,
        embedding_type: str = "structure",
        embedding_size: int = 1536,
        protein_set: str | None = None,
        pre_load: bool = False,
    ):
        self.alphafold_embedding_dir = alphafold_embedding_dir
        self.max_len = embedding_size
        self.embedding_type = embedding_type
        self.lengths: dict[str, int] = {}
        self.emb_min: torch.Tensor | None = None
        self.emb_max: torch.Tensor | None = None

        if pre_load:
            self.embeddings = self.load_protein_embeddings(
                protein_set=protein_set, embedding_type=embedding_type
            )
        else:
            self.embeddings = {}

    # -- scaling -----------------------------------------------------------
    def _load_scaling(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Load and cache the per-feature min/max used to scale embeddings."""
        if self.emb_min is None or self.emb_max is None:
            min_path = os.path.join(dirs.ALPHAFOLD_DIR, "emb_min.npy")
            max_path = os.path.join(dirs.ALPHAFOLD_DIR, "emb_max.npy")
            for path in (min_path, max_path):
                if not os.path.isfile(path):
                    raise FileNotFoundError(f"Embedding scaling file not found: {path}")
            self.emb_min = torch.from_numpy(np.load(min_path)).float()
            self.emb_max = torch.from_numpy(np.load(max_path)).float()
        return self.emb_min, self.emb_max

    def _scale(self, embedding: torch.Tensor, length: int) -> torch.Tensor:
        """Scale to [-1, 1] per feature and re-zero the padding rows."""
        emb_min, emb_max = self._load_scaling()
        span = (emb_max - emb_min).clamp(min=1e-12)
        scaled = (embedding - emb_min) / span * 2 - 1
        scaled[length:, :] = 0
        return scaled

    # -- single protein ----------------------------------------------------
    def get_protein_embedding(
        self, protein_id: str, embedding_type: str | None = None
    ) -> tuple[torch.Tensor | None, tuple[int, ...]]:
        """Read one padded embedding from disk, unscaled."""
        embedding_type = embedding_type or self.embedding_type
        embedding_file = os.path.join(
            self.alphafold_embedding_dir, protein_id, f"{embedding_type}.npy"
        )
        if not os.path.isfile(embedding_file):
            raise FileNotFoundError(f"No {embedding_type} embedding for {protein_id} at {embedding_file}")

        embedding = torch.from_numpy(np.load(embedding_file)).float()
        n, f = embedding.shape
        if n >= self.max_len:
            return None, (0,)
        output = torch.zeros(self.max_len, f)
        output[:n, :] = embedding
        self.lengths[protein_id] = n
        return output, embedding.shape

    def fetch(self, protein_id: str, cache: bool = True) -> torch.Tensor:
        """Return one scaled embedding, loading it from disk if needed.

        This is the path generation uses.  1.0 had no equivalent: it called
        ``load_dataset(pre_load=True)`` and read the whole corpus to use one
        entry, once per target.
        """
        cached = self.embeddings.get(protein_id)
        if cached is not None:
            return cached

        embedding, shape = self.get_protein_embedding(protein_id)
        if embedding is None:
            raise ValueError(
                f"Embedding for {protein_id} is longer than the {self.max_len}-residue "
                "window the model accepts."
            )
        scaled = self._scale(embedding, shape[0])
        if cache:
            self.embeddings[protein_id] = scaled
        return scaled

    # -- bulk --------------------------------------------------------------
    def load_protein_embeddings(
        self,
        protein_set: str | None = None,
        embedding_type: str = "structure",
        scale: bool = True,
        recalc: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Load every embedding in the directory (needed for training)."""
        protein_ids = [
            folder
            for folder in os.listdir(self.alphafold_embedding_dir)
            if os.path.isdir(os.path.join(self.alphafold_embedding_dir, folder))
        ]

        if protein_set is not None:
            with open(protein_set) as handle:
                wanted = {line.strip() for line in handle if line.strip()}
            protein_ids = sorted(wanted.intersection(protein_ids))
        else:
            protein_ids.sort()

        embs, filtered_pids, lengths = [], [], []
        print(f"Loading AlphaFold2 <{embedding_type}> embeddings...")
        for pid in tqdm(protein_ids):
            try:
                emb, shape = self.get_protein_embedding(pid, embedding_type)
            except FileNotFoundError:
                continue
            if emb is not None:
                embs.append(emb)
                filtered_pids.append(pid)
                lengths.append(shape[0])

        if not embs:
            raise RuntimeError(f"No usable embeddings found in {self.alphafold_embedding_dir}")

        if recalc:
            # Only materialise the concatenation when it is actually used.
            # 1.0 built it unconditionally: a second full-size copy of every
            # embedding, for a statistic it then discarded.
            concat = torch.cat(embs, dim=0)
            self.emb_max = torch.max(concat, dim=0)[0]
            self.emb_min = torch.min(concat, dim=0)[0]
            del concat
        else:
            self._load_scaling()

        protein_dict: dict[str, torch.Tensor] = {}
        if scale:
            # Pop as we go so the unscaled copy is freed incrementally rather
            # than held alongside the scaled one.
            for i in range(len(embs)):
                protein_dict[filtered_pids[i]] = self._scale(embs[i], lengths[i])
                embs[i] = None
        else:
            protein_dict = dict(zip(filtered_pids, embs, strict=False))

        return protein_dict


class ProteinSmilesDataset(TorchDataset):
    """Pairs AlphaFold2 embeddings with Papyrus SMILES."""

    def __init__(
        self,
        alphafold_embedding_dir: str,
        dataset_file: str,
        voc_smiles: VocSmiles,
        pre_load: bool = False,
        protein_set: str | None = None,
        train: bool = False,
        embedding_type: str = "structure",
        embedding_size: int = 1536,
        **kwargs,
    ) -> None:
        self.proteins = ProteinDataset(
            alphafold_embedding_dir,
            pre_load=pre_load,
            protein_set=protein_set,
            embedding_type=embedding_type,
            embedding_size=embedding_size,
        )
        self.voc_smiles = voc_smiles
        self.dataframe: pd.DataFrame | None = None
        self.tsv_dataset: list[str] | None = None
        self.pre_load = pre_load
        self.encoded_smiles: list[torch.Tensor] = []
        self.skipped: list[int] = []

        if train:
            self.tsv_dataset = self.read_dataset(dataset_file)
            self.dataframe = read_dataset(dataset_file)
            self._drop_unusable()
            print(f"Dataset: {len(self)} rows ({len(self.skipped)} dropped)")

    def _drop_unusable(self) -> None:
        """Drop rows whose protein has no embedding, once, at load time.

        1.0 discovered these inside ``__getitem__`` and recursed to a random
        neighbouring index, which could recurse without bound and silently
        reweighted the sampling distribution.
        """
        if not self.tsv_dataset or not self.proteins.embeddings:
            return
        available = self.proteins.embeddings
        keep = []
        for i, line in enumerate(self.tsv_dataset):
            pid = line.split("\t", 1)[0]
            if pid in available:
                keep.append(line)
            else:
                self.skipped.append(i)
        self.tsv_dataset = keep

    def encode_smiles(self) -> None:
        """Pre-tokenise the SMILES column to save time during training."""
        self.encoded_smiles = []
        for i in tqdm(range(len(self.tsv_dataset))):
            _, _, smiles = self.tsv_dataset[i].split("\t")
            self.encoded_smiles.append(self.voc_smiles.encode([smiles.strip("\n").split(" ")]))

    def __len__(self) -> int:
        return len(self.tsv_dataset) if self.tsv_dataset else 0

    def __getitem__(self, idx: int):
        pid, pchembl, smiles = self.tsv_dataset[idx].split("\t")
        protein_embedding = self.proteins.embeddings[pid]
        encoded_smiles = self.voc_smiles.encode([smiles.strip("\n").split(" ")])
        return protein_embedding, encoded_smiles, torch.tensor(float(pchembl))

    def write_dataset(self, dataset_path: str) -> None:
        with open(dataset_path, "w") as data:
            for line in self.tsv_dataset:
                data.write(line)

    def read_dataset(self, dataset_path: str) -> list[str]:
        print(f"Reading SMILES dataset from {dataset_path}...")
        with open(dataset_path) as data:
            return data.readlines()[1:]

    def get_molecules(self, target_id: str) -> list[str]:
        if self.dataframe is None:
            raise RuntimeError("Dataset was not loaded with train=True; no dataframe available")
        return self.dataframe[self.dataframe["target_id"] == target_id]["SMILES"].tolist()

    def embedding_available(self, target_id: str) -> bool:
        if target_id in self.proteins.embeddings:
            return True
        path = os.path.join(self.proteins.alphafold_embedding_dir, target_id)
        return os.path.isdir(path)


def clean_dataset(af_output_dir: str, output_dir: str, trusted: bool = False) -> None:
    """Convert raw AlphaFold output into ``.npy`` representations.

    AlphaFold writes its results as pickles, and unpickling executes code.
    Pass ``trusted=True`` only for output your own pipeline produced.
    """
    if not trusted:
        raise PermissionError(
            "clean_dataset unpickles AlphaFold result files, which executes arbitrary "
            "code. Re-run with trusted=True only for output you generated yourself."
        )

    protein_ids = [
        folder
        for folder in os.listdir(af_output_dir)
        if os.path.isdir(os.path.join(af_output_dir, folder))
    ]

    os.makedirs(os.path.join(output_dir, "proteins"), exist_ok=True)

    for protein in protein_ids:
        src_dir = os.path.join(af_output_dir, protein)
        protein_dir = os.path.join(output_dir, "proteins", protein)
        os.makedirs(protein_dir, exist_ok=True)

        with open(os.path.join(src_dir, "result_model_1_pred_0.pkl"), "rb") as handle:
            result = pickle.load(handle)
        reps = result["representations"]

        np.save(os.path.join(protein_dir, "single.npy"), reps["single"])
        np.save(os.path.join(protein_dir, "struct.npy"), reps["structure_module"])

        for file in ("ranked_0.pdb", "unrelaxed_model_1_pred_0.pdb", f"{protein}.fasta"):
            src = os.path.join(src_dir, file)
            if os.path.isfile(src):
                shutil.copy(src, os.path.join(protein_dir, file))


class Ligand:
    """A SMILES string with its target and pChEMBL value."""

    def __init__(self, string: str, target: str, pchembl: float) -> None:
        self.string = string
        self.target = target
        self.pchembl = pchembl

    def __len__(self) -> int:
        return len(self.string)

    def __repr__(self) -> str:
        return f"{self.target} L={len(self)} | {self.pchembl}"


def read_dataset(path: str) -> pd.DataFrame:
    """Read a Papyrus-style TSV."""
    return pd.read_csv(path, sep="\t")


def augment_ligands(ligand_list, num_augmentations, weighted_sampling=True, r=1.5):
    """Expand a ligand list with enumerated SMILES.

    With ``weighted_sampling``, ligands are drawn with weight
    ``(pchembl - 5.5) ** r``, so a pChEMBL of 8.5 is sampled about 5.2x as
    often as one of 6.5.
    """
    augmented = []
    if weighted_sampling:
        # Clamp at zero: a pChEMBL below 5.5 gave a negative weight in 1.0,
        # which random.choices rejects outright.
        weights = [max((lig.pchembl - 5.5), 0.0) ** r for lig in ligand_list]
        if sum(weights) <= 0:
            weights = None
        sampled = random.choices(ligand_list, k=num_augmentations, weights=weights)
    else:
        sampled = random.choices(ligand_list, k=num_augmentations)

    counts: dict[int, int] = {}
    for lig in sampled:
        counts[id(lig)] = counts.get(id(lig), 0) + 1

    for ligand in ligand_list:
        n_alternatives = counts.get(id(ligand), 0)
        if not n_alternatives:
            continue
        alt_smiles = generate_alternative_smiles(
            ligand.string, n_alternatives=n_alternatives, n_attempts=int(n_alternatives * 4)
        )
        augmented += [Ligand(s, ligand.target, ligand.pchembl) for s in alt_smiles]
    return augmented


def create_dataset(df, pids, min_num_smiles, max_num_smiles, coeff_dict):
    """Augment each target up to a coefficient-scaled number of SMILES."""
    augmented = {}
    for j, target in enumerate(pids):
        rows = df[df["target_id"] == target]
        smiles = rows["SMILES"].to_list()
        pchembl = rows["pchembl_value_Mean"].to_list()
        ligands = [Ligand(s, target, pchembl[i]) for i, s in enumerate(smiles)]

        num_augmentations = int(min_num_smiles - len(smiles) + int(coeff_dict[target] * max_num_smiles))
        num_augmentations = max(num_augmentations, int(min_num_smiles))

        ligands += augment_ligands(ligands, num_augmentations)
        print(
            f"{j:5} | Target: {target} | before: {len(smiles):8} | "
            f"augmentations: {num_augmentations:5} | result: {len(ligands):5}",
            end="\r",
        )
        augmented[target] = ligands
    return augmented


def get_coefficients(dataframe, column="target_id", scaling_factor=1.1, plot=False):
    """Per-target augmentation coefficients in ``[0, scaling_factor]``.

    The SMILES-per-target distribution follows a power law, so counts are
    log-transformed before being normalised.
    """
    counts = dataframe[column].value_counts()
    pids = counts.index.to_list()
    order = np.argsort(counts.to_list())
    n_smiles = np.array(counts.to_list())[order]
    pids = [pids[i] for i in order]

    logd = np.log(n_smiles)
    spread = max(logd.max() - logd.min(), 1e-12)
    coefficients = (logd - logd.min()) / spread * scaling_factor
    coeff_dict = dict(zip(pids, coefficients, strict=False))

    if plot:
        import matplotlib.pyplot as plt  # imported lazily: optional dependency

        plt.title("Coefficients for the number of SMILES per protein")
        plt.bar(range(len(coefficients)), coefficients[::-1])
        plt.xlabel("Protein #")
        plt.ylabel("Coefficient")
        plt.show()

    return coeff_dict
