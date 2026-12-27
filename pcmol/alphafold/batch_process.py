"""Run AlphaFold over the protein sequences present in Papyrus.

This script drives an external AlphaFold installation and is only useful if
you are regenerating the embedding set from scratch.  Paths come from
environment variables or the command line rather than being hard-coded.

Changes in 1.1
--------------
* ``subprocess.run`` with an argument list replaces ``subprocess.Popen`` given a
  single string, which raised ``FileNotFoundError`` and was never waited on.
* ``check_if_already_processed`` returns False for a missing directory instead
  of raising ``UnboundLocalError`` on an unbound ``exists``.
* ``process_result_pkl`` interpolates the model number; 1.0 used a plain string
  containing a literal ``{num}``.
* Unpickling AlphaFold output is gated behind an explicit ``--trusted`` flag.
"""

from __future__ import annotations

import argparse
import os
import pickle
import shutil
import subprocess
import sys

import numpy as np

join = os.path.join

DATA_DIR = os.environ.get("PCMOL_AF_DATA", os.path.abspath("af_data"))
FASTA_DIR = join(DATA_DIR, "fasta")
PAPYRUS_PATH = join(DATA_DIR, "papyrus.tsv")
OUT_DIR = join(DATA_DIR, "af_output")
ALPHAFOLD_DIR = os.environ.get("PCMOL_ALPHAFOLD_DIR", "")
DATESTRING = os.environ.get("PCMOL_AF_MAX_DATE", "2022-04-14")

MODEL_NUMBERS = range(1, 6)


def filter_proteins(protein_dict, max_len: int = 450) -> list:
    """Proteins shorter than ``max_len``, most-measured first."""
    prot_list = [p for p in protein_dict.values() if p and len(p) < max_len]
    return sorted(prot_list, key=lambda p: p.n_ligands, reverse=True)


def run_alphafold(protein_id: str | None = None, fasta_input: str | None = None,
                  out_dir: str = OUT_DIR) -> None:
    """Invoke AlphaFold's run script for one sequence."""
    if protein_id:
        fasta_input = join(FASTA_DIR, f"{protein_id}.fasta")
    if not fasta_input or not os.path.isfile(fasta_input):
        raise FileNotFoundError(f"FASTA input not found: {fasta_input}")

    command = [
        "bash", "run_alphafold.sh",
        "-d", DATA_DIR,
        "-o", out_dir,
        "-f", fasta_input,
        "-t", DATESTRING,
        "-c", "reduced_dbs",
        "-p", "true",
    ]
    # An argument list, and waited on: 1.0 passed the whole command as one
    # string to Popen and returned before AlphaFold had produced anything.
    subprocess.run(command, check=True, cwd=ALPHAFOLD_DIR or None)

    if protein_id:
        destination = join(out_dir, protein_id)
        os.makedirs(destination, exist_ok=True)
        shutil.copy(fasta_input, join(destination, f"{protein_id}.fasta"))


def check_if_already_processed(protein_id: str, out_dir: str = OUT_DIR) -> bool:
    """True when AlphaFold's expected outputs are all present."""
    af_out_dir = join(out_dir, protein_id)
    if not os.path.isdir(af_out_dir):
        return False
    expected = ["result_model_5_pred_0.pkl", "ranked_4.pdb", "relaxed_model_5_pred_0.pdb"]
    return all(os.path.isfile(join(af_out_dir, f)) for f in expected)


def process_result_pkl(directory: str, trusted: bool = False) -> None:
    """Extract evoformer and structure-module representations to ``.npy``."""
    if not trusted:
        raise PermissionError(
            "Reading AlphaFold .pkl output unpickles data, which executes code. "
            "Pass trusted=True only for output you produced yourself."
        )
    rep_dir = join(directory, "representations")
    os.makedirs(rep_dir, exist_ok=True)

    for num in MODEL_NUMBERS:
        path = join(directory, f"result_model_{num}_pred_0.pkl")
        if not os.path.isfile(path):
            continue
        with open(path, "rb") as handle:
            result = pickle.load(handle)
        reps = result["representations"]
        np.save(join(rep_dir, f"single_{num}.npy"), reps["single"])
        np.save(join(rep_dir, f"struct_{num}.npy"), reps["structure_module"])


def clean_alphafold_output(protein_id: str, out_dir: str = OUT_DIR, trusted: bool = False) -> None:
    """Sort AlphaFold's ``.pdb`` and ``.pkl`` output and extract representations."""
    prot_dir = join(out_dir, protein_id)
    process_result_pkl(prot_dir, trusted=trusted)

    pdb_dir, pkl_dir = join(prot_dir, "pdb"), join(prot_dir, "pkl")
    os.makedirs(pdb_dir, exist_ok=True)
    os.makedirs(pkl_dir, exist_ok=True)

    for output_file in os.listdir(prot_dir):
        source = join(prot_dir, output_file)
        if not os.path.isfile(source):
            continue
        if output_file.endswith(".pdb"):
            shutil.move(source, join(pdb_dir, output_file))
        elif output_file.endswith(".pkl"):
            shutil.move(source, join(pkl_dir, output_file))


def batch_process(start: int = 0, end: int | None = None, trusted: bool = False) -> None:
    """Fold every Papyrus protein in ``[start, end)``."""
    from pcmol.utils.proteins import get_papyrus_proteins

    protein_dict = get_papyrus_proteins(PAPYRUS_PATH, output_folder=FASTA_DIR)
    protein_ids = [p.protein_id for p in filter_proteins(protein_dict)]
    end = len(protein_ids) if end is None else end

    for i in range(start, min(end, len(protein_ids))):
        protein_id = protein_ids[i]
        print(f'\n{"*" * 80}\n  Running protein {protein_id}... {i + 1}/{end}\n{"*" * 80}\n')
        if check_if_already_processed(protein_id):
            print(f"AlphaFold output for {protein_id} already exists.")
            continue
        run_alphafold(protein_id)
        clean_alphafold_output(protein_id, trusted=trusted)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Batch-run AlphaFold over Papyrus proteins.")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=None)
    parser.add_argument("--trusted", action="store_true",
                        help="Acknowledge that AlphaFold .pkl output will be unpickled")
    args = parser.parse_args(argv)
    batch_process(start=args.start, end=args.end, trusted=args.trusted)
    return 0


if __name__ == "__main__":
    sys.exit(main())
