"""UniProt sequence retrieval and Papyrus protein-family helpers.

Changes in 1.1
--------------
* Accessions are validated before being placed in a URL or a file path.
* The UniProt REST endpoint replaces ``uniprot.org/uniprot/<id>.fasta``, which
  was retired.
* ``get_names`` takes the data folder as an argument instead of a hard-coded
  ``/home/andrius/...`` path, and its name/tag parsing no longer builds a list
  inside ``' '.join``.
* ``parse_family_data`` takes the target list it needs; 1.0 referenced an
  undefined global and raised ``NameError``.
"""

from __future__ import annotations

import csv
import os
import urllib.error
import urllib.request
from collections import OrderedDict
from collections.abc import Iterable

from tqdm import tqdm

from pcmol.utils.downloader import validate_accession

__all__ = [
    "ProteinSequence",
    "download_fasta",
    "get_families",
    "get_names",
    "get_papyrus_proteins",
    "get_proteins",
    "load_protein_sequence",
    "parse_family_data",
    "read_fasta",
]

UNIPROT_FASTA_URL = "https://rest.uniprot.org/uniprotkb/{accession}.fasta"
DEFAULT_TIMEOUT = 30


class ProteinSequence:
    """A protein sequence with its accession and FASTA header."""

    def __init__(self, sequence=None, protein_id=None, filename=None, info=None):
        self.info = info
        self.seq = sequence
        self.protein_id = protein_id
        self.filename = filename
        self.ligand_idxs: list[int] = []
        self.n_ligands = 0

    def __len__(self) -> int:
        return len(self.seq) if self.seq else 0

    def __repr__(self) -> str:
        return f"ProteinSequence({self.protein_id}, length={len(self)}, ligands={self.n_ligands})"


def download_fasta(protein_id: str, output_folder: str, timeout: int = DEFAULT_TIMEOUT) -> str | None:
    """Fetch a FASTA file from UniProt.  Returns the path, or None on failure."""
    protein_id = validate_accession(protein_id)
    os.makedirs(output_folder, exist_ok=True)
    local_file = os.path.join(output_folder, f"{protein_id}.fasta")
    url = UNIPROT_FASTA_URL.format(accession=protein_id)
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            payload = response.read()
    except (urllib.error.URLError, OSError, TimeoutError) as exc:
        print(f"FASTA for {protein_id} could not be downloaded: {exc}")
        return None
    if not payload.startswith(b">"):
        print(f"FASTA for {protein_id} looks malformed; not saving.")
        return None
    with open(local_file, "wb") as handle:
        handle.write(payload)
    return local_file


def read_fasta(file_path: str) -> ProteinSequence | None:
    """Parse a FASTA file into a :class:`ProteinSequence`."""
    try:
        with open(file_path) as fasta:
            lines = fasta.read().splitlines()
    except OSError:
        return None
    if not lines or not lines[0].startswith(">"):
        return None

    header = lines[0]
    sequence = "".join(line.strip() for line in lines[1:] if not line.startswith(">"))
    parts = header.split("|")
    protein_id = parts[1].strip() if len(parts) > 2 else header[1:].split()[0]
    return ProteinSequence(sequence=sequence, protein_id=protein_id, info=header, filename=file_path)


def load_protein_sequence(protein_id: str, data_folder: str) -> ProteinSequence | None:
    """Return a :class:`ProteinSequence`, downloading the FASTA if needed."""
    protein_id = validate_accession(protein_id)
    nested = os.path.join(data_folder, protein_id, f"{protein_id}.fasta")
    flat = os.path.join(data_folder, f"{protein_id}.fasta")

    for candidate in (nested, flat):
        if os.path.isfile(candidate):
            return read_fasta(candidate)

    downloaded = download_fasta(protein_id, data_folder)
    return read_fasta(downloaded) if downloaded else None


def get_proteins(pids: Iterable[str], output_folder: str) -> dict[str, ProteinSequence | None]:
    """Fetch many sequences, keyed by accession."""
    return {pid: load_protein_sequence(pid, output_folder) for pid in tqdm(list(pids))}


def get_papyrus_proteins(papyrus_file: str, output_folder: str, start: int = 0, end: int | None = None):
    """Scan a Papyrus TSV and fetch the FASTA for every accession in column 9."""
    if not os.path.isfile(papyrus_file):
        raise FileNotFoundError(f"Papyrus file not found: {papyrus_file}")

    proteins: dict[str, ProteinSequence | None] = {}
    with open(papyrus_file) as papyrus:
        next(papyrus, None)  # header
        for idx, entry in enumerate(tqdm(papyrus)):
            if idx < start:
                continue
            if end is not None and idx >= end:
                break
            attributes = entry.split("\t")
            if len(attributes) <= 9:
                continue
            protein_id = attributes[9].strip()
            existing = proteins.get(protein_id)
            if existing is None:
                proteins[protein_id] = load_protein_sequence(protein_id, data_folder=output_folder)
            else:
                existing.n_ligands += 1
    return proteins


def get_names(target_proteins: list[str], data_folder: str) -> tuple[OrderedDict, OrderedDict]:
    """Map accessions to UniProt entry names and descriptions, from FASTA headers."""
    targets = sorted(target_proteins)
    tag_dict: OrderedDict[str, str] = OrderedDict()
    name_dict: OrderedDict[str, str] = OrderedDict()

    for pid in targets:
        protein = load_protein_sequence(pid, data_folder)
        if protein is None or not protein.info:
            tag_dict[pid], name_dict[pid] = "", ""
            continue
        parts = protein.info.split("|")
        descriptor = parts[2] if len(parts) > 2 else protein.info
        descriptor = descriptor.split(" OS=")[0]
        words = descriptor.split(" ")
        tag_dict[pid] = words[0]
        name_dict[pid] = " ".join(words[1:])
    return name_dict, tag_dict


def parse_family_data(papyrus_targets_file: str) -> dict[str, str]:
    """Map each target to its protein family, read from a Papyrus target file."""
    target_families: dict[str, str] = {}
    with open(papyrus_targets_file) as handle:
        reader = csv.reader(handle, delimiter="\t")
        next(reader, None)  # header
        for line in reader:
            if len(line) < 6:
                continue
            target = line[0].replace("_WT", "")
            classes = line[5].split("->")
            family = classes[1] if len(classes) > 1 else classes[0]
            target_families[target] = family or "Unknown"
    return target_families


def get_families(papyrus_targets_file: str, targets: list[str], cutoff: int = 25) -> OrderedDict[str, int]:
    """Count targets per family, grouping everything past ``cutoff`` into 'Other'."""
    target_families = parse_family_data(papyrus_targets_file)

    members: dict[str, list[str]] = {}
    for protein in targets:
        family = target_families.get(protein, "Unknown")
        members.setdefault(family, []).append(protein)

    ordered = sorted(members.items(), key=lambda kv: len(kv[1]), reverse=True)

    grouped: OrderedDict[str, list[str]] = OrderedDict()
    grouped["G protein-coupled receptor"] = []
    grouped["Other"] = []
    for rank, (family, family_members) in enumerate(ordered):
        if "protein-coupled" in family:
            grouped["G protein-coupled receptor"] += family_members
        elif "Other" in family or rank >= cutoff:
            grouped["Other"] += family_members
        else:
            grouped.setdefault(family, []).extend(family_members)

    counted = [(name, len(mem)) for name, mem in grouped.items() if mem]
    counted.sort(key=lambda kv: kv[1], reverse=True)
    return OrderedDict(counted)
