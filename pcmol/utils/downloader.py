"""Download AlphaFold2 embeddings for a target protein.

Changes in 1.1
--------------
* Accession IDs are validated against a strict pattern and URL-encoded.  1.0
  interpolated them straight into ``os.system(f'wget ... {data_url}')``, so any
  target list containing shell metacharacters executed them.
* ``urllib`` replaces the ``wget`` subprocess: no shell, a real timeout, and
  errors that actually raise instead of being returned as an exit status the
  caller ignored.
* Zip members are checked before extraction, so an archive containing
  ``../`` or absolute paths cannot write outside the target directory.
* Optional SHA-256 verification of the downloaded archive.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from collections.abc import Iterable

from pcmol.config import dirs

__all__ = ["ACCESSION_RE", "download_protein_data", "main", "unzip_file", "validate_accession"]

DATASET_URL_LITE = "https://surfdrive.surf.nl/files/index.php/s/Gqy5vPOYJUHVaU7/download?path=%2F&files="

# UniProt accessions are 6 or 10 alphanumeric characters; some entries in the
# Papyrus target list carry an isoform suffix such as '-2' or a '_WT' tag.
ACCESSION_RE = re.compile(r"^[A-Za-z0-9]{6,10}(-[0-9]{1,2})?$")

DEFAULT_TIMEOUT = 60


def validate_accession(pid: str) -> str:
    """Return ``pid`` if it is a plausible UniProt accession, else raise.

    This is the gate that makes the download path safe: everything downstream
    builds a URL and a filesystem path out of this string.
    """
    if not isinstance(pid, str):
        raise TypeError(f"Accession must be a string, got {type(pid).__name__}")
    pid = pid.strip()
    # Strip the Papyrus '_WT' / '_MUTANT' suffix if present.
    pid = pid.split("_")[0]
    if not ACCESSION_RE.match(pid):
        raise ValueError(
            f"Refusing to use {pid!r} as a UniProt accession: expected 6-10 alphanumeric "
            "characters, optionally followed by an isoform suffix such as '-2'."
        )
    return pid


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_within(directory: str, target: str) -> bool:
    """True when ``target`` resolves inside ``directory``."""
    directory = os.path.realpath(directory)
    target = os.path.realpath(target)
    return os.path.commonpath([directory, target]) == directory


def safe_extract(zip_ref: zipfile.ZipFile, target_dir: str) -> None:
    """Extract a zip archive, rejecting members that escape ``target_dir``.

    ``ZipFile.extractall`` honours ``../`` and absolute paths in member names,
    so an archive fetched over the network can otherwise write anywhere the
    process can.
    """
    os.makedirs(target_dir, exist_ok=True)
    for member in zip_ref.infolist():
        name = member.filename
        if os.path.isabs(name) or os.path.splitdrive(name)[0]:
            raise ValueError(f"Refusing absolute path in archive: {name!r}")
        destination = os.path.join(target_dir, name)
        if not _is_within(target_dir, destination):
            raise ValueError(f"Refusing path traversal in archive: {name!r}")
        if member.is_dir():
            continue
        if (member.external_attr >> 16) & 0o170000 == 0o120000:
            raise ValueError(f"Refusing symlink in archive: {name!r}")
    zip_ref.extractall(target_dir)


def unzip_file(filename: str, target_dir: str | None = None, remove_original: bool = True) -> str:
    """Extract ``filename`` into ``target_dir`` (default: alongside, by stem).

    1.0 computed the destination as ``filename.split('.')[0]`` on a full path,
    which produced the wrong directory for any checkout whose path contained a
    dot.
    """
    if target_dir is None:
        stem = os.path.splitext(os.path.basename(filename))[0]
        target_dir = os.path.join(dirs.ALPHAFOLD_DIR, stem)

    with zipfile.ZipFile(filename, "r") as zip_ref:
        safe_extract(zip_ref, target_dir)

    if remove_original:
        os.remove(filename)
    return target_dir


def download_protein_data(
    pid: str,
    unzip: bool = True,
    status: str = "",
    data_url: str | None = None,
    timeout: int = DEFAULT_TIMEOUT,
    sha256: str | None = None,
    **_legacy,
) -> bool:
    """Download the AlphaFold2 embedding archive for ``pid``.

    Returns True on success (including when the data is already present).
    """
    pid = validate_accession(pid)
    destination = os.path.join(dirs.ALPHAFOLD_DIR, pid)

    if os.path.isdir(destination):
        print(f"{status} Embeddings for {pid} already present.")
        return True

    if data_url is None:
        data_url = DATASET_URL_LITE + urllib.parse.quote(f"{pid}.zip", safe="")

    os.makedirs(dirs.ALPHAFOLD_DIR, exist_ok=True)
    local_file = os.path.join(dirs.ALPHAFOLD_DIR, f"{pid}.zip")
    print(f"{status} Downloading AlphaFold embeddings for {pid} to <{dirs.ALPHAFOLD_DIR}>...")

    try:
        with urllib.request.urlopen(data_url, timeout=timeout) as response, open(
            local_file, "wb"
        ) as handle:
            while True:
                chunk = response.read(1 << 20)
                if not chunk:
                    break
                handle.write(chunk)
    except (urllib.error.URLError, OSError, TimeoutError) as exc:
        print(f"Could not download embeddings for {pid}: {exc}")
        if os.path.exists(local_file):
            os.remove(local_file)
        return False

    if sha256 is not None:
        actual = _sha256(local_file)
        if actual != sha256:
            os.remove(local_file)
            print(f"Checksum mismatch for {pid}: expected {sha256}, got {actual}")
            return False

    if not zipfile.is_zipfile(local_file):
        # A 404 from the host arrives as an HTML page with a 200 status.
        os.remove(local_file)
        print(f"Download for {pid} is not a zip archive; the target is probably unavailable.")
        return False

    if unzip:
        try:
            unzip_file(local_file, target_dir=destination)
        except (zipfile.BadZipFile, ValueError, OSError) as exc:
            print(f"Could not extract embeddings for {pid}: {exc}")
            if os.path.exists(local_file):
                os.remove(local_file)
            return False
    return True


def _accessions_from_file(path: str) -> Iterable[str]:
    with open(path) as handle:
        for line in handle:
            line = line.strip()
            if line and not line.startswith("#"):
                yield line


def main(argv: list | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download AlphaFold2 embeddings for PCMol targets.")
    parser.add_argument("-p", "--pid", type=str, default=None, help="Single UniProt accession")
    parser.add_argument("-f", "--pid_file", type=str, default=None, help="File of accessions, one per line")
    parser.add_argument("--delay", type=float, default=1.0, help="Seconds between requests")
    parser.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT, help="Per-request timeout")
    args = parser.parse_args(argv)

    if not args.pid and not args.pid_file:
        parser.error("one of --pid or --pid_file is required")

    print(f'{"*" * 30}\nDownloading foldedPapyrus data...\n{"*" * 30}\n')

    if args.pid:
        return 0 if download_protein_data(args.pid, timeout=args.timeout) else 1

    accessions = list(_accessions_from_file(args.pid_file))
    unavailable, processed = [], 0
    print(f"Downloading {len(accessions)} proteins listed in {args.pid_file}...\n")
    for i, accession in enumerate(accessions):
        try:
            ok = download_protein_data(
                accession, status=f"{i + 1}/{len(accessions)}", timeout=args.timeout
            )
        except ValueError as exc:
            print(exc)
            ok = False
        if ok:
            processed += 1
        else:
            unavailable.append(accession)
        time.sleep(args.delay)  # be polite to the host

    print(f'{"*" * 50} \nDownloaded data for {processed}/{len(accessions)} proteins.')
    if unavailable:
        print("Not found:\n" + "\n".join(unavailable))
    print("*" * 50)
    return 0 if processed else 1


if __name__ == "__main__":
    sys.exit(main())
