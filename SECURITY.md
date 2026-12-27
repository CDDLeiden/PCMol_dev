# Security

## Reporting

Please report security issues to the maintainers at the addresses on the
[Computational Drug Discovery group page](https://www.universiteitleiden.nl/en/science/drug-research/drug-discovery-and-safety)
rather than opening a public issue.

## Threat model

PCMol is a research tool, but it does two things that carry real risk:

1. It downloads model weights and protein embeddings from third-party hosting
   (SURFdrive, Zenodo) over the network.
2. It loads those weights with `torch.load`, and `torch.load` without
   `weights_only=True` executes whatever is in the file.

The combination means that anyone able to modify the hosted archive — or to
persuade a user to download a "PCMol checkpoint" from somewhere else — could run
code on that user's machine. 1.1 addresses this at both ends.

## What 1.1 does

| Control | Where |
| --- | --- |
| `torch.load(..., weights_only=True)` | `pcmol/models/runner.py` |
| Accession IDs validated against `^[A-Za-z0-9]{6,10}(-[0-9]{1,2})?$` before entering any URL or path | `pcmol/utils/downloader.py` |
| No shell: `urllib` with a timeout, never `os.system` | `pcmol/utils/downloader.py` |
| Zip members checked for traversal, absolute paths and symlinks before extraction | `safe_extract` |
| Archive members pre-checked and SHA-256 verified before `tar` | `setup.sh` |
| `yaml.safe_load` for config files | `pcmol/config.py` |
| Unpickling AlphaFold output gated behind `trusted=True` | `pcmol/utils/dataset.py`, `pcmol/alphafold/batch_process.py` |

`tests/test_security.py` covers each of these, including a parsed (not grepped)
check that no shell execution has crept back into the package.

## For maintainers: publish the checkpoint digest

`setup.sh` refuses to extract an unverified archive. To make the happy path work,
compute the digest once and commit it:

```bash
sha256sum XL.tar
```

then set `MODEL_SHA256` at the top of `setup.sh` (or publish it in the README and
have users pass `PCMOL_MODEL_SHA256`). Until that is done, users must set
`PCMOL_SKIP_CHECKSUM=1` to proceed, which is deliberately inconvenient.

## For users: verifying what you downloaded

```bash
sha256sum data/models/XL.tar      # compare against the published digest
python -c "import torch; torch.load('data/models/XL/model_7.pkg', weights_only=True)"
```

The second command succeeds for a plain tensor checkpoint and fails for one
carrying executable payloads.
