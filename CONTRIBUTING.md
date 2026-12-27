# Contributing to PCMol

Thanks for your interest. PCMol is a research codebase from the
[Computational Drug Discovery group at Leiden University](https://www.universiteitleiden.nl/en/science/drug-research/drug-discovery-and-safety),
and contributions of all sizes are welcome: bug reports, documentation, new
targets, or model work.

## Getting set up

```bash
git clone https://github.com/CDDLeiden/PCMol_dev.git && cd PCMol_dev
conda env create -f environment.yml && conda activate pcmol
pip install -e ".[dev]"
pytest
```

The test suite needs no GPU, no network and no pretrained weights; it runs
against a small randomly initialised model and should finish in a few seconds.
If it does not pass on a clean checkout, that is a bug worth reporting.

## Before you open a pull request

```bash
pytest                      # 135 tests
ruff check pcmol tests scripts
```

CI runs both on Python 3.10 through 3.13. The version matrix is not decoration:
PCMol 1.0 failed to import at all on 3.11+ because of a dataclass default, and
nothing caught it.

## House rules

**Tests are hermetic.** An autouse fixture in `tests/conftest.py` fails any test
that opens a socket. If you genuinely need the network, stub the call or mark the
test `@pytest.mark.network`. A test that quietly reaches SURFdrive becomes a flake
that looks like a code bug.

**No shell interpolation.** `tests/test_security.py` parses the package with `ast`
and fails the build on `os.system`, `os.popen` or `subprocess(..., shell=True)`.
Protein accessions arrive from user-supplied files and go into URLs and paths;
route them through `validate_accession` first. See [SECURITY.md](SECURITY.md).

**`torch.load` stays `weights_only=True`.** Checkpoints are downloaded from
third-party hosting, and unpickling is code execution.

**Narrow your `except` clauses.** Bare `except:` swallows `KeyboardInterrupt` and
hides real failures; several bugs in 1.0 survived for exactly that reason.

## Changing the model

`ModelConfig.legacy_arch` defaults to `True` so the released XL checkpoint keeps
reproducing the published results. If a change alters what the network computes,
put it behind that flag rather than changing the default, and say so in the PR.
[docs/ARCHITECTURE_NOTES.md](docs/ARCHITECTURE_NOTES.md) explains the three
defects already handled this way.

Two tests guard this contract:

* `test_legacy_and_modern_architectures_have_identical_parameters` — both modes
  must load the same `state_dict`.
* `test_kv_cache_matches_uncached_generation` — the cached decoder must produce
  the same tokens as the original loop, in both modes.

If you touch the decoder, run `python scripts/benchmark_generation.py` and put
the before/after numbers in the PR.

## Reporting bugs

Open an issue using the bug report template. The most useful report includes the
output of `python -c "import pcmol, torch, rdkit; print(pcmol.__version__, torch.__version__, rdkit.__version__)"`
and the exact command you ran.

For security issues, please follow [SECURITY.md](SECURITY.md) instead of opening
a public issue.

## Citing

If PCMol is useful in your work, please cite the
[JCIM paper](https://doi.org/10.1021/acs.jcim.4c00309); the BibTeX entry is in the
README.
