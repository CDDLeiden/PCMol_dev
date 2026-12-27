# Changelog

## 1.1.0

A maintenance release of [CDDLeiden/PCMol](https://github.com/CDDLeiden/PCMol) 1.0.
It fixes the security issues in the download and checkpoint-loading paths, repairs
code paths that could not run, and makes generation roughly an order of magnitude
faster. **The released XL checkpoint keeps working unchanged**: the three
architectural defects described in `docs/ARCHITECTURE_NOTES.md` are fixed behind
`legacy_arch`, which defaults to the 1.0 behaviour.

### Security

| ID | Issue | Fix |
| --- | --- | --- |
| S1 | Shell injection: `os.system(f'wget ... {pid}.zip')` executed metacharacters in any accession from `--targets`, a target file or a TSV | `validate_accession` + `urllib`; no shell anywhere in the package |
| S2 | `torch.load` without `weights_only` on a checkpoint downloaded over plain HTTP | `weights_only=True` |
| S3 | No integrity check on any download | SHA-256 verification in `setup.sh`, optional per-target `sha256=` |
| S4 | Zip Slip in `extractall`; `tar -xvf` on an unverified archive | `safe_extract` rejects traversal, absolute paths and symlinks; `setup.sh` pre-checks members |
| S5 | `pickle.load` on AlphaFold output with no warning | gated behind an explicit `trusted=True` / `--trusted` |
| S6 | `yaml.FullLoader` on config files shipped inside downloaded archives | `yaml.safe_load` |
| S7 | Unpinned dependencies, one installed from a personal fork's default branch | version bounds in `pyproject.toml` |
| S8 | ~20 bare `except:` clauses swallowing `KeyboardInterrupt` | narrowed to the exceptions actually expected |

### Correctness

* **C1** `metrics.py` defined `def qed(...)` after `from rdkit.Chem.QED import qed`, so
  `calculate_property` resolved its own wrapper and recursed; the bare `except` turned
  the result into `None`. Every `qed` column written by 1.0 is blank.
* **C2** `PreNorm` computed a LayerNorm and discarded it (`legacy_arch`).
* **C3** The same `[0]` unpacking was applied to the feed-forward sub-layer, broadcasting
  position 0's output across the sequence (`legacy_arch`).
* **C4** The positional embedding was indexed by token ID, not position (`legacy_arch`).
* **C5** Dataclass defaults were shared mutable instances: aliasing on Python 3.10, and
  `ValueError` on import from 3.11 onwards.
* **C6** `Runner.evaluate` referenced `self.eval_model`, never assigned.
* **C7** `Evaluator.test_model` unpacked a DataFrame as a tuple; `train()` read
  `df.unique` (a method) and `df.novel_overall` (only written when `run_eval=True`).
* **C8** `Evaluator.load_set` returned `None` before its body.
* **C9** `generate.py --file` dereferenced `args.targets` when it was `None`.
* **C10** `CUDA_VISIBLE_DEVICES` was set after `config.py` had already initialised CUDA,
  so `--device_id` did nothing.
* **C11** `--batch_size` was parsed and then overridden with a literal `1`.
* **C12** `ProteinSmilesDataset.__getitem__` recursed on error without bound.
* **C13** The generative loss summed per-sample means over padded sequences, so the
  gradient scaled with `batch_size` (`masked_loss`).
* **C14** The pChEMBL auxiliary loss was added as `p_loss.item()`, a Python float, which
  detached it from the graph: the head never trained.
* **C15** `check_if_already_processed` raised `UnboundLocalError` for a missing directory.
* **C16** `process_result_pkl` used a non-f string containing a literal `{num}`.
* **C17** `subprocess.Popen` was given a command string without `shell=True`, and never waited on.
* **C18** `VocSmiles.calc_voc_fp` passed a flat token list to `encode`, which expects a
  list of sequences.
* **C19** `PapyrusStandardizer.fromSettings` was an instance method called off the class;
  `getHashID` passed a `str` to `hashlib.md5`.
* **C20** `parse_family_data` referenced an undefined `targets`; `get_names` had a
  hard-coded `/home/andrius/...` path and built a list inside `' '.join`.
* **C21** `parallel_apply` called `terminate()`/`join()` on an already-closed pool.
* **C22** `augment_ligands` gave negative sampling weights for pChEMBL below 5.5, which
  `random.choices` rejects, and used `list.count` per ligand (O(n²)).

### Performance

Measured on 4 CPU threads at the XL geometry (12 layers, d_model 512, 32 heads,
1,536-position protein memory, 102-token sequences):

| Batch | 1.0 loop | 1.1 cached | Speed-up |
| --- | --- | --- | --- |
| 1 | 3.08 s | 0.65 s | 4.7x |
| 8 | 125.35 s | 13.75 s | 9.1x |

Output is token-for-token identical; `tests/test_model.py` asserts this, and
`scripts/benchmark_generation.py` reproduces the table.

* **P1** Key/value cache for self-attention: O(L) instead of O(L²).
* **P2** The cross-attention projection over the protein memory is computed once per
  sequence rather than once per token. With a 1,536-position memory and 102 steps,
  this is the larger half of the win.
* **P3** `model.eval()` is called for inference. 1.0 never did, so all dropout layers
  were active during generation.
* **P4** Generation fetches one embedding instead of calling `load_dataset(pre_load=True)`
  once per target.
* **P5** `load_protein_embeddings` no longer builds an unconditional `torch.cat` copy of
  the whole corpus, and frees unscaled embeddings as it scales them. Peak memory for a
  full load drops from roughly three copies (~28 GiB at 4,331 proteins) to one.
* **P6** Attention runs with `need_weights=False`, which lets PyTorch use its fused
  kernels; 1.0 always materialised the attention matrix.
* **P7** Loop invariants (memory transpose, encoder mask) hoisted out of the decode loop;
  the causal mask is allocated once and sliced.
* **P8** `bulk_similarity` uses RDKit's `Bulk*` routines instead of a Python double loop,
  and no longer indexes the target list with the query index.
* **P9** Novelty lookups use a set instead of rebuilding a list per molecule.
* **P10** Properties are computed in one pass; 1.0 re-parsed every SMILES once per property.
* **P11** `init_states` moves the model to its device once rather than once per parameter.

### Packaging

* `pyproject.toml` replaces a `setup.py` whose `packages = []` installed nothing.
* **PyTorch floor raised to 2.3.** `torch.amp.GradScaler(device, ...)` is 2.3+; the
  declared range of `>=1.13` would have let pip resolve a torch on which `Runner`
  raises `AttributeError` partway through. `pcmol/_compat.py` also checks at import,
  because conda environments and cluster module systems bypass pip's resolver.
  Blackwell/aarch64 machines such as the DGX Spark (GB10, `sm_121`) need a CUDA 13
  build from the `cu130` index; the README and `environment.yml` say so.
* **`environment.yml` installed the package twice.** Its `pip:` section listed both
  `-e .` and `.[train,standardize]`, so the editable install was immediately
  overwritten by a regular one. Now a single `-e .[train,standardize]`.
* **`setup.sh` no longer dead-ends on a fresh clone.** The expected digest lives in
  `data/models/XL.tar.sha256`. When it has not been recorded, an interactive run
  prints the digest it saw, shows the one-line command to store it, and asks before
  continuing; non-interactive runs still abort rather than guess.
* The README BibTeX entry carried `year = {0}`, `volume = {0}` and `pages = {null}`
  from the ASAP listing; it now has the final citation (JCIM 2024, 64(21), 8113-8122).
* Console scripts: `pcmol-generate`, `pcmol-train`, `pcmol-download`.
* `pcmol/alphafold/papyrus.py` is now a shim over `pcmol/utils/proteins.py` rather than a
  130-line divergent copy.
* `pcmol.utils` and `pcmol.Runner` import lazily, so optional dependencies
  (`wandb`, `papyrus-structure-pipeline`, `matplotlib`) are no longer required to import.
* SAScore falls back to the `fpscores.pkl.gz` shipped with RDKit; 1.0 referenced a file
  that is not in the repository.
* 135 tests and a GitHub Actions matrix on Python 3.10-3.13. The suite is hermetic:
  an autouse fixture fails any test that opens a socket.
