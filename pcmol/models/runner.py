"""Training and generation entry point.

Changes in 1.1
--------------
* ``torch.load(..., weights_only=True)``.  Checkpoints are downloaded from a
  third-party host, and unpickling is code execution.
* ``model.eval()`` is called for inference.  1.0 never called it, so all 36
  dropout layers stayed active and every generated molecule was sampled from a
  perturbed network.
* ``targetted_generation`` fetches the one embedding it needs instead of
  calling ``load_dataset(pre_load=True)`` -- which re-read the whole corpus,
  once per target.
* Generation runs under ``inference_mode`` and without ``DataParallel`` unless
  more than one CUDA device is actually in use.
* ``wandb`` is imported only when logging is switched on.
* The AMP calls use the ``torch.amp`` API and are disabled on CPU; the
  training step no longer hard-codes ``.cuda()``.
"""

from __future__ import annotations

import datetime
import os
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from pcmol.config import RunnerConfig, dirs
from pcmol.models import AF2SmilesTransformer, count_parameters
from pcmol.utils.dataset import ProteinDataset, load_dataset, load_voc
from pcmol.utils.downloader import download_protein_data, validate_accession
from pcmol.utils.evaluate import Evaluator
from pcmol.utils.smiles import check_smiles

__all__ = ["Runner"]


def _suppress_rdkit_warnings() -> None:
    from rdkit import RDLogger

    RDLogger.logger().setLevel(RDLogger.CRITICAL)


class Runner:
    """Loads a model and either trains it or generates molecules for a target.

    Args:
        config: full configuration; built from the checkpoint when ``model_id``
            names an existing model directory
        model_id: name of a directory under ``data/models``
        checkpoint: checkpoint index to load (``model_<n>.pkg``)
        load_weights: force weight loading
        inference: skip building the training dataset and switch to eval mode
        device: ``'cuda'``, ``'cpu'`` or an explicit device string
    """

    def __init__(
        self,
        config: RunnerConfig | None = None,
        model_id: str | None = None,
        checkpoint: int = 0,
        load_weights: bool = False,
        inference: bool = False,
        device: str | None = None,
        model: str | None = None,  # README spells this 'model'
        quiet: bool = False,
    ) -> None:
        _suppress_rdkit_warnings()
        model_id = model_id if model_id is not None else model

        source_dir = None
        if model_id is not None:
            source_dir = os.path.join(dirs.MODEL_DIR, str(model_id))
            if os.path.isdir(source_dir):
                config_path = os.path.join(source_dir, "config.yaml")
                if os.path.isfile(config_path):
                    config = RunnerConfig.load(config_path)
                load_weights = True
            elif config is None:
                raise FileNotFoundError(
                    f"No model directory at {source_dir}. Download the pretrained model "
                    "(see README) or pass an explicit config."
                )

        self.config = config if config is not None else RunnerConfig()
        if device is not None:
            self.config.trainer.device = device
        self.device = self.config.trainer.dev

        self.timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        self.parent_model = model_id
        # Keep the checkpoint's own name when only generating, so results do not
        # scatter across a new directory on every run.
        self.model_id = str(model_id) if inference else f"{model_id}{self.timestamp}"
        self.model_dir = os.path.join(dirs.MODEL_DIR, self.model_id)
        self.config.model_id = self.model_id
        self.config.model_dir = self.model_dir

        self.voc = load_voc(self.config.dataset)
        self.dataset = None if inference else load_dataset(self.config.dataset, pre_load=True, train=True)
        # Embeddings are fetched one at a time during generation.
        self.proteins = ProteinDataset(
            dirs.ALPHAFOLD_DIR,
            embedding_type=self.config.dataset.embedding_type,
            embedding_size=self.config.dataset.embedding_size,
        )

        self.model = AF2SmilesTransformer(
            self.voc,
            **self.config.model.__dict__,
            masked_loss=self.config.trainer.masked_loss,
            dev=self.device,
        )
        self.evaluator = Evaluator(self, self.config.evaluator, use_wandb=self.config.use_wandb)
        self.checkpoint = checkpoint

        if load_weights and source_dir is not None:
            self.load_weights(source_dir, checkpoint)

        if inference:
            # Without this, dropout stays on and generation is non-reproducible.
            self.model.eval()

        self.optim = torch.optim.AdamW(
            self.model.parameters(), lr=self.config.trainer.lr, betas=(0.95, 0.98)
        )
        self.use_amp = self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

        param_count = count_parameters(self.model)
        self.config.trainer.parameter_count = param_count
        if not quiet:
            print(
                f"Loaded model {model_id} ({param_count:,} parameters) on {self.device}\n"
                f"  model dir: {self.config.model_dir}, checkpoint: {checkpoint}, "
                f"legacy_arch: {self.config.model.legacy_arch}"
            )

    # -- weights -----------------------------------------------------------
    def load_weights(self, model_dir: str, checkpoint: int) -> None:
        """Load ``model_<checkpoint>.pkg`` from ``model_dir``."""
        weights = os.path.join(model_dir, f"model_{checkpoint}.pkg")
        if not os.path.isfile(weights):
            available = sorted(f for f in os.listdir(model_dir) if f.endswith(".pkg"))
            raise FileNotFoundError(
                f"Checkpoint {weights} not found. Available in {model_dir}: {available or 'none'}"
            )
        # weights_only=True refuses to execute pickled code. These files are
        # downloaded over the network; see SECURITY.md.
        state_dict = torch.load(weights, map_location=self.device, weights_only=True)
        missing, unexpected = self.model.load_state_dict(state_dict, strict=False)
        if missing or unexpected:
            print(f"State dict mismatch -- missing: {list(missing)}, unexpected: {list(unexpected)}")

    def save_model(self, checkpoint: bool = False, timestamp: bool = False) -> str:
        """Save weights and config under ``model_dir``."""
        os.makedirs(self.config.model_dir, exist_ok=True)
        if checkpoint:
            self.checkpoint += 1
        name = (
            f"model_{datetime.datetime.now():%Y%m%d-%H%M%S}.pkg"
            if timestamp
            else f"model_{self.checkpoint}.pkg"
        )
        path = os.path.join(self.config.model_dir, name)
        torch.save(self.model.state_dict(), path)
        self.config.save()
        return path

    # -- embeddings --------------------------------------------------------
    def get_embedding(self, protein_id: str, download: bool = True) -> torch.Tensor | None:
        """Return the scaled embedding for ``protein_id``, downloading if needed."""
        protein_id = validate_accession(protein_id)

        if self.dataset is not None and protein_id in self.dataset.proteins.embeddings:
            return self.dataset.proteins.embeddings[protein_id]

        path = os.path.join(dirs.ALPHAFOLD_DIR, protein_id)
        if not os.path.isdir(path) and (not download or not download_protein_data(protein_id)):
            return None
        try:
            return self.proteins.fetch(protein_id)
        except (FileNotFoundError, ValueError) as exc:
            print(f"Could not load embeddings for {protein_id}: {exc}")
            return None

    # -- generation --------------------------------------------------------
    @torch.inference_mode()
    def targetted_generation(
        self,
        protein_id: str,
        repeat: int = 1,
        batch_size: int = 16,
        verbose: bool = True,
        dev: str | None = None,
        visualize: bool = False,
        save: bool = True,
        evaluate: bool = True,
        calc_similarity: bool = False,
        seed: int | None = None,
        use_cache: bool = True,
    ) -> pd.DataFrame | None:
        """Generate ``repeat * batch_size`` molecules for one target.

        Returns a DataFrame indexed by canonical SMILES, or ``None`` when the
        target's embedding is unavailable.
        """
        device = torch.device(dev) if dev is not None else self.device
        self.model.to(device)
        self.model.eval()

        embedding = self.get_embedding(protein_id)
        if embedding is None:
            print(f"Protein embeddings for {protein_id} not found; skipping.")
            return None

        protein_embedding = embedding.unsqueeze(0).repeat(batch_size, 1, 1).to(device)
        x = torch.full((batch_size, 1), self.voc.tk2ix["GO"], dtype=torch.long, device=device)

        generator = None
        if seed is not None:
            generator = torch.Generator(device=device).manual_seed(seed)

        if verbose:
            print(f'{"*" * 80}\nGenerating SMILES for target {protein_id}...')

        smiles_list: list[str] = []
        iterator = tqdm(range(repeat)) if verbose else range(repeat)
        for _ in iterator:
            tokens = self.model.generate(x, protein_embedding, use_cache=use_cache, generator=generator)
            tokens = tokens.cpu().numpy()
            smiles_list.extend(self.voc.decode(tokens[i, :], is_tk=False) for i in range(batch_size))

        if verbose:
            scores = check_smiles(smiles_list)
            print(f"Valid SMILES:  {int(scores.sum())} / {len(scores)}")
            print(f"Unique SMILES: {len(set(smiles_list))} / {len(smiles_list)}")

        if not evaluate:
            return pd.DataFrame({"generated": smiles_list, "target": protein_id})

        result_df = self.evaluator.evaluate(
            smiles_list,
            protein_id,
            calc_molprops=True,
            calc_similarity=calc_similarity,
            verbose=verbose,
        )

        if save:
            path = os.path.join(dirs.RESULTS_DIR, self.model_id)
            os.makedirs(path, exist_ok=True)
            out = os.path.join(path, f"results_{protein_id}.csv")
            result_df.to_csv(out)
            if verbose:
                print(f"\nSaved results to {out}")

        if visualize:
            from chemFilters.img_render import MolGridPlotter

            plotter = MolGridPlotter(from_smi=True, size=(200, 200))
            plotter.mol_grid_png(result_df[result_df.valid].index.tolist(), n_cols=5)

        return result_df

    def pcm(self, smiles: str, target: str):
        """pChEMBL prediction for a SMILES/target pair (pcm models only)."""
        if not self.config.model.pcm:
            raise RuntimeError("This model was not trained with the pChEMBL head (pcm=False)")

        device = self.device
        embedding = self.get_embedding(target)
        if embedding is None:
            raise ValueError(f"No embedding available for {target}")

        tokenized = self.voc.encode([smiles.split(" ")[:-1]]).to(device)
        bos = torch.full((1, 1), self.voc.tk2ix["GO"], dtype=torch.long, device=device)
        tokenized = torch.cat([bos, tokenized], dim=1)

        self.model.eval()
        with torch.inference_mode():
            predictions, _ = self.model(
                tokenized, af_emb=embedding.unsqueeze(0).to(device), train=True, calc_pchembl=True
            )
        return predictions

    # -- training ----------------------------------------------------------
    def train(self) -> None:
        """Training loop.  Hyperparameters live in :mod:`pcmol.config`."""
        if self.dataset is None:
            raise RuntimeError("Runner was built with inference=True; no training dataset loaded")

        wandb = None
        if self.config.use_wandb:
            import wandb

        device = self.device
        trainer_cfg = self.config.trainer
        batch_size = trainer_cfg.batch_size

        net = self.model
        if device.type == "cuda" and torch.cuda.device_count() > 1:
            net = nn.DataParallel(self.model, device_ids=trainer_cfg.devices)

        dataloader = DataLoader(
            self.dataset, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=device.type == "cuda"
        )
        os.makedirs(self.model_dir, exist_ok=True)
        print(f"Model id: {self.model_id}, training on {device}...")

        self.model.train()
        running_loss, best = 2.0, float("inf")
        start = time.time()

        for epoch in range(trainer_cfg.epochs):
            n_samples_total = 0
            if wandb:
                wandb.log({"Epoch": epoch})
            print(f"\nEpoch {epoch + 1}/{trainer_cfg.epochs}\n")

            for i, (proteins, smiles, pchembl) in enumerate(dataloader):
                proteins = proteins.to(device, non_blocking=True)
                smiles = smiles.squeeze(1).to(device, non_blocking=True)
                pchembl = pchembl.to(device, non_blocking=True)
                self.optim.zero_grad(set_to_none=True)

                with torch.amp.autocast(device.type, enabled=self.use_amp):
                    _, loss = net(
                        x=smiles,
                        af_emb=proteins,
                        pchembl_targets=pchembl,
                        calc_pchembl=self.config.model.pcm,
                        train=True,
                    )
                loss = loss.mean()  # DataParallel returns one loss per device

                self.scaler.scale(loss).backward()
                self.scaler.step(self.optim)
                self.scaler.update()

                loss_item = loss.detach().item()
                running_loss = 0.98 * running_loss + 0.02 * loss_item
                n_samples_total += batch_size
                percent = n_samples_total / max(len(self.dataset), 1) * 100

                print(
                    f"Batch {i:4}, running loss: {running_loss:.4f} "
                    f"| {n_samples_total:8}/{len(self.dataset):8} "
                    f"| ({percent:.3f}%) | t: {time.time() - start:.2f}",
                    end="\r",
                )
                if wandb:
                    wandb.log(
                        {"running loss": running_loss, "loss": loss_item, "n_samples": n_samples_total}
                    )

                trainer_cfg.trained_for += batch_size

                if i and i % trainer_cfg.save_every_n_batches == 0 and running_loss < best:
                    self.save_model()
                    best = running_loss

                if i and i % trainer_cfg.eval_every_n_batches == 0:
                    self._run_eval(wandb)
                    self.model.train()

                if i and i % trainer_cfg.backup_every_n_batches == 0:
                    self.save_model(timestamp=True)

            self.save_model(checkpoint=True)
        print("\nFinished training.")

    def _run_eval(self, wandb=None) -> None:
        """Mid-training evaluation.  Guarded so a failure does not kill the run."""
        print("\nEvaluating...")
        self.model.eval()
        df = self.evaluator.test_model()
        if df is None or df.empty:
            print("Evaluation produced no rows; skipping.")
            return

        # 1.0 read df.unique (a DataFrame method, never a column) and
        # novel_overall (only written when run_eval=True), so this crashed.
        metrics = {}
        for name, column in (("Valid %", "valid"), ("Unique %", "unique"), ("Novel %", "novel_overall")):
            if column in df.columns:
                metrics[name] = float(df[column].mean())
        print(" | ".join(f"{k} {v:.3f}" for k, v in metrics.items()) or "no metrics available")
        if wandb and metrics:
            wandb.log(metrics)

    def evaluate(self, molecules: int = 50, verbose: bool = False, dev: str | None = None):
        """Sample ``molecules`` molecules across random targets and score validity.

        1.0 referenced ``self.eval_model``, which was never assigned, so this
        method raised ``AttributeError`` on its first use.
        """
        if self.dataset is None:
            raise RuntimeError("Runner was built with inference=True; no dataset to sample targets from")

        device = torch.device(dev) if dev is not None else self.device
        self.model.eval()
        dataloader = DataLoader(self.dataset, batch_size=1, shuffle=True)

        generated: list[str] = []
        lengths: list[int] = []
        with torch.inference_mode():
            for i, (proteins, _, _) in enumerate(dataloader):
                if i >= molecules:
                    break
                if verbose:
                    print(f"Evaluating {i}/{molecules}", end="\r")
                x = torch.full((1, 1), self.voc.tk2ix["GO"], dtype=torch.long, device=device)
                tokens = self.model.generate(x, proteins.to(device))
                decoded = self.voc.decode(tokens[0].cpu().numpy(), is_tk=False)
                generated.append(decoded)
                lengths.append(len(decoded))

        scores = check_smiles(generated)
        valid = [s for i, s in enumerate(generated) if scores[i] == 1 and s.strip()]
        percent_valid = len(valid) / len(scores) * 100 if len(scores) else 0.0
        return percent_valid, float(np.mean(lengths)) if lengths else 0.0, valid
