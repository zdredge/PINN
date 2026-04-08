#!/usr/bin/env python3
"""
phase2_runner.py

What this script does:
  - load_patient_data
  - GliomaPINNDataset (physical coords + time in days + tumor/healthy sampling)
  - get_collocation_points(bounds, ...)
  - FisherKolmogorovPINN wrapper
  - Adam via pinn.get_optimizer(... include_pde_params=True)
  - Mixed precision (autocast + GradScaler)
  - Physics loss every N batches (PHYSICS_EVERY_N = 10) with scaling
  - Gradient clipping
  - Optional Early Stopping
  - evaluate_timepoint(... time_idx=1, threshold=0.15)

It runs experimental tables:
A) LR scheduling
  A: None
  B: StepLR gamma=0.9 every N epochs
  C: StepLR gamma=0.5 every N epochs

B) Loss weighting
  A: lambda_data=1, lambda_phys=0.1
  B: lambda_data=1, lambda_phys=0.5
  C: lambda_data=1, lambda_phys=1.0

"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm


from architectures.pinn_model import GliomaPINN, FisherKolmogorovPINN
from data_analysis.dataset_preparation import (
    load_patient_data,
    GliomaPINNDataset,
    get_collocation_points,
    get_postop_time_days,
)
from evaluation.evaluate_pinn import evaluate_timepoint

# ---- Top-2 architectures per patient ----
try:
    from patient_arch_map import PATIENT_ARCH_TOP3  # type: ignore
except Exception as e:
    raise RuntimeError(
        "Could not import PATIENT_ARCH_TOP3.\n"
        "Create ~/PINN/patient_arch_map.py containing:\n"
        "  PATIENT_ARCH_TOP3 = {'RHUH-0001': [(L,N), (L,N)], ...}\n\n"
        f"Import error: {e}"
    )

# ---- constants ----
DEFAULT_DATASET_BASE = "./RHUH-GBM/PKG - RHUH-GBM-nii-v1/RHUH-GBM_nii_v1"
DEFAULT_BATCH_SIZE = 4096
DEFAULT_N_COLLOCATION = 5000
DEFAULT_EVAL_THRESHOLD = 0.15

PHYSICS_EVERY_N = 10
GRAD_CLIP_NORM = 1.0

# Early stopping
DEFAULT_EARLY_STOP_PATIENCE = 100
DEFAULT_EARLY_STOP_MIN_DELTA = 1e-6


# =============================================================================
# Utilities
# =============================================================================

def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def compute_domain_bounds(dataset: GliomaPINNDataset) -> Dict[str, Tuple[float, float]]:
    coords = dataset.coords
    return {
        "x": (float(coords[:, 0].min()), float(coords[:, 0].max())),
        "y": (float(coords[:, 1].min()), float(coords[:, 1].max())),
        "z": (float(coords[:, 2].min()), float(coords[:, 2].max())),
        "t": (float(coords[:, 3].min()), float(coords[:, 3].max())),
    }


class EarlyStopping:
    def __init__(self, patience: int, min_delta: float):
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float("inf")
        self.epochs_without_improvement = 0
        self.should_stop = False

    def __call__(self, loss: float) -> bool:
        if loss < self.best_loss - self.min_delta:
            self.best_loss = loss
            self.epochs_without_improvement = 0
        else:
            self.epochs_without_improvement += 1

        if self.epochs_without_improvement >= self.patience:
            self.should_stop = True
        return self.should_stop


# =============================================================================
# Experiment definitions
# =============================================================================

def lr_experiments(step_size: int) -> List[dict]:
    # Table: Only scheduler changes; Adam + LR=1e-3 fixed
    return [
        {"name": "A_base_const", "lr": 1e-3, "use_steplr": False, "step_size": None,      "gamma": None},
        {"name": "B_StepLR_g0p9", "lr": 1e-3, "use_steplr": True,  "step_size": step_size, "gamma": 0.9},
        {"name": "C_StepLR_g0p5", "lr": 1e-3, "use_steplr": True,  "step_size": step_size, "gamma": 0.5},
    ]


def loss_experiments() -> List[dict]:
    # Table: Only loss weights change; lambda_data fixed at 1
    return [
        {"name": "A_base_wPhys_0p1", "lambda_data": 1.0, "lambda_physics": 0.1},
        {"name": "B_wPhys_0p5",      "lambda_data": 1.0, "lambda_physics": 0.5},
        {"name": "C_wPhys_1p0",      "lambda_data": 1.0, "lambda_physics": 1.0},
    ]


# =============================================================================
# Training
# =============================================================================

@dataclass
class RunConfig:
    patient_id: str
    hidden_layers: int
    hidden_neurons: int

    epochs: int
    batch_size: int
    n_collocation: int
    eval_threshold: float

    # experiment knobs
    lr: float
    use_steplr: bool
    step_size: Optional[int]
    gamma: Optional[float]
    lambda_data: float
    lambda_physics: float

    # early stopping
    early_stop_patience: int
    early_stop_min_delta: float


@dataclass
class RunResult:
    patient_id: str
    hidden_layers: int
    hidden_neurons: int
    experiment_group: str
    experiment_name: str

    lr: float
    use_steplr: bool
    step_size: Optional[int]
    gamma: Optional[float]
    lambda_data: float
    lambda_physics: float

    best_loss: float
    epochs_trained: int
    early_stopped: bool

    dice: float
    nsd: float
    nsd_mm: float

    seconds: float
    out_dir: str


def train_one_run(
    cfg: RunConfig,
    *,
    dataset_base: str,
    device: str,
    out_dir: Path,
    seed: int,
) -> RunResult:
    out_dir.mkdir(parents=True, exist_ok=True)

    # reproducibility
    set_all_seeds(seed)

    # ---- data loading ----
    time_days = get_postop_time_days(cfg.patient_id)
    data = load_patient_data(
        cfg.patient_id,
        dataset_base,
        time_days=time_days,
        include_preop=False,
    )
    dataset = GliomaPINNDataset(data)
    dataloader = DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        persistent_workers=False,
        prefetch_factor=2,
    )

    bounds = compute_domain_bounds(dataset)

    model = GliomaPINN(hidden_layers=cfg.hidden_layers, hidden_neurons=cfg.hidden_neurons)
    pinn = FisherKolmogorovPINN(
        model=model,
        D=0.1,
        rho=0.1,
        lambda_data=cfg.lambda_data,
        lambda_physics=cfg.lambda_physics,
        device=device,
    )

    optimizer = pinn.get_optimizer(lr=cfg.lr, include_pde_params=True)

    scheduler = None
    if cfg.use_steplr:
        if cfg.step_size is None or cfg.gamma is None:
            raise ValueError("use_steplr=True requires step_size and gamma.")
        scheduler = pinn.get_scheduler(optimizer, step_size=cfg.step_size, gamma=cfg.gamma)

    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))
    early_stopping = EarlyStopping(cfg.early_stop_patience, cfg.early_stop_min_delta)

    t0 = time.perf_counter()
    best_loss = float("inf")
    epochs_trained = 0
    early_stopped = False

    history_path = out_dir / "history.jsonl"

    for epoch in range(cfg.epochs):
        epoch_total_loss = 0.0
        n_batches = 0

        collocation = get_collocation_points(bounds, cfg.n_collocation, device)

        for batch_coords, batch_density in dataloader:
            batch_coords = batch_coords.to(device, non_blocking=True)
            batch_density = batch_density.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=(device == "cuda")):
                data_loss = pinn.data_loss(batch_coords, batch_density)

                if n_batches % PHYSICS_EVERY_N == 0:
                    physics_loss = pinn.physics_loss(collocation)
                    total_loss = (
                        cfg.lambda_data * data_loss
                        + cfg.lambda_physics * physics_loss * PHYSICS_EVERY_N
                    )
                else:
                    total_loss = cfg.lambda_data * data_loss

            scaler.scale(total_loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(pinn.model.parameters(), max_norm=GRAD_CLIP_NORM)
            scaler.step(optimizer)
            scaler.update()

            epoch_total_loss += float(total_loss.detach().cpu().item())
            n_batches += 1

        epoch_total_loss /= max(n_batches, 1)
        best_loss = min(best_loss, epoch_total_loss)
        epochs_trained = epoch + 1

        if scheduler is not None:
            scheduler.step()

        # log each epoch (small + useful)
        rec = {
            "epoch": epochs_trained,
            "loss": epoch_total_loss,
            "best_loss": best_loss,
            "lr": float(optimizer.param_groups[0]["lr"]),
        }
        with open(history_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

        if early_stopping(epoch_total_loss):
            early_stopped = True
            break

    seconds = time.perf_counter() - t0

    ckpt_path = out_dir / "model.pt"
    torch.save(pinn.model.state_dict(), ckpt_path)

    metrics, _, _ = evaluate_timepoint(
        pinn=pinn,
        patient_id=cfg.patient_id,
        dataset_base=dataset_base,
        time_idx=1,
        time_days=list(time_days),
        threshold=cfg.eval_threshold,
        device=device,
    )

    run_json = {
        "config": asdict(cfg),
        "metrics": metrics,
        "epochs_trained": epochs_trained,
        "early_stopped": early_stopped,
        "best_loss": best_loss,
        "seconds": seconds,
        "checkpoint": str(ckpt_path),
    }
    with open(out_dir / "run.json", "w", encoding="utf-8") as f:
        json.dump(run_json, f, indent=2)

    return RunResult(
        patient_id=cfg.patient_id,
        hidden_layers=cfg.hidden_layers,
        hidden_neurons=cfg.hidden_neurons,
        experiment_group="",
        experiment_name=out_dir.name,
        lr=cfg.lr,
        use_steplr=cfg.use_steplr,
        step_size=cfg.step_size,
        gamma=cfg.gamma,
        lambda_data=cfg.lambda_data,
        lambda_physics=cfg.lambda_physics,
        best_loss=float(best_loss),
        epochs_trained=int(epochs_trained),
        early_stopped=bool(early_stopped),
        dice=float(metrics["dice"]),
        nsd=float(metrics["surface_distance"]),
        nsd_mm=float(metrics["surface_distance_mm"]),
        seconds=float(seconds),
        out_dir=str(out_dir),
    )


def write_summary_csv(out_root: Path, results: List[RunResult]) -> Path:
    out_path = out_root / "phase2_summary.csv"
    fieldnames = list(asdict(results[0]).keys())
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in results:
            w.writerow(asdict(r))
    return out_path


# =============================================================================
# Main
# =============================================================================

def parse_patients(arg: str) -> List[str]:
    if arg.strip().upper() == "ALL":
        return sorted(PATIENT_ARCH_TOP3.keys())
    return [p.strip() for p in arg.split(",") if p.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-base", type=str, default=DEFAULT_DATASET_BASE)
    ap.add_argument("--out-root", type=str, default="./phase2_results")
    ap.add_argument("--patients", type=str, default="ALL", help="Comma list or ALL")
    ap.add_argument("--only", type=str, default="both", choices=["lr", "loss", "both"])

    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    ap.add_argument("--collocation", type=int, default=DEFAULT_N_COLLOCATION)
    ap.add_argument("--eval-threshold", type=float, default=DEFAULT_EVAL_THRESHOLD)

    # LR schedule settings
    ap.add_argument("--step-size", type=int, default=1000, help="StepLR step_size = every N epochs")

    # Loss-weight experiment baseline scheduler
    # Default: None
    ap.add_argument("--loss-use-steplr", action="store_true", help="Use StepLR (gamma=0.9) for ALL loss-weight runs")
    ap.add_argument("--loss-gamma", type=float, default=0.9)
    ap.add_argument("--loss-step-size", type=int, default=1000)

    # Early stopping
    ap.add_argument("--early-stop-patience", type=int, default=DEFAULT_EARLY_STOP_PATIENCE)
    ap.add_argument("--early-stop-min-delta", type=float, default=DEFAULT_EARLY_STOP_MIN_DELTA)

    # Reproducibility
    ap.add_argument("--seed", type=int, default=1337)

    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dataset_base = args.dataset_base
    out_root = Path(args.out_root).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    patient_ids = parse_patients(args.patients)

    lr_grid = lr_experiments(step_size=args.step_size)
    loss_grid = loss_experiments()

    all_results: List[RunResult] = []

    for patient_id in patient_ids:
        if patient_id not in PATIENT_ARCH_TOP3:
            print(f"[WARN] {patient_id} not in PATIENT_ARCH_TOP3 — skipping.")
            continue

        arch_list = PATIENT_ARCH_TOP3[patient_id]
        if not arch_list:
            print(f"[WARN] {patient_id} has empty arch list — skipping.")
            continue

        for (layers, neurons) in arch_list:
            arch_tag = f"L{layers}_N{neurons}"

            # --------------------------
            # A) LR scheduling experiments
            # --------------------------
            if args.only in ("lr", "both"):
                for e in lr_grid:
                    exp_group = "lr_scheduling"
                    exp_name = e["name"]
                    run_dir = out_root / patient_id / arch_tag / exp_group / exp_name

                    # Seed per run (stable + comparable)
                    run_seed = args.seed + abs(hash((patient_id, layers, neurons, exp_group, exp_name))) % 10_000_000

                    cfg = RunConfig(
                        patient_id=patient_id,
                        hidden_layers=layers,
                        hidden_neurons=neurons,
                        epochs=args.epochs,
                        batch_size=args.batch_size,
                        n_collocation=args.collocation,
                        eval_threshold=args.eval_threshold,
                        lr=e["lr"],
                        use_steplr=e["use_steplr"],
                        step_size=e["step_size"],
                        gamma=e["gamma"],
                        lambda_data=1.0,
                        lambda_physics=0.1,  # baseline weight for LR experiment
                        early_stop_patience=args.early_stop_patience,
                        early_stop_min_delta=args.early_stop_min_delta,
                    )

                    print(f"\n=== {patient_id} {arch_tag} [{exp_group}] {exp_name} ===")
                    res = train_one_run(
                        cfg,
                        dataset_base=dataset_base,
                        device=device,
                        out_dir=run_dir,
                        seed=run_seed,
                    )
                    res.experiment_group = exp_group
                    all_results.append(res)

            # --------------------------
            # B) Loss-weight experiments
            # --------------------------
            if args.only in ("loss", "both"):
                exp_group = "loss_weighting"

                # Baseline optimizer settings fixed for ALL A/B/C loss runs
                base_lr = 1e-3
                use_steplr = bool(args.loss_use_steplr)
                gamma = float(args.loss_gamma) if use_steplr else None
                step_size = int(args.loss_step_size) if use_steplr else None

                for e in loss_grid:
                    exp_name = e["name"]
                    run_dir = out_root / patient_id / arch_tag / exp_group / exp_name

                    run_seed = args.seed + abs(hash((patient_id, layers, neurons, exp_group, exp_name))) % 10_000_000

                    cfg = RunConfig(
                        patient_id=patient_id,
                        hidden_layers=layers,
                        hidden_neurons=neurons,
                        epochs=args.epochs,
                        batch_size=args.batch_size,
                        n_collocation=args.collocation,
                        eval_threshold=args.eval_threshold,
                        lr=base_lr,
                        use_steplr=use_steplr,
                        step_size=step_size,
                        gamma=gamma,
                        lambda_data=e["lambda_data"],
                        lambda_physics=e["lambda_physics"],
                        early_stop_patience=args.early_stop_patience,
                        early_stop_min_delta=args.early_stop_min_delta,
                    )

                    print(f"\n=== {patient_id} {arch_tag} [{exp_group}] {exp_name} ===")
                    res = train_one_run(
                        cfg,
                        dataset_base=dataset_base,
                        device=device,
                        out_dir=run_dir,
                        seed=run_seed,
                    )
                    res.experiment_group = exp_group
                    all_results.append(res)

    if not all_results:
        print("\nNo runs executed. Check --patients and PATIENT_ARCH_TOP3.")
        return

    summary_path = write_summary_csv(out_root, all_results)
    print(f"\nSaved Phase-2 summary CSV to: {summary_path}")


if __name__ == "__main__":
    main()
