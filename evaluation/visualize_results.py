"""
Visualization of PINN Model Results.

Loads all trained models from the models/ and optimized_models/ folders,
evaluates them against ground truth at the final timepoint, and produces:
1. Per-patient side-by-side predicted vs actual tumor slices
2. Dice score bar chart across all patients
3. Normalized Surface Distance bar chart across all patients
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import torch
import os
import sys
import glob
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from architectures.pinn_model import GliomaPINN, FisherKolmogorovPINN
from evaluation.evaluate_pinn import (
    evaluate_timepoint,
    density_to_binary,
)
from data_analysis.dataset_preparation import (
    load_patient_data,
    get_postop_time_days,
)


# =============================================================================
# Configuration
# =============================================================================

DATASET_BASE = "./RHUH-GBM/PKG - RHUH-GBM-nii-v1/RHUH-GBM_nii_v1"
BASELINE_MODELS_DIR = "./models"
OPTIMIZED_MODELS_DIR = "./optimized_models"
RESULTS_DIR = "./results"
THRESHOLD = 0.15


# =============================================================================
# Model Discovery & Loading
# =============================================================================

def discover_baseline_models(models_dir):
    """Find baseline model files (models/*_best.pt)."""
    pattern = os.path.join(models_dir, "*_best.pt")
    model_files = sorted(glob.glob(pattern))
    models = {}
    for path in model_files:
        filename = os.path.basename(path)
        patient_id = filename.replace("_best.pt", "")
        models[patient_id] = path
    return models


def discover_optimized_models(models_dir):
    """Find optimized model files (optimized_models/*/L*_N*/best_config/model.pt)."""
    pattern = os.path.join(models_dir, "*", "L*", "best_config", "model.pt")
    model_files = sorted(glob.glob(pattern))
    models = {}
    for path in model_files:
        # run.json sits next to model.pt
        run_json = os.path.join(os.path.dirname(path), "run.json")
        if os.path.exists(run_json):
            with open(run_json) as f:
                run_data = json.load(f)
            patient_id = run_data['config']['patient_id']
            models[patient_id] = {'model_path': path, 'run': run_data}
    return models


def load_baseline_model(checkpoint_path, device='cpu'):
    """
    Load a model from the models/ folder checkpoint format.

    Keys: model_state_dict, patient_id, hidden_layers, hidden_neurons, D, rho, ...
    """
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    hl = checkpoint.get('hidden_layers', 5)
    hn = checkpoint.get('hidden_neurons', 64)

    model = GliomaPINN(hidden_layers=hl, hidden_neurons=hn)
    model.load_state_dict(checkpoint['model_state_dict'])

    pinn = FisherKolmogorovPINN(
        model=model,
        D=checkpoint.get('D', 0.1),
        rho=checkpoint.get('rho', 0.1),
        device=device
    )
    return pinn


def load_optimized_model(model_info, device='cpu'):
    """
    Load a model from the optimized_models/ folder.

    The .pt file is a raw state dict; architecture comes from run.json.
    """
    model_path = model_info['model_path']
    config = model_info['run']['config']

    hl = config['hidden_layers']
    hn = config['hidden_neurons']

    model = GliomaPINN(hidden_layers=hl, hidden_neurons=hn)
    state_dict = torch.load(model_path, map_location=device, weights_only=False)
    model.load_state_dict(state_dict)

    pinn = FisherKolmogorovPINN(
        model=model,
        D=0.1,
        rho=0.1,
        device=device
    )
    return pinn


# =============================================================================
# Evaluation
# =============================================================================

def evaluate_models(models, loader_fn, dataset_base, threshold=0.15, device='cpu'):
    """
    Evaluate a set of models.

    Args:
        models: dict of patient_id -> model_path (baseline) or model_info (optimized)
        loader_fn: callable(value, device) -> pinn
        dataset_base: path to dataset
        threshold: density threshold
        device: computation device

    Returns:
        all_metrics, predictions
    """
    all_metrics = []
    predictions = {}

    for patient_id, model_data in models.items():
        print(f"\nEvaluating {patient_id}...")
        try:
            pinn = loader_fn(model_data, device=device)
            time_days = list(get_postop_time_days(patient_id))
            time_idx = len(time_days) - 1

            metrics, pred_density, gt_density = evaluate_timepoint(
                pinn, patient_id, dataset_base, time_idx, time_days,
                threshold=threshold, device=device
            )
            all_metrics.append(metrics)
            predictions[patient_id] = (pred_density, gt_density)

            print(f"  Dice: {metrics['dice']:.4f}  |  "
                  f"Surface Dist: {metrics['surface_distance_mm']:.2f} mm")

        except Exception as e:
            print(f"  ERROR: {e}")

    return all_metrics, predictions


# =============================================================================
# Visualization 1: Per-patient predicted vs actual slices
# =============================================================================

def visualize_patient_comparison(pred_density, gt_density, patient_id, metrics,
                                 threshold=0.15, save_dir=None):
    """
    Combined figure for one patient: predicted vs actual slices + metrics.

    Layout (1 row of 4):
      Ground Truth | Predicted | Difference | Overlap (TP/FP/FN)
    """
    tumor_content = np.sum(gt_density > threshold, axis=(1, 2))
    best_slice = np.argmax(tumor_content)

    gt_slice = gt_density[best_slice]
    pred_slice = pred_density[best_slice]

    fig, axes = plt.subplots(1, 4, figsize=(18, 4.5))

    im0 = axes[0].imshow(gt_slice, cmap='hot', vmin=0, vmax=1)
    axes[0].set_title('Ground Truth')
    axes[0].axis('off')
    plt.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

    im1 = axes[1].imshow(pred_slice, cmap='hot', vmin=0, vmax=1)
    axes[1].set_title('Predicted')
    axes[1].axis('off')
    plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    diff = pred_slice - gt_slice
    im2 = axes[2].imshow(diff, cmap='RdBu_r', vmin=-1, vmax=1)
    axes[2].set_title('Difference (Pred - GT)')
    axes[2].axis('off')
    plt.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)

    pred_bin = (pred_slice > threshold).astype(float)
    gt_bin = (gt_slice > threshold).astype(float)
    overlay = np.zeros((*pred_slice.shape, 3))
    overlay[:, :, 0] = pred_bin * (1 - gt_bin)   # FP = Red
    overlay[:, :, 1] = pred_bin * gt_bin          # TP = Green
    overlay[:, :, 2] = (1 - pred_bin) * gt_bin    # FN = Blue
    axes[3].imshow(overlay)
    axes[3].set_title('Overlap (G=TP, R=FP, B=FN)')
    axes[3].axis('off')

    dice = metrics['dice']
    sd = metrics['surface_distance_mm']
    fig.suptitle(
        f"{patient_id}  |  Slice {best_slice}  |  "
        f"Dice: {dice:.4f}  |  Surface Dist: {sd:.2f} mm",
        fontsize=13, fontweight='bold'
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])

    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        path = os.path.join(save_dir, f"{patient_id}_prediction_vs_actual.png")
        plt.savefig(path, dpi=150, bbox_inches='tight')
        print(f"  Saved: {path}")

    plt.close()


# =============================================================================
# Visualization 2 & 3: Combined metrics dashboard
# =============================================================================

def visualize_metrics_dashboard(all_metrics, title_suffix="", save_dir=None,
                                filename="metrics_dashboard.png"):
    """
    Combined dashboard with Dice scores, NSD, and summary statistics.

    Layout (2x2 grid):
      Top-left:     Dice score bar chart
      Top-right:    Surface distance bar chart
      Bottom-left:  Volume comparison (grouped bars)
      Bottom-right: Summary statistics text box
    """
    if not all_metrics:
        print("No metrics to visualize.")
        return

    patients = [m['patient_id'] for m in all_metrics]
    dice_scores = np.array([m['dice'] for m in all_metrics])
    surf_dist = np.array([m['surface_distance_mm'] for m in all_metrics])
    pred_vol = np.array([m['pred_volume_mm3'] / 1000 for m in all_metrics])
    gt_vol = np.array([m['gt_volume_mm3'] / 1000 for m in all_metrics])

    short_labels = [p.replace("RHUH-", "") for p in patients]

    fig = plt.figure(figsize=(20, 12))
    gs = gridspec.GridSpec(2, 2, hspace=0.35, wspace=0.3)

    # --- Top-left: Dice score bar chart ---
    ax1 = fig.add_subplot(gs[0, 0])
    colors_dice = ['#2ecc71' if d > 0.7 else '#f39c12' if d > 0.5 else '#e74c3c'
                   for d in dice_scores]
    bars1 = ax1.bar(short_labels, dice_scores, color=colors_dice, edgecolor='black',
                    linewidth=0.5)
    mean_dice = np.mean(dice_scores)
    ax1.axhline(y=mean_dice, color='#3498db', linestyle='--', linewidth=2,
                label=f'Mean: {mean_dice:.3f}')
    ax1.set_ylabel('Dice Score', fontsize=12)
    ax1.set_title('Dice Similarity Coefficient by Patient', fontsize=13, fontweight='bold')
    ax1.set_ylim(0, 1.05)
    ax1.legend(fontsize=10)
    ax1.tick_params(axis='x', rotation=45, labelsize=8)
    for bar, val in zip(bars1, dice_scores):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.015,
                 f'{val:.2f}', ha='center', va='bottom', fontsize=7)

    # --- Top-right: Surface distance bar chart ---
    ax2 = fig.add_subplot(gs[0, 1])
    sd_display = np.where(np.isinf(surf_dist), np.nan, surf_dist)
    valid_sd = sd_display[~np.isnan(sd_display)]
    colors_sd = ['#2ecc71' if s < 5 else '#f39c12' if s < 10 else '#e74c3c'
                 for s in np.nan_to_num(sd_display, nan=999)]
    bars2 = ax2.bar(short_labels, np.nan_to_num(sd_display, nan=0),
                    color=colors_sd, edgecolor='black', linewidth=0.5)
    if len(valid_sd) > 0:
        mean_sd = np.mean(valid_sd)
        ax2.axhline(y=mean_sd, color='#3498db', linestyle='--', linewidth=2,
                    label=f'Mean: {mean_sd:.2f} mm')
    ax2.set_ylabel('Surface Distance (mm)', fontsize=12)
    ax2.set_title('Avg. Symmetric Surface Distance by Patient', fontsize=13, fontweight='bold')
    ax2.legend(fontsize=10)
    ax2.tick_params(axis='x', rotation=45, labelsize=8)
    for bar, val in zip(bars2, sd_display):
        if not np.isnan(val):
            ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.2,
                     f'{val:.1f}', ha='center', va='bottom', fontsize=7)

    # --- Bottom-left: Volume comparison ---
    ax3 = fig.add_subplot(gs[1, 0])
    x = np.arange(len(patients))
    width = 0.35
    ax3.bar(x - width / 2, gt_vol, width, label='Ground Truth',
            color='#3498db', edgecolor='black', linewidth=0.5)
    ax3.bar(x + width / 2, pred_vol, width, label='Predicted',
            color='#e74c3c', edgecolor='black', linewidth=0.5)
    ax3.set_ylabel('Volume (cm3)', fontsize=12)
    ax3.set_title('Tumor Volume Comparison', fontsize=13, fontweight='bold')
    ax3.set_xticks(x)
    ax3.set_xticklabels(short_labels, rotation=45, fontsize=8)
    ax3.legend(fontsize=10)

    # --- Bottom-right: Summary statistics ---
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.axis('off')

    median_dice = np.median(dice_scores)
    std_dice = np.std(dice_scores)
    median_sd = np.median(valid_sd) if len(valid_sd) > 0 else float('nan')
    std_sd = np.std(valid_sd) if len(valid_sd) > 0 else float('nan')
    mean_vol_err = np.mean(np.abs(pred_vol - gt_vol))

    summary_text = (
        f"EVALUATION SUMMARY\n"
        f"{'=' * 35}\n\n"
        f"Patients Evaluated:   {len(all_metrics)}\n\n"
        f"Dice Score:\n"
        f"  Mean:    {mean_dice:.4f}\n"
        f"  Median:  {median_dice:.4f}\n"
        f"  Std:     {std_dice:.4f}\n"
        f"  Min:     {np.min(dice_scores):.4f}\n"
        f"  Max:     {np.max(dice_scores):.4f}\n\n"
        f"Surface Distance (mm):\n"
        f"  Mean:    {np.mean(valid_sd):.2f}\n"
        f"  Median:  {median_sd:.2f}\n"
        f"  Std:     {std_sd:.2f}\n\n"
        f"Volume Error:\n"
        f"  Mean Abs Error: {mean_vol_err:.2f} cm3\n"
    )

    ax4.text(0.05, 0.95, summary_text, transform=ax4.transAxes, fontsize=11,
             verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='#ecf0f1', alpha=0.9))

    dashboard_title = 'PINN Glioma Growth Model - Evaluation Results'
    if title_suffix:
        dashboard_title += f' ({title_suffix})'
    fig.suptitle(dashboard_title, fontsize=16, fontweight='bold', y=0.98)

    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        path = os.path.join(save_dir, filename)
        plt.savefig(path, dpi=150, bbox_inches='tight')
        print(f"Saved dashboard: {path}")

    plt.close()


# =============================================================================
# Pipeline: evaluate + visualize a model set
# =============================================================================

def run_pipeline(models, loader_fn, label, results_subdir, dataset_base,
                 threshold=0.15, device='cpu'):
    """Run evaluation and visualization for one set of models."""
    save_dir = os.path.join(RESULTS_DIR, results_subdir)

    print(f"\n{'='*70}")
    print(f"  {label}  ({len(models)} patients)")
    print(f"{'='*70}")

    all_metrics, predictions = evaluate_models(
        models, loader_fn, dataset_base, threshold=threshold, device=device
    )

    # Per-patient slice figures
    print(f"\nGenerating per-patient visualizations for {label}...")
    patient_dir = os.path.join(save_dir, "patients")
    for metrics in all_metrics:
        pid = metrics['patient_id']
        if pid in predictions:
            pred_density, gt_density = predictions[pid]
            visualize_patient_comparison(
                pred_density, gt_density, pid, metrics,
                threshold=threshold, save_dir=patient_dir
            )

    # Dashboard
    print(f"\nGenerating metrics dashboard for {label}...")
    visualize_metrics_dashboard(
        all_metrics, title_suffix=label, save_dir=save_dir,
        filename="metrics_dashboard.png"
    )

    # Summary table
    print(f"\n{'='*70}")
    print(f"{'Patient':<14} {'Dice':<10} {'Surf Dist (mm)':<18} "
          f"{'Pred Vol (cm3)':<16} {'GT Vol (cm3)'}")
    print("-" * 70)
    for m in all_metrics:
        print(f"{m['patient_id']:<14} {m['dice']:<10.4f} "
              f"{m['surface_distance_mm']:<18.2f} "
              f"{m['pred_volume_mm3']/1000:<16.2f} "
              f"{m['gt_volume_mm3']/1000:.2f}")
    print("=" * 70)

    return all_metrics, predictions


# =============================================================================
# Main Execution
# =============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate and visualize PINN models.")
    parser.add_argument(
        "--source", choices=["baseline", "optimized", "both"], default="both",
        help="Which model set to run: baseline, optimized, or both (default: both)"
    )
    args = parser.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # --- Baseline models (models/) ---
    if args.source in ("baseline", "both"):
        baseline_models = discover_baseline_models(BASELINE_MODELS_DIR)
        if baseline_models:
            run_pipeline(
                baseline_models,
                loader_fn=lambda path, device: load_baseline_model(path, device),
                label="Baseline",
                results_subdir="baseline",
                dataset_base=DATASET_BASE,
                threshold=THRESHOLD,
                device=device,
            )
        else:
            print(f"No baseline models found in {BASELINE_MODELS_DIR}")

    # --- Optimized models (optimized_models/) ---
    if args.source in ("optimized", "both"):
        optimized_models = discover_optimized_models(OPTIMIZED_MODELS_DIR)
        if optimized_models:
            run_pipeline(
                optimized_models,
                loader_fn=lambda info, device: load_optimized_model(info, device),
                label="Optimized",
                results_subdir="optimized",
                dataset_base=DATASET_BASE,
                threshold=THRESHOLD,
                device=device,
            )
        else:
            print(f"No optimized models found in {OPTIMIZED_MODELS_DIR}")

    print(f"\nAll results saved to: {RESULTS_DIR}")
