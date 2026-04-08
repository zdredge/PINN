"""
Visualization of PINN Model Results.

This module provides visualization tools for:
- Predicted vs Actual tumor density comparisons
- Evaluation metrics visualization (Dice, Surface Distance)
- Training loss curves
- Volume comparison charts
"""

import numpy as np
import matplotlib.pyplot as plt
import torch
import os

from architectures.pinn_model import GliomaPINN, FisherKolmogorovPINN
from training.train_pinn import load_checkpoint
from evaluation.evaluate_pinn import (
    evaluate_timepoint,
    density_to_binary,
    POSTOP_TIME_DAYS
)
from data_analysis.dataset_preparation import load_patient_data_postop


# =============================================================================
# Slice Visualization Functions
# =============================================================================

def visualize_prediction_slices(pred_density, gt_density, patient_id, time_days,
                                slice_indices=None, threshold=0.15, save_path=None):
    """
    Visualize predicted vs ground truth tumor density as 2D slices.
    
    Args:
        pred_density: 3D predicted density array
        gt_density: 3D ground truth density array
        patient_id: Patient ID for title
        time_days: Time point in days
        slice_indices: List of slice indices to show (default: auto-select)
        threshold: Threshold for binary overlay
        save_path: Path to save figure (optional)
    """
    # Auto-select slices with tumor if not specified
    if slice_indices is None:
        # Find slices with highest tumor content
        tumor_content = np.sum(gt_density > threshold, axis=(1, 2))
        top_slices = np.argsort(tumor_content)[-3:][::-1]  # Top 3 slices
        slice_indices = sorted(top_slices)
    
    n_slices = len(slice_indices)
    fig, axes = plt.subplots(n_slices, 4, figsize=(16, 4 * n_slices))
    
    if n_slices == 1:
        axes = axes.reshape(1, -1)
    
    for i, slice_idx in enumerate(slice_indices):
        pred_slice = pred_density[slice_idx]
        gt_slice = gt_density[slice_idx]
        
        # Density maps
        im1 = axes[i, 0].imshow(gt_slice, cmap='hot', vmin=0, vmax=1)
        axes[i, 0].set_title(f'Ground Truth (Slice {slice_idx})')
        axes[i, 0].axis('off')
        plt.colorbar(im1, ax=axes[i, 0], fraction=0.046)
        
        im2 = axes[i, 1].imshow(pred_slice, cmap='hot', vmin=0, vmax=1)
        axes[i, 1].set_title(f'Predicted (Slice {slice_idx})')
        axes[i, 1].axis('off')
        plt.colorbar(im2, ax=axes[i, 1], fraction=0.046)
        
        # Difference map
        diff = pred_slice - gt_slice
        im3 = axes[i, 2].imshow(diff, cmap='RdBu_r', vmin=-1, vmax=1)
        axes[i, 2].set_title('Difference (Pred - GT)')
        axes[i, 2].axis('off')
        plt.colorbar(im3, ax=axes[i, 2], fraction=0.046)
        
        # Binary overlay comparison
        pred_binary = (pred_slice > threshold).astype(float)
        gt_binary = (gt_slice > threshold).astype(float)
        
        # Create RGB overlay: Green=TP, Red=FP, Blue=FN
        overlay = np.zeros((*pred_slice.shape, 3))
        tp = pred_binary * gt_binary  # True positive
        fp = pred_binary * (1 - gt_binary)  # False positive
        fn = (1 - pred_binary) * gt_binary  # False negative
        
        overlay[:, :, 0] = fp  # Red = False Positive
        overlay[:, :, 1] = tp  # Green = True Positive
        overlay[:, :, 2] = fn  # Blue = False Negative
        
        axes[i, 3].imshow(overlay)
        axes[i, 3].set_title('Overlap (G=TP, R=FP, B=FN)')
        axes[i, 3].axis('off')
    
    plt.suptitle(f'{patient_id} - t={time_days} days', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")
    
    plt.show()


def visualize_3d_projection(pred_density, gt_density, patient_id, time_days,
                            threshold=0.15, save_path=None):
    """
    Visualize maximum intensity projections along each axis.
    
    Args:
        pred_density: 3D predicted density array
        gt_density: 3D ground truth density array
        patient_id: Patient ID for title
        time_days: Time point in days
        threshold: Threshold for binary mask
        save_path: Path to save figure (optional)
    """
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    projections = ['Axial (Z)', 'Coronal (Y)', 'Sagittal (X)']
    
    for i, (axis, proj_name) in enumerate(zip([0, 1, 2], projections)):
        # Maximum intensity projection
        gt_mip = np.max(gt_density, axis=axis)
        pred_mip = np.max(pred_density, axis=axis)
        
        axes[0, i].imshow(gt_mip, cmap='hot', vmin=0, vmax=1)
        axes[0, i].set_title(f'GT - {proj_name}')
        axes[0, i].axis('off')
        
        axes[1, i].imshow(pred_mip, cmap='hot', vmin=0, vmax=1)
        axes[1, i].set_title(f'Predicted - {proj_name}')
        axes[1, i].axis('off')
    
    plt.suptitle(f'{patient_id} - Maximum Intensity Projections (t={time_days} days)', 
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")
    
    plt.show()


# =============================================================================
# Metrics Visualization Functions
# =============================================================================

def visualize_metrics(all_metrics, save_path=None):
    """
    Create bar charts for evaluation metrics across patients.
    
    Args:
        all_metrics: List of metric dictionaries from evaluate_patient
        save_path: Path to save figure (optional)
    """
    patients = [m['patient_id'] for m in all_metrics]
    dice_scores = [m['dice'] for m in all_metrics]
    surf_dist = [m['surface_distance_mm'] for m in all_metrics]
    pred_volumes = [m['pred_volume_mm3'] / 1000 for m in all_metrics]  # Convert to cm³
    gt_volumes = [m['gt_volume_mm3'] / 1000 for m in all_metrics]
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Dice Score Bar Chart
    colors_dice = ['green' if d > 0.7 else 'orange' if d > 0.5 else 'red' for d in dice_scores]
    bars1 = axes[0].bar(patients, dice_scores, color=colors_dice, edgecolor='black')
    axes[0].axhline(y=np.mean(dice_scores), color='blue', linestyle='--', 
                    label=f'Mean: {np.mean(dice_scores):.3f}')
    axes[0].set_ylabel('Dice Score')
    axes[0].set_xlabel('Patient')
    axes[0].set_title('Dice Similarity Coefficient')
    axes[0].set_ylim(0, 1)
    axes[0].legend()
    axes[0].tick_params(axis='x', rotation=45)
    
    # Add value labels on bars
    for bar, val in zip(bars1, dice_scores):
        axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02, 
                     f'{val:.3f}', ha='center', va='bottom', fontsize=9)
    
    # Surface Distance Bar Chart
    valid_surf_dist = [s for s in surf_dist if s != float('inf')]
    if valid_surf_dist:
        colors_sd = ['green' if s < 5 else 'orange' if s < 10 else 'red' for s in surf_dist]
        bars2 = axes[1].bar(patients, surf_dist, color=colors_sd, edgecolor='black')
        axes[1].axhline(y=np.mean(valid_surf_dist), color='blue', linestyle='--',
                        label=f'Mean: {np.mean(valid_surf_dist):.2f} mm')
        axes[1].set_ylabel('Surface Distance (mm)')
        axes[1].set_xlabel('Patient')
        axes[1].set_title('Average Surface Distance')
        axes[1].legend()
        axes[1].tick_params(axis='x', rotation=45)
        
        for bar, val in zip(bars2, surf_dist):
            axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2,
                         f'{val:.1f}', ha='center', va='bottom', fontsize=9)
    
    # Volume Comparison
    x = np.arange(len(patients))
    width = 0.35
    bars3 = axes[2].bar(x - width/2, gt_volumes, width, label='Ground Truth', 
                        color='steelblue', edgecolor='black')
    bars4 = axes[2].bar(x + width/2, pred_volumes, width, label='Predicted',
                        color='coral', edgecolor='black')
    axes[2].set_ylabel('Volume (cm³)')
    axes[2].set_xlabel('Patient')
    axes[2].set_title('Tumor Volume Comparison')
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(patients, rotation=45)
    axes[2].legend()
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")
    
    plt.show()


def visualize_scatter_comparison(all_metrics, save_path=None):
    """
    Create scatter plots comparing predicted vs actual values.
    
    Args:
        all_metrics: List of metric dictionaries
        save_path: Path to save figure (optional)
    """
    pred_volumes = np.array([m['pred_volume_mm3'] / 1000 for m in all_metrics])
    gt_volumes = np.array([m['gt_volume_mm3'] / 1000 for m in all_metrics])
    dice_scores = np.array([m['dice'] for m in all_metrics])
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Volume scatter plot
    max_vol = max(pred_volumes.max(), gt_volumes.max()) * 1.1
    axes[0].scatter(gt_volumes, pred_volumes, c=dice_scores, cmap='RdYlGn', 
                    s=100, edgecolor='black', vmin=0, vmax=1)
    axes[0].plot([0, max_vol], [0, max_vol], 'k--', label='Perfect Prediction')
    axes[0].set_xlabel('Ground Truth Volume (cm³)')
    axes[0].set_ylabel('Predicted Volume (cm³)')
    axes[0].set_title('Predicted vs Actual Tumor Volume')
    axes[0].set_xlim(0, max_vol)
    axes[0].set_ylim(0, max_vol)
    axes[0].legend()
    axes[0].set_aspect('equal')
    
    # Add colorbar for Dice scores
    sm = plt.cm.ScalarMappable(cmap='RdYlGn', norm=plt.Normalize(0, 1))
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=axes[0])
    cbar.set_label('Dice Score')
    
    # Add patient labels
    for i, m in enumerate(all_metrics):
        axes[0].annotate(m['patient_id'], (gt_volumes[i], pred_volumes[i]),
                         textcoords="offset points", xytext=(5, 5), fontsize=8)
    
    # Volume error vs Dice
    volume_errors = np.abs(pred_volumes - gt_volumes)
    axes[1].scatter(dice_scores, volume_errors, s=100, c='steelblue', edgecolor='black')
    axes[1].set_xlabel('Dice Score')
    axes[1].set_ylabel('Absolute Volume Error (cm³)')
    axes[1].set_title('Volume Error vs Dice Score')
    axes[1].axvline(x=0.5, color='orange', linestyle='--', alpha=0.5)
    axes[1].axvline(x=0.7, color='green', linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")
    
    plt.show()


# =============================================================================
# Training Loss Visualization
# =============================================================================

def visualize_training_loss(pinn, save_path=None):
    """
    Visualize training loss curves from the PINN loss history.
    
    Args:
        pinn: Trained PINN with loss_history
        save_path: Path to save figure (optional)
    """
    history = pinn.loss_history
    
    if not history['total']:
        print("No training history available.")
        return
    
    epochs = range(1, len(history['total']) + 1)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Loss curves
    axes[0].semilogy(epochs, history['total'], 'b-', label='Total Loss', linewidth=2)
    axes[0].semilogy(epochs, history['data'], 'g--', label='Data Loss', linewidth=1.5)
    axes[0].semilogy(epochs, history['physics'], 'r--', label='Physics Loss', linewidth=1.5)
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss (log scale)')
    axes[0].set_title('Training Loss Curves')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Loss components ratio
    data_ratio = np.array(history['data']) / np.array(history['total'])
    physics_ratio = np.array(history['physics']) / np.array(history['total'])
    
    axes[1].fill_between(epochs, 0, data_ratio, alpha=0.5, label='Data Loss Ratio', color='green')
    axes[1].fill_between(epochs, data_ratio, data_ratio + physics_ratio, 
                         alpha=0.5, label='Physics Loss Ratio', color='red')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss Component Ratio')
    axes[1].set_title('Loss Component Breakdown')
    axes[1].legend()
    axes[1].set_ylim(0, 1)
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")
    
    plt.show()


def visualize_learned_parameters(pinn, save_path=None):
    """
    Display the learned Fisher-Kolmogorov parameters.
    
    Args:
        pinn: Trained PINN with learned D and rho
        save_path: Path to save figure (optional)
    """
    D = pinn.D.item()
    rho = pinn.rho.item()
    
    fig, ax = plt.subplots(figsize=(8, 4))
    
    params = ['D (Diffusion)', 'ρ (Proliferation)']
    values = [D, rho]
    colors = ['steelblue', 'coral']
    
    bars = ax.bar(params, values, color=colors, edgecolor='black', width=0.5)
    
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f'{val:.4f}', ha='center', va='bottom', fontsize=12, fontweight='bold')
    
    ax.set_ylabel('Parameter Value')
    ax.set_title('Learned Fisher-Kolmogorov Parameters\n∂u/∂t = D∇²u + ρu(1-u)')
    ax.set_ylim(0, max(values) * 1.2)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")
    
    plt.show()


# =============================================================================
# Summary Dashboard
# =============================================================================

def create_summary_dashboard(pinn, all_metrics, save_path=None):
    """
    Create a comprehensive summary dashboard of model results.
    
    Args:
        pinn: Trained PINN model
        all_metrics: List of evaluation metrics
        save_path: Path to save figure (optional)
    """
    fig = plt.figure(figsize=(16, 12))
    
    # Create grid spec for layout
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
    
    # 1. Learned Parameters (top left)
    ax1 = fig.add_subplot(gs[0, 0])
    D = pinn.D.item()
    rho = pinn.rho.item()
    bars = ax1.bar(['D (Diffusion)', 'ρ (Proliferation)'], [D, rho], 
                   color=['steelblue', 'coral'], edgecolor='black')
    for bar, val in zip(bars, [D, rho]):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                 f'{val:.4f}', ha='center', va='bottom', fontsize=10)
    ax1.set_ylabel('Value')
    ax1.set_title('Learned Parameters')
    
    # 2. Loss curves (top middle and right)
    if pinn.loss_history['total']:
        ax2 = fig.add_subplot(gs[0, 1:])
        epochs = range(1, len(pinn.loss_history['total']) + 1)
        ax2.semilogy(epochs, pinn.loss_history['total'], 'b-', label='Total', linewidth=2)
        ax2.semilogy(epochs, pinn.loss_history['data'], 'g--', label='Data', linewidth=1.5)
        ax2.semilogy(epochs, pinn.loss_history['physics'], 'r--', label='Physics', linewidth=1.5)
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Loss (log)')
        ax2.set_title('Training Loss')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
    
    # 3. Dice scores (middle left)
    ax3 = fig.add_subplot(gs[1, 0])
    patients = [m['patient_id'] for m in all_metrics]
    dice_scores = [m['dice'] for m in all_metrics]
    colors = ['green' if d > 0.7 else 'orange' if d > 0.5 else 'red' for d in dice_scores]
    ax3.bar(patients, dice_scores, color=colors, edgecolor='black')
    ax3.axhline(y=np.mean(dice_scores), color='blue', linestyle='--', 
                label=f'Mean: {np.mean(dice_scores):.3f}')
    ax3.set_ylabel('Dice Score')
    ax3.set_title('Dice Scores by Patient')
    ax3.set_ylim(0, 1)
    ax3.legend(fontsize=8)
    ax3.tick_params(axis='x', rotation=45)
    
    # 4. Surface Distance (middle center)
    ax4 = fig.add_subplot(gs[1, 1])
    surf_dist = [m['surface_distance_mm'] for m in all_metrics]
    valid_sd = [s for s in surf_dist if s != float('inf')]
    if valid_sd:
        ax4.bar(patients, surf_dist, color='purple', edgecolor='black')
        ax4.axhline(y=np.mean(valid_sd), color='blue', linestyle='--',
                    label=f'Mean: {np.mean(valid_sd):.2f} mm')
        ax4.set_ylabel('Surface Distance (mm)')
        ax4.set_title('Surface Distance by Patient')
        ax4.legend(fontsize=8)
        ax4.tick_params(axis='x', rotation=45)
    
    # 5. Volume comparison (middle right)
    ax5 = fig.add_subplot(gs[1, 2])
    pred_volumes = [m['pred_volume_mm3'] / 1000 for m in all_metrics]
    gt_volumes = [m['gt_volume_mm3'] / 1000 for m in all_metrics]
    x = np.arange(len(patients))
    width = 0.35
    ax5.bar(x - width/2, gt_volumes, width, label='GT', color='steelblue')
    ax5.bar(x + width/2, pred_volumes, width, label='Pred', color='coral')
    ax5.set_ylabel('Volume (cm³)')
    ax5.set_title('Volume Comparison')
    ax5.set_xticks(x)
    ax5.set_xticklabels(patients, rotation=45)
    ax5.legend(fontsize=8)
    
    # 6. Predicted vs Actual scatter (bottom left and center)
    ax6 = fig.add_subplot(gs[2, :2])
    pred_v = np.array(pred_volumes)
    gt_v = np.array(gt_volumes)
    max_vol = max(pred_v.max(), gt_v.max()) * 1.1
    scatter = ax6.scatter(gt_v, pred_v, c=dice_scores, cmap='RdYlGn', 
                          s=150, edgecolor='black', vmin=0, vmax=1)
    ax6.plot([0, max_vol], [0, max_vol], 'k--', label='Perfect')
    ax6.set_xlabel('Ground Truth Volume (cm³)')
    ax6.set_ylabel('Predicted Volume (cm³)')
    ax6.set_title('Predicted vs Actual Tumor Volume')
    ax6.legend()
    ax6.set_aspect('equal')
    plt.colorbar(scatter, ax=ax6, label='Dice Score')
    
    # 7. Summary statistics (bottom right)
    ax7 = fig.add_subplot(gs[2, 2])
    ax7.axis('off')
    
    avg_dice = np.mean(dice_scores)
    avg_sd = np.mean(valid_sd) if valid_sd else float('nan')
    avg_vol_error = np.mean(np.abs(np.array(pred_volumes) - np.array(gt_volumes)))
    
    summary_text = (
        f"EVALUATION SUMMARY\n"
        f"{'='*30}\n\n"
        f"Patients Evaluated: {len(all_metrics)}\n\n"
        f"Mean Dice Score: {avg_dice:.4f}\n"
        f"Mean Surface Dist: {avg_sd:.2f} mm\n"
        f"Mean Volume Error: {avg_vol_error:.2f} cm³\n\n"
        f"Learned Parameters:\n"
        f"  D (Diffusion): {D:.4f}\n"
        f"  ρ (Proliferation): {rho:.4f}\n"
    )
    
    ax7.text(0.1, 0.9, summary_text, transform=ax7.transAxes, fontsize=11,
             verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.8))
    
    plt.suptitle('PINN Glioma Growth Model - Results Summary', fontsize=16, fontweight='bold')
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")
    
    plt.show()


# =============================================================================
# Main Execution
# =============================================================================

if __name__ == "__main__":
    # Configuration
    DATASET_BASE = "./RHUH-GBM/PKG - RHUH-GBM-nii-v1/RHUH-GBM_nii_v1"
    CHECKPOINT_PATH = "./checkpoints/model_v1.pt"
    PATIENT_IDS = ["RHUH-0001"]
    TIME_DAYS = list(POSTOP_TIME_DAYS)
    THRESHOLD = 0.15
    SAVE_DIR = "./results"
    
    # Create results directory
    os.makedirs(SAVE_DIR, exist_ok=True)
    
    print("="*70)
    print("PINN Results Visualization")
    print("="*70)
    
    # Check if checkpoint exists
    if not os.path.exists(CHECKPOINT_PATH):
        print(f"Error: Checkpoint not found at {CHECKPOINT_PATH}")
        exit(1)
    
    # Load trained model
    print(f"\nLoading model from {CHECKPOINT_PATH}...")
    pinn = load_checkpoint(CHECKPOINT_PATH)
    
    # Collect metrics and predictions for all patients
    all_metrics = []
    
    for patient_id in PATIENT_IDS:
        print(f"\nEvaluating {patient_id}...")
        
        # Evaluate final timepoint
        time_idx = len(TIME_DAYS) - 1
        metrics, pred_density, gt_density = evaluate_timepoint(
            pinn, patient_id, DATASET_BASE, time_idx, TIME_DAYS,
            threshold=THRESHOLD
        )
        all_metrics.append(metrics)
        
        print(f"  Dice: {metrics['dice']:.4f}")
        print(f"  Surface Distance: {metrics['surface_distance_mm']:.2f} mm")
        
        # Visualize slices for this patient
        print(f"\nGenerating slice visualizations for {patient_id}...")
        visualize_prediction_slices(
            pred_density, gt_density, patient_id, TIME_DAYS[time_idx],
            threshold=THRESHOLD,
            save_path=os.path.join(SAVE_DIR, f"{patient_id}_slices.png")
        )
        
        # 3D projections
        visualize_3d_projection(
            pred_density, gt_density, patient_id, TIME_DAYS[time_idx],
            threshold=THRESHOLD,
            save_path=os.path.join(SAVE_DIR, f"{patient_id}_projections.png")
        )
    
    # Overall metrics visualization
    print("\nGenerating metrics visualizations...")
    visualize_metrics(all_metrics, save_path=os.path.join(SAVE_DIR, "metrics_comparison.png"))
    visualize_scatter_comparison(all_metrics, save_path=os.path.join(SAVE_DIR, "scatter_comparison.png"))
    
    # Training loss visualization
    print("\nGenerating training loss curves...")
    visualize_training_loss(pinn, save_path=os.path.join(SAVE_DIR, "training_loss.png"))
    
    # Learned parameters
    visualize_learned_parameters(pinn, save_path=os.path.join(SAVE_DIR, "learned_parameters.png"))
    
    # Summary dashboard
    print("\nGenerating summary dashboard...")
    create_summary_dashboard(pinn, all_metrics, save_path=os.path.join(SAVE_DIR, "summary_dashboard.png"))
    
    print("\n" + "="*70)
    print(f"All visualizations saved to: {SAVE_DIR}")
    print("="*70)
