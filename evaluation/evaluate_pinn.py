"""
Evaluation metrics for PINN-based glioma tumor growth modeling using MONAI.

Metrics implemented:
- Dice Similarity Coefficient (DiceMetric)
- Normalized Surface Distance (SurfaceDistanceMetric)

These metrics compare predicted tumor density against ground truth
segmentations at specific timepoints.
"""

import numpy as np
import torch
import SimpleITK as sitk
import os

# MONAI metrics
from monai.metrics import DiceMetric, SurfaceDistanceMetric

from architectures.pinn_model import GliomaPINN, FisherKolmogorovPINN
# from training.train_pinn import load_checkpoint
from data_analysis.dataset_preparation import (
    load_patient_data, 
    segmentation_to_density,
    POSTOP_TIME_DAYS
)


# =============================================================================
# Helper Functions
# =============================================================================

def density_to_binary(density, threshold=0.15):
    """
    Convert continuous density to binary tumor mask.
    
    Args:
        density: Density values in [0, 1]
        threshold: Density threshold for tumor classification
                   (default 0.15 to capture edema region)
    
    Returns:
        Binary mask
    """
    return (density > threshold).astype(np.uint8)


def prepare_for_monai(pred_binary, gt_binary):
    """
    Prepare binary masks for MONAI metrics.
    
    MONAI expects tensors with shape (batch, channels, spatial_dims...)
    
    Args:
        pred_binary: Binary prediction mask (numpy array)
        gt_binary: Binary ground truth mask (numpy array)
    
    Returns:
        pred_tensor, gt_tensor: Tensors with shape (1, 1, D, H, W)
    """
    # Add batch and channel dimensions
    pred_tensor = torch.from_numpy(pred_binary).unsqueeze(0).unsqueeze(0).float()
    gt_tensor = torch.from_numpy(gt_binary).unsqueeze(0).unsqueeze(0).float()
    
    return pred_tensor, gt_tensor


# =============================================================================
# PINN Evaluation Functions
# =============================================================================

def predict_volume(pinn, scan_shape, spacing, origin, time_value, device='cpu', batch_size=50000):
    """
    Generate full 3D volume prediction from PINN at a specific time.
    
    Args:
        pinn: Trained PINN model
        scan_shape: Shape of output volume (D, H, W)
        spacing: Physical spacing (z, y, x)
        origin: Physical origin (z, y, x)
        time_value: Time point to predict
        device: Computation device
        batch_size: Points per batch for memory efficiency
    
    Returns:
        3D numpy array of predicted density
    """
    d, h, w = scan_shape
    
    # Create coordinate grid
    z_coords, y_coords, x_coords = np.meshgrid(
        np.arange(d), np.arange(h), np.arange(w), indexing='ij'
    )
    
    # Convert to physical coordinates
    z_phys = z_coords * spacing[0] + origin[0]
    y_phys = y_coords * spacing[1] + origin[1]
    x_phys = x_coords * spacing[2] + origin[2]
    
    # Flatten and create input tensor
    coords = np.stack([
        x_phys.flatten(),
        y_phys.flatten(),
        z_phys.flatten(),
        np.full(x_phys.size, time_value)
    ], axis=1).astype(np.float32)
    
    # Predict in batches
    pinn.model.eval()
    predictions = []
    
    with torch.no_grad():
        for i in range(0, len(coords), batch_size):
            batch = torch.tensor(coords[i:i+batch_size], device=device)
            pred = pinn.model(batch)
            predictions.append(pred.cpu().numpy())
    
    # Reshape to volume
    pred_flat = np.concatenate(predictions).flatten()
    pred_volume = pred_flat.reshape(scan_shape)
    
    return pred_volume


def evaluate_timepoint(pinn, patient_id, dataset_base, time_idx, time_days, 
                       threshold=0.15, device='cpu'):
    """
    Evaluate PINN predictions against ground truth at a specific timepoint.
    
    Uses MONAI metrics:
    - DiceMetric for Dice Similarity Coefficient
    - SurfaceDistanceMetric for Normalized Surface Distance
    
    Args:
        pinn: Trained PINN model
        patient_id: Patient ID string
        dataset_base: Base path to dataset
        time_idx: Index of timepoint to evaluate (0 or 1 for post-op data)
        time_days: List of time values
        threshold: Density threshold for binary conversion
        device: Computation device
    
    Returns:
        Dictionary with evaluation metrics
    """
    # Load patient data
    patient_data = load_patient_data(patient_id, dataset_base, time_days, include_preop=False)
    tp_data = patient_data['timepoints'][time_idx]
    
    # Load ground truth
    mask = sitk.ReadImage(tp_data['mask_path'])
    mask_array = sitk.GetArrayFromImage(mask)
    gt_density = segmentation_to_density(mask_array)
    gt_binary = density_to_binary(gt_density, threshold)
    
    # Get scan metadata
    scan = sitk.ReadImage(tp_data['scan_path'])
    spacing = np.array(scan.GetSpacing())[::-1]  # (z, y, x)
    origin = np.array(scan.GetOrigin())[::-1]
    
    # Generate prediction
    time_value = tp_data['time']
    pred_density = predict_volume(
        pinn, mask_array.shape, spacing, origin, time_value, device
    )
    pred_binary = density_to_binary(pred_density, threshold)
    
    # Prepare tensors for MONAI
    pred_tensor, gt_tensor = prepare_for_monai(pred_binary, gt_binary)
    
    # Initialize MONAI metrics
    dice_metric = DiceMetric(include_background=False, reduction="mean")
    nsd_metric = SurfaceDistanceMetric(
        include_background=False, 
        symmetric=True,
        distance_metric="euclidean"
    )
    
    # Compute Dice
    dice_metric(pred_tensor, gt_tensor)
    dice_value = dice_metric.aggregate().item()
    dice_metric.reset()
    
    # Compute NSD (Surface Distance)
    # Note: SurfaceDistanceMetric returns average surface distance
    # We need to handle empty masks
    if pred_binary.sum() > 0 and gt_binary.sum() > 0:
        nsd_metric(pred_tensor, gt_tensor)
        nsd_value = nsd_metric.aggregate().item()
        nsd_metric.reset()
    else:
        nsd_value = float('inf') if pred_binary.sum() != gt_binary.sum() else 0.0
    
    # Compute volumes
    voxel_volume = np.prod(spacing)
    pred_volume_mm3 = np.sum(pred_binary) * voxel_volume
    gt_volume_mm3 = np.sum(gt_binary) * voxel_volume
    
    metrics = {
        'patient_id': patient_id,
        'time_idx': time_idx,
        'time_days': time_value,
        'threshold': threshold,
        'dice': dice_value,
        'surface_distance': nsd_value,  # Average symmetric surface distance in voxels
        'surface_distance_mm': nsd_value * spacing.mean(),  # Approximate in mm
        'pred_volume_mm3': pred_volume_mm3,
        'gt_volume_mm3': gt_volume_mm3,
    }
    
    return metrics, pred_density, gt_density


def evaluate_patient(pinn, patient_id, dataset_base, time_days=None,
                     threshold=0.15, device='cpu', eval_final_only=True):
    """
    Evaluate PINN on timepoints for a patient.
    
    Args:
        pinn: Trained PINN model
        patient_id: Patient ID string
        dataset_base: Base path to dataset
        time_days: List of time values (defaults to POSTOP_TIME_DAYS)
        threshold: Density threshold for binary conversion
        device: Computation device
        eval_final_only: If True, only evaluate the final timepoint
    
    Returns:
        List of metric dictionaries for evaluated timepoints
    """
    if time_days is None:
        time_days = list(POSTOP_TIME_DAYS)
    
    all_metrics = []
    
    # Determine which timepoints to evaluate
    if eval_final_only:
        timepoint_indices = [len(time_days) - 1]  # Only final timepoint
    else:
        timepoint_indices = range(len(time_days))  # All timepoints
    
    for time_idx in timepoint_indices:
        print(f"  Evaluating t={time_days[time_idx]} days...")
        metrics, _, _ = evaluate_timepoint(
            pinn, patient_id, dataset_base, time_idx, time_days,
            threshold, device
        )
        all_metrics.append(metrics)
        
        print(f"    Dice: {metrics['dice']:.4f}")
        print(f"    Surface Distance: {metrics['surface_distance_mm']:.2f} mm")
        print(f"    Pred Volume: {metrics['pred_volume_mm3']/1000:.2f} cm³")
        print(f"    GT Volume: {metrics['gt_volume_mm3']/1000:.2f} cm³")
    
    return all_metrics


def print_evaluation_summary(all_metrics):
    """Print formatted evaluation summary."""
    print("\n" + "="*70)
    print("EVALUATION SUMMARY (MONAI Metrics)")
    print("="*70)
    print(f"{'Patient':<12} {'Time':<10} {'Dice':<10} {'Surf Dist (mm)':<15} {'Volume (cm³)':<12}")
    print("-"*70)
    
    for m in all_metrics:
        vol_diff = (m['pred_volume_mm3'] - m['gt_volume_mm3']) / 1000
        print(f"{m['patient_id']:<12} t={m['time_days']:<6} "
              f"{m['dice']:.4f}     {m['surface_distance_mm']:.2f}            "
              f"{m['pred_volume_mm3']/1000:.2f} (Δ{vol_diff:+.2f})")
    
    # Compute averages
    avg_dice = np.mean([m['dice'] for m in all_metrics])
    avg_sd = np.mean([m['surface_distance_mm'] for m in all_metrics 
                      if m['surface_distance_mm'] != float('inf')])
    
    print("-"*70)
    print(f"{'AVERAGE':<12} {'':<10} {avg_dice:.4f}     {avg_sd:.2f}")
    print("="*70)
    
    return {'avg_dice': avg_dice, 'avg_surface_distance_mm': avg_sd}


# =============================================================================
# Main Execution
# =============================================================================

if __name__ == "__main__":
    # Configuration
    DATASET_BASE = "./RHUH-GBM/PKG - RHUH-GBM-nii-v1/RHUH-GBM_nii_v1"
    CHECKPOINT_PATH = "./checkpoints/model_v1.pt"
    PATIENT_IDS = ["RHUH-0001"]
    TIME_DAYS = list(POSTOP_TIME_DAYS)
    
    # Evaluation parameters
    THRESHOLD = 0.15  # Density threshold for tumor detection
    
    print("="*70)
    print("PINN Evaluation (MONAI Metrics)")
    print("="*70)
    
    # Check if checkpoint exists
    if not os.path.exists(CHECKPOINT_PATH):
        print(f"Error: Checkpoint not found at {CHECKPOINT_PATH}")
        print("Please train the model first using train_pinn.py")
        exit(1)
    
    # Load trained model
    print(f"\nLoading model from {CHECKPOINT_PATH}...")
    # pinn = load_checkpoint(CHECKPOINT_PATH)
    
    # print(f"\nEvaluation Settings:")
    # print(f"  Density threshold: {THRESHOLD}")
    # print(f"  Time points: {TIME_DAYS} days")
    # print(f"  Evaluating: Final timepoint only (t={TIME_DAYS[-1]} days)")
    
    # # Evaluate each patient
    # all_metrics = []
    
    # for patient_id in PATIENT_IDS:
    #     print(f"\nEvaluating {patient_id}...")
    #     patient_metrics = evaluate_patient(
    #         pinn, patient_id, DATASET_BASE, TIME_DAYS,
    #         threshold=THRESHOLD, eval_final_only=True
    #     )
    #     all_metrics.extend(patient_metrics)
    
    # # Print summary
    # summary = print_evaluation_summary(all_metrics)
