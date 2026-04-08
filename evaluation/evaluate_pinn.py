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
