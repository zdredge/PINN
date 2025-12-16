"""
Dataset preparation module for PINN-based glioma tumor growth modeling.

This module loads the registered MRI scans and segmentation masks,
extracts spatial coordinates and maps tumor regions to cell density values,
preparing the data for Physics-Informed Neural Network training.

For visualization functions, see visualize_dataset.py
"""

import numpy as np
import SimpleITK as sitk
import torch
from torch.utils.data import Dataset, DataLoader
import os


# =============================================================================
# CONSTANTS - Shared configuration for data preparation and visualization
# =============================================================================

# Time point labels for clinical context TODO: update on per patient basis
TIME_POINT_LABELS = {
    0: "Pre-operative",
    30: "Post-operative (after surgery)",
    90: "Follow-up (recurrence)"
}

# Default time points (days since baseline)
DEFAULT_TIME_DAYS = (0, 30, 90)  # Tuple to avoid mutable default argument issues TODO: update per patient

# RHUH-GBM segmentation labels
SEGMENTATION_LABELS = {
    0: "background",
    1: "necrotic_core",
    2: "edema",
    3: "enhancing_tumor"
}

# Mapping from segmentation labels to cell density values
# Higher density = more aggressive tumor cells
DENSITY_MAPPING = {
    0: 0.0,   # Background/healthy tissue
    1: 0.8,   # Necrotic core (dead cells, but surrounded by tumor)
    2: 0.3,   # Edema (infiltrating cells, lower density)
    3: 1.0,   # Enhancing tumor (highest cell density)
}


def get_time_label(time_value):
    """Get clinical annotation for a time point."""
    return TIME_POINT_LABELS.get(time_value, f"t={time_value} days")


def segmentation_to_density(mask_array):
    """
    Convert segmentation labels to continuous cell density values.
    
    Args:
        mask_array: numpy array with integer segmentation labels
        
    Returns:
        numpy array with float density values
    """
    density = np.zeros_like(mask_array, dtype=np.float32)
    for label, density_value in DENSITY_MAPPING.items():
        if label != 0:  # Skip background for efficiency
            density[mask_array == label] = density_value
    return density


class GliomaPINNDataset(Dataset):
    """
    Dataset for PINN training on glioma growth modeling.
    
    Provides:
    - Spatial coordinates (x, y, z)
    - Temporal coordinates (t)
    - Tumor cell density (u) derived from segmentation
    """
    
    def __init__(self, patient_data_list):
        """
        Args:
            patient_data_list: List of dicts with patient data
        """
        self.coords = []  # (x, y, z, t)
        self.tumor_density = []  # u(x, y, z, t)
        
        for patient_data in patient_data_list:
            self._process_patient(patient_data)
        
        # Stack all data
        self.coords = np.vstack(self.coords).astype(np.float32)
        self.tumor_density = np.concatenate(self.tumor_density).astype(np.float32)
        
        print(f"Dataset created with {len(self.coords)} points")
    
    def _process_patient(self, patient_data):
        """Process a single patient's time series."""
        for tp_data in patient_data['timepoints']:
            coords, density = self._extract_training_points(
                tp_data['scan_path'],
                tp_data['mask_path'],
                tp_data['time'],
                sample_ratio=0.1  # Sample 10% of points to manage memory
            )
            self.coords.append(coords)
            self.tumor_density.append(density)
    
    def _extract_training_points(self, scan_path, mask_path, time_value, sample_ratio=0.1):
        """
        Extract spatial coordinates and tumor density from a scan.
        
        Returns:
            coords: (N, 4) array of (x, y, z, t) coordinates
            density: (N,) array of tumor cell density values
        """
        # Load images
        scan = sitk.ReadImage(scan_path)
        mask = sitk.ReadImage(mask_path)
        
        scan_array = sitk.GetArrayFromImage(scan)  # Shape: (D, H, W)
        mask_array = sitk.GetArrayFromImage(mask)
        
        # Get physical spacing and origin for coordinate computation
        spacing = np.array(scan.GetSpacing())[::-1]  # (z, y, x) order
        origin = np.array(scan.GetOrigin())[::-1]
        
        # Convert segmentation to tumor cell density using centralized mapping
        density = segmentation_to_density(mask_array)
        
        # Create coordinate grid
        d, h, w = scan_array.shape
        z_coords, y_coords, x_coords = np.meshgrid(
            np.arange(d), np.arange(h), np.arange(w), indexing='ij'
        )
        
        # Convert to physical coordinates
        z_phys = z_coords * spacing[0] + origin[0]
        y_phys = y_coords * spacing[1] + origin[1]
        x_phys = x_coords * spacing[2] + origin[2]
        
        # Flatten everything
        x_flat = x_phys.flatten()
        y_flat = y_phys.flatten()
        z_flat = z_phys.flatten()
        density_flat = density.flatten()
        
        # Sample points (focus on tumor region + some healthy tissue)
        tumor_mask = density_flat > 0
        healthy_mask = ~tumor_mask
        
        # Keep all tumor points, sample healthy points
        n_tumor = tumor_mask.sum()
        n_healthy_sample = min(int(n_tumor * 2), int(healthy_mask.sum() * sample_ratio))
        
        tumor_indices = np.where(tumor_mask)[0]
        healthy_indices = np.random.choice(
            np.where(healthy_mask)[0], 
            size=n_healthy_sample, 
            replace=False
        )
        selected_indices = np.concatenate([tumor_indices, healthy_indices])
        
        # Build coordinate array (x, y, z, t)
        coords = np.stack([
            x_flat[selected_indices],
            y_flat[selected_indices],
            z_flat[selected_indices],
            np.full(len(selected_indices), time_value)
        ], axis=1)
        
        selected_density = density_flat[selected_indices]
        
        return coords, selected_density
    
    def __len__(self):
        return len(self.coords)
    
    def __getitem__(self, idx):
        return (
            torch.tensor(self.coords[idx], dtype=torch.float32),
            torch.tensor(self.tumor_density[idx], dtype=torch.float32)
        )


def load_patient_data(patient_id, dataset_base, time_days=None):
    """
    Load registered scans for a patient.
    
    Args:
        patient_id: Patient ID string
        dataset_base: Base path to dataset
        time_days: Sequence of time values (in days) for each time point.
                   Defaults to DEFAULT_TIME_DAYS if None.
    
    Returns:
        dict with patient data structure
    """
    if time_days is None:
        time_days = DEFAULT_TIME_DAYS
    patient_dir = os.path.join(dataset_base, patient_id)
    registered_dir = os.path.join(patient_dir, "registered")
    
    timepoints = []
    
    # Time point 0 (baseline - original location, no registration needed)
    timepoints.append({
        'time': time_days[0],
        'scan_path': os.path.join(patient_dir, "0", f"{patient_id}_0_t1ce.nii.gz"),
        'mask_path': os.path.join(patient_dir, "0", f"{patient_id}_0_segmentations.nii.gz")
    })
    
    # Time point 1 (registered to baseline)
    timepoints.append({
        'time': time_days[1],
        'scan_path': os.path.join(registered_dir, f"{patient_id}_1_t1ce_registered.nii.gz"),
        'mask_path': os.path.join(registered_dir, f"{patient_id}_1_segmentations_registered.nii.gz")
    })
    
    # Time point 2 (registered to baseline)
    timepoints.append({
        'time': time_days[2],
        'scan_path': os.path.join(registered_dir, f"{patient_id}_2_t1ce_registered.nii.gz"),
        'mask_path': os.path.join(registered_dir, f"{patient_id}_2_segmentations_registered.nii.gz")
    })
    
    return {
        'patient_id': patient_id,
        'timepoints': timepoints
    }


def prepare_pinn_data(dataset_base, patient_ids, time_days=None, batch_size=4096):
    """
    Prepare complete dataset for PINN training.
    
    Args:
        dataset_base: Base path to dataset
        patient_ids: List of patient IDs to include
        time_days: Time values for each time point. Defaults to DEFAULT_TIME_DAYS.
        batch_size: Batch size for DataLoader
    
    Returns:
        DataLoader for training
    """
    if time_days is None:
        time_days = DEFAULT_TIME_DAYS
    patient_data_list = []
    
    for pid in patient_ids:
        try:
            data = load_patient_data(pid, dataset_base, time_days)
            # Verify files exist
            all_exist = all(
                os.path.exists(tp['scan_path']) and os.path.exists(tp['mask_path'])
                for tp in data['timepoints']
            )
            if all_exist:
                patient_data_list.append(data)
                print(f"✓ Loaded data for {pid}")
            else:
                print(f"✗ Missing files for {pid}")
        except Exception as e:
            print(f"✗ Error loading {pid}: {e}")
    
    dataset = GliomaPINNDataset(patient_data_list)
    
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=True
    )
    
    return dataloader, dataset


def get_collocation_points(domain_bounds, n_points=10000, device='cpu'):
    """
    Generate collocation points for physics loss computation.
    
    These are random points in the spatial-temporal domain where
    the PDE residual will be evaluated.
    
    Args:
        domain_bounds: dict with 'x', 'y', 'z', 't' bounds as (min, max) tuples
        n_points: Number of collocation points
        device: torch device
    
    Returns:
        Tensor of shape (n_points, 4) with (x, y, z, t) coordinates
    """
    x = torch.rand(n_points) * (domain_bounds['x'][1] - domain_bounds['x'][0]) + domain_bounds['x'][0]
    y = torch.rand(n_points) * (domain_bounds['y'][1] - domain_bounds['y'][0]) + domain_bounds['y'][0]
    z = torch.rand(n_points) * (domain_bounds['z'][1] - domain_bounds['z'][0]) + domain_bounds['z'][0]
    t = torch.rand(n_points) * (domain_bounds['t'][1] - domain_bounds['t'][0]) + domain_bounds['t'][0]
    
    collocation = torch.stack([x, y, z, t], dim=1).to(device)
    collocation.requires_grad_(True)
    
    return collocation


# --- Main execution example ---
if __name__ == "__main__":
    from visualize_dataset import (
        visualize_dataset, visualize_single_timepoint, 
        visualize_scan_vs_density, print_dataset_summary,
        generate_all_visualizations
    )
    
    DATASET_BASE = "./RHUH-GBM/PKG - RHUH-GBM-nii-v1/RHUH-GBM_nii_v1"
    PATIENT_IDS = ["RHUH-0001", "RHUH-0002", "RHUH-0003"]
    
    # Time points in clinical trajectory:
    # - t=0: Pre-operative scan (tumor before surgery)
    # - t=30: Post-operative scan (after surgical resection, minimal residual)
    # - t=90: Follow-up scan (potential recurrence/progression)
    TIME_DAYS = [0, 30, 90]
    
    print("Preparing PINN training data...")
    
    # Process each patient individually for visualization
    for pid in PATIENT_IDS:
        print(f"\n{'='*60}")
        print(f"Processing {pid}")
        print('='*60)
        
        try:
            data = load_patient_data(pid, DATASET_BASE, TIME_DAYS)
            
            # Check if all files exist
            all_exist = all(
                os.path.exists(tp['scan_path']) and os.path.exists(tp['mask_path'])
                for tp in data['timepoints']
            )
            
            if not all_exist:
                print(f"✗ Missing files for {pid}, skipping...")
                continue
            
            # Create dataset for this patient only
            patient_dataset = GliomaPINNDataset([data])
            
            # Generate all visualizations for this patient
            generate_all_visualizations(pid, DATASET_BASE, patient_dataset, TIME_DAYS)
            
        except Exception as e:
            print(f"✗ Error processing {pid}: {e}")