"""
Dataset preparation module for PINN-based glioma tumor growth modeling.

This module loads the registered MRI scans and segmentation masks,
extracts spatial coordinates and maps tumor regions to cell density values,
preparing the data for Physics-Informed Neural Network training.

For visualization functions, see visualize_dataset.py
"""

import numpy as np
import pandas as pd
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

# Default time points (days since baseline) - includes pre-op
DEFAULT_TIME_DAYS = (0, 30, 90)  # TODO: update per patient

# Post-operative time points (days since surgery) - for recurrence modeling
# Uses post-op scan as t=0, follow-up as t=60
# TODO: update per patient
POSTOP_TIME_DAYS = (0, 60)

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


# =============================================================================
# Clinical Data Helpers
# =============================================================================

# Path to clinical data CSV
CLINICAL_DATA_CSV = "./RHUH-GBM/clinical_data_TCIA_RHUH-GBM.csv"

# Post-op scan is within 72 hours of surgery
# We assume midpoint: 36 hours = 1.5 days, rounded to 1 day for simplicity
POSTOP_SCAN_DELAY_DAYS = 1


def get_patient_clinical_data(patient_id, csv_path=None):
    """
    Get clinical data for a patient from the CSV.
    
    Args:
        patient_id: Patient ID string (e.g., "RHUH-0001")
        csv_path: Path to clinical data CSV (defaults to CLINICAL_DATA_CSV)
        
    Returns:
        dict with keys:
            - 'pfs': Progression Free Survival in days (from earliest imaging)
            - 'days_to_surgery': Days from earliest imaging to surgery
            
    Raises:
        ValueError: If patient not found in CSV
    """
    if csv_path is None:
        csv_path = CLINICAL_DATA_CSV
    
    df = pd.read_csv(csv_path)
    
    # Find patient row
    patient_row = df[df['Patient ID'] == patient_id]
    
    if len(patient_row) == 0:
        raise ValueError(f"Patient {patient_id} not found in clinical data CSV")
    
    pfs = patient_row['Progression free survival [PFS] (days)'].values[0]
    days_to_surgery = patient_row['Days from earliest imaging to surgery '].values[0]
    
    return {
        'pfs': int(pfs),
        'days_to_surgery': int(days_to_surgery)
    }


def get_patient_pfs(patient_id, csv_path=None):
    """
    Get the Progression Free Survival (PFS) in days for a patient.
    
    Note: PFS is measured from earliest imaging/diagnosis, not from surgery.
    
    Args:
        patient_id: Patient ID string (e.g., "RHUH-0001")
        csv_path: Path to clinical data CSV (defaults to CLINICAL_DATA_CSV)
        
    Returns:
        int: PFS in days (from earliest imaging)
    """
    return get_patient_clinical_data(patient_id, csv_path)['pfs']


def get_postop_time_days(patient_id, csv_path=None, postop_delay=POSTOP_SCAN_DELAY_DAYS):
    """
    Calculate the time points (in days) for post-operative modeling.
    
    For recurrence modeling, we use:
    - t=0: Post-operative scan (baseline after surgery)
    - t=recurrence_delta: Recurrence/follow-up scan
    
    Timeline:
    - Day 0: Earliest imaging/diagnosis
    - Day D: Surgery (D = "Days from earliest imaging to surgery")
    - Day D+1: Post-op scan (~1 day after surgery, within 72 hours)
    - Day PFS: Recurrence detected
    
    The time delta between post-op scan and recurrence is:
        recurrence_delta = PFS - (D + postop_delay)
    
    Args:
        patient_id: Patient ID string (e.g., "RHUH-0001")
        csv_path: Path to clinical data CSV
        postop_delay: Days between surgery and post-op scan (default: 1)
        
    Returns:
        tuple: (t_postop, t_recurrence) in days, e.g., (0, 647)
        
    Example:
        For RHUH-0001 with PFS=649 days, days_to_surgery=1:
        - Surgery at day 1 from diagnosis
        - Post-op scan at day 2 (1 day after surgery)
        - Recurrence at day 649 from diagnosis
        - Time delta = 649 - (1 + 1) = 647 days
        - Returns: (0, 647)
    """
    clinical = get_patient_clinical_data(patient_id, csv_path)
    pfs = clinical['pfs']
    days_to_surgery = clinical['days_to_surgery']
    
    # Recurrence time relative to post-op scan
    # Post-op scan is at day (days_to_surgery + postop_delay) from diagnosis
    # Recurrence is at day PFS from diagnosis
    t_recurrence = pfs - (days_to_surgery + postop_delay)
    
    return (0, t_recurrence)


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
    
    Designed for patient-specific models - each dataset contains
    data from a single patient's timepoints.
    
    Provides:
    - Spatial coordinates (x, y, z)
    - Temporal coordinates (t)
    - Tumor cell density (u) derived from segmentation
    """
    
    def __init__(self, patient_data):
        """
        Args:
            patient_data: Dict with single patient's data containing:
                - 'patient_id': str
                - 'timepoints': list of timepoint dicts
        """
        self.patient_id = patient_data['patient_id']
        self.coords = []  # (x, y, z, t)
        self.tumor_density = []  # u(x, y, z, t)
        
        # Process all timepoints for this patient
        self._process_patient(patient_data)
        
        # Stack timepoints (within single patient)
        self.coords = np.vstack(self.coords).astype(np.float32)
        self.tumor_density = np.concatenate(self.tumor_density).astype(np.float32)
        
        print(f"Dataset created for {self.patient_id} with {len(self.coords)} points")
    
    def _process_patient(self, patient_data):
        """Process a single patient's time series."""
        for tp_data in patient_data['timepoints']:
            coords, density = self._extract_training_points(
                tp_data['scan_path'],
                tp_data['mask_path'],
                tp_data['time'],
                sample_ratio=0.1  # Sample 10% of (healthy) points to manage memory - possibly a tuning point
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
        
        # Flatten everything for processing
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


def load_patient_data(patient_id, dataset_base, time_days=None, include_preop=False):
    """
    Load registered scans for a patient.
    
    Args:
        patient_id: Patient ID string
        dataset_base: Base path to dataset
        time_days: Sequence of time values (in days) for each time point.
                   For post-op only: defaults to POSTOP_TIME_DAYS (0, 60)
                   For all scans: defaults to DEFAULT_TIME_DAYS (0, 30, 90)
        include_preop: If True, include pre-operative scan (3 timepoints).
                       If False, only post-op scans for recurrence modeling (2 timepoints).
    
    Returns:
        dict with patient data structure
    """
    patient_dir = os.path.join(dataset_base, patient_id)
    registered_dir = os.path.join(patient_dir, "registered")
    
    timepoints = []
    
    if include_preop:
        # Full timeline including pre-operative
        if time_days is None:
            time_days = DEFAULT_TIME_DAYS
        
        if len(time_days) != 3:
            raise ValueError(f"Pre-op loading requires 3 time points, got {len(time_days)}")
        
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
    else:
        # Post-operative only (for recurrence modeling)
        # Surgery creates a discontinuity that violates PDE assumptions
        if time_days is None:
            time_days = POSTOP_TIME_DAYS
        
        if len(time_days) != 2:
            raise ValueError(f"Post-op loading requires 2 time points, got {len(time_days)}")
        
        # Post-operative scan → t=0 (initial condition)
        timepoints.append({
            'time': time_days[0],
            'scan_path': os.path.join(registered_dir, f"{patient_id}_1_t1ce_registered.nii.gz"),
            'mask_path': os.path.join(registered_dir, f"{patient_id}_1_segmentations_registered.nii.gz")
        })
        
        # Follow-up scan → t=60 (observation)
        timepoints.append({
            'time': time_days[1],
            'scan_path': os.path.join(registered_dir, f"{patient_id}_2_t1ce_registered.nii.gz"),
            'mask_path': os.path.join(registered_dir, f"{patient_id}_2_segmentations_registered.nii.gz")
        })
    
    return {
        'patient_id': patient_id,
        'timepoints': timepoints
    }


def prepare_pinn_data(dataset_base, patient_ids, time_days=None, batch_size=4096, include_preop=False):
    """
    Prepare patient-specific datasets for PINN training.
    
    Creates separate datasets and dataloaders for each patient,
    enabling patient-specific model training.
    
    Args:
        dataset_base: Base path to dataset
        patient_ids: List of patient IDs to include
        time_days: Time values for each time point.
                   Defaults to POSTOP_TIME_DAYS if include_preop=False,
                   DEFAULT_TIME_DAYS if include_preop=True.
        batch_size: Batch size for DataLoader
        include_preop: Whether to include pre-operative scan
    
    Returns:
        Dict mapping patient_id -> (dataloader, dataset)
    """
    if time_days is None:
        time_days = DEFAULT_TIME_DAYS if include_preop else POSTOP_TIME_DAYS
    
    patient_datasets = {}
    
    for pid in patient_ids:
        try:
            data = load_patient_data(pid, dataset_base, time_days, include_preop=include_preop)
            # Verify files exist
            all_exist = all(
                os.path.exists(tp['scan_path']) and os.path.exists(tp['mask_path'])
                for tp in data['timepoints']
            )
            if all_exist:
                dataset = GliomaPINNDataset(data)
                dataloader = DataLoader(
                    dataset,
                    batch_size=batch_size,
                    shuffle=True,
                    num_workers=0,
                    pin_memory=True
                )
                patient_datasets[pid] = (dataloader, dataset)
                print(f"✓ Prepared dataset for {pid}")
            else:
                print(f"✗ Missing files for {pid}")
        except Exception as e:
            print(f"✗ Error loading {pid}: {e}")
    
    return patient_datasets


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
    # Generate random points directly on target device to avoid CPU→GPU transfer
    x = torch.rand(n_points, device=device) * (domain_bounds['x'][1] - domain_bounds['x'][0]) + domain_bounds['x'][0]
    y = torch.rand(n_points, device=device) * (domain_bounds['y'][1] - domain_bounds['y'][0]) + domain_bounds['y'][0]
    z = torch.rand(n_points, device=device) * (domain_bounds['z'][1] - domain_bounds['z'][0]) + domain_bounds['z'][0]
    t = torch.rand(n_points, device=device) * (domain_bounds['t'][1] - domain_bounds['t'][0]) + domain_bounds['t'][0]
    
    collocation = torch.stack([x, y, z, t], dim=1)
    collocation.requires_grad_(True)
    
    return collocation


# --- Main execution example ---
if __name__ == "__main__":
    import sys
    # Add parent directory to path for imports
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    
    # from data_analysis.visualize_dataset import (
    #     visualize_dataset, visualize_single_timepoint, 
    #     visualize_scan_vs_density, print_dataset_summary,
    #     generate_all_visualizations
    # )
    
    DATASET_BASE = "./RHUH-GBM/PKG - RHUH-GBM-nii-v1/RHUH-GBM_nii_v1"
    PATIENT_IDS = ["RHUH-0001", "RHUH-0002", "RHUH-0003"]
    
    # Use post-operative scans only for recurrence modeling
    INCLUDE_PREOP = False
    
    # Visualization toggle
    VISUALIZE = True
    
    print("="*60)
    print("PINN Dataset Preparation")
    print("="*60)
    print(f"\nMode: {'Full timeline' if INCLUDE_PREOP else 'Post-op recurrence modeling'}")
    print(f"Patients: {PATIENT_IDS}")
    print(f"Visualization: {'Enabled' if VISUALIZE else 'Disabled'}")
    
    # Import visualization functions if needed
    if VISUALIZE:
        from data_analysis.visualize_dataset import (
            visualize_dataset,
            visualize_3d_tumor_evolution,
            print_dataset_summary
        )
    
    # Process each patient individually
    for pid in PATIENT_IDS:
        print(f"\n{'='*60}")
        print(f"Processing {pid}")
        print('='*60)
        
        try:
            # Get patient-specific time points from clinical data
            time_days = get_postop_time_days(pid)
            print(f"Time points: {time_days} days (from clinical data)")
            
            data = load_patient_data(pid, DATASET_BASE, time_days, include_preop=INCLUDE_PREOP)
            
            # Check if all files exist
            all_exist = all(
                os.path.exists(tp['scan_path']) and os.path.exists(tp['mask_path'])
                for tp in data['timepoints']
            )
            
            if not all_exist:
                print(f"✗ Missing files for {pid}, skipping...")
                for tp in data['timepoints']:
                    scan_exists = os.path.exists(tp['scan_path'])
                    mask_exists = os.path.exists(tp['mask_path'])
                    print(f"  t={tp['time']}: scan={'✓' if scan_exists else '✗'}, mask={'✓' if mask_exists else '✗'}")
                continue
            
            print(f"✓ All files found for {pid}")
            
            # Create patient-specific dataset
            patient_dataset = GliomaPINNDataset(data)
            
            # Print dataset statistics
            print(f"\nDataset Statistics for {pid}:")
            print(f"  Total points: {len(patient_dataset):,}")
            print(f"  Coords shape: {patient_dataset.coords.shape}")
            print(f"  Density range: [{patient_dataset.tumor_density.min():.3f}, {patient_dataset.tumor_density.max():.3f}]")
            print(f"  Time range: [{patient_dataset.coords[:, 3].min():.0f}, {patient_dataset.coords[:, 3].max():.0f}] days")
            print(f"  Memory usage: {patient_dataset.coords.nbytes / 1e6:.2f} MB (coords) + {patient_dataset.tumor_density.nbytes / 1e6:.2f} MB (density)")
            
            # Visualize the processed data
            if VISUALIZE:
                print(f"\nGenerating visualizations for {pid}...")
                output_dir = os.path.join(DATASET_BASE, pid, "visualizations")
                os.makedirs(output_dir, exist_ok=True)
                
                # Print detailed summary
                print_dataset_summary(patient_dataset)
                
                # Dataset overview visualization
                visualize_dataset(patient_dataset, patient_id=pid, output_dir=output_dir)
                
                # 3D tumor evolution visualization
                visualize_3d_tumor_evolution(patient_dataset, patient_id=pid, output_dir=output_dir)
                
                print(f"✓ Visualizations saved to {output_dir}")
            
        except Exception as e:
            print(f"✗ Error processing {pid}: {e}")
            import traceback
            traceback.print_exc()
    
    print(f"\n{'='*60}")
    print("Dataset preparation complete!")
    print("="*60)