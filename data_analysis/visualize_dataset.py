"""
Visualization functions for PINN glioma dataset.

This module provides visualization tools for examining the prepared
dataset including 3D point clouds, 2D slice views, and scan-to-density
comparisons.
"""

import numpy as np
import SimpleITK as sitk
import os
import sys
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# Add parent directory to path for imports when running directly
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Import shared constants from data preparation module
from data_analysis.dataset_preparation import (
    TIME_POINT_LABELS,
    DEFAULT_TIME_DAYS,
    DENSITY_MAPPING,
    segmentation_to_density,
    get_time_label
)


def visualize_dataset(dataset, patient_id="", output_dir=None, max_points=50000):
    """
    Visualize the prepared PINN dataset with multiple plots.
    
    Args:
        dataset: GliomaPINNDataset instance
        patient_id: Patient ID for title labeling
        output_dir: Directory to save plots (if None, displays interactively)
        max_points: Maximum points to plot (for performance)
    """
    coords = dataset.coords
    density = dataset.tumor_density
    
    # Subsample if too many points
    if len(coords) > max_points:
        indices = np.random.choice(len(coords), max_points, replace=False)
        coords = coords[indices]
        density = density[indices]
    
    # Get unique time points
    time_points = np.unique(coords[:, 3])
    
    # Create figure with subplots
    fig = plt.figure(figsize=(16, 12))
    fig.suptitle(f'PINN Dataset Visualization - {patient_id}', fontsize=14, fontweight='bold')
    
    # --- Plot 1: 3D scatter of tumor points (all time points) ---
    ax1 = fig.add_subplot(2, 2, 1, projection='3d')
    tumor_mask = density > 0
    scatter = ax1.scatter(
        coords[tumor_mask, 0], 
        coords[tumor_mask, 1], 
        coords[tumor_mask, 2],
        c=density[tumor_mask],
        cmap='hot',
        s=1,
        alpha=0.6
    )
    ax1.set_xlabel('X (mm)')
    ax1.set_ylabel('Y (mm)')
    ax1.set_zlabel('Z (mm)')
    ax1.set_title('3D Tumor Point Cloud (All Time Points)')
    plt.colorbar(scatter, ax=ax1, label='Cell Density', shrink=0.6)
    
    # --- Plot 2: Tumor points by time point (color-coded) ---
    ax2 = fig.add_subplot(2, 2, 2, projection='3d')
    colors = plt.cm.viridis(np.linspace(0, 1, len(time_points)))
    for i, t in enumerate(time_points):
        time_mask = (coords[:, 3] == t) & (density > 0)
        label = TIME_POINT_LABELS.get(t, f't={t:.0f} days')
        ax2.scatter(
            coords[time_mask, 0],
            coords[time_mask, 1],
            coords[time_mask, 2],
            c=[colors[i]],
            s=1,
            alpha=0.5,
            label=label
        )
    ax2.set_xlabel('X (mm)')
    ax2.set_ylabel('Y (mm)')
    ax2.set_zlabel('Z (mm)')
    ax2.set_title('Tumor Evolution Over Time')
    ax2.legend(loc='upper left', markerscale=5, fontsize=8)
    
    # --- Plot 3: 2D slices at different time points ---
    ax3 = fig.add_subplot(2, 2, 3)
    
    # Find the Z-slice with most tumor points
    tumor_coords = coords[tumor_mask]
    z_values = tumor_coords[:, 2]
    z_median = np.median(z_values)
    
    # Use distinct, high-contrast colors for each time point
    time_colors = ['#E63946', '#2A9D8F', '#457B9D']  # Red, Teal, Steel Blue
    time_markers = ['o', 's', '^']  # Circle, Square, Triangle
    
    for i, t in enumerate(time_points):
        time_mask = coords[:, 3] == t
        time_coords = coords[time_mask]
        time_density = density[time_mask]
        
        # Get points near the median Z slice
        z_slice_mask = np.abs(time_coords[:, 2] - z_median) < 2  # 2mm tolerance
        slice_coords = time_coords[z_slice_mask]
        slice_density = time_density[z_slice_mask]
        
        if len(slice_coords) > 0:
            tumor_slice = slice_density > 0
            label = TIME_POINT_LABELS.get(t, f't={t:.0f} days')
            color = time_colors[i % len(time_colors)]
            marker = time_markers[i % len(time_markers)]
            ax3.scatter(
                slice_coords[tumor_slice, 0],
                slice_coords[tumor_slice, 1],
                c=color,
                marker=marker,
                s=15,
                alpha=0.8,
                label=label,
                edgecolors='white',
                linewidths=0.3
            )
    
    ax3.set_xlabel('X (mm)')
    ax3.set_ylabel('Y (mm)')
    ax3.set_title(f'Axial Slice at Z≈{z_median:.1f}mm')
    ax3.legend(fontsize=9, loc='upper right', framealpha=0.9)
    ax3.set_aspect('equal')
    
    # --- Plot 4: Density distribution histogram ---
    ax4 = fig.add_subplot(2, 2, 4)
    
    # Histogram for each time point
    for i, t in enumerate(time_points):
        time_mask = (coords[:, 3] == t) & (density > 0)
        time_density = density[time_mask]
        label = TIME_POINT_LABELS.get(t, f't={t:.0f} days')
        ax4.hist(time_density, bins=20, alpha=0.5, label=label, 
                 edgecolor='black', linewidth=0.5)
    
    ax4.set_xlabel('Tumor Cell Density')
    ax4.set_ylabel('Count')
    ax4.set_title('Density Distribution by Time Point')
    ax4.legend(fontsize=8)
    
    plt.tight_layout()
    
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        save_path = os.path.join(output_dir, f'{patient_id}_dataset_visualization.png')
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved visualization to: {save_path}")
    else:
        plt.show()
    
    plt.close()


def visualize_single_timepoint(patient_id, dataset_base, time_index, time_days=None, output_dir=None):
    """
    Detailed visualization for a single time point showing actual 2D slices.
    
    Args:
        patient_id: Patient ID string
        dataset_base: Base path to dataset
        time_index: Index of the time point (0, 1, or 2)
        time_days: Sequence of time values for each time point. Defaults to DEFAULT_TIME_DAYS.
        output_dir: Directory to save plots
    """
    if time_days is None:
        time_days = DEFAULT_TIME_DAYS
    patient_dir = os.path.join(dataset_base, patient_id)
    registered_dir = os.path.join(patient_dir, "registered")
    
    # Get file paths based on time index
    if time_index == 0:
        scan_path = os.path.join(patient_dir, "0", f"{patient_id}_0_t1ce.nii.gz")
        mask_path = os.path.join(patient_dir, "0", f"{patient_id}_0_segmentations.nii.gz")
    else:
        scan_path = os.path.join(registered_dir, f"{patient_id}_{time_index}_t1ce_registered.nii.gz")
        mask_path = os.path.join(registered_dir, f"{patient_id}_{time_index}_segmentations_registered.nii.gz")
    
    if not os.path.exists(scan_path) or not os.path.exists(mask_path):
        print(f"Files not found for {patient_id} time index {time_index}")
        return
    
    # Load images
    scan = sitk.GetArrayFromImage(sitk.ReadImage(scan_path))
    mask = sitk.GetArrayFromImage(sitk.ReadImage(mask_path))
    
    # Create density mapping using centralized function
    density = segmentation_to_density(mask)
    
    # Find slice with most tumor
    tumor_slices = np.sum(mask > 0, axis=(1, 2))
    best_slice = np.argmax(tumor_slices)
    
    time_value = time_days[time_index]
    time_label = TIME_POINT_LABELS.get(time_value, f't={time_value} days')
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle(f'{patient_id} - {time_label} (Day {time_value})\nSlice {best_slice}', fontsize=12, fontweight='bold')
    
    # Get slices
    scan_slice = scan[best_slice, :, :]
    mask_slice = mask[best_slice, :, :]
    density_slice = density[best_slice, :, :]
    
    # Normalize scan
    scan_norm = (scan_slice - scan_slice.min()) / (scan_slice.max() - scan_slice.min() + 1e-8)
    
    # Row 1: Axial view (main slice)
    # Scan
    axes[0, 0].imshow(scan_norm, cmap='gray')
    axes[0, 0].set_title('T1CE MRI Scan')
    axes[0, 0].axis('off')
    
    # Segmentation
    seg_display = np.zeros((*mask_slice.shape, 3))
    seg_display[mask_slice == 1] = [1, 0, 0]      # Necrotic = Red
    seg_display[mask_slice == 2] = [0, 1, 0]      # Edema = Green
    seg_display[mask_slice == 3] = [1, 1, 0]      # Enhancing = Yellow
    axes[0, 1].imshow(seg_display)
    axes[0, 1].set_title('Segmentation Mask')
    axes[0, 1].axis('off')
    
    # Density
    im = axes[0, 2].imshow(density_slice, cmap='hot', vmin=0, vmax=1)
    axes[0, 2].set_title('Cell Density')
    axes[0, 2].axis('off')
    plt.colorbar(im, ax=axes[0, 2], shrink=0.8)
    
    # Row 2: Coronal and Sagittal views
    # Find center of tumor for coronal/sagittal slices
    tumor_coords = np.argwhere(mask > 0)
    if len(tumor_coords) > 0:
        center = tumor_coords.mean(axis=0).astype(int)
        coronal_idx = center[1]
        sagittal_idx = center[2]
    else:
        coronal_idx = mask.shape[1] // 2
        sagittal_idx = mask.shape[2] // 2
    
    # Coronal view (Y slice)
    scan_coronal = scan[:, coronal_idx, :]
    density_coronal = density[:, coronal_idx, :]
    scan_coronal_norm = (scan_coronal - scan_coronal.min()) / (scan_coronal.max() - scan_coronal.min() + 1e-8)
    
    axes[1, 0].imshow(scan_coronal_norm.T, cmap='gray', aspect='auto', origin='lower')
    axes[1, 0].set_title(f'Coronal View (Y={coronal_idx})')
    axes[1, 0].set_xlabel('Slice (Z)')
    axes[1, 0].set_ylabel('X')
    
    axes[1, 1].imshow(density_coronal.T, cmap='hot', vmin=0, vmax=1, aspect='auto', origin='lower')
    axes[1, 1].set_title(f'Coronal Density')
    axes[1, 1].set_xlabel('Slice (Z)')
    axes[1, 1].set_ylabel('X')
    
    # Sagittal view (X slice)
    scan_sagittal = scan[:, :, sagittal_idx]
    density_sagittal = density[:, :, sagittal_idx]
    scan_sagittal_norm = (scan_sagittal - scan_sagittal.min()) / (scan_sagittal.max() - scan_sagittal.min() + 1e-8)
    
    axes[1, 2].imshow(scan_sagittal_norm.T, cmap='gray', aspect='auto', origin='lower')
    axes[1, 2].set_title(f'Sagittal View (X={sagittal_idx})')
    axes[1, 2].set_xlabel('Slice (Z)')
    axes[1, 2].set_ylabel('Y')
    
    plt.tight_layout()
    
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        save_path = os.path.join(output_dir, f'{patient_id}_t{time_value}_visualization.png')
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved visualization to: {save_path}")
    else:
        plt.show()
    
    plt.close()


def visualize_scan_vs_density(patient_id, dataset_base, time_days=None, output_dir=None):
    """
    Create side-by-side comparison of MRI scans and cell density mappings.
    
    Shows for each time point:
    - Left: Original MRI scan (T1CE)
    - Middle: Segmentation mask (raw labels)
    - Right: Cell density mapping
    
    Args:
        patient_id: Patient ID string
        dataset_base: Base path to dataset
        time_days: Sequence of time values for each time point. Defaults to DEFAULT_TIME_DAYS.
        output_dir: Directory to save the visualization
    """
    if time_days is None:
        time_days = DEFAULT_TIME_DAYS
    patient_dir = os.path.join(dataset_base, patient_id)
    registered_dir = os.path.join(patient_dir, "registered")
    
    # Define file paths for each time point
    timepoint_files = [
        {
            'time': time_days[0],
            'label': TIME_POINT_LABELS.get(time_days[0], f't={time_days[0]}'),
            'scan': os.path.join(patient_dir, "0", f"{patient_id}_0_t1ce.nii.gz"),
            'mask': os.path.join(patient_dir, "0", f"{patient_id}_0_segmentations.nii.gz")
        },
        {
            'time': time_days[1],
            'label': TIME_POINT_LABELS.get(time_days[1], f't={time_days[1]}'),
            'scan': os.path.join(registered_dir, f"{patient_id}_1_t1ce_registered.nii.gz"),
            'mask': os.path.join(registered_dir, f"{patient_id}_1_segmentations_registered.nii.gz")
        },
        {
            'time': time_days[2],
            'label': TIME_POINT_LABELS.get(time_days[2], f't={time_days[2]}'),
            'scan': os.path.join(registered_dir, f"{patient_id}_2_t1ce_registered.nii.gz"),
            'mask': os.path.join(registered_dir, f"{patient_id}_2_segmentations_registered.nii.gz")
        }
    ]
    
    # Create figure: 3 rows (time points) x 4 columns (scan, segmentation, density, overlay)
    fig, axes = plt.subplots(3, 4, figsize=(18, 14))
    fig.suptitle(f'{patient_id} - MRI Scan vs Cell Density Comparison', fontsize=14, fontweight='bold')
    
    # Find a common slice to display (will use the slice with most tumor in first scan)
    first_mask = sitk.GetArrayFromImage(sitk.ReadImage(timepoint_files[0]['mask']))
    tumor_slices = np.sum(first_mask > 0, axis=(1, 2))
    best_slice = np.argmax(tumor_slices)
    
    # Custom colormap for density that shows low values better
    colors = [(0, 0, 0), (0.2, 0, 0.3), (0.8, 0.2, 0), (1, 0.5, 0), (1, 1, 0)]
    density_cmap = LinearSegmentedColormap.from_list('density', colors, N=256)
    
    for row, tp in enumerate(timepoint_files):
        # Check if files exist
        if not os.path.exists(tp['scan']) or not os.path.exists(tp['mask']):
            for col in range(4):
                axes[row, col].text(0.5, 0.5, 'File not found', ha='center', va='center')
                axes[row, col].axis('off')
            continue
        
        # Load images
        scan = sitk.GetArrayFromImage(sitk.ReadImage(tp['scan']))
        mask = sitk.GetArrayFromImage(sitk.ReadImage(tp['mask']))
        
        # Create density mapping using centralized function
        density = segmentation_to_density(mask)
        
        # Get the slice
        scan_slice = scan[best_slice, :, :]
        mask_slice = mask[best_slice, :, :]
        density_slice = density[best_slice, :, :]
        
        # Normalize scan for display
        scan_norm = (scan_slice - scan_slice.min()) / (scan_slice.max() - scan_slice.min() + 1e-8)
        
        # Column 0: MRI Scan
        axes[row, 0].imshow(scan_norm, cmap='gray')
        axes[row, 0].set_title(f'{tp["label"]}\nT1CE MRI Scan')
        axes[row, 0].axis('off')
        
        # Column 1: Raw segmentation mask with discrete colors
        seg_display = np.zeros((*mask_slice.shape, 3))
        seg_display[mask_slice == 1] = [1, 0, 0]      # Necrotic = Red
        seg_display[mask_slice == 2] = [0, 1, 0]      # Edema = Green
        seg_display[mask_slice == 3] = [1, 1, 0]      # Enhancing = Yellow
        
        axes[row, 1].imshow(seg_display)
        axes[row, 1].set_title(f'{tp["label"]}\nSegmentation Mask')
        axes[row, 1].axis('off')
        
        # Column 2: Cell density mapping (continuous)
        im = axes[row, 2].imshow(density_slice, cmap=density_cmap, vmin=0, vmax=1)
        axes[row, 2].set_title(f'{tp["label"]}\nCell Density')
        axes[row, 2].axis('off')
        
        # Column 3: Overlay - density on scan
        scan_rgb = np.stack([scan_norm]*3, axis=-1)
        density_rgb = plt.cm.hot(density_slice)[:, :, :3]  # Get RGB from colormap
        
        # Blend: show scan where density=0, show density where density>0
        alpha = (density_slice > 0).astype(float)[:, :, np.newaxis] * 0.7
        overlay = scan_rgb * (1 - alpha) + density_rgb * alpha
        overlay = np.clip(overlay, 0, 1)
        
        axes[row, 3].imshow(overlay)
        axes[row, 3].set_title(f'{tp["label"]}\nDensity Overlay')
        axes[row, 3].axis('off')
    
    # Add legend for segmentation colors
    legend_elements = [
        plt.Line2D([0], [0], marker='s', color='w', markerfacecolor='red', markersize=12, label='Necrotic Core (density=0.8)'),
        plt.Line2D([0], [0], marker='s', color='w', markerfacecolor='green', markersize=12, label='Edema (density=0.3)'),
        plt.Line2D([0], [0], marker='s', color='w', markerfacecolor='yellow', markersize=12, label='Enhancing Tumor (density=1.0)')
    ]
    fig.legend(handles=legend_elements, loc='lower center', ncol=3, bbox_to_anchor=(0.5, 0.01), fontsize=10)
    
    # Density colorbar with values from DENSITY_MAPPING
    cbar_ax = fig.add_axes([0.93, 0.15, 0.015, 0.7])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.set_label('Cell Density', rotation=270, labelpad=15)
    density_ticks = sorted(set(DENSITY_MAPPING.values()))
    cbar.set_ticks(density_ticks)
    cbar.set_ticklabels([f'{v} ({k})' for k, v in sorted(DENSITY_MAPPING.items(), key=lambda x: x[1])])
    
    plt.tight_layout(rect=[0, 0.05, 0.92, 0.95])
    
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        save_path = os.path.join(output_dir, f'{patient_id}_scan_vs_density_comparison.png')
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved comparison to: {save_path}")
    else:
        plt.show()
    
    plt.close()


def print_dataset_summary(dataset, time_point_labels=None):
    """Print a detailed summary of the dataset statistics."""
    if time_point_labels is None:
        time_point_labels = TIME_POINT_LABELS
    
    coords = dataset.coords
    density = dataset.tumor_density
    
    print("\n" + "="*60)
    print("DATASET SUMMARY")
    print("="*60)
    
    print(f"\nTotal data points: {len(coords):,}")
    print(f"Tumor points (density > 0): {(density > 0).sum():,}")
    print(f"Healthy points (density = 0): {(density == 0).sum():,}")
    
    print(f"\nSpatial bounds:")
    print(f"  X: [{coords[:, 0].min():.2f}, {coords[:, 0].max():.2f}] mm")
    print(f"  Y: [{coords[:, 1].min():.2f}, {coords[:, 1].max():.2f}] mm")
    print(f"  Z: [{coords[:, 2].min():.2f}, {coords[:, 2].max():.2f}] mm")
    
    time_points = np.unique(coords[:, 3])
    print(f"\nTime points: {time_points}")
    
    print(f"\nPoints per time point:")
    for t in time_points:
        mask = coords[:, 3] == t
        tumor_count = ((density > 0) & mask).sum()
        label = time_point_labels.get(t, "")
        label_str = f" [{label}]" if label else ""
        print(f"  t={t:.0f} days{label_str}: {mask.sum():,} total ({tumor_count:,} tumor)")
    
    print(f"\nDensity distribution:")
    print(f"  Enhancing tumor (1.0): {(density == 1.0).sum():,}")
    print(f"  Necrotic core (0.8): {(density == 0.8).sum():,}")
    print(f"  Edema (0.3): {(density == 0.3).sum():,}")
    print(f"  Healthy (0.0): {(density == 0.0).sum():,}")
    print("="*60 + "\n")


def visualize_3d_tumor_evolution(dataset, patient_id="", output_dir=None, max_points=50000):
    """
    Create dedicated 3D visualizations of tumor density for each time point separately.
    
    Args:
        dataset: GliomaPINNDataset instance
        patient_id: Patient ID for title labeling
        output_dir: Directory to save plots (if None, displays interactively)
        max_points: Maximum points to plot per time point (for performance)
    """
    coords = dataset.coords
    density = dataset.tumor_density
    
    # Get unique time points
    time_points = np.unique(coords[:, 3])
    
    for i, t in enumerate(time_points):
        # Get data for this time point only
        time_mask = coords[:, 3] == t
        time_coords = coords[time_mask]
        time_density = density[time_mask]
        
        # Filter to tumor points only
        tumor_mask = time_density > 0
        tumor_coords = time_coords[tumor_mask]
        tumor_density = time_density[tumor_mask]
        
        if len(tumor_coords) == 0:
            continue
        
        # Subsample if too many points
        if len(tumor_coords) > max_points:
            indices = np.random.choice(len(tumor_coords), max_points, replace=False)
            tumor_coords = tumor_coords[indices]
            tumor_density = tumor_density[indices]
        
        time_label = TIME_POINT_LABELS.get(t, f't={t:.0f} days')
        
        # Create figure for this time point
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(1, 1, 1, projection='3d')
        
        scatter = ax.scatter(
            tumor_coords[:, 0], 
            tumor_coords[:, 1], 
            tumor_coords[:, 2],
            c=tumor_density,
            cmap='hot',
            s=3,
            alpha=0.7,
            vmin=0,
            vmax=1
        )
        
        ax.set_xlabel('X (mm)', fontsize=11)
        ax.set_ylabel('Y (mm)', fontsize=11)
        ax.set_zlabel('Z (mm)', fontsize=11)
        ax.set_title(f'{patient_id} - {time_label} (Day {int(t)})\n'
                     f'Tumor Points: {len(tumor_coords):,}', 
                     fontsize=12, fontweight='bold')
        
        cbar = plt.colorbar(scatter, ax=ax, shrink=0.6, pad=0.1)
        cbar.set_label('Cell Density', fontsize=10)
        cbar.set_ticks([0, 0.3, 0.8, 1.0])
        cbar.set_ticklabels(['0 (healthy)', '0.3 (edema)', '0.8 (necrotic)', '1.0 (enhancing)'])
        
        plt.tight_layout()
        
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
            save_path = os.path.join(output_dir, f'{patient_id}_3d_density_t{int(t)}.png')
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Saved 3D visualization to: {save_path}")
        else:
            plt.show()
        
        plt.close()


def generate_all_visualizations(patient_id, dataset_base, dataset, time_days=None):
    """
    Generate all visualizations for a patient.
    
    Args:
        patient_id: Patient ID string
        dataset_base: Base path to dataset
        dataset: GliomaPINNDataset instance for this patient
        time_days: Sequence of time values for each time point. Defaults to DEFAULT_TIME_DAYS.
    """
    if time_days is None:
        time_days = DEFAULT_TIME_DAYS
    output_dir = os.path.join(dataset_base, patient_id, "visualizations")
    
    # Print summary
    print_dataset_summary(dataset)
    
    # Overall dataset visualization
    visualize_dataset(dataset, patient_id=patient_id, output_dir=output_dir)
    
    # 3D tumor evolution visualization (separate image)
    visualize_3d_tumor_evolution(dataset, patient_id=patient_id, output_dir=output_dir)
    
    # Visualize each time point separately
    for t_idx in range(len(time_days)):
        visualize_single_timepoint(patient_id, dataset_base, t_idx, time_days, output_dir=output_dir)
    
    # Generate side-by-side scan vs density comparison
    visualize_scan_vs_density(patient_id, dataset_base, time_days, output_dir=output_dir)
    
    print(f"✓ Completed all visualizations for {patient_id}")


# --- Main execution ---
if __name__ == "__main__":
    from data_analysis.dataset_preparation import load_patient_data, GliomaPINNDataset
    
    DATASET_BASE = "./RHUH-GBM/PKG - RHUH-GBM-nii-v1/RHUH-GBM_nii_v1"
    PATIENT_IDS = ["RHUH-0001", "RHUH-0002", "RHUH-0003"]
    INCLUDE_PREOP = True  # Include pre-operative scan (3 time points)
    
    print(f"Dataset base: {DATASET_BASE}")
    print(f"Patients to visualize: {PATIENT_IDS}")
    print(f"Include pre-operative: {INCLUDE_PREOP}")
    
    # Track results
    results = {"success": [], "failed": []}
    
    for patient_id in PATIENT_IDS:
        print(f"\n{'='*70}")
        print(f"Generating visualizations for: {patient_id}")
        print(f"{'='*70}")
        
        try:
            # Load patient data and create dataset
            data = load_patient_data(patient_id, DATASET_BASE, DEFAULT_TIME_DAYS, include_preop=INCLUDE_PREOP)
            dataset = GliomaPINNDataset(data)
            
            # Generate all visualizations
            generate_all_visualizations(patient_id, DATASET_BASE, dataset, DEFAULT_TIME_DAYS)
            results["success"].append(patient_id)
            
        except Exception as e:
            print(f"✗ Error processing {patient_id}: {e}")
            results["failed"].append(patient_id)
    
    # Print summary
    print("\n" + "="*70)
    print("VISUALIZATION SUMMARY")
    print("="*70)
    print(f"Successfully visualized: {len(results['success'])}/{len(PATIENT_IDS)}")
    for p in results["success"]:
        print(f"  ✓ {p}")
    if results["failed"]:
        print(f"\nFailed: {len(results['failed'])}/{len(PATIENT_IDS)}")
        for p in results["failed"]:
            print(f"  ✗ {p}")
