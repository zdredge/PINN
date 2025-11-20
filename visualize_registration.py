import SimpleITK as sitk
import numpy as np
import matplotlib.pyplot as plt
import os

def load_nii_as_array(filepath):
    """Load a NIfTI file and return as numpy array."""
    image = sitk.ReadImage(filepath)
    return sitk.GetArrayFromImage(image)

def get_middle_slice(array_3d):
    """Extract the middle slice from a 3D array for visualization."""
    middle_idx = array_3d.shape[0] // 2
    return array_3d[middle_idx, :, :]

def normalize_slice(slice_2d):
    """Normalize a 2D slice to [0, 1] range for display."""
    min_val = np.min(slice_2d)
    max_val = np.max(slice_2d)
    if max_val > min_val:
        return (slice_2d - min_val) / (max_val - min_val)
    return slice_2d

def create_overlay(fixed_slice, moving_slice, alpha=0.5):
    """Create an overlay image with fixed in red and moving in green."""
    # Normalize both slices
    fixed_norm = normalize_slice(fixed_slice)
    moving_norm = normalize_slice(moving_slice)
    
    # Create RGB image
    overlay = np.zeros((fixed_norm.shape[0], fixed_norm.shape[1], 3))
    overlay[:, :, 0] = fixed_norm      # Red channel: fixed image
    overlay[:, :, 1] = moving_norm     # Green channel: moving image
    overlay[:, :, 2] = 0               # Blue channel: empty
    
    return overlay

def visualize_registration(
    fixed_scan_path,
    moving_scan_path,
    registered_scan_path,
    moving_mask_path,
    registered_mask_path,
    title,
    output_image_path=None
):
    """
    Create a 2x3 comparison figure showing:
    - Row 1: Fixed image (ref), Moving image (original), Overlay (fixed+moving)
    - Row 2: Moving image mask, Registered scan, Registered mask
    """
    
    print(f"\nLoading images for: {title}")
    
    # Load all images
    fixed_scan = load_nii_as_array(fixed_scan_path)
    moving_scan = load_nii_as_array(moving_scan_path)
    registered_scan = load_nii_as_array(registered_scan_path)
    moving_mask = load_nii_as_array(moving_mask_path)
    registered_mask = load_nii_as_array(registered_mask_path)
    
    # Extract middle slices
    fixed_slice = get_middle_slice(fixed_scan)
    moving_slice = get_middle_slice(moving_scan)
    registered_slice = get_middle_slice(registered_scan)
    moving_mask_slice = get_middle_slice(moving_mask)
    registered_mask_slice = get_middle_slice(registered_mask)
    
    # Create overlay
    overlay_before = create_overlay(fixed_slice, moving_slice, alpha=0.5)
    overlay_after = create_overlay(fixed_slice, registered_slice, alpha=0.5)
    
    # Create figure with subplots
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    fig.suptitle(f"Image Registration Comparison - {title}", fontsize=16, fontweight='bold')
    
    # Row 1: Registration visualization
    axes[0, 0].imshow(normalize_slice(fixed_slice), cmap='gray')
    axes[0, 0].set_title('Fixed Image (Baseline)', fontsize=12, fontweight='bold')
    axes[0, 0].axis('off')
    
    axes[0, 1].imshow(normalize_slice(moving_slice), cmap='gray')
    axes[0, 1].set_title('Moving Image (Original)\nBefore Registration', fontsize=12, fontweight='bold')
    axes[0, 1].axis('off')
    
    axes[0, 2].imshow(overlay_before)
    axes[0, 2].set_title('Overlay Before\n(Red=Fixed, Green=Moving)', fontsize=12, fontweight='bold')
    axes[0, 2].axis('off')
    
    # Row 2: Segmentation and registered results
    # Show moving mask with labels
    axes[1, 0].imshow(normalize_slice(moving_slice), cmap='gray', alpha=0.7)
    mask_cmap = plt.cm.get_cmap('tab10')
    mask_display = np.ma.masked_where(moving_mask_slice == 0, moving_mask_slice)
    axes[1, 0].imshow(mask_display, cmap=mask_cmap, alpha=0.5)
    axes[1, 0].set_title('Moving Mask (Original)', fontsize=12, fontweight='bold')
    axes[1, 0].axis('off')
    
    axes[1, 1].imshow(overlay_after)
    axes[1, 1].set_title('Overlay After Registration\n(Red=Fixed, Green=Registered)', fontsize=12, fontweight='bold')
    axes[1, 1].axis('off')
    
    axes[1, 2].imshow(normalize_slice(registered_slice), cmap='gray', alpha=0.7)
    reg_mask_display = np.ma.masked_where(registered_mask_slice == 0, registered_mask_slice)
    axes[1, 2].imshow(reg_mask_display, cmap=mask_cmap, alpha=0.5)
    axes[1, 2].set_title('Registered Mask (After Transform)', fontsize=12, fontweight='bold')
    axes[1, 2].axis('off')
    
    plt.tight_layout()
    
    # Save figure
    if output_image_path:
        plt.savefig(output_image_path, dpi=150, bbox_inches='tight')
        print(f"  Saved visualization to: {output_image_path}")
    
    plt.show()

# --- Main execution ---
if __name__ == "__main__":
    
    PATIENT_ID = "RHUH-0001"
    DATASET_BASE = "./RHUH-GBM/PKG - RHUH-GBM-nii-v1/RHUH-GBM_nii_v1"
    OUTPUT_DIR = os.path.join(DATASET_BASE, PATIENT_ID, "registered")
    VIZ_DIR = os.path.join(DATASET_BASE, PATIENT_ID, "visualizations")
    
    # Create visualization directory
    if not os.path.exists(VIZ_DIR):
        os.makedirs(VIZ_DIR)
    
    # Baseline (fixed) images
    FIXED_SCAN = os.path.join(DATASET_BASE, PATIENT_ID, "0", f"{PATIENT_ID}_0_t1ce.nii.gz")
    FIXED_MASK = os.path.join(DATASET_BASE, PATIENT_ID, "0", f"{PATIENT_ID}_0_segmentations.nii.gz")
    
    print(f"Patient: {PATIENT_ID}")
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Visualization directory: {VIZ_DIR}")
    
    # --- Visualize Time Point 1 ---
    print("\n" + "="*70)
    print("TIME POINT 1 REGISTRATION")
    print("="*70)
    
    MOVING_SCAN_TP1 = os.path.join(DATASET_BASE, PATIENT_ID, "1", f"{PATIENT_ID}_1_t1ce.nii.gz")
    MOVING_MASK_TP1 = os.path.join(DATASET_BASE, PATIENT_ID, "1", f"{PATIENT_ID}_1_segmentations.nii.gz")
    OUTPUT_SCAN_TP1 = os.path.join(OUTPUT_DIR, f"{PATIENT_ID}_1_t1ce_registered.nii.gz")
    OUTPUT_MASK_TP1 = os.path.join(OUTPUT_DIR, f"{PATIENT_ID}_1_segmentations_registered.nii.gz")
    VIZ_TP1 = os.path.join(VIZ_DIR, f"{PATIENT_ID}_TP1_registration_comparison.png")
    
    # Check files exist
    if all(os.path.exists(f) for f in [FIXED_SCAN, FIXED_MASK, MOVING_SCAN_TP1, MOVING_MASK_TP1, 
                                        OUTPUT_SCAN_TP1, OUTPUT_MASK_TP1]):
        visualize_registration(
            FIXED_SCAN,
            MOVING_SCAN_TP1,
            OUTPUT_SCAN_TP1,
            MOVING_MASK_TP1,
            OUTPUT_MASK_TP1,
            f"{PATIENT_ID}: Baseline (TP0) ← Time Point 1",
            VIZ_TP1
        )
    else:
        print("Missing files for TP1 visualization.")
    
    # --- Visualize Time Point 2 ---
    print("\n" + "="*70)
    print("TIME POINT 2 REGISTRATION")
    print("="*70)
    
    MOVING_SCAN_TP2 = os.path.join(DATASET_BASE, PATIENT_ID, "2", f"{PATIENT_ID}_2_t1ce.nii.gz")
    MOVING_MASK_TP2 = os.path.join(DATASET_BASE, PATIENT_ID, "2", f"{PATIENT_ID}_2_segmentations.nii.gz")
    OUTPUT_SCAN_TP2 = os.path.join(OUTPUT_DIR, f"{PATIENT_ID}_2_t1ce_registered.nii.gz")
    OUTPUT_MASK_TP2 = os.path.join(OUTPUT_DIR, f"{PATIENT_ID}_2_segmentations_registered.nii.gz")
    VIZ_TP2 = os.path.join(VIZ_DIR, f"{PATIENT_ID}_TP2_registration_comparison.png")
    
    if all(os.path.exists(f) for f in [FIXED_SCAN, FIXED_MASK, MOVING_SCAN_TP2, MOVING_MASK_TP2,
                                        OUTPUT_SCAN_TP2, OUTPUT_MASK_TP2]):
        visualize_registration(
            FIXED_SCAN,
            MOVING_SCAN_TP2,
            OUTPUT_SCAN_TP2,
            MOVING_MASK_TP2,
            OUTPUT_MASK_TP2,
            f"{PATIENT_ID}: Baseline (TP0) ← Time Point 2",
            VIZ_TP2
        )
    else:
        print("Missing files for TP2 visualization.")
    
    print("\n" + "="*70)
    print("Visualization Complete!")
    print(f"Images saved to: {VIZ_DIR}")
    print("="*70)
