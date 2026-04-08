import SimpleITK as sitk
import os

def register_scans(fixed_image_path, moving_image_path, output_image_path):
    """
    Registers a "moving" NIfTI image to a "fixed" NIfTI image and returns
    the calculated transformation.

    Args:
        fixed_image_path (str): Filepath to the reference (e.g., pre-op) scan.
        moving_image_path (str): Filepath to the scan to be aligned (e.g., post-op).
        output_image_path (str): Path to save the new, registered image.

    Returns:
        sitk.Transform: The calculated transformation object.
    """
    
    print(f"--- Starting Registration ---")
    print(f"  Fixed Image: {os.path.basename(fixed_image_path)}")
    print(f"  Moving Image: {os.path.basename(moving_image_path)}")

    # 1. Load Images
    # We cast to Float32, as registration algorithms typically work on floating-point data
    fixed_image = sitk.ReadImage(fixed_image_path, sitk.sitkFloat32)
    moving_image = sitk.ReadImage(moving_image_path, sitk.sitkFloat32)

    # 2. Set up the Registration Method
    registration_method = sitk.ImageRegistrationMethod()

    # Set the similarity metric
    # MattesMutualInformation is robust for scans from different times or modalities
    registration_method.SetMetricAsMattesMutualInformation(numberOfHistogramBins=50)
    registration_method.SetMetricSamplingStrategy(registration_method.RANDOM)
    registration_method.SetMetricSamplingPercentage(0.01)

    # Set the interpolator
    registration_method.SetInterpolator(sitk.sitkLinear)

    # Set the optimizer
    registration_method.SetOptimizerAsGradientDescent(
        learningRate=1.0,
        numberOfIterations=100,
        convergenceMinimumValue=1e-6,
        convergenceWindowSize=10,
    )
    registration_method.SetOptimizerScalesFromPhysicalShift()

    # 3. Set up the Transformation
    # We will find an Affine transform (rotation, translation, scaling, shearing)
    initial_transform = sitk.CenteredTransformInitializer(
        fixed_image,
        moving_image,
        sitk.AffineTransform(fixed_image.GetDimension()),
        sitk.CenteredTransformInitializerFilter.GEOMETRY,
    )
    registration_method.SetInitialTransform(initial_transform)

    # 4. Execute Registration
    # This runs the optimization and finds the best transform
    final_transform = registration_method.Execute(fixed_image, moving_image)

    print(f"  Final transform parameters: {final_transform.GetParameters()}")
    print(f"  Optimizer's stopping condition: {registration_method.GetOptimizerStopConditionDescription()}")

    # 5. Resample the "Moving" Image
    # Apply the calculated transform to the moving image to create the new, aligned version.
    # We resample it onto the grid of the fixed_image.
    resampled_moving_image = sitk.Resample(
        moving_image,
        fixed_image,
        final_transform,
        sitk.sitkLinear,  # Use Linear interpolation for the image itself
        0.0,  # Default pixel value
        moving_image.GetPixelID(),
    )

    # 6. Save the new, registered image
    sitk.WriteImage(resampled_moving_image, output_image_path)
    print(f"  Saved registered image to: {output_image_path}")
    
    return final_transform


def apply_transform_to_mask(
    mask_path, fixed_image_path, transform, output_mask_path
):
    """
    Applies a pre-calculated transformation to a segmentation mask.
    
    CRITICAL: Uses Nearest Neighbor interpolation to preserve integer labels.
    """
    print(f"  Applying transform to mask: {os.path.basename(mask_path)}")
    
    # Load the fixed image (as the reference grid) and the mask to be warped
    fixed_image = sitk.ReadImage(fixed_image_path)
    moving_mask = sitk.ReadImage(mask_path)

    # Resample the mask
    resampled_mask = sitk.Resample(
        moving_mask,
        fixed_image,  # Use the fixed image to define the output grid
        transform,
        sitk.sitkNearestNeighbor,  # <-- CRITICAL! Preserves integer labels (0, 1, 2, 4)
        0.0,  # Default pixel value
        moving_mask.GetPixelID(),
    )

    # Save the new, registered mask
    sitk.WriteImage(resampled_mask, output_mask_path)
    print(f"  Saved registered mask to: {output_mask_path}")


def process_patient(patient_id, dataset_base):
    """
    Process a single patient: register time points 1 and 2 to baseline (time point 0).
    
    Args:
        patient_id (str): Patient ID (e.g., "RHUH-0001")
        dataset_base (str): Base path to the dataset
    
    Returns:
        bool: True if successful, False otherwise
    """
    print(f"\n{'='*70}")
    print(f"Processing Patient: {patient_id}")
    print(f"{'='*70}")
    
    # The "anchor" scan (baseline, time point 0)
    fixed_scan = os.path.join(
        dataset_base, patient_id, "0", f"{patient_id}_0_t1ce.nii.gz"
    )
    fixed_mask = os.path.join(
        dataset_base, patient_id, "0", f"{patient_id}_0_segmentations.nii.gz"
    )
    
    # Time point 1 (post-op or follow-up)
    moving_scan_tp1 = os.path.join(
        dataset_base, patient_id, "1", f"{patient_id}_1_t1ce.nii.gz"
    )
    moving_mask_tp1 = os.path.join(
        dataset_base, patient_id, "1", f"{patient_id}_1_segmentations.nii.gz"
    )
    
    # Time point 2 (final follow-up)
    moving_scan_tp2 = os.path.join(
        dataset_base, patient_id, "2", f"{patient_id}_2_t1ce.nii.gz"
    )
    moving_mask_tp2 = os.path.join(
        dataset_base, patient_id, "2", f"{patient_id}_2_segmentations.nii.gz"
    )
    
    # Define output directory for this patient
    output_dir = os.path.join(dataset_base, patient_id, "registered")
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    output_scan_tp1 = os.path.join(output_dir, f"{patient_id}_1_t1ce_registered.nii.gz")
    output_mask_tp1 = os.path.join(output_dir, f"{patient_id}_1_segmentations_registered.nii.gz")
    
    output_scan_tp2 = os.path.join(output_dir, f"{patient_id}_2_t1ce_registered.nii.gz")
    output_mask_tp2 = os.path.join(output_dir, f"{patient_id}_2_segmentations_registered.nii.gz")
    
    # Check if all required files exist before running
    required_files = [fixed_scan, fixed_mask, moving_scan_tp1, moving_mask_tp1, 
                      moving_scan_tp2, moving_mask_tp2]
    missing_files = [f for f in required_files if not os.path.exists(f)]
    
    if missing_files:
        print(f"Error: Missing files for {patient_id}:")
        for f in missing_files:
            print(f"  - {f}")
        return False
    
    try:
        # --- Process Time Point 1 (TP1) ---
        print("\n--- Processing Time Point 1 ---")
        transform_tp1 = register_scans(
            fixed_scan, moving_scan_tp1, output_scan_tp1
        )
        
        # Apply the *same* transform to the TP1 MASK
        apply_transform_to_mask(
            moving_mask_tp1, fixed_scan, transform_tp1, output_mask_tp1
        )

        # --- Process Time Point 2 (TP2) ---
        print("\n--- Processing Time Point 2 ---")
        transform_tp2 = register_scans(
            fixed_scan, moving_scan_tp2, output_scan_tp2
        )
        
        # Apply the *same* transform to the TP2 MASK
        apply_transform_to_mask(
            moving_mask_tp2, fixed_scan, transform_tp2, output_mask_tp2
        )
        
        print(f"\n--- Registration Complete for Patient {patient_id} ---")
        print(f"Outputs saved to: {output_dir}")
        return True

    except Exception as e:
        print(f"\nAn error occurred during registration for {patient_id}.")
        print(f"Error details: {e}")
        import traceback
        traceback.print_exc()
        return False


# --- Main execution ---
if __name__ == "__main__":
    
    # --- --- --- --- --- --- --- --- --- --- --- --- --- --- --- ---
    # RHUH-GBM Dataset Configuration
    # Processing first 3 patients across time points (0, 1, 2)
    # Modality: T1 Contrast Enhanced (t1ce) | Segmentations: segmentations
    # --- --- --- --- --- --- --- --- --- --- --- --- --- --- --- ---
    
    DATASET_BASE = "./RHUH-GBM/PKG - RHUH-GBM-nii-v1/RHUH-GBM_nii_v1"
    PATIENT_IDS = ["RHUH-0004", "RHUH-0005", "RHUH-0006", "RHUH-0007", "RHUH-0008",
                   "RHUH-0009", "RHUH-0010", "RHUH-0011", "RHUH-0012", "RHUH-0013",
                   "RHUH-0014", "RHUH-0015", "RHUH-0016", "RHUH-0017", "RHUH-0018",
                   "RHUH-0019", "RHUH-0020", "RHUH-0021", "RHUH-0022", "RHUH-0023",
                   "RHUH-0024", "RHUH-0025", "RHUH-0026", "RHUH-0027", "RHUH-0028",
                   "RHUH-0029", "RHUH-0030", "RHUH-0031", "RHUH-0032", "RHUH-0033"]
    
    print(f"Dataset base: {DATASET_BASE}")
    print(f"Patients to process: {PATIENT_IDS}\n")
    
    # Track results
    results = {"success": [], "failed": []}
    
    for patient_id in PATIENT_IDS:
        success = process_patient(patient_id, DATASET_BASE)
        if success:
            results["success"].append(patient_id)
        else:
            results["failed"].append(patient_id)
    
    # Print summary
    print("\n" + "="*70)
    print("REGISTRATION SUMMARY")
    print("="*70)
    print(f"Successfully processed: {len(results['success'])}/{len(PATIENT_IDS)}")
    for p in results["success"]:
        print(f"  ✓ {p}")
    if results["failed"]:
        print(f"\nFailed: {len(results['failed'])}/{len(PATIENT_IDS)}")
        for p in results["failed"]:
            print(f"  ✗ {p}")