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


# --- Main execution ---
if __name__ == "__main__":
    
    # --- --- --- --- --- --- --- --- --- --- --- --- --- --- --- ---
    # RHUH-GBM Dataset Configuration
    # Testing with first patient (RHUH-0001) across time points (0, 1, 2)
    # Modality: T1 Contrast Enhanced (t1ce) | Segmentations: segmentations
    # --- --- --- --- --- --- --- --- --- --- --- --- --- --- --- ---
    
    PATIENT_ID = "RHUH-0001"
    DATASET_BASE = "./RHUH-GBM/PKG - RHUH-GBM-nii-v1/RHUH-GBM_nii_v1"
    
    # The "anchor" scan (baseline, time point 0)
    FIXED_SCAN = os.path.join(
        DATASET_BASE, PATIENT_ID, "0", f"{PATIENT_ID}_0_t1ce.nii.gz"
    )
    FIXED_MASK = os.path.join(
        DATASET_BASE, PATIENT_ID, "0", f"{PATIENT_ID}_0_segmentations.nii.gz"
    )
    
    # Time point 1 (post-op or follow-up)
    MOVING_SCAN_TP1 = os.path.join(
        DATASET_BASE, PATIENT_ID, "1", f"{PATIENT_ID}_1_t1ce.nii.gz"
    )
    MOVING_MASK_TP1 = os.path.join(
        DATASET_BASE, PATIENT_ID, "1", f"{PATIENT_ID}_1_segmentations.nii.gz"
    )
    
    # Time point 2 (final follow-up)
    MOVING_SCAN_TP2 = os.path.join(
        DATASET_BASE, PATIENT_ID, "2", f"{PATIENT_ID}_2_t1ce.nii.gz"
    )
    MOVING_MASK_TP2 = os.path.join(
        DATASET_BASE, PATIENT_ID, "2", f"{PATIENT_ID}_2_segmentations.nii.gz"
    )
    
    # Define output directory for this patient
    OUTPUT_DIR = os.path.join(DATASET_BASE, PATIENT_ID, "registered")
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)

    OUTPUT_SCAN_TP1 = os.path.join(OUTPUT_DIR, f"{PATIENT_ID}_1_t1ce_registered.nii.gz")
    OUTPUT_MASK_TP1 = os.path.join(OUTPUT_DIR, f"{PATIENT_ID}_1_segmentations_registered.nii.gz")
    
    OUTPUT_SCAN_TP2 = os.path.join(OUTPUT_DIR, f"{PATIENT_ID}_2_t1ce_registered.nii.gz")
    OUTPUT_MASK_TP2 = os.path.join(OUTPUT_DIR, f"{PATIENT_ID}_2_segmentations_registered.nii.gz")
    
    print(f"Patient: {PATIENT_ID}")
    print(f"Dataset base: {DATASET_BASE}")
    print(f"Output directory: {OUTPUT_DIR}\n")
    
    # --- --- --- --- --- --- --- --- --- --- --- --- --- --- --- ---
    
    # Check if all required files exist before running
    required_files = [FIXED_SCAN, FIXED_MASK, MOVING_SCAN_TP1, MOVING_MASK_TP1, 
                      MOVING_SCAN_TP2, MOVING_MASK_TP2]
    missing_files = [f for f in required_files if not os.path.exists(f)]
    
    if missing_files:
        print("Error: Missing files:")
        for f in missing_files:
            print(f"  - {f}")
        print("\nPlease verify the RHUH-GBM dataset structure and paths.")
    else:
        try:
            # --- Process Time Point 1 (TP1) ---
            print("\n--- Processing Time Point 1 ---")
            transform_tp1 = register_scans(
                FIXED_SCAN, MOVING_SCAN_TP1, OUTPUT_SCAN_TP1
            )
            
            # Apply the *same* transform to the TP1 MASK
            apply_transform_to_mask(
                MOVING_MASK_TP1, FIXED_SCAN, transform_tp1, OUTPUT_MASK_TP1
            )

            # --- Process Time Point 2 (TP2) ---
            print("\n--- Processing Time Point 2 ---")
            transform_tp2 = register_scans(
                FIXED_SCAN, MOVING_SCAN_TP2, OUTPUT_SCAN_TP2
            )
            
            # Apply the *same* transform to the TP2 MASK
            apply_transform_to_mask(
                MOVING_MASK_TP2, FIXED_SCAN, transform_tp2, OUTPUT_MASK_TP2
            )
            
            print(f"\n--- Registration Complete for Patient {PATIENT_ID} ---")
            print(f"Outputs saved to: {OUTPUT_DIR}")

        except Exception as e:
            print(f"\nAn error occurred during registration.")
            print(f"Error details: {e}")
            import traceback
            traceback.print_exc()
            print("\nPlease ensure SimpleITK is installed: pip install SimpleITK")