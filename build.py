"""
Build Script for PINN Glioma Tumor Growth Modeling

This script:
1. Prepares data for the first three patients (if not already prepared)
   - Runs image registration to align time points to baseline
2. Runs the Phase 1 architecture hyperparameter tuning

Usage:
    python build.py
    python build.py --skip-training    # Only prepare data, skip training
    python build.py --force-prep       # Force re-preparation of data
"""

import os
import sys
import argparse


# =============================================================================
# Configuration
# =============================================================================

# Base paths
DATASET_BASE = "./RHUH-GBM/PKG - RHUH-GBM-nii-v1/RHUH-GBM_nii_v1"

# First three patients for Phase 1 tuning
PATIENT_IDS = ["RHUH-0011", "RHUH-0012", "RHUH-0013", "RHUH-0014", "RHUH-0015"]

# Expected registered files per patient
REGISTERED_FILES = [
    "{patient_id}_1_t1ce_registered.nii.gz",
    "{patient_id}_1_segmentations_registered.nii.gz",
    "{patient_id}_2_t1ce_registered.nii.gz",
    "{patient_id}_2_segmentations_registered.nii.gz",
]


# =============================================================================
# Helper Functions
# =============================================================================

def is_patient_data_prepared(patient_id):
    """
    Check if a patient's data has been prepared (registered).
    
    A patient is considered prepared if:
    - The registered/ folder exists
    - All 4 expected registered files are present
    
    Args:
        patient_id: Patient ID string (e.g., "RHUH-0001")
        
    Returns:
        bool: True if data is fully prepared, False otherwise
    """
    registered_dir = os.path.join(DATASET_BASE, patient_id, "registered")
    
    # Check if registered directory exists
    if not os.path.exists(registered_dir):
        return False
    
    # Check if all expected files exist
    for file_template in REGISTERED_FILES:
        file_name = file_template.format(patient_id=patient_id)
        file_path = os.path.join(registered_dir, file_name)
        if not os.path.exists(file_path):
            return False
    
    return True


def get_preparation_status():
    """
    Get the preparation status for all patients.
    
    Returns:
        dict: {patient_id: bool} indicating if each patient is prepared
    """
    status = {}
    for patient_id in PATIENT_IDS:
        status[patient_id] = is_patient_data_prepared(patient_id)
    return status


def prepare_patient_data(patients_to_prepare):
    """
    Run image registration for specified patients.
    
    Args:
        patients_to_prepare: List of patient IDs to prepare
        
    Returns:
        dict: {"success": [...], "failed": [...]}
    """
    # Import the registration module
    from data_analysis.image_registration import process_patient
    
    results = {"success": [], "failed": []}
    
    for patient_id in patients_to_prepare:
        print(f"\nPreparing data for {patient_id}...")
        success = process_patient(patient_id, DATASET_BASE)
        
        if success:
            results["success"].append(patient_id)
        else:
            results["failed"].append(patient_id)
    
    return results


def run_phase1_training():
    """
    Run the Phase 1 architecture hyperparameter tuning.
    
    Returns:
        bool: True if training completed successfully, False otherwise
    """
    print("\n" + "=" * 70)
    print("STARTING PHASE 1: ARCHITECTURE HYPERPARAMETER TUNING")
    print("=" * 70)
    
    # Import and run the phase 1 training
    try:
        from tuning.phase1_architecture import run_grid_search
        run_grid_search()
        return True
        
    except Exception as e:
        print(f"\nError during Phase 1 training: {e}")
        import traceback
        traceback.print_exc()
        return False


# =============================================================================
# Main Build Function
# =============================================================================

def main():
    """Main build function."""
    parser = argparse.ArgumentParser(
        description="Build script for PINN Glioma Tumor Growth Modeling"
    )
    parser.add_argument(
        "--skip-training",
        action="store_true",
        help="Only prepare data, skip Phase 1 training"
    )
    parser.add_argument(
        "--force-prep",
        action="store_true",
        help="Force re-preparation of data even if already prepared"
    )
    args = parser.parse_args()
    
    print("=" * 70)
    print("PINN GLIOMA BUILD SCRIPT")
    print("=" * 70)
    print(f"Patients: {', '.join(PATIENT_IDS)}")
    print(f"Dataset: {DATASET_BASE}")
    print()
    
    # Step 1: Check data preparation status
    print("-" * 70)
    print("STEP 1: Checking data preparation status...")
    print("-" * 70)
    
    status = get_preparation_status()
    
    for patient_id, is_prepared in status.items():
        status_str = "✓ Prepared" if is_prepared else "✗ Not prepared"
        print(f"  {patient_id}: {status_str}")
    
    # Determine which patients need preparation
    if args.force_prep:
        patients_to_prepare = PATIENT_IDS.copy()
        print(f"\n  Force preparation enabled - will re-prepare all patients")
    else:
        patients_to_prepare = [p for p, is_prepared in status.items() if not is_prepared]
    
    # Step 2: Prepare data if needed
    if patients_to_prepare:
        print("\n" + "-" * 70)
        print(f"STEP 2: Preparing data for {len(patients_to_prepare)} patient(s)...")
        print("-" * 70)
        
        prep_results = prepare_patient_data(patients_to_prepare)
        
        print("\n--- Data Preparation Summary ---")
        print(f"  Successful: {len(prep_results['success'])}")
        for p in prep_results["success"]:
            print(f"    ✓ {p}")
        
        if prep_results["failed"]:
            print(f"  Failed: {len(prep_results['failed'])}")
            for p in prep_results["failed"]:
                print(f"    ✗ {p}")
            print("\nError: Some patients failed data preparation. Aborting.")
            sys.exit(1)
    else:
        print("\n  All patient data is already prepared. Skipping preparation step.")
    
    # Step 3: Run Phase 1 training
    if args.skip_training:
        print("\n" + "-" * 70)
        print("STEP 3: Skipping Phase 1 training (--skip-training flag set)")
        print("-" * 70)
    else:
        print("\n" + "-" * 70)
        print("STEP 3: Running Phase 1 Architecture Tuning...")
        print("-" * 70)
        
        success = run_phase1_training()
        
        if not success:
            print("\nError: Phase 1 training failed.")
            sys.exit(1)
    
    # Final summary
    print("\n" + "=" * 70)
    print("BUILD COMPLETE")
    print("=" * 70)
    print("✓ Data prepared for all patients")
    if not args.skip_training:
        print("✓ Phase 1 architecture tuning completed")
        print(f"\nResults saved to: ./tuning/results/")


if __name__ == "__main__":
    main()
