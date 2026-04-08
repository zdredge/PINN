"""
Parameter Recovery Script

Extracts the learned Fisher-Kolmogorov physics parameters (D and rho)
from trained PINN checkpoints saved during Phase 1 architecture tuning.

Each checkpoint dict contains:
    - model_state_dict: network weights
    - patient_id, hidden_layers, hidden_neurons: architecture info
    - D: diffusion coefficient (mm²/day)
    - rho: proliferation rate (1/day)
    - dice, nsd: evaluation metrics
    - run_timestamp: when the model was trained

Usage:
    python parameter_recovery.py
"""

import os
import glob
import torch
import pandas as pd


# =============================================================================
# Configuration
# =============================================================================

MODELS_DIR = "./models"
OUTPUT_CSV = "./recovered_physics_parameters.csv"
OUTPUT_CSV_BACKUP = "./recovered_physics_parameters_new.csv"

# Biologically plausible ranges for GBM (from hyperparameters.py)
D_RANGE = (0.001, 1.0)    # mm²/day
RHO_RANGE = (0.001, 0.5)  # 1/day


# =============================================================================
# Recovery
# =============================================================================

def recover_parameters(models_dir=MODELS_DIR):
    """
    Load all patient checkpoints and extract D and rho values.

    Returns:
        pd.DataFrame with columns:
            patient_id, hidden_layers, hidden_neurons,
            recovered_d, recovered_rho, source_dice, source_nsd,
            d_plausible, rho_plausible, run_timestamp
    """
    checkpoint_paths = sorted(glob.glob(os.path.join(models_dir, "*_best.pt")))

    if not checkpoint_paths:
        raise FileNotFoundError(f"No *_best.pt files found in {models_dir}")

    print(f"Found {len(checkpoint_paths)} checkpoint(s) in {models_dir}\n")

    rows = []
    for path in checkpoint_paths:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)

        patient_id = ckpt["patient_id"]
        D = ckpt["D"]
        rho = ckpt["rho"]

        row = {
            "patient_id": patient_id,
            "hidden_layers": ckpt["hidden_layers"],
            "hidden_neurons": ckpt["hidden_neurons"],
            "recovered_d": D,
            "recovered_rho": rho,
            "source_dice": ckpt.get("dice"),
            "source_nsd": ckpt.get("nsd"),
            "d_plausible": D_RANGE[0] <= D <= D_RANGE[1],
            "rho_plausible": RHO_RANGE[0] <= rho <= RHO_RANGE[1],
            "run_timestamp": ckpt.get("run_timestamp", ""),
        }
        rows.append(row)

        flag = ""
        if not row["d_plausible"] or not row["rho_plausible"]:
            flag = "  ⚠ outside plausible range"
        print(f"  {patient_id}:  D={D:.6f}  rho={rho:.6f}  dice={row['source_dice']:.4f}{flag}")

    df = pd.DataFrame(rows)
    return df


# =============================================================================
# Summary
# =============================================================================

def print_summary(df):
    """Print aggregate statistics for the recovered parameters."""
    print("\n" + "=" * 65)
    print("RECOVERED PARAMETER SUMMARY")
    print("=" * 65)
    print(f"  Patients:         {len(df)}")
    print(f"  D  mean ± std:    {df['recovered_d'].mean():.6f} ± {df['recovered_d'].std():.6f}")
    print(f"  D  range:         [{df['recovered_d'].min():.6f}, {df['recovered_d'].max():.6f}]")
    print(f"  rho mean ± std:   {df['recovered_rho'].mean():.6f} ± {df['recovered_rho'].std():.6f}")
    print(f"  rho range:        [{df['recovered_rho'].min():.6f}, {df['recovered_rho'].max():.6f}]")

    n_d_flag = (~df["d_plausible"]).sum()
    n_rho_flag = (~df["rho_plausible"]).sum()
    if n_d_flag or n_rho_flag:
        print(f"\n  ⚠ {n_d_flag} patient(s) with D outside {D_RANGE}")
        print(f"  ⚠ {n_rho_flag} patient(s) with rho outside {RHO_RANGE}")
    else:
        print("\n  All values within biologically plausible ranges.")
    print("=" * 65)


# =============================================================================
# Main
# =============================================================================

if __name__ == "__main__":
    df = recover_parameters()
    print_summary(df)

    try:
        df.to_csv(OUTPUT_CSV, index=False)
        print(f"\nSaved to {OUTPUT_CSV}")
    except PermissionError:
        df.to_csv(OUTPUT_CSV_BACKUP, index=False)
        print(f"\n{OUTPUT_CSV} is locked — saved to {OUTPUT_CSV_BACKUP} instead.")
