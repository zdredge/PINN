"""
Phase 1: Architectural Hyperparameter Tuning

Grid search over network architecture parameters:
- hidden_layers: [3, 4, 5, 6, 7, 8]
- hidden_neurons: [32, 64, 128, 256]

Metrics tracked:
- Dice Similarity Coefficient (DSC)
- Normalized Surface Distance (NSD)
- Training runtime (seconds)

Evaluated on the first 3 patients (RHUH-0001, RHUH-0002, RHUH-0003)
at the final timepoint only (t=60 days).
"""

import os
import sys
import time
import itertools
import pandas as pd
import numpy as np
import torch
import torch.amp
from datetime import datetime
from tqdm import tqdm

# Enable cuDNN auto-tuning for faster convolutions
torch.backends.cudnn.benchmark = True

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from torch.utils.data import DataLoader

from architectures.pinn_model import GliomaPINN, FisherKolmogorovPINN
from data_analysis.dataset_preparation import (
    load_patient_data,
    GliomaPINNDataset,
    get_collocation_points,
    get_postop_time_days
)
from evaluation.evaluate_pinn import evaluate_timepoint


# =============================================================================
# Configuration
# =============================================================================

# Grid search parameters
HIDDEN_LAYERS_GRID = [3, 4, 5, 6, 7, 8]
HIDDEN_NEURONS_GRID = [32, 64, 128, 256]

# Patients to tune on
PATIENT_IDS = ["RHUH-0011", "RHUH-0012", "RHUH-0013", "RHUH-0014", "RHUH-0015"]

# Dataset path
DATASET_BASE = "./RHUH-GBM/PKG - RHUH-GBM-nii-v1/RHUH-GBM_nii_v1"

# Training parameters (fixed for phase 1)
EPOCHS = 200  # Reduced for faster tuning
LEARNING_RATE = 1e-3
LAMBDA_DATA = 1.0
LAMBDA_PHYSICS = 1.0  # Updated default
N_COLLOCATION = 5000
BATCH_SIZE = 4096

# Early stopping parameters
EARLY_STOP_PATIENCE = 100  # Epochs without improvement before stopping
EARLY_STOP_MIN_DELTA = 1e-6  # Minimum change to qualify as improvement

# Evaluation parameters
EVAL_THRESHOLD = 0.15

# Output directory
RESULTS_DIR = "./tuning/results"
MODELS_DIR = "./tuning/results/models"
CUMULATIVE_CSV = "./tuning/results/phase1_results_all.csv"


# =============================================================================
# Helper: Compute Domain Bounds
# =============================================================================

def compute_domain_bounds(dataset):
    """Compute spatial and temporal bounds from dataset."""
    coords = dataset.coords  # GliomaPINNDataset uses 'coords' not 'coordinates'
    
    bounds = {
        'x': (coords[:, 0].min(), coords[:, 0].max()),
        'y': (coords[:, 1].min(), coords[:, 1].max()),
        'z': (coords[:, 2].min(), coords[:, 2].max()),
        't': (coords[:, 3].min(), coords[:, 3].max())
    }
    
    return bounds


# =============================================================================
# Helper: Load Existing Best Scores
# =============================================================================

def load_existing_best_scores():
    """
    Load existing best Dice scores per patient from cumulative CSV.
    
    Returns:
        dict: {patient_id: best_dice_score} for all patients with prior results
    """
    best_scores = {}
    
    if os.path.exists(CUMULATIVE_CSV):
        try:
            df = pd.read_csv(CUMULATIVE_CSV)
            if 'dice' in df.columns and 'patient_id' in df.columns:
                # Get best Dice per patient
                for patient_id in df['patient_id'].unique():
                    patient_df = df[df['patient_id'] == patient_id]
                    valid_dice = patient_df['dice'].dropna()
                    if len(valid_dice) > 0:
                        best_scores[patient_id] = valid_dice.max()
        except Exception as e:
            print(f"Warning: Could not load existing results: {e}")
    
    return best_scores


# =============================================================================
# Early Stopping Callback
# =============================================================================

class EarlyStopping:
    """
    Early stopping to terminate training when loss plateaus.
    """
    def __init__(self, patience=100, min_delta=1e-6):
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float('inf')
        self.epochs_without_improvement = 0
        self.should_stop = False
    
    def __call__(self, loss):
        """
        Check if training should stop.
        
        Args:
            loss: Current epoch loss
            
        Returns:
            True if training should stop, False otherwise
        """
        if loss < self.best_loss - self.min_delta:
            self.best_loss = loss
            self.epochs_without_improvement = 0
        else:
            self.epochs_without_improvement += 1
            
        if self.epochs_without_improvement >= self.patience:
            self.should_stop = True
            
        return self.should_stop
    
    def reset(self):
        """Reset the early stopping state."""
        self.best_loss = float('inf')
        self.epochs_without_improvement = 0
        self.should_stop = False


# =============================================================================
# Training Function with Early Stopping
# =============================================================================

def train_with_early_stopping(
    dataloader,
    dataset,
    hidden_layers,
    hidden_neurons,
    epochs=EPOCHS,
    lr=LEARNING_RATE,
    lambda_data=LAMBDA_DATA,
    lambda_physics=LAMBDA_PHYSICS,
    n_collocation=N_COLLOCATION,
    patience=EARLY_STOP_PATIENCE,
    min_delta=EARLY_STOP_MIN_DELTA,
    device=None,
    verbose=False
):
    """
    Train PINN with early stopping.
    
    Returns:
        pinn: Trained model
        final_loss: Best loss achieved
        epochs_trained: Number of epochs actually trained
        early_stopped: Whether training stopped early
    """
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Create model
    model = GliomaPINN(hidden_layers=hidden_layers, hidden_neurons=hidden_neurons)
    
    # Note: torch.compile is disabled because PINNs require create_graph=True
    # for physics loss (second-order derivatives), which is incompatible with
    # compiled models' donated buffer optimization.
    
    # Create PINN trainer
    pinn = FisherKolmogorovPINN(
        model=model,
        D=0.1,
        rho=0.1,
        lambda_data=lambda_data,
        lambda_physics=lambda_physics,
        device=device
    )
    
    # Compute domain bounds
    bounds = compute_domain_bounds(dataset)
    
    # Create optimizer and scheduler
    optimizer = pinn.get_optimizer(lr=lr, include_pde_params=True)
    scheduler = pinn.get_scheduler(optimizer, step_size=1000, gamma=0.9)
    
    # Mixed precision scaler
    scaler = torch.amp.GradScaler('cuda', enabled=(device == 'cuda'))
    
    # Early stopping
    early_stopping = EarlyStopping(patience=patience, min_delta=min_delta)
    
    best_loss = float('inf')
    epochs_trained = 0
    early_stopped = False
    
    # Training loop
    iterator = range(epochs)
    if verbose:
        iterator = tqdm(iterator, desc="Training", leave=False)
    
    for epoch in iterator:
        epoch_total_loss = 0.0
        n_batches = 0
        
        # Generate fresh collocation points each epoch (random sampling)
        collocation = get_collocation_points(bounds, n_collocation, device)
        
        # Compute physics loss every N batches for efficiency
        PHYSICS_EVERY_N = 10
        
        for batch_coords, batch_density in dataloader:
            batch_coords = batch_coords.to(device, non_blocking=True)
            batch_density = batch_density.to(device, non_blocking=True)
            
            optimizer.zero_grad(set_to_none=True)
            
            # Mixed precision forward pass
            with torch.amp.autocast('cuda', enabled=(device == 'cuda')):
                # Compute data loss every batch
                data_loss = pinn.data_loss(batch_coords, batch_density)
                
                # Compute physics loss every N batches (expensive operation)
                if n_batches % PHYSICS_EVERY_N == 0:
                    physics_loss = pinn.physics_loss(collocation)
                    # Scale physics by N since we compute it less frequently  
                    total_loss = lambda_data * data_loss + lambda_physics * physics_loss * PHYSICS_EVERY_N
                else:
                    total_loss = lambda_data * data_loss
            
            # Scaled backward pass and optimizer step
            scaler.scale(total_loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(pinn.model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            
            epoch_total_loss += total_loss.item()
            n_batches += 1
        
        epoch_total_loss /= n_batches
        scheduler.step()
        
        # Track best loss
        if epoch_total_loss < best_loss:
            best_loss = epoch_total_loss
        
        epochs_trained = epoch + 1
        
        # Check early stopping
        if early_stopping(epoch_total_loss):
            early_stopped = True
            if verbose:
                tqdm.write(f"  Early stopping at epoch {epochs_trained}")
            break
    
    return pinn, best_loss, epochs_trained, early_stopped


# =============================================================================
# Single Trial Execution
# =============================================================================

def run_trial(
    patient_id,
    hidden_layers,
    hidden_neurons,
    device=None
):
    """
    Run a single trial with given architecture parameters.
    
    Returns:
        dict with trial results
    """
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Get patient-specific time points from clinical data
    time_days = get_postop_time_days(patient_id)
    
    # Load patient data
    data = load_patient_data(
        patient_id, 
        DATASET_BASE, 
        time_days=time_days, 
        include_preop=False
    )
    dataset = GliomaPINNDataset(data)
    dataloader = DataLoader(
        dataset, 
        batch_size=BATCH_SIZE, 
        shuffle=True, 
        num_workers=4,
        pin_memory=True,
        persistent_workers=False,
        prefetch_factor=2
    )
    
    # Train with timing
    start_time = time.perf_counter()
    
    pinn, final_loss, epochs_trained, early_stopped = train_with_early_stopping(
        dataloader=dataloader,
        dataset=dataset,
        hidden_layers=hidden_layers,
        hidden_neurons=hidden_neurons,
        device=device,
        verbose=False
    )
    
    runtime_seconds = time.perf_counter() - start_time
    
    # Evaluate at final timepoint (recurrence scan, index 1)
    metrics, _, _ = evaluate_timepoint(
        pinn=pinn,
        patient_id=patient_id,
        dataset_base=DATASET_BASE,
        time_idx=1,  # Final timepoint
        time_days=list(time_days),
        threshold=EVAL_THRESHOLD,
        device=device
    )
    
    return {
        'patient_id': patient_id,
        'hidden_layers': hidden_layers,
        'hidden_neurons': hidden_neurons,
        'time_delta_days': time_days[1],  # Days between post-op and recurrence
        'dice': metrics['dice'],
        'nsd': metrics['surface_distance'],
        'nsd_mm': metrics['surface_distance_mm'],
        'final_loss': final_loss,
        'epochs_trained': epochs_trained,
        'early_stopped': early_stopped,
        'runtime_seconds': runtime_seconds
    }, pinn


# =============================================================================
# Grid Search
# =============================================================================

def run_grid_search():
    """
    Execute the full grid search across all configurations and patients.
    """
    # Setup
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\n{'='*70}")
    print("Phase 1: Architectural Hyperparameter Tuning")
    print('='*70)
    print(f"Device: {device}")
    print(f"Patients: {PATIENT_IDS}")
    print(f"Hidden Layers: {HIDDEN_LAYERS_GRID}")
    print(f"Hidden Neurons: {HIDDEN_NEURONS_GRID}")
    print(f"Max Epochs: {EPOCHS}")
    print(f"Early Stopping Patience: {EARLY_STOP_PATIENCE}")
    print('='*70)
    
    # Create results directory
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)
    
    # Load existing best scores per patient
    existing_best_scores = load_existing_best_scores()
    if existing_best_scores:
        print(f"\nLoaded existing best scores for {len(existing_best_scores)} patient(s)")
        for pid, score in existing_best_scores.items():
            print(f"  {pid}: DSC={score:.4f}")
    
    # Generate all configurations
    configs = list(itertools.product(PATIENT_IDS, HIDDEN_LAYERS_GRID, HIDDEN_NEURONS_GRID))
    total_trials = len(configs)
    
    print(f"\nTotal trials: {total_trials}")
    print(f"({len(PATIENT_IDS)} patients x {len(HIDDEN_LAYERS_GRID)} layers x {len(HIDDEN_NEURONS_GRID)} neurons)\n")
    
    # Estimate time
    est_time_per_trial = 60  # Rough estimate: 60 seconds per trial
    est_total_time = total_trials * est_time_per_trial
    print(f"Estimated time: ~{est_total_time // 60} minutes ({est_total_time // 3600:.1f} hours)\n")
    
    # Results storage
    results = []
    
    # Track best model per patient: {patient_id: {'dice': score, 'pinn': model, 'config': dict}}
    best_per_patient = {}
    # Initialize with existing best scores (models will be updated only if we beat them)
    for pid, score in existing_best_scores.items():
        best_per_patient[pid] = {'dice': score, 'pinn': None, 'config': None}
    
    # Progress bar for overall grid search
    pbar = tqdm(configs, desc="Grid Search", unit="trial")
    
    for patient_id, hidden_layers, hidden_neurons in pbar:
        # Update progress bar description
        pbar.set_description(
            f"Patient: {patient_id} | Layers: {hidden_layers} | Neurons: {hidden_neurons}"
        )
        
        try:
            trial_result, pinn = run_trial(
                patient_id=patient_id,
                hidden_layers=hidden_layers,
                hidden_neurons=hidden_neurons,
                device=device
            )
            results.append(trial_result)
            
            # Track best model per patient by Dice score
            pid = trial_result['patient_id']
            current_dice = trial_result['dice']
            
            # Check if this beats existing best for this patient
            if pid not in best_per_patient or current_dice > best_per_patient[pid]['dice']:
                best_per_patient[pid] = {
                    'dice': current_dice,
                    'pinn': pinn,
                    'config': trial_result
                }
            
            # Log result
            pbar.set_postfix({
                'DSC': f"{trial_result['dice']:.4f}",
                'NSD': f"{trial_result['nsd']:.2f}",
                'Time': f"{trial_result['runtime_seconds']:.1f}s"
            })
            
        except Exception as e:
            print(f"\n  ERROR in trial: {e}")
            results.append({
                'patient_id': patient_id,
                'hidden_layers': hidden_layers,
                'hidden_neurons': hidden_neurons,
                'dice': np.nan,
                'nsd': np.nan,
                'nsd_mm': np.nan,
                'final_loss': np.nan,
                'epochs_trained': 0,
                'early_stopped': False,
                'runtime_seconds': 0,
                'error': str(e)
            })
    
    # Convert to DataFrame
    df = pd.DataFrame(results)
    
    # Add timestamp column to track when each trial was run
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    df['run_timestamp'] = timestamp
    
    # Save timestamped backup
    csv_path = os.path.join(RESULTS_DIR, f"phase1_results_{timestamp}.csv")
    df.to_csv(csv_path, index=False)
    print(f"\nRun results saved to: {csv_path}")
    
    # Append to cumulative CSV (or create if doesn't exist)
    if os.path.exists(CUMULATIVE_CSV):
        existing_df = pd.read_csv(CUMULATIVE_CSV)
        combined_df = pd.concat([existing_df, df], ignore_index=True)
    else:
        combined_df = df
    combined_df.to_csv(CUMULATIVE_CSV, index=False)
    print(f"Cumulative results updated: {CUMULATIVE_CSV} ({len(combined_df)} total trials)")
    
    # Also save as latest (this run only)
    latest_path = os.path.join(RESULTS_DIR, "phase1_results_latest.csv")
    df.to_csv(latest_path, index=False)
    
    # Save best model per patient (only if we have a new best)
    models_saved = 0
    for pid, data in best_per_patient.items():
        if data['pinn'] is not None:  # Only save if we trained a new best this run
            model_path = os.path.join(MODELS_DIR, f"{pid}_best.pt")
            
            # Get the underlying model (unwrap if compiled)
            model_to_save = data['pinn'].model
            if hasattr(model_to_save, '_orig_mod'):
                model_to_save = model_to_save._orig_mod
            
            checkpoint = {
                'model_state_dict': model_to_save.state_dict(),
                'patient_id': pid,
                'hidden_layers': data['config']['hidden_layers'],
                'hidden_neurons': data['config']['hidden_neurons'],
                'D': data['pinn'].D.item() if hasattr(data['pinn'].D, 'item') else data['pinn'].D,
                'rho': data['pinn'].rho.item() if hasattr(data['pinn'].rho, 'item') else data['pinn'].rho,
                'dice': data['config']['dice'],
                'nsd': data['config']['nsd'],
                'run_timestamp': timestamp,
            }
            torch.save(checkpoint, model_path)
            models_saved += 1
            print(f"Best model for {pid} saved: {model_path} (DSC={data['dice']:.4f})")
    
    if models_saved == 0:
        print("No models improved upon existing bests - no models saved this run.")
    
    # Print summary
    print_summary(df)
    
    return df


def print_summary(df):
    """
    Print summary of grid search results.
    """
    print("\n" + "="*70)
    print("GRID SEARCH SUMMARY")
    print("="*70)
    
    # Filter out failed trials
    df_valid = df[df['dice'].notna()]
    
    if len(df_valid) == 0:
        print("No valid trials completed.")
        return
    
    # Best config per patient
    print("\nBest Configuration per Patient (by DSC):")
    print("-"*70)
    for patient_id in PATIENT_IDS:
        patient_df = df_valid[df_valid['patient_id'] == patient_id]
        if len(patient_df) > 0:
            best_row = patient_df.loc[patient_df['dice'].idxmax()]
            print(f"  {patient_id}:")
            print(f"    Layers: {int(best_row['hidden_layers'])}, Neurons: {int(best_row['hidden_neurons'])}")
            print(f"    DSC: {best_row['dice']:.4f}, NSD: {best_row['nsd']:.2f} mm")
            print(f"    Runtime: {best_row['runtime_seconds']:.1f}s, Epochs: {int(best_row['epochs_trained'])}")
    
    # Aggregate stats by architecture
    print("\nMean DSC by Architecture (across patients):")
    print("-"*70)
    
    agg = df_valid.groupby(['hidden_layers', 'hidden_neurons']).agg({
        'dice': ['mean', 'std'],
        'nsd': 'mean',
        'runtime_seconds': 'mean',
        'epochs_trained': 'mean'
    }).round(4)
    
    agg.columns = ['dice_mean', 'dice_std', 'nsd_mean', 'runtime_mean', 'epochs_mean']
    agg = agg.sort_values('dice_mean', ascending=False)
    
    print(f"{'Layers':>8} {'Neurons':>8} {'DSC Mean':>10} {'DSC Std':>10} {'NSD Mean':>10} {'Runtime':>10}")
    print("-"*70)
    for (layers, neurons), row in agg.iterrows():
        print(f"{layers:>8} {neurons:>8} {row['dice_mean']:>10.4f} {row['dice_std']:>10.4f} "
              f"{row['nsd_mean']:>10.2f} {row['runtime_mean']:>10.1f}s")
    
    # Overall best
    print("\n" + "="*70)
    print("RECOMMENDED CONFIGURATION:")
    print("="*70)
    
    # Get best by mean DSC across patients
    best_config = agg['dice_mean'].idxmax()
    best_layers, best_neurons = best_config
    best_stats = agg.loc[best_config]
    
    print(f"  Hidden Layers: {best_layers}")
    print(f"  Hidden Neurons: {best_neurons}")
    print(f"  Mean DSC: {best_stats['dice_mean']:.4f} +/- {best_stats['dice_std']:.4f}")
    print(f"  Mean NSD: {best_stats['nsd_mean']:.2f} mm")
    print(f"  Mean Runtime: {best_stats['runtime_mean']:.1f}s")
    print("="*70 + "\n")


# =============================================================================
# Main
# =============================================================================

if __name__ == "__main__":
    run_grid_search()
