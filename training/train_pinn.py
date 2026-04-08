"""
Training script for the Glioma PINN model.

This module handles the training loop, integrating the PINN model
with the prepared dataset and Fisher-Kolmogorov physics constraints.
"""

import torch
import numpy as np
import os
from datetime import datetime
from tqdm import tqdm

from architectures.pinn_model import (
    GliomaPINN, 
    FisherKolmogorovPINN, 
    print_model_summary,
    compute_domain_bounds
)
from data_analysis.dataset_preparation import (
    prepare_pinn_data,
    get_collocation_points,
    load_patient_data,
    GliomaPINNDataset,
    POSTOP_TIME_DAYS
)


def train_pinn(
    dataloader,
    dataset,
    epochs=5000,
    lr=1e-3,
    lambda_data=1.0,
    lambda_physics=0.1,
    n_collocation=5000,
    hidden_layers=5,
    hidden_neurons=64,
    save_dir="./checkpoints",
    device=None,
    log_interval=100,
    save_interval=500,
    resume=True
):
    """
    Train the PINN model.
    
    Args:
        dataloader: PyTorch DataLoader with training data
        dataset: GliomaPINNDataset for computing domain bounds
        epochs: Number of training epochs
        lr: Learning rate
        lambda_data: Weight for data loss
        lambda_physics: Weight for physics loss
        n_collocation: Number of collocation points per batch
        hidden_layers: Number of hidden layers in the network
        hidden_neurons: Number of neurons per hidden layer
        save_dir: Directory to save checkpoints
        device: Computation device
        log_interval: Epochs between logging
        save_interval: Epochs between saving checkpoints
        resume: Whether to resume from latest checkpoint if available
    
    Returns:
        Trained PINN trainer object
    """
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Create checkpoint directory
    os.makedirs(save_dir, exist_ok=True)
    
    # Check for existing checkpoint to resume from
    start_epoch = 0
    best_loss = float('inf')
    
    if resume:
        latest_checkpoint = find_latest_checkpoint(save_dir)
        if latest_checkpoint:
            pinn, optimizer, scheduler, start_epoch, best_loss = resume_from_checkpoint(
                latest_checkpoint, lr=lr, device=device,
                hidden_layers=hidden_layers, hidden_neurons=hidden_neurons
            )
        else:
            print("No checkpoint found. Starting training from scratch.")
            resume = False  # Fall through to fresh start
    
    if not resume or start_epoch == 0:
        print(f"\n{'='*60}")
        print("PINN Training Configuration")
        print('='*60)
        print(f"Device: {device}")
        print(f"Epochs: {epochs}")
        print(f"Learning Rate: {lr}")
        print(f"Lambda Data: {lambda_data}")
        print(f"Lambda Physics: {lambda_physics}")
        print(f"Collocation Points: {n_collocation}")
        print(f"Hidden Layers: {hidden_layers}")
        print(f"Hidden Neurons: {hidden_neurons}")
        print('='*60 + "\n")
        
        # Create model
        model = GliomaPINN(hidden_layers=hidden_layers, hidden_neurons=hidden_neurons)
        print_model_summary(model)
        
        # Create PINN trainer
        pinn = FisherKolmogorovPINN(
            model=model,
            D=0.1,
            rho=0.1,
            lambda_data=lambda_data,
            lambda_physics=lambda_physics,
            device=device
        )
        
        # Compute domain bounds for collocation points
        bounds = compute_domain_bounds(dataset)
        print("Domain Bounds:")
        for key, (min_val, max_val) in bounds.items():
            print(f"  {key}: [{min_val:.2f}, {max_val:.2f}]")
        
        # Create optimizer with learnable PDE parameters
        optimizer = pinn.get_optimizer(lr=lr, include_pde_params=True)
        scheduler = pinn.get_scheduler(optimizer, step_size=1000, gamma=0.9)
        
        start_epoch = 0
        best_loss = float('inf')
    
    # Compute domain bounds for collocation points (needed for both fresh start and resume)
    bounds = compute_domain_bounds(dataset)
    
    # Check if training is already complete
    if start_epoch >= epochs:
        print(f"\nTraining already complete (epoch {start_epoch}/{epochs}).")
        print("Use a higher epoch count or delete checkpoints to retrain.")
        return pinn
    
    # Training loop
    remaining_epochs = epochs - start_epoch
    print(f"\nStarting training from epoch {start_epoch + 1} to {epochs} ({remaining_epochs} epochs remaining)...")
    
    for epoch in tqdm(range(start_epoch, epochs), desc="Training", initial=start_epoch, total=epochs):
        epoch_data_loss = 0.0
        epoch_physics_loss = 0.0
        epoch_total_loss = 0.0
        n_batches = 0
        
        for batch_coords, batch_density in dataloader:
            # Move to device
            batch_coords = batch_coords.to(device)
            batch_density = batch_density.to(device)
            
            # Generate collocation points
            collocation = get_collocation_points(bounds, n_collocation, device)
            
            # Zero gradients
            optimizer.zero_grad()
            
            # Compute losses
            total_loss, data_loss, physics_loss = pinn.total_loss(
                batch_coords, batch_density, collocation
            )
            
            # Backward pass
            total_loss.backward()
            
            # Gradient clipping for stability
            torch.nn.utils.clip_grad_norm_(pinn.model.parameters(), max_norm=1.0)
            
            # Optimizer step
            optimizer.step()
            
            # Accumulate losses
            epoch_data_loss += data_loss.item()
            epoch_physics_loss += physics_loss.item()
            epoch_total_loss += total_loss.item()
            n_batches += 1
        
        # Average losses
        epoch_data_loss /= n_batches
        epoch_physics_loss /= n_batches
        epoch_total_loss /= n_batches
        
        # Update scheduler
        scheduler.step()
        
        # Record history
        pinn.loss_history['data'].append(epoch_data_loss)
        pinn.loss_history['physics'].append(epoch_physics_loss)
        pinn.loss_history['total'].append(epoch_total_loss)
        
        # Logging
        if (epoch + 1) % log_interval == 0:
            tqdm.write(
                f"Epoch {epoch+1:5d} | "
                f"Total: {epoch_total_loss:.6f} | "
                f"Data: {epoch_data_loss:.6f} | "
                f"Physics: {epoch_physics_loss:.6f} | "
                f"D: {pinn.D.item():.4f} | "
                f"ρ: {pinn.rho.item():.4f}"
            )
        
        # Save best model
        if epoch_total_loss < best_loss:
            best_loss = epoch_total_loss
            save_checkpoint(pinn, optimizer, scheduler, epoch, save_dir, "best_model.pt")
        
        # Periodic checkpoint
        if (epoch + 1) % save_interval == 0:
            save_checkpoint(pinn, optimizer, scheduler, epoch, save_dir, f"checkpoint_epoch_{epoch+1}.pt")
    
    # Save final model
    save_checkpoint(pinn, optimizer, scheduler, epochs, save_dir, "final_model.pt")
    
    print("\n" + "="*60)
    print("Training Complete!")
    print(f"Best Loss: {best_loss:.6f}")
    print(f"Final D (diffusion): {pinn.D.item():.4f}")
    print(f"Final ρ (proliferation): {pinn.rho.item():.4f}")
    print("="*60 + "\n")
    
    return pinn


def save_checkpoint(pinn, optimizer, scheduler, epoch, save_dir, filename):
    """Save model checkpoint."""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': pinn.model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
        'D': pinn.D.item(),  # Save the actual (positive) value
        'rho': pinn.rho.item(),  # Save the actual (positive) value
        '_D_raw': pinn._D_raw.item(),  # Also save raw for exact restoration
        '_rho_raw': pinn._rho_raw.item(),
        'loss_history': pinn.loss_history,
        'lambda_data': pinn.lambda_data,
        'lambda_physics': pinn.lambda_physics,
        'hidden_layers': pinn.model.hidden_layers,
        'hidden_neurons': pinn.model.hidden_neurons
    }
    path = os.path.join(save_dir, filename)
    torch.save(checkpoint, path)


def load_checkpoint(checkpoint_path, device=None, hidden_layers=5, hidden_neurons=64):
    """
    Load a trained model from checkpoint.
    
    Args:
        checkpoint_path: Path to checkpoint file
        device: Computation device
        hidden_layers: Number of hidden layers (used if not in checkpoint)
        hidden_neurons: Neurons per layer (used if not in checkpoint)
    
    Returns:
        Loaded PINN trainer
    """
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    
    # Get architecture from checkpoint or use defaults
    hl = checkpoint.get('hidden_layers', hidden_layers)
    hn = checkpoint.get('hidden_neurons', hidden_neurons)
    
    # Recreate model
    model = GliomaPINN(hidden_layers=hl, hidden_neurons=hn)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # Recreate PINN trainer with saved D and rho values
    pinn = FisherKolmogorovPINN(
        model=model,
        D=checkpoint['D'],
        rho=checkpoint['rho'],
        lambda_data=checkpoint['lambda_data'],
        lambda_physics=checkpoint['lambda_physics'],
        device=device
    )
    
    # If raw parameters were saved, restore them exactly
    if '_D_raw' in checkpoint:
        pinn._D_raw.data = torch.tensor(checkpoint['_D_raw'], device=device)
    if '_rho_raw' in checkpoint:
        pinn._rho_raw.data = torch.tensor(checkpoint['_rho_raw'], device=device)
    
    pinn.loss_history = checkpoint['loss_history']
    
    print(f"Loaded checkpoint from epoch {checkpoint['epoch']}")
    print(f"  D: {pinn.D.item():.4f}")
    print(f"  ρ: {pinn.rho.item():.4f}")
    
    return pinn


def find_latest_checkpoint(save_dir):
    """
    Find the latest checkpoint in the save directory.
    
    Looks for checkpoint files in this priority order:
    1. checkpoint_epoch_*.pt files (sorted by epoch number, highest first)
    2. best_model.pt (if no epoch checkpoints exist)
    
    Note: final_model.pt is not used for resuming as it indicates completed training.
    
    Args:
        save_dir: Directory containing checkpoints
    
    Returns:
        Path to latest checkpoint or None if no checkpoints found
    """
    if not os.path.exists(save_dir):
        return None
    
    # First, look for epoch-numbered checkpoints
    checkpoint_files = []
    for f in os.listdir(save_dir):
        if f.startswith('checkpoint_epoch_') and f.endswith('.pt'):
            try:
                epoch = int(f.replace('checkpoint_epoch_', '').replace('.pt', ''))
                checkpoint_files.append((epoch, os.path.join(save_dir, f)))
            except ValueError:
                continue
    
    if checkpoint_files:
        # Sort by epoch number and return the latest
        checkpoint_files.sort(key=lambda x: x[0], reverse=True)
        return checkpoint_files[0][1]
    
    # If no epoch checkpoints, check for best_model.pt
    best_model_path = os.path.join(save_dir, 'best_model.pt')
    if os.path.exists(best_model_path):
        return best_model_path
    
    return None


def resume_from_checkpoint(checkpoint_path, lr=1e-3, device=None, hidden_layers=5, hidden_neurons=64):
    """
    Resume training from a checkpoint.
    
    Args:
        checkpoint_path: Path to checkpoint file
        lr: Learning rate (used if optimizer state is not available)
        device: Computation device
        hidden_layers: Number of hidden layers (used if not in checkpoint)
        hidden_neurons: Neurons per layer (used if not in checkpoint)
    
    Returns:
        Tuple of (pinn, optimizer, scheduler, start_epoch, best_loss)
    """
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    
    # Get architecture from checkpoint or use provided defaults
    hl = checkpoint.get('hidden_layers', hidden_layers)
    hn = checkpoint.get('hidden_neurons', hidden_neurons)
    
    # Recreate model
    model = GliomaPINN(hidden_layers=hl, hidden_neurons=hn)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # Recreate PINN trainer
    pinn = FisherKolmogorovPINN(
        model=model,
        D=checkpoint['D'],
        rho=checkpoint['rho'],
        lambda_data=checkpoint['lambda_data'],
        lambda_physics=checkpoint['lambda_physics'],
        device=device
    )
    
    # Restore raw parameters exactly
    if '_D_raw' in checkpoint:
        pinn._D_raw.data = torch.tensor(checkpoint['_D_raw'], device=device)
    if '_rho_raw' in checkpoint:
        pinn._rho_raw.data = torch.tensor(checkpoint['_rho_raw'], device=device)
    
    pinn.loss_history = checkpoint['loss_history']
    
    # Recreate optimizer and load state
    optimizer = pinn.get_optimizer(lr=lr, include_pde_params=True)
    if 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    # Recreate scheduler and load state
    scheduler = pinn.get_scheduler(optimizer, step_size=1000, gamma=0.9)
    if 'scheduler_state_dict' in checkpoint and checkpoint['scheduler_state_dict'] is not None:
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    
    start_epoch = checkpoint['epoch'] + 1
    
    # Calculate best loss from history
    best_loss = min(pinn.loss_history['total']) if pinn.loss_history['total'] else float('inf')
    
    print(f"\n{'='*60}")
    print("Resuming Training from Checkpoint")
    print('='*60)
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Resuming from epoch: {start_epoch}")
    print(f"Best loss so far: {best_loss:.6f}")
    print(f"D: {pinn.D.item():.4f}")
    print(f"ρ: {pinn.rho.item():.4f}")
    print('='*60 + "\n")
    
    return pinn, optimizer, scheduler, start_epoch, best_loss


def predict(pinn, coords):
    """
    Make predictions with trained model.
    
    Args:
        pinn: Trained PINN trainer
        coords: Tensor of shape (N, 4) with (x, y, z, t)
    
    Returns:
        Predicted cell density of shape (N,)
    """
    pinn.model.eval()
    with torch.no_grad():
        coords = coords.to(pinn.device)
        predictions = pinn.model(coords)
    return predictions.squeeze()


# =============================================================================
# Main Execution
# =============================================================================

if __name__ == "__main__":
    from torch.utils.data import DataLoader
    
    # Configuration
    DATASET_BASE = "./RHUH-GBM/PKG - RHUH-GBM-nii-v1/RHUH-GBM_nii_v1"
    # Train patient-specific models
    PATIENT_IDS = ["RHUH-0001"]
    # Post-operative time points: t=0 (post-op), t=60 (follow-up)
    TIME_DAYS = list(POSTOP_TIME_DAYS)
    
    # Training hyperparameters
    EPOCHS = 1000  # Reduced for testing stability
    BATCH_SIZE = 4096
    LEARNING_RATE = 1e-3
    LAMBDA_DATA = 1.0
    LAMBDA_PHYSICS = 0.1  # Start with lower physics weight
    N_COLLOCATION = 5000
    
    print("="*60)
    print("Glioma PINN Training (Patient-Specific Models)")
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*60)
    print("\nUsing post-operative data only:")
    print("  - Post-op scan → t=0 (initial condition after surgery)")
    print("  - Follow-up scan → t=60 days (recurrence observation)")
    
    # Train a separate model for each patient
    for pid in PATIENT_IDS:
        print(f"\n{'='*60}")
        print(f"Training model for {pid}")
        print('='*60)
        
        try:
            # Load patient-specific data (post-op only for recurrence modeling)
            data = load_patient_data(pid, DATASET_BASE, TIME_DAYS, include_preop=False)
            
            # Verify files exist
            all_exist = all(
                os.path.exists(tp['scan_path']) and os.path.exists(tp['mask_path'])
                for tp in data['timepoints']
            )
            if not all_exist:
                print(f"✗ Missing files for {pid}, skipping...")
                continue
            
            print(f"✓ Loaded post-op data for {pid}")
            
            # Create patient-specific dataset
            dataset = GliomaPINNDataset(data)
            dataloader = DataLoader(
                dataset,
                batch_size=BATCH_SIZE,
                shuffle=True,
                num_workers=0,
                pin_memory=True
            )
            
            print(f"\nDataset Statistics for {pid}:")
            print(f"  Total points: {len(dataset):,}")
            print(f"  Batches per epoch: {len(dataloader)}")
            print(f"  Density range: [{dataset.tumor_density.min():.3f}, {dataset.tumor_density.max():.3f}]")
            print(f"  Time range: [{dataset.coords[:, 3].min():.0f}, {dataset.coords[:, 3].max():.0f}] days")
            
            # Train patient-specific model
            pinn = train_pinn(
                dataloader=dataloader,
                dataset=dataset,
                epochs=EPOCHS,
                lr=LEARNING_RATE,
                lambda_data=LAMBDA_DATA,
                lambda_physics=LAMBDA_PHYSICS,
                n_collocation=N_COLLOCATION,
                save_dir=f"./checkpoints/{pid}",  # Patient-specific checkpoint folder
                log_interval=100,
                save_interval=500
            )
            
        except Exception as e:
            print(f"✗ Error training {pid}: {e}")
    
    print(f"\nFinished: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
