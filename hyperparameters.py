"""
PINN Hyperparameter Configuration and Tracking

This module defines all tunable parameters for the Glioma PINN model,
organized by category. Use this for systematic hyperparameter tuning.
"""

from dataclasses import dataclass, field
from typing import List, Optional
import json
import os
from datetime import datetime


@dataclass
class ModelArchitectureParams:
    """
    Neural network architecture parameters.
    
    These affect model capacity and expressiveness.
    """
    hidden_layers: int = 5          # Number of hidden layers (range: 3-8)
    hidden_neurons: int = 64        # Neurons per layer (range: 32-256)
    activation: str = "tanh"        # Activation function: "tanh", "relu", "silu"
    output_activation: str = "sigmoid"  # Output activation: "sigmoid" for [0,1] density
    
    # Weight initialization
    weight_init: str = "xavier_normal"  # "xavier_normal", "xavier_uniform", "he_normal"


@dataclass
class PhysicsParams:
    """
    Fisher-Kolmogorov equation parameters.
    
    These are the PDE parameters that can be:
    - Fixed (set initial values and freeze during training)
    - Learnable (optimize during training from initial values)
    """
    # Initial values for learnable parameters
    D_init: float = 0.1             # Diffusion coefficient (mm²/day, range: 0.001-1.0)
    rho_init: float = 0.1           # Proliferation rate (1/day, range: 0.001-0.5)
    
    # Whether to learn these parameters during training
    learn_D: bool = True            # If False, D is frozen at D_init
    learn_rho: bool = True          # If False, rho is frozen at rho_init


@dataclass
class LossWeightParams:
    """
    Loss function weighting parameters.
    
    Total Loss = λ_data * L_data + λ_physics * L_physics
    
    The balance between data fidelity and physics constraint is critical.
    """
    lambda_data: float = 1.0        # Weight for data loss (range: 0.1-10.0)
    lambda_physics: float = 1.0     # Weight for physics loss (range: 0.01-1.0)
    
    # Notes on tuning:
    # - Higher lambda_physics: Stronger physics constraint, smoother predictions
    # - Higher lambda_data: Better fit to observations, may overfit noise
    # - Typical ratio: lambda_data / lambda_physics = 10-100


@dataclass 
class TrainingParams:
    """
    Training loop parameters.
    """
    epochs: int = 1000              # Total training epochs (range: 500-10000)
    batch_size: int = 4096          # Batch size for data points (range: 1024-16384)
    n_collocation: int = 20000      # Collocation points per batch (range: 1000-20000)
    
    # Optimizer parameters
    learning_rate: float = 1e-3     # Initial learning rate (range: 1e-4 to 1e-2)
    optimizer: str = "adam"         # Optimizer: "adam", "adamw", "lbfgs"
    weight_decay: float = 0.0       # L2 regularization (range: 0 to 1e-4)
    
    # Learning rate scheduler
    scheduler_type: str = "step"    # "step", "cosine", "plateau", "none"
    scheduler_step_size: int = 1000 # Epochs between LR decay (for step scheduler)
    scheduler_gamma: float = 0.9    # LR decay factor (range: 0.5-0.99)
    
    # Gradient clipping
    grad_clip_norm: float = 1.0     # Max gradient norm (range: 0.5-5.0, 0 = disabled)


@dataclass
class DataParams:
    """
    Data processing parameters.
    """
    # Time configuration
    time_points: List[float] = field(default_factory=lambda: [0.0, 60.0])
    # Post-op baseline (t=0) and follow-up in days
    
    # Density conversion
    density_threshold: float = 0.15  # Threshold for binary tumor mask (range: 0.05-0.3)
    # Used for evaluation metrics (Dice, Surface Distance)
    
    # Data augmentation (if implemented)
    use_augmentation: bool = False
    augment_noise_std: float = 0.01  # Gaussian noise std for augmentation


@dataclass
class EvaluationParams:
    """
    Evaluation and inference parameters.
    """
    eval_threshold: float = 0.15    # Density threshold for binary conversion
    batch_size_inference: int = 50000  # Points per batch during inference
    
    # Metrics to compute
    compute_dice: bool = True
    compute_surface_distance: bool = True
    compute_volume: bool = True


@dataclass
class PINNConfig:
    """
    Complete PINN configuration combining all parameter groups.
    """
    # Parameter groups
    architecture: ModelArchitectureParams = field(default_factory=ModelArchitectureParams)
    physics: PhysicsParams = field(default_factory=PhysicsParams)
    loss_weights: LossWeightParams = field(default_factory=LossWeightParams)
    training: TrainingParams = field(default_factory=TrainingParams)
    data: DataParams = field(default_factory=DataParams)
    evaluation: EvaluationParams = field(default_factory=EvaluationParams)
    
    # Experiment metadata
    experiment_name: str = "default"
    description: str = ""
    timestamp: str = field(default_factory=lambda: datetime.now().strftime("%Y%m%d_%H%M%S"))
    
    def to_dict(self):
        """Convert config to dictionary."""
        return {
            'experiment_name': self.experiment_name,
            'description': self.description,
            'timestamp': self.timestamp,
            'architecture': self.architecture.__dict__,
            'physics': self.physics.__dict__,
            'loss_weights': self.loss_weights.__dict__,
            'training': self.training.__dict__,
            'data': {k: v for k, v in self.data.__dict__.items()},
            'evaluation': self.evaluation.__dict__
        }
    
    def save(self, path: str):
        """Save configuration to JSON file."""
        with open(path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)
        print(f"Configuration saved to: {path}")
    
    @classmethod
    def load(cls, path: str) -> 'PINNConfig':
        """Load configuration from JSON file."""
        with open(path, 'r') as f:
            data = json.load(f)
        
        config = cls()
        config.experiment_name = data.get('experiment_name', 'default')
        config.description = data.get('description', '')
        config.timestamp = data.get('timestamp', '')
        
        for key, value in data.get('architecture', {}).items():
            setattr(config.architecture, key, value)
        for key, value in data.get('physics', {}).items():
            setattr(config.physics, key, value)
        for key, value in data.get('loss_weights', {}).items():
            setattr(config.loss_weights, key, value)
        for key, value in data.get('training', {}).items():
            setattr(config.training, key, value)
        for key, value in data.get('data', {}).items():
            setattr(config.data, key, value)
        for key, value in data.get('evaluation', {}).items():
            setattr(config.evaluation, key, value)
            
        return config


# =============================================================================
# Predefined Configurations for Common Experiments
# =============================================================================

def get_baseline_config() -> PINNConfig:
    """Default baseline configuration."""
    return PINNConfig(
        experiment_name="baseline",
        description="Default baseline PINN configuration"
    )


def get_high_physics_config() -> PINNConfig:
    """Configuration with stronger physics constraint."""
    config = PINNConfig(
        experiment_name="high_physics",
        description="Stronger physics constraint for smoother predictions"
    )
    config.loss_weights.lambda_physics = 0.5
    config.training.epochs = 2000
    return config


def get_deep_network_config() -> PINNConfig:
    """Configuration with deeper network."""
    config = PINNConfig(
        experiment_name="deep_network",
        description="Deeper network with more capacity"
    )
    config.architecture.hidden_layers = 8
    config.architecture.hidden_neurons = 128
    config.training.learning_rate = 5e-4
    return config


def get_fixed_physics_config(D: float = 0.05, rho: float = 0.1) -> PINNConfig:
    """Configuration with fixed (non-learnable) physics parameters."""
    config = PINNConfig(
        experiment_name=f"fixed_D{D}_rho{rho}",
        description=f"Fixed physics parameters: D={D}, rho={rho}"
    )
    config.physics.D_init = D
    config.physics.rho_init = rho
    config.physics.learn_D = False
    config.physics.learn_rho = False
    return config


# =============================================================================
# Parameter Tuning Guide
# =============================================================================

TUNING_GUIDE = """
================================================================================
PINN HYPERPARAMETER TUNING GUIDE
================================================================================

1. MODEL ARCHITECTURE
---------------------
Parameters:
  - hidden_layers: 3-8 (start with 5)
  - hidden_neurons: 32-256 (start with 64)

Tuning Strategy:
  - Start simple (5 layers, 64 neurons)
  - If underfitting: increase layers/neurons
  - If overfitting: decrease or add regularization
  - Larger models need more data and longer training

2. PHYSICS PARAMETERS (Fisher-Kolmogorov)
-----------------------------------------
Parameters:
  - D_init: 0.001-1.0 (diffusion, mm²/day)
  - rho_init: 0.001-0.5 (proliferation, 1/day)
  - learn_D, learn_rho: True/False

Tuning Strategy:
  - Literature values for GBM: D ≈ 0.01-0.1, rho ≈ 0.01-0.1
  - Start with learnable parameters
  - If learned values are unrealistic, constrain or fix them
  - Consider patient-specific vs population values

3. LOSS WEIGHTS (MOST CRITICAL)
-------------------------------
Parameters:
  - lambda_data: 0.1-10.0 (typically 1.0)
  - lambda_physics: 0.01-1.0 (typically 0.1)

Tuning Strategy:
  - Start with lambda_data=1.0, lambda_physics=0.1
  - If physics loss dominates: decrease lambda_physics
  - If predictions are noisy: increase lambda_physics
  - Monitor both loss components during training
  - Ideal: both losses decrease together

4. TRAINING PARAMETERS
----------------------
Parameters:
  - epochs: 500-10000
  - batch_size: 1024-16384
  - n_collocation: 1000-20000
  - learning_rate: 1e-4 to 1e-2

Tuning Strategy:
  - Epochs: train until validation loss plateaus
  - Batch size: larger = more stable, smaller = faster initial learning
  - Collocation: more points = better physics, but slower
  - Learning rate: use scheduler, start with 1e-3

5. SCHEDULER PARAMETERS
-----------------------
Parameters:
  - scheduler_step_size: 500-2000
  - scheduler_gamma: 0.5-0.99

Tuning Strategy:
  - Step scheduler: decay every ~1000 epochs by 0.9
  - If loss oscillates: use smaller gamma (more aggressive decay)
  - Consider cosine annealing for better convergence

6. EVALUATION PARAMETERS
------------------------
Parameters:
  - density_threshold: 0.05-0.3

Tuning Strategy:
  - Lower threshold: captures more infiltrating cells (more false positives)
  - Higher threshold: only core tumor (more false negatives)
  - Standard for GBM: 0.15 (approximate T2/FLAIR enhancement boundary)

================================================================================
RECOMMENDED EXPERIMENTS
================================================================================

Experiment 1: Baseline
  - Use default parameters
  - Establish baseline performance

Experiment 2: Loss Weight Sweep
  - Fix architecture, vary lambda_physics: [0.01, 0.05, 0.1, 0.5, 1.0]
  - Find optimal physics/data balance

Experiment 3: Architecture Search
  - Vary hidden_layers: [3, 5, 7]
  - Vary hidden_neurons: [32, 64, 128]
  - Grid search or random search

Experiment 4: Physics Parameter Study
  - Compare learnable vs fixed D, rho
  - Test sensitivity to initial values

Experiment 5: Learning Rate Study
  - Vary learning_rate: [1e-4, 5e-4, 1e-3, 5e-3]
  - With and without scheduler

================================================================================
"""


def print_tuning_guide():
    """Print the hyperparameter tuning guide."""
    print(TUNING_GUIDE)


# =============================================================================
# Quick Reference Table
# =============================================================================

def print_parameter_summary():
    """Print a quick reference of all tunable parameters."""
    
    summary = """
╔══════════════════════════════════════════════════════════════════════════════╗
║                    PINN TUNABLE PARAMETERS SUMMARY                           ║
╠══════════════════════════════════════════════════════════════════════════════╣
║ CATEGORY          │ PARAMETER           │ DEFAULT  │ RANGE          │ NOTES  ║
╠═══════════════════╪═════════════════════╪══════════╪════════════════╪════════╣
║ Architecture      │ hidden_layers       │ 5        │ 3-8            │ Depth  ║
║                   │ hidden_neurons      │ 64       │ 32-256         │ Width  ║
╠═══════════════════╪═════════════════════╪══════════╪════════════════╪════════╣
║ Physics (FK)      │ D_init              │ 0.1      │ 0.001-1.0      │ mm²/d  ║
║                   │ rho_init            │ 0.1      │ 0.001-0.5      │ 1/day  ║
║                   │ learn_D             │ True     │ True/False     │        ║
║                   │ learn_rho           │ True     │ True/False     │        ║
╠═══════════════════╪═════════════════════╪══════════╪════════════════╪════════╣
║ Loss Weights      │ lambda_data         │ 1.0      │ 0.1-10.0       │ ⭐KEY  ║
║                   │ lambda_physics      │ 0.1      │ 0.01-1.0       │ ⭐KEY  ║
╠═══════════════════╪═════════════════════╪══════════╪════════════════╪════════╣
║ Training          │ epochs              │ 1000     │ 500-10000      │        ║
║                   │ batch_size          │ 4096     │ 1024-16384     │        ║
║                   │ n_collocation       │ 5000     │ 1000-20000     │        ║
║                   │ learning_rate       │ 1e-3     │ 1e-4 to 1e-2   │ ⭐KEY  ║
║                   │ grad_clip_norm      │ 1.0      │ 0.5-5.0        │        ║
╠═══════════════════╪═════════════════════╪══════════╪════════════════╪════════╣
║ Scheduler         │ scheduler_step_size │ 1000     │ 500-2000       │        ║
║                   │ scheduler_gamma     │ 0.9      │ 0.5-0.99       │        ║
╠═══════════════════╪═════════════════════╪══════════╪════════════════╪════════╣
║ Evaluation        │ density_threshold   │ 0.15     │ 0.05-0.3       │        ║
╚══════════════════════════════════════════════════════════════════════════════╝

⭐KEY = Most impactful parameters for tuning

Priority Order for Tuning:
  1. lambda_data / lambda_physics ratio
  2. learning_rate
  3. hidden_layers / hidden_neurons
  4. D_init / rho_init
"""
    print(summary)


if __name__ == "__main__":
    # Print summary and guide
    print_parameter_summary()
    print("\n" + "="*80 + "\n")
    print_tuning_guide()
    
    # Create and save example configurations
    os.makedirs("./configs", exist_ok=True)
    
    configs = [
        get_baseline_config(),
        get_high_physics_config(),
        get_deep_network_config(),
        get_fixed_physics_config(D=0.05, rho=0.1)
    ]
    
    for config in configs:
        config.save(f"./configs/{config.experiment_name}.json")
    
    print(f"\nExample configurations saved to ./configs/")
