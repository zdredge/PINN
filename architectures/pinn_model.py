"""
Physics-Informed Neural Network (PINN) for Glioma Tumor Growth Modeling.

This module implements a vanilla PINN architecture to model glioma growth
using the Fisher-Kolmogorov equation as the physics constraint.

Fisher-Kolmogorov Equation:
    ∂u/∂t = D∇²u + ρu(1 - u)

Where:
    u = tumor cell density (normalized 0-1)
    D = diffusion coefficient (cell migration/infiltration)
    ρ = proliferation rate (cell division rate)
    ∇²u = Laplacian (∂²u/∂x² + ∂²u/∂y² + ∂²u/∂z²)

Architecture:
    - Input: (x, y, z, t) - 4D spatial-temporal coordinates
    - Output: u - tumor cell density at that point
    - 5 hidden layers, 64 neurons each
    - tanh activation function
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class GliomaPINN(nn.Module):
    """
    Physics-Informed Neural Network for glioma tumor growth.
    
    Architecture:
        Input (4) → [Linear(64) → tanh] × 5 → Linear(1) → sigmoid
    
    The sigmoid output ensures density is bounded in [0, 1].
    """
    
    def __init__(self, hidden_layers=5, hidden_neurons=64):
        """
        Initialize the PINN architecture.
        
        Args:
            hidden_layers: Number of hidden layers (default: 5)
            hidden_neurons: Neurons per hidden layer (default: 64)
        """
        super(GliomaPINN, self).__init__()
        
        self.hidden_layers = hidden_layers
        self.hidden_neurons = hidden_neurons
        
        # Build network layers
        layers = []
        
        # Input layer: 4D input (x, y, z, t)
        layers.append(nn.Linear(4, hidden_neurons))
        layers.append(nn.Tanh())
        
        # Hidden layers
        for _ in range(hidden_layers - 1):
            layers.append(nn.Linear(hidden_neurons, hidden_neurons))
            layers.append(nn.Tanh())
        
        # Output layer: 1D output (cell density)
        layers.append(nn.Linear(hidden_neurons, 1))
        layers.append(nn.Sigmoid())  # Bound output to [0, 1]
        
        self.network = nn.Sequential(*layers)
        
        # Initialize weights using Xavier initialization
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Apply Xavier initialization for better training with tanh."""
        for layer in self.network:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_normal_(layer.weight)
                nn.init.zeros_(layer.bias)
    
    def forward(self, x):
        """
        Forward pass through the network.
        
        Args:
            x: Input tensor of shape (batch_size, 4) containing (x, y, z, t)
        
        Returns:
            Predicted cell density of shape (batch_size, 1)
        """
        return self.network(x)


class FisherKolmogorovPINN:
    """
    PINN trainer with Fisher-Kolmogorov physics constraint.
    
    Loss = λ_data * L_data + λ_physics * L_physics
    
    Where:
        L_data = MSE between predicted and observed cell density
        L_physics = MSE of PDE residual at collocation points
    """
    
    def __init__(self, model, D=0.1, rho=0.1, lambda_data=1.0, lambda_physics=1.0, 
                 device='cuda' if torch.cuda.is_available() else 'cpu'):
        """
        Initialize the PINN trainer.
        
        Args:
            model: GliomaPINN model instance
            D: Diffusion coefficient (tumor cell migration rate)
            rho: Proliferation rate (tumor cell division rate)
            lambda_data: Weight for data loss term
            lambda_physics: Weight for physics loss term
            device: Computation device ('cuda' or 'cpu')
        """
        self.model = model.to(device)
        self.device = device
        
        # Fisher-Kolmogorov parameters (learnable)
        # We store raw parameters and use softplus to ensure positivity
        # softplus(x) = log(1 + exp(x)), which is always positive
        # Initialize raw params so that softplus gives desired initial values
        # softplus^(-1)(y) = log(exp(y) - 1) for y > 0
        init_D_raw = self._inverse_softplus(D)
        init_rho_raw = self._inverse_softplus(rho)
        
        # Handle tensor vs float input
        if isinstance(init_D_raw, torch.Tensor):
            init_D_raw = init_D_raw.item()
        if isinstance(init_rho_raw, torch.Tensor):
            init_rho_raw = init_rho_raw.item()
            
        self._D_raw = nn.Parameter(torch.tensor(
            init_D_raw, dtype=torch.float32, device=device
        ))
        self._rho_raw = nn.Parameter(torch.tensor(
            init_rho_raw, dtype=torch.float32, device=device
        ))
        
        # Loss weights
        self.lambda_data = lambda_data
        self.lambda_physics = lambda_physics
        
        # Track loss components for monitoring
        self.loss_history = {
            'total': [],
            'data': [],
            'physics': []
        }
    
    @staticmethod
    def _inverse_softplus(y, beta=1.0):
        """Compute inverse of softplus: x such that softplus(x) = y."""
        # softplus(x) = (1/beta) * log(1 + exp(beta * x))
        # inverse: x = (1/beta) * log(exp(beta * y) - 1)
        return (1.0 / beta) * torch.log(torch.exp(torch.tensor(beta * y)) - 1)
    
    @property
    def D(self):
        """Diffusion coefficient (always positive via softplus)."""
        return F.softplus(self._D_raw)
    
    @property
    def rho(self):
        """Proliferation rate (always positive via softplus)."""
        return F.softplus(self._rho_raw)
    
    def compute_pde_residual(self, collocation_points):
        """
        Compute the Fisher-Kolmogorov PDE residual.
        
        Fisher-Kolmogorov: ∂u/∂t - D∇²u - ρu(1 - u) = 0
        
        Args:
            collocation_points: Tensor of shape (N, 4) with (x, y, z, t)
                               Must have requires_grad=True
        
        Returns:
            PDE residual at each collocation point
        """
        # Ensure gradients are tracked
        collocation_points = collocation_points.requires_grad_(True)
        
        # Forward pass
        u = self.model(collocation_points)
        
        # Compute gradients using automatic differentiation
        # First derivatives
        grad_u = torch.autograd.grad(
            outputs=u,
            inputs=collocation_points,
            grad_outputs=torch.ones_like(u),
            create_graph=True,
            retain_graph=True
        )[0]
        
        # Extract individual derivatives
        u_x = grad_u[:, 0:1]  # ∂u/∂x
        u_y = grad_u[:, 1:2]  # ∂u/∂y
        u_z = grad_u[:, 2:3]  # ∂u/∂z
        u_t = grad_u[:, 3:4]  # ∂u/∂t
        
        # Second derivatives for Laplacian
        u_xx = torch.autograd.grad(
            outputs=u_x,
            inputs=collocation_points,
            grad_outputs=torch.ones_like(u_x),
            create_graph=True,
            retain_graph=True
        )[0][:, 0:1]
        
        u_yy = torch.autograd.grad(
            outputs=u_y,
            inputs=collocation_points,
            grad_outputs=torch.ones_like(u_y),
            create_graph=True,
            retain_graph=True
        )[0][:, 1:2]
        
        u_zz = torch.autograd.grad(
            outputs=u_z,
            inputs=collocation_points,
            grad_outputs=torch.ones_like(u_z),
            create_graph=True,
            retain_graph=True
        )[0][:, 2:3]
        
        # Laplacian: ∇²u = ∂²u/∂x² + ∂²u/∂y² + ∂²u/∂z²
        laplacian = u_xx + u_yy + u_zz
        
        # Fisher-Kolmogorov residual: ∂u/∂t - D∇²u - ρu(1-u) = 0
        # Rearranged: residual = ∂u/∂t - D∇²u - ρu(1-u)
        reaction = self.rho * u * (1 - u)  # Logistic growth term
        diffusion = self.D * laplacian
        
        residual = u_t - diffusion - reaction
        
        return residual
    
    def data_loss(self, coords, true_density):
        """
        Compute MSE data loss between predictions and observations.
        
        Args:
            coords: Input coordinates (x, y, z, t) of shape (N, 4)
            true_density: Observed tumor density of shape (N,) or (N, 1)
        
        Returns:
            MSE loss value
        """
        pred_density = self.model(coords)
        
        # Ensure shapes match
        if true_density.dim() == 1:
            true_density = true_density.unsqueeze(1)
        
        return nn.functional.mse_loss(pred_density, true_density)
    
    def physics_loss(self, collocation_points):
        """
        Compute physics loss from PDE residual.
        
        Args:
            collocation_points: Random points in domain for PDE evaluation
        
        Returns:
            MSE of PDE residual
        """
        residual = self.compute_pde_residual(collocation_points)
        return torch.mean(residual ** 2)
    
    def total_loss(self, data_coords, true_density, collocation_points):
        """
        Compute total PINN loss.
        
        Args:
            data_coords: Coordinates of observed data points
            true_density: Observed tumor density values
            collocation_points: Points for physics loss evaluation
        
        Returns:
            total_loss, data_loss, physics_loss
        """
        l_data = self.data_loss(data_coords, true_density)
        l_physics = self.physics_loss(collocation_points)
        
        total = self.lambda_data * l_data + self.lambda_physics * l_physics
        
        return total, l_data, l_physics
    
    def get_optimizer(self, lr=1e-3, include_pde_params=True):
        """
        Create optimizer for training.
        
        Args:
            lr: Learning rate
            include_pde_params: Whether to include D and rho as learnable
        
        Returns:
            Adam optimizer
        """
        params = list(self.model.parameters())
        
        if include_pde_params:
            # Use raw parameters (before softplus transformation)
            params.extend([self._D_raw, self._rho_raw])
        
        return torch.optim.Adam(params, lr=lr)
    
    def get_scheduler(self, optimizer, step_size=1000, gamma=0.9):
        """
        Create learning rate scheduler.
        
        Args:
            optimizer: PyTorch optimizer
            step_size: Steps between LR decay
            gamma: Decay factor
        
        Returns:
            StepLR scheduler
        """
        return torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)


def normalize_coordinates(coords, bounds):
    """
    Normalize coordinates to [-1, 1] range for better training.
    
    Args:
        coords: Tensor of shape (N, 4) with (x, y, z, t)
        bounds: Dict with 'x', 'y', 'z', 't' keys, each (min, max) tuple
    
    Returns:
        Normalized coordinates
    """
    normalized = coords.clone()
    
    for i, key in enumerate(['x', 'y', 'z', 't']):
        min_val, max_val = bounds[key]
        normalized[:, i] = 2 * (coords[:, i] - min_val) / (max_val - min_val) - 1
    
    return normalized


def compute_domain_bounds(dataset):
    """
    Compute spatial-temporal domain bounds from dataset.
    
    Args:
        dataset: GliomaPINNDataset instance
    
    Returns:
        Dict with bounds for each dimension
    """
    coords = dataset.coords
    
    bounds = {
        'x': (coords[:, 0].min(), coords[:, 0].max()),
        'y': (coords[:, 1].min(), coords[:, 1].max()),
        'z': (coords[:, 2].min(), coords[:, 2].max()),
        't': (coords[:, 3].min(), coords[:, 3].max())
    }
    
    return bounds


# =============================================================================
# Model Summary and Utilities
# =============================================================================

def count_parameters(model):
    """Count total trainable parameters in the model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def print_model_summary(model):
    """Print a summary of the model architecture."""
    print("\n" + "=" * 60)
    print("PINN Model Architecture Summary")
    print("=" * 60)
    print(f"\nInput:  4D (x, y, z, t)")
    print(f"Output: 1D (cell density u)")
    print(f"\nHidden Layers: {model.hidden_layers}")
    print(f"Neurons per Layer: {model.hidden_neurons}")
    print(f"Activation: tanh")
    print(f"Output Activation: sigmoid (bounds u ∈ [0,1])")
    print(f"\nTotal Parameters: {count_parameters(model):,}")
    print("\nLayer Details:")
    print("-" * 40)
    for name, layer in model.network.named_children():
        if isinstance(layer, nn.Linear):
            print(f"  Linear: {layer.in_features} → {layer.out_features}")
        else:
            print(f"  {layer.__class__.__name__}")
    print("=" * 60 + "\n")
