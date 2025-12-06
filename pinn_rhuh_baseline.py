# pinn_rhuh_baseline.py
# proof of concept model

# Baseline Fisher–KPP PINN for RHUH-GBM patient RHUH-0001.
# Uses:
#   - TP0 segmentations as baseline
#   - Registered TP1/TP2 segmentations from image_registration.py

import os
import numpy as np
import SimpleITK as sitk
import torch
import torch.nn as nn
from torch.autograd import grad

# 1. Dataset paths

PATIENT_ID = "RHUH-0001"
DATASET_BASE = "./RHUH-GBM/PKG - RHUH-GBM-nii-v1/RHUH-GBM_nii_v1"

# Baseline mask at TP0
MASK_TP0 = os.path.join(
    DATASET_BASE, PATIENT_ID, "0", f"{PATIENT_ID}_0_segmentations.nii.gz"
)

# Registered TP1/TP2 masks produced by image_registration.py
REGISTERED_DIR = os.path.join(DATASET_BASE, PATIENT_ID, "registered")
MASK_TP1_REG = os.path.join(
    REGISTERED_DIR, f"{PATIENT_ID}_1_segmentations_registered.nii.gz"
)
MASK_TP2_REG = os.path.join(
    REGISTERED_DIR, f"{PATIENT_ID}_2_segmentations_registered.nii.gz"
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# Utilities: load masks and convert to density

def load_mask_as_array(path):
    img = sitk.ReadImage(path)
    arr = sitk.GetArrayFromImage(img)  # shape: (Z, Y, X)
    return arr.astype(np.int16)


def mask_to_density(mask, label_mapping=None):
    """
    Convert integer labels to a continuous tumor cell density c in [0,1].

    """
    if label_mapping is None:
        # Placeholder: 0 = background, {1,2,4} = tumor-ish → density 1.0
        # needs to be Adjusted to match biological assumptions.
        label_mapping = {
            0: 0.0,
            1: 1.0,
            2: 1.0,
            4: 1.0,
        }

    density = np.zeros_like(mask, dtype=np.float32)
    for lbl, val in label_mapping.items():
        density[mask == lbl] = val
    return density


def normalise_coords(z, y, x, nz, ny, nx):
    """
    Map voxel indices (0..N-1) -> [-1, 1] for each axis.
    """
    z_norm = 2.0 * (z / (nz - 1.0)) - 1.0
    y_norm = 2.0 * (y / (ny - 1.0)) - 1.0
    x_norm = 2.0 * (x / (nx - 1.0)) - 1.0
    return z_norm, y_norm, x_norm



#  Build training data (x,y,z,t -> c)

def build_training_data(
    n_samples_per_tp=4000,
    t0=0.0,
    t1=0.5,
    t2=1.0,
):
    """
    Build training samples from TP0 + registered TP1/TP2 masks.

    Returns:
      xyt_data:  (N, 4) tensor  [x, y, z, t] in [-1,1] x [-1,1] x [-1,1] x [0,1]
      c_targets: (N, 1) tensor  tumor cell density in [0,1]
    """
    # Load masks
    mask0 = load_mask_as_array(MASK_TP0)
    mask1 = load_mask_as_array(MASK_TP1_REG)
    mask2 = load_mask_as_array(MASK_TP2_REG)

    # Convert to density
    dens0 = mask_to_density(mask0)
    dens1 = mask_to_density(mask1)
    dens2 = mask_to_density(mask2)

    nz, ny, nx = dens0.shape

    # Pre build index grids
    Z, Y, X = np.meshgrid(
        np.arange(nz), np.arange(ny), np.arange(nx), indexing="ij"
    )
    Z_flat = Z.reshape(-1)
    Y_flat = Y.reshape(-1)
    X_flat = X.reshape(-1)

    dens0_flat = dens0.reshape(-1)
    dens1_flat = dens1.reshape(-1)
    dens2_flat = dens2.reshape(-1)

    total_voxels = dens0_flat.shape[0]
    n_samples_per_tp = min(n_samples_per_tp, total_voxels)

    def sample_one_timepoint(dens_flat, t_value):
        idx = np.random.choice(total_voxels, size=n_samples_per_tp, replace=False)
        z = Z_flat[idx].astype(np.float32)
        y = Y_flat[idx].astype(np.float32)
        x = X_flat[idx].astype(np.float32)
        c = dens_flat[idx].astype(np.float32)

        z_n, y_n, x_n = normalise_coords(z, y, x, nz, ny, nx)
        t = np.full_like(z_n, fill_value=t_value, dtype=np.float32)

        coords = np.stack([x_n, y_n, z_n, t], axis=1)  # (N,4)
        return coords, c.reshape(-1, 1)

    coords0, c0 = sample_one_timepoint(dens0_flat, t0)
    coords1, c1 = sample_one_timepoint(dens1_flat, t1)
    coords2, c2 = sample_one_timepoint(dens2_flat, t2)

    xyt_data = np.concatenate([coords0, coords1, coords2], axis=0)
    c_targets = np.concatenate([c0, c1, c2], axis=0)

    xyt_data = torch.from_numpy(xyt_data).float().to(DEVICE)
    c_targets = torch.from_numpy(c_targets).float().to(DEVICE)

    return xyt_data, c_targets


def sample_collocation_points(n_collocation=10000):
    """
    Sample collocation points in (x,y,z,t) ∈ [-1,1]^3 × [0,1]
    for enforcing the Fisher–KPP PDE residual.
    """
    x = torch.rand(n_collocation, 1, device=DEVICE) * 2.0 - 1.0
    y = torch.rand(n_collocation, 1, device=DEVICE) * 2.0 - 1.0
    z = torch.rand(n_collocation, 1, device=DEVICE) * 2.0 - 1.0
    t = torch.rand(n_collocation, 1, device=DEVICE)  # [0,1]
    xyt_f = torch.cat([x, y, z, t], dim=1)
    return xyt_f



# Fisher–KPP PINN model

class FisherKPP_PINN(nn.Module):
    """
    Fully-connected PINN:
      input:  (x, y, z, t)
      output: tumor cell density c(x,y,z,t) in [0,1] 

    Learns:
      - network weights
      - D (diffusivity) and p (proliferation rate) as positive parameters.
    """

    def __init__(self, in_dim=4, out_dim=1, hidden_layers=5, hidden_units=64):
        super().__init__()

        layers = []
        dims = [in_dim] + [hidden_units] * hidden_layers + [out_dim]
        for i in range(len(dims) - 2):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            layers.append(nn.Tanh())
        layers.append(nn.Linear(dims[-2], dims[-1]))
        self.net = nn.Sequential(*layers)

        # Trainable log-parameters to enforce positivity
        self.log_D = nn.Parameter(torch.tensor(-3.0))  # exp(-3) ~ 0.05
        self.log_p = nn.Parameter(torch.tensor(0.0))   # exp(0)  ~ 1.0

    @property
    def D(self):
        return torch.exp(self.log_D)

    @property
    def p(self):
        return torch.exp(self.log_p)

    def forward(self, xyt):
        return self.net(xyt)


# PDE residual: Fisher–KPP
#    c_t - D ∇²c - p c (1 - c) = 0

def fisher_kpp_residual(model, xyt):
    """
    Compute PDE residual at collocation points xyt

    Args:
      model: FisherKPP_PINN
      xyt:   (N,4) tensor with requires_grad=True

    Returns:
      r_pde: (N,1) PDE residual
    """
    xyt = xyt.clone().detach().requires_grad_(True)

    c = model(xyt)               # (N,1)
    grads = grad(
        outputs=c,
        inputs=xyt,
        grad_outputs=torch.ones_like(c),
        create_graph=True,
        retain_graph=True,
    )[0]  # (N,4) -> [dc/dx, dc/dy, dc/dz, dc/dt]

    dc_dx = grads[:, 0:1]
    dc_dy = grads[:, 1:2]
    dc_dz = grads[:, 2:3]
    dc_dt = grads[:, 3:4]

    # Second derivatives for Laplacian
    d2c_dx2 = grad(
        dc_dx,
        xyt,
        grad_outputs=torch.ones_like(dc_dx),
        create_graph=True,
        retain_graph=True,
    )[0][:, 0:1]

    d2c_dy2 = grad(
        dc_dy,
        xyt,
        grad_outputs=torch.ones_like(dc_dy),
        create_graph=True,
        retain_graph=True,
    )[0][:, 1:2]

    d2c_dz2 = grad(
        dc_dz,
        xyt,
        grad_outputs=torch.ones_like(dc_dz),
        create_graph=True,
        retain_graph=True,
    )[0][:, 2:3]

    laplacian_c = d2c_dx2 + d2c_dy2 + d2c_dz2

    D = model.D
    p = model.p

    r_pde = dc_dt - D * laplacian_c - p * c * (1.0 - c)
    return r_pde


# Training loop

def train_pinn(
    n_epochs=2000,
    n_collocation=8000,
    lambda_data=1.0,
    lambda_pde=1.0,
    lr=1e-3,
):
    print("Building training data from RHUH-0001 masks...")
    xyt_data, c_targets = build_training_data()
    xyt_f = sample_collocation_points(n_collocation=n_collocation)

    model = FisherKPP_PINN().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for epoch in range(1, n_epochs + 1):
        model.train()
        optimizer.zero_grad()

        # Data loss: match observed densities at TP0/TP1/TP2
        c_pred = model(xyt_data)
        data_loss = nn.MSELoss()(c_pred, c_targets)

        # PDE loss: residual at collocation points
        r_pde = fisher_kpp_residual(model, xyt_f)
        pde_loss = torch.mean(r_pde ** 2)

        loss = lambda_data * data_loss + lambda_pde * pde_loss
        loss.backward()
        optimizer.step()

        if epoch % 200 == 0 or epoch == 1:
            print(
                f"[Epoch {epoch:4d}] "
                f"Total={loss.item():.4e}  "
                f"Data={data_loss.item():.4e}  "
                f"PDE={pde_loss.item():.4e}  "
                f"D={model.D.item():.4e}  p={model.p.item():.4e}"
            )

    print("\nTraining finished.")
    print(f"Final D estimate: {model.D.item():.4e}")
    print(f"Final p estimate: {model.p.item():.4e}")

    return model


if __name__ == "__main__":
    # Quick sanity check that all required files exist
    required = [MASK_TP0, MASK_TP1_REG, MASK_TP2_REG]
    missing = [p for p in required if not os.path.exists(p)]

    if missing:
        print("ERROR: Missing required mask files:")
        for m in missing:
            print("  -", m)
        print("Run image_registration.py first for this patient.")
    else:
        model = train_pinn(
            n_epochs=1000,      # keep small at first to test
            n_collocation=5000, # adjust if training is too slow
        )
