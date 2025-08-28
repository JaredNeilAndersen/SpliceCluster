"""
SpliceCluster — RNA Velocity Autoencoder (PyTorch)

Goal
-----
Learn denoised / adjusted spliced & unspliced counts that better respect shared
structure between the two modalities, while keeping single‑cell scale.

Outputs
-------
- adata.layers['spliced_ae']     : reconstructed (denoised) spliced counts (cells × genes)
- adata.layers['unspliced_ae']   : reconstructed (denoised) unspliced counts (cells × genes)
- adata.obsm['z_velocity_ae']    : low‑dim latent representation per cell
- adata.uns['velocity_ae_stats'] : training losses & settings

Notes
-----
* This is a denoising multi‑view autoencoder with shared encoder and two decoders
  (spliced, unspliced). Reconstruction uses a Negative Binomial likelihood.
* A coupling loss encourages the decoders to produce consistent s/u counts.
* An optional graph smoothness loss can regularize the latent space using a
  precomputed neighbor graph (Scanpy connectivities) if provided.

Requirements
------------
- torch
- numpy
- scanpy / anndata (for data access)

"""

from __future__ import annotations
import math
import time
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

try:
    import anndata as ad
except Exception:
    ad = None

# ----------------------------- Utility -------------------------------------

def as_torch(x: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(x).to(device)


def nb_nll(x: torch.Tensor, mu: torch.Tensor, theta: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Negative log-likelihood for Negative Binomial.
    x, mu: (..., G)
    theta: (G,) or (..., G) inverse dispersion (>0)
    Returns mean over batch.
    """
    theta = theta.clamp_min(1e-6)
    mu = mu.clamp_min(eps)
    # log prob following scVI formulation
    t1 = torch.lgamma(x + theta) - torch.lgamma(theta) - torch.lgamma(x + 1.0)
    t2 = theta * (torch.log(theta) - torch.log(theta + mu))
    t3 = x * (torch.log(mu) - torch.log(theta + mu))
    ll = t1 + t2 + t3
    return -(ll.sum(dim=-1).mean())


# ---------------------------- Model ----------------------------------------

class Encoder(nn.Module):
    def __init__(self, n_genes: int, latent_dim: int, hidden: Tuple[int, ...] = (512, 256), dropout=0.1):
        super().__init__()
        dims = [n_genes * 2, *hidden, latent_dim]
        layers = []
        for i in range(len(dims) - 2):
            layers += [nn.Linear(dims[i], dims[i+1]), nn.BatchNorm1d(dims[i+1]), nn.ReLU(), nn.Dropout(dropout)]
        layers += [nn.Linear(dims[-2], dims[-1])]
        self.net = nn.Sequential(*layers)

    def forward(self, s, u):
        x = torch.cat([s, u], dim=-1)
        z = self.net(x)
        return z


class NBDecoder(nn.Module):
    def __init__(self, latent_dim: int, n_genes: int, hidden: Tuple[int, ...] = (256, 256)):
        super().__init__()
        dims = [latent_dim, *hidden, n_genes]
        layers = []
        for i in range(len(dims) - 2):
            layers += [nn.Linear(dims[i], dims[i+1]), nn.ReLU()]
        layers += [nn.Linear(dims[-2], dims[-1])]  # outputs log_mu (before library)
        self.net = nn.Sequential(*layers)
        # gene-wise inverse-dispersion (theta) parameters, separate per decoder
        self.log_theta = nn.Parameter(torch.zeros(n_genes))

    def forward(self, z, library=None):
        log_mu = self.net(z)
        if library is not None:
            # add library size (log scale) as a global offset per cell
            log_mu = log_mu + library.unsqueeze(-1)
        mu = F.softplus(log_mu)  # ensure positivity
        theta = torch.exp(self.log_theta)  # >0
        return mu, theta


class RNAVelocityAE(nn.Module):
    def __init__(self, n_genes: int, latent_dim: int = 32, enc_hidden=(512, 256), dec_hidden=(256, 256)):
        super().__init__()
        self.encoder = Encoder(n_genes, latent_dim, enc_hidden)
        self.decoder_s = NBDecoder(latent_dim, n_genes, dec_hidden)
        self.decoder_u = NBDecoder(latent_dim, n_genes, dec_hidden)
        # coupling gate per gene to softly tie s/u reconstructions (0..1)
        self.couple_logit = nn.Parameter(torch.zeros(n_genes))

    def forward(self, s, u, lib):
        z = self.encoder(s, u)
        mu_s, theta_s = self.decoder_s(z, lib)
        mu_u, theta_u = self.decoder_u(z, lib)
        return z, (mu_s, theta_s), (mu_u, theta_u)


# -------------------------- Training Loop ----------------------------------

@dataclass
class TrainConfig:
    latent_dim: int = 32
    batch_size: int = 512
    lr: float = 1e-3
    epochs: int = 50
    enc_hidden: Tuple[int, ...] = (512, 256)
    dec_hidden: Tuple[int, ...] = (256, 256)
    coupling_weight: float = 1e-2
    smooth_weight: float = 0.0  # set >0 to enable latent smoothness with neighbor graph
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


def prepare_inputs_from_anndata(adata, gene_mask: Optional[np.ndarray] = None):
    """Return normalized tensors (log1p CPM) for spliced & unspliced and library size (log total)."""
    import scipy.sparse as sp

    if gene_mask is None:
        gene_mask = np.ones(adata.n_vars, dtype=bool)
    s = adata.layers["spliced"][:, gene_mask]
    u = adata.layers["unspliced"][:, gene_mask]
    if sp.issparse(s):
        s = s.tocsr()
        u = u.tocsr()
    s = np.asarray(s.todense() if sp.issparse(s) else s)
    u = np.asarray(u.todense() if sp.issparse(u) else u)

    # Library size on total counts (spliced + unspliced)
    total = s.sum(axis=1) + u.sum(axis=1)
    lib = np.log1p(np.clip(total, 1, None))

    # CPM-like normalization then log1p
    s_norm = np.log1p(1e4 * (s / np.maximum(total[:, None], 1)))
    u_norm = np.log1p(1e4 * (u / np.maximum(total[:, None], 1)))
    return s_norm.astype(np.float32), u_norm.astype(np.float32), lib.astype(np.float32)


def latent_smoothness_loss(z: torch.Tensor, knn_index: Optional[np.ndarray] = None) -> torch.Tensor:
    """Simple neighbor smoothness: average squared distance to neighbors (if provided).
    z: (N, d); knn_index: (N, k) indices of neighbors in full dataset.
    """
    if knn_index is None:
        return torch.tensor(0.0, device=z.device)
    N, d = z.shape
    # sample a subset for efficiency
    idx = torch.randint(0, N, (min(N, 4096),), device=z.device)
    neigh = torch.from_numpy(knn_index[idx.cpu().numpy()]).to(z.device)
    zi = z[idx]
    zj = z[neigh]  # (m, k, d)
    loss = ((zi.unsqueeze(1) - zj) ** 2).sum(dim=-1).mean()
    return loss


def train_velocity_autoencoder(
    adata,
    gene_mask: Optional[np.ndarray] = None,
    cfg: TrainConfig = TrainConfig(),
    knn_index: Optional[np.ndarray] = None,
    seed: int = 0,
):
    """Train RNAVelocityAE and write reconstructions back to AnnData.

    Parameters
    ----------
    adata : AnnData with layers 'spliced' and 'unspliced'.
    gene_mask : optional boolean mask over genes to train on (e.g., velocity/HVG union).
    cfg : training hyperparameters.
    knn_index : optional (n_cells × k) neighbor indices (e.g., from adata.obsp connectivities) for smoothness.
    seed : RNG seed.
    """
    torch.manual_seed(seed)
    device = torch.device(cfg.device)

    s_norm, u_norm, lib = prepare_inputs_from_anndata(adata, gene_mask)
    n_cells, n_genes = s_norm.shape

    ds = TensorDataset(
        as_torch(s_norm, device),
        as_torch(u_norm, device),
        as_torch(lib, device),
    )
    loader = DataLoader(ds, batch_size=cfg.batch_size, shuffle=True, drop_last=False)

    model = RNAVelocityAE(n_genes=n_genes, latent_dim=cfg.latent_dim, enc_hidden=cfg.enc_hidden, dec_hidden=cfg.dec_hidden).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)

    history = {"loss_total": [], "loss_nb_s": [], "loss_nb_u": [], "loss_couple": [], "loss_smooth": []}

    start = time.time()
    for epoch in range(cfg.epochs):
        model.train()
        lt = l_s = l_u = l_c = l_sm = 0.0
        n_batches = 0
        for s_b, u_b, lib_b in loader:
            opt.zero_grad()
            z, (mu_s, th_s), (mu_u, th_u) = model(s_b, u_b, lib_b)
            # Reconstruction losses (NB)
            loss_nb_s = nb_nll(s_b, mu_s, th_s)
            loss_nb_u = nb_nll(u_b, mu_u, th_u)
            # Coupling: encourage consistent s/u by aligning their log means
            loss_couple = F.mse_loss(torch.log1p(mu_s), torch.log1p(mu_u))
            # Optional latent smoothness
            loss_smooth = latent_smoothness_loss(z, knn_index) if cfg.smooth_weight > 0 else torch.tensor(0.0, device=z.device)

            loss = loss_nb_s + loss_nb_u + cfg.coupling_weight * loss_couple + cfg.smooth_weight * loss_smooth
            loss.backward()
            opt.step()

            lt += loss.item(); l_s += loss_nb_s.item(); l_u += loss_nb_u.item(); l_c += loss_couple.item(); l_sm += float(loss_smooth.item())
            n_batches += 1

        history["loss_total"].append(lt / n_batches)
        history["loss_nb_s"].append(l_s / n_batches)
        history["loss_nb_u"].append(l_u / n_batches)
        history["loss_couple"].append(l_c / n_batches)
        history["loss_smooth"].append(l_sm / n_batches)
        # print(f"epoch {epoch+1}/{cfg.epochs}: loss={lt/n_batches:.3f}")

    elapsed = time.time() - start

    # Reconstruct full matrices
    model.eval()
    with torch.no_grad():
        z_all = []
        mu_s_all = []
        mu_u_all = []
        for s_b, u_b, lib_b in DataLoader(ds, batch_size=cfg.batch_size, shuffle=False):
            z, (mu_s, _), (mu_u, _) = model(s_b, u_b, lib_b)
            z_all.append(z.cpu().numpy())
            mu_s_all.append(mu_s.cpu().numpy())
            mu_u_all.append(mu_u.cpu().numpy())
        z_all = np.vstack(z_all)
        mu_s_all = np.vstack(mu_s_all)
        mu_u_all = np.vstack(mu_u_all)

    # Insert back into AnnData, respecting gene mask
    s_full = np.zeros((adata.n_obs, adata.n_vars), dtype=np.float32)
    u_full = np.zeros((adata.n_obs, adata.n_vars), dtype=np.float32)
    if gene_mask is None:
        gene_mask = np.ones(adata.n_vars, dtype=bool)
    s_full[:, gene_mask] = mu_s_all
    u_full[:, gene_mask] = mu_u_all

    adata.layers["spliced_ae"] = s_full
    adata.layers["unspliced_ae"] = u_full
    adata.obsm["z_velocity_ae"] = z_all
    adata.uns["velocity_ae_stats"] = {
        "train_seconds": elapsed,
        "cfg": cfg.__dict__,
        "history": history,
        "n_genes_masked": int(gene_mask.sum()),
    }

    return model


# -------------------------- Helper to build mask ----------------------------

def build_velocity_hvg_union_mask(adata) -> np.ndarray:
    """Return a boolean mask that is the union of HVGs and previously computed velocity genes.
    Falls back to all genes if neither available.
    """
    mask = np.zeros(adata.n_vars, dtype=bool)
    if "highly_variable" in adata.var.columns:
        mask |= adata.var["highly_variable"].values.astype(bool)
    if "velocity_genes" in adata.uns:
        vg = np.isin(adata.var_names, adata.uns["velocity_genes"])
        mask |= vg
    if not mask.any():
        mask[:] = True
    return mask


# ------------------------------- Usage -------------------------------------
if __name__ == "__main__":
    try:
        import scanpy as sc
    except Exception:
        sc = None

    # Example (assuming `adata` is loaded and has spliced/unspliced layers)
    # gene_mask = build_velocity_hvg_union_mask(adata)
    # model = train_velocity_autoencoder(adata, gene_mask=gene_mask, cfg=TrainConfig(epochs=20))
    # Now use adata.layers['spliced_ae'] / ['unspliced_ae'] as denoised counts for downstream velocity.
    pass
