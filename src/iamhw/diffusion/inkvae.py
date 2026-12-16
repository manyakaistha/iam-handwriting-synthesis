"""InkVAE from the original Kaggle notebook (cell 10): a stroke autoencoder with a 4x temporally
downsampled 128-d latent and a 20-component mixture decoder. Model code is unchanged; the training
loop, Kaggle paths and W&B project constants were removed."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import math
import numpy as np
import matplotlib.pyplot as plt
import os
import time
import pickle
from tqdm import tqdm

CONFIG = {
    "learning_rate": 0.0003,
    "epochs": 100,           
    "batch_size": 16, 
    "latent_dim": 128,       
    "downsample_factor": 4,  
    "num_gaussians": 20,
    "grad_clip": 2.0,
    "pen_lift_weight": 20.0,
    "eos_weight": 20.0,
    "sigma_min": 1e-3, 
    "rho_max": 0.995,
    "kl_weight": 0.001       
}

# ==========================================
# 1. DATASET (UPDATED FOR EPISODIC PKL)
# ==========================================
class HandwritingDataset(Dataset):
    def __init__(self, pkl_path):
        with open(pkl_path, 'rb') as f:
            self.writer_data = pickle.load(f)
            
        self.writers = list(self.writer_data.keys())
        
        # Flatten for VAE training (we don't need style pairs until the DiT phase)
        self.all_samples = []
        for wid in self.writers:
            for sample in self.writer_data[wid]:
                self.all_samples.append(sample['trajectory'])
                
    def __len__(self):
        return len(self.all_samples)
        
    def __getitem__(self, idx):
        stroke_data = self.all_samples[idx].copy()
        
        # Ensure pen_lift is strictly binary
        stroke_data[:, 2] = np.where(stroke_data[:, 2] > 0, 1.0, 0.0)
        
        # Add EOS column (all zeros, except the last point is 1.0)
        eos_col = np.zeros((stroke_data.shape[0], 1))
        eos_col[-1, 0] = 1.0 
        stroke_data = np.concatenate([stroke_data, eos_col], axis=1) 
        
        # Ensure sequence length is cleanly divisible by downsample factor (4x)
        remainder = stroke_data.shape[0] % CONFIG["downsample_factor"]
        if remainder != 0:
            pad_len = CONFIG["downsample_factor"] - remainder
            pad_arr = np.zeros((pad_len, 4))
            stroke_data = np.concatenate([stroke_data, pad_arr], axis=0)
            
        return torch.tensor(stroke_data, dtype=torch.float32)

def collate_fn(batch):
    strokes = batch
    stroke_lengths = torch.tensor([len(s) for s in strokes])
    strokes_padded = torch.nn.utils.rnn.pad_sequence(strokes, batch_first=True, padding_value=0.0)
    return strokes_padded, stroke_lengths

# ==========================================
# 2. PHASE 2A ARCHITECTURE: INK-VAE ONLY
# ==========================================
class InkVAE(nn.Module):
    def __init__(self, in_channels=4, latent_dim=128, num_gaussians=20):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(in_channels, 64, kernel_size=4, stride=2, padding=1),
            nn.GELU(),
            nn.Conv1d(64, latent_dim * 2, kernel_size=4, stride=2, padding=1)
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose1d(latent_dim, 64, kernel_size=4, stride=2, padding=1),
            nn.GELU(),
            nn.ConvTranspose1d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.GELU()
        )
        self.mdn_pi = nn.Linear(128, num_gaussians)
        self.mdn_mu = nn.Linear(128, num_gaussians * 2)
        self.mdn_sigma = nn.Linear(128, num_gaussians * 2)
        self.mdn_rho = nn.Linear(128, num_gaussians)
        self.pen_lift = nn.Linear(128, 1)
        self.eos_head = nn.Linear(128, 1)

    def encode(self, x):
        h = self.encoder(x.transpose(1, 2)).transpose(1, 2)
        mu, logvar = torch.chunk(h, 2, dim=-1)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        h = self.decoder(z.transpose(1, 2)).transpose(1, 2)
        pi = self.mdn_pi(h)
        mu = self.mdn_mu(h).view(-1, h.size(1), 20, 2)
        sigma = self.mdn_sigma(h).view(-1, h.size(1), 20, 2)
        rho = self.mdn_rho(h)
        pen = self.pen_lift(h)
        eos = self.eos_head(h)
        return pi, mu, sigma, rho, pen, eos

# ==========================================
# 3. LOSS FUNCTIONS
# ==========================================
def mdn_loss(pi_logits, mu, sigma_raw, rho_raw, target_coords, pen_pred, target_pen, eos_pred, target_eos, mask, device, cfg):
    target_x, target_y = target_coords[..., 0:1], target_coords[..., 1:2]
    mu_x, mu_y = mu[..., 0], mu[..., 1]
    
    log_pi = F.log_softmax(pi_logits, dim=-1)
    sigma_x = F.softplus(sigma_raw[..., 0]) + cfg['sigma_min']
    sigma_y = F.softplus(sigma_raw[..., 1]) + cfg['sigma_min']
    rho = cfg['rho_max'] * torch.tanh(rho_raw)
    
    log_det = torch.log(sigma_x) + torch.log(sigma_y) + 0.5 * torch.log(1 - rho**2)
    Z = ((target_x - mu_x) / sigma_x)**2 + ((target_y - mu_y) / sigma_y)**2 - (2 * rho * (target_x - mu_x) * (target_y - mu_y)) / (sigma_x * sigma_y)
    log_pdf = -math.log(2 * math.pi) - log_det - (Z / (2 * (1 - rho**2)))
    
    nll_loss = -torch.logsumexp(log_pi + log_pdf, dim=-1)
    masked_nll = (nll_loss * mask).sum() / mask.sum()
    
    bce_pen = F.binary_cross_entropy_with_logits(pen_pred, target_pen, pos_weight=torch.tensor([cfg['pen_lift_weight']]).to(device), reduction='none').squeeze(-1)
    bce_eos = F.binary_cross_entropy_with_logits(eos_pred, target_eos, pos_weight=torch.tensor([cfg['eos_weight']]).to(device), reduction='none').squeeze(-1)
    
    masked_bce_pen = (bce_pen * mask).sum() / mask.sum()
    masked_bce_eos = (bce_eos * mask).sum() / mask.sum()
    
    return masked_nll + masked_bce_pen + masked_bce_eos, masked_nll, masked_bce_pen, masked_bce_eos

# ==========================================
# 4. UTILS & EVALUATION
# ==========================================
def get_grad_norm(model):
    total_norm = 0.0
    for p in model.parameters():
        if p.grad is not None:
            param_norm = p.grad.detach().data.norm(2)
            total_norm += param_norm.item() ** 2
    return total_norm ** 0.5

def plot_reconstruction(original_strokes, recon_strokes, title="VAE Reconstruction"):
    fig, axes = plt.subplots(2, 1, figsize=(10, 4))
    
    for ax, strokes, label in zip(axes, [original_strokes, recon_strokes], ["Original Ground Truth", "VAE Reconstruction"]):
        x_pos, y_pos = 0.0, 0.0
        current_x, current_y = [], []
        all_lines = []
        
        for point in strokes:
            dx, dy, pen_lift = point[:3]
            x_pos += dx; y_pos += dy
            current_x.append(x_pos); current_y.append(y_pos)
            
            if pen_lift > 0.5:
                all_lines.append((current_x, current_y))
                current_x, current_y = [], []
                
        if current_x: all_lines.append((current_x, current_y))
            
        for sx, sy in all_lines:
            if len(sx) > 1:
                ax.plot(sx, [-y for y in sy], color='black', linewidth=2)
            elif len(sx) == 1:
                ax.plot(sx, [-y for y in sy], color='black', marker='.', markersize=4)
                
        ax.axis('off')
        ax.set_title(label)
        
    plt.suptitle(title)
    plt.tight_layout()
    return fig

def evaluate_reconstruction(vae, target_strokes, device, cfg):
    vae.eval()
    with torch.no_grad():
        mu, logvar = vae.encode(target_strokes)
        z0 = mu # Use deterministic mean for evaluation
        pi_logits, mdn_mu, sigma_raw, rho_raw, pen_logits, eos_logits = vae.decode(z0)
        
        seq_len = target_strokes.size(1)
        generated_strokes = []
        
        for step in range(seq_len):
            pi_step = F.softmax(pi_logits[0, step, :], dim=-1)
            idx = torch.distributions.Categorical(probs=pi_step).sample().item()
            
            mu_x = mdn_mu[0, step, idx, 0]
            mu_y = mdn_mu[0, step, idx, 1]
            sig_x = F.softplus(sigma_raw[0, step, idx, 0]) + cfg['sigma_min']
            sig_y = F.softplus(sigma_raw[0, step, idx, 1]) + cfg['sigma_min']
            rho = cfg['rho_max'] * torch.tanh(rho_raw[0, step, idx])
            
            cov = torch.tensor([[sig_x**2 + 1e-5, rho * sig_x * sig_y], [rho * sig_x * sig_y, sig_y**2 + 1e-5]], device=device)
            mean = torch.tensor([mu_x, mu_y], device=device)
            sample = torch.distributions.MultivariateNormal(mean, cov).sample()
            
            # Predict pen lift dynamically
            pen_prob = torch.sigmoid(pen_logits[0, step, 0]).item()
            next_pen = 1.0 if pen_prob > 0.5 else 0.0
            
            is_eos = torch.sigmoid(eos_logits[0, step, 0]).item() > 0.5
            
            generated_strokes.append([sample[0].item(), sample[1].item(), next_pen])
            if is_eos and step > 50: 
                break
                
    return generated_strokes

# ==========================================
# 5. TRAINING LOOP
# ==========================================
