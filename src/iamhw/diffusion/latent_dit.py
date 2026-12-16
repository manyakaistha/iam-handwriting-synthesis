"""Latent diffusion transformer from the original Kaggle notebook (cell 14): InkVAE latents denoised
by a DiT conditioned on text (convolutional text encoder) and a style reference (global plus local
style tokens), with classifier-free guidance. Model and sampling code is unchanged; the training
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
    "learning_rate": 0.0002,
    "epochs": 200,
    "batch_size": 24, 
    "d_model": 384,          
    "latent_dim": 128,       
    "downsample_factor": 4,  
    "diffusion_timesteps": 1000,
    "nhead": 8,
    "num_dit_layers": 12,    
    "num_local_style_tokens": 16, 
    "num_gaussians": 20,
    "grad_clip": 1.0,
    "cfg_drop_rate": 0.1,    # Classifier-Free Guidance training dropout
    "cfg_scale": 3.0,        # Classifier-Free Guidance inference scale
    "sigma_min": 1e-3, 
    "rho_max": 0.995,
    "latent_scale_factor": 5.7861,
    "mean_dx": 8.1534,
    "std_dx": 41.9146,
    "mean_dy": 0.1262,
    "std_dy": 36.9429
}

# ==========================================
# 1. POSITIONAL ENCODING & DATASET
# ==========================================
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=2000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]

class HandwritingDataset(Dataset):
    def __init__(self, pkl_path):
        with open(pkl_path, 'rb') as f:
            self.writer_data = pickle.load(f)
            
        self.writers = list(self.writer_data.keys())
        
        chars = set()
        for wid in self.writers:
            for sample in self.writer_data[wid]:
                chars.update(list(sample['text']))
                
        self.chars = sorted(list(chars))
        self.char2idx = {c: i+2 for i, c in enumerate(self.chars)}
        self.char2idx['<PAD>'] = 0
        self.char2idx['<UNK>'] = 1
        self.vocab_size = len(self.char2idx)
        
        self.all_samples = []
        for wid in self.writers:
            for sample in self.writer_data[wid]:
                self.all_samples.append((wid, sample))
                
    def __len__(self): 
        return len(self.all_samples)
        
    def __getitem__(self, idx):
        writer_id, target_sample = self.all_samples[idx]
        
        text_idx = [self.char2idx.get(c, 1) for c in target_sample['text']]
        target_strokes = target_sample['trajectory'].copy()
        
        target_strokes[:, 2] = np.where(target_strokes[:, 2] > 0, 1.0, 0.0)
        eos_col = np.zeros((target_strokes.shape[0], 1))
        eos_col[-1, 0] = 1.0 
        target_strokes = np.concatenate([target_strokes, eos_col], axis=1) 
        
        remainder = target_strokes.shape[0] % CONFIG["downsample_factor"]
        if remainder != 0:
            pad_len = CONFIG["downsample_factor"] - remainder
            target_strokes = np.concatenate([target_strokes, np.zeros((pad_len, 4))], axis=0)
            
        writer_samples = self.writer_data[writer_id]
        ref_sample = writer_samples[np.random.randint(len(writer_samples))]
        if len(writer_samples) > 1:
            while ref_sample['line_id'] == target_sample['line_id']:
                ref_sample = writer_samples[np.random.randint(len(writer_samples))]
                
        ref_strokes = ref_sample['trajectory'].copy()
        ref_strokes[:, 2] = np.where(ref_strokes[:, 2] > 0, 1.0, 0.0)
        
        return (torch.tensor(text_idx, dtype=torch.long), 
                torch.tensor(target_strokes, dtype=torch.float32),
                torch.tensor(ref_strokes, dtype=torch.float32))

def collate_fn(batch):
    texts, strokes, refs = zip(*batch)
    text_padded = torch.nn.utils.rnn.pad_sequence(texts, batch_first=True, padding_value=0)
    
    # Track exact stroke lengths for self-attention masking
    stroke_lengths = torch.tensor([len(s) for s in strokes], dtype=torch.long)
    strokes_padded = torch.nn.utils.rnn.pad_sequence(strokes, batch_first=True, padding_value=0.0)
    refs_padded = torch.nn.utils.rnn.pad_sequence(refs, batch_first=True, padding_value=0.0)
    
    return text_padded, strokes_padded, refs_padded, stroke_lengths

# ==========================================
# 2. ARCHITECTURE
# ==========================================
class InkVAE(nn.Module):
    def __init__(self, in_channels=4, latent_dim=128, num_gaussians=20):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(in_channels, 64, kernel_size=4, stride=2, padding=1), nn.GELU(),
            nn.Conv1d(64, latent_dim * 2, kernel_size=4, stride=2, padding=1)
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose1d(latent_dim, 64, kernel_size=4, stride=2, padding=1), nn.GELU(),
            nn.ConvTranspose1d(64, 128, kernel_size=4, stride=2, padding=1), nn.GELU()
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

    def decode(self, z):
        h = self.decoder(z.transpose(1, 2)).transpose(1, 2)
        return self.mdn_pi(h), self.mdn_mu(h).view(-1, h.size(1), 20, 2), self.mdn_sigma(h).view(-1, h.size(1), 20, 2), self.mdn_rho(h), self.pen_lift(h), self.eos_head(h)

class ConvTextEncoder(nn.Module):
    def __init__(self, vocab_size, d_model):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.conv = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1, groups=d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.norm = nn.LayerNorm(d_model)
        
    def forward(self, x):
        x_emb = self.emb(x)
        h = self.conv(x_emb.transpose(1, 2)).transpose(1, 2)
        return self.norm(x_emb + self.proj(h))

class DualStyleEncoder(nn.Module):
    def __init__(self, d_model, nhead, num_local_tokens=16):
        super().__init__()
        self.num_local_tokens = num_local_tokens
        self.stroke_emb = nn.Linear(3, d_model)
        self.pe = PositionalEncoding(d_model) # FIX: Positional Encoding added
        
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
        
        self.global_query = nn.Parameter(torch.randn(1, 1, d_model))
        self.local_queries = nn.Parameter(torch.randn(1, num_local_tokens, d_model))
        self.attn_pool = nn.MultiheadAttention(d_model, nhead, batch_first=True)

    def forward(self, reference_strokes):
        x = self.stroke_emb(reference_strokes)
        x = self.pe(x) # Apply PE
        encoded_strokes = self.transformer(x)
        
        B = encoded_strokes.size(0)
        g_q = self.global_query.expand(B, -1, -1)
        l_q = self.local_queries.expand(B, -1, -1)
        queries = torch.cat([g_q, l_q], dim=1)
        
        pooled, _ = self.attn_pool(queries, encoded_strokes, encoded_strokes)
        global_style = pooled[:, 0, :]
        local_style = pooled[:, 1:, :]
        return global_style, local_style

class DiTBlock(nn.Module):
    def __init__(self, d_model, nhead):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(d_model, nhead, batch_first=True)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_model*4), nn.GELU(), nn.Linear(d_model*4, d_model))
        
        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.norm3 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.adaLN_modulation = nn.Linear(d_model, 6 * d_model)

    def forward(self, x, cond_emb, cross_features, src_padding_mask=None, self_padding_mask=None):
        shift1, scale1, gate1, shift2, scale2, gate2 = self.adaLN_modulation(cond_emb).chunk(6, dim=-1)
        
        # Self Attention with Latent Masking
        h = self.norm1(x) * (1 + scale1.unsqueeze(1)) + shift1.unsqueeze(1)
        attn_out, _ = self.self_attn(h, h, h, key_padding_mask=self_padding_mask)
        x = x + gate1.unsqueeze(1) * attn_out
        
        # Cross Attention with Text/Style Masking
        h2 = self.norm2(x)
        cross_out, _ = self.cross_attn(h2, cross_features, cross_features, key_padding_mask=src_padding_mask)
        x = x + cross_out
        
        # FFN
        h3 = self.norm3(x) * (1 + scale2.unsqueeze(1)) + shift2.unsqueeze(1)
        x = x + gate2.unsqueeze(1) * self.ffn(h3)
        return x

class LatentDiT(nn.Module):
    def __init__(self, vocab_size, cfg):
        super().__init__()
        self.d_model = cfg["d_model"]
        self.text_encoder = ConvTextEncoder(vocab_size, self.d_model)
        self.style_encoder = DualStyleEncoder(self.d_model, cfg["nhead"], cfg["num_local_style_tokens"])
        self.time_embed = nn.Sequential(nn.Linear(self.d_model, self.d_model), nn.GELU(), nn.Linear(self.d_model, self.d_model))
        
        self.latent_proj = nn.Linear(cfg["latent_dim"], self.d_model)
        self.pe = PositionalEncoding(self.d_model) # FIX: Positional Encoding for Sequence
        
        self.blocks = nn.ModuleList([DiTBlock(self.d_model, cfg["nhead"]) for _ in range(cfg["num_dit_layers"])])
        self.final_layer = nn.Linear(self.d_model, cfg["latent_dim"])
        
        self.initialize_weights()

    def initialize_weights(self):
        nn.init.constant_(self.final_layer.bias, 0)
        for block in self.blocks:
            nn.init.constant_(block.adaLN_modulation.weight, 0)
            nn.init.constant_(block.adaLN_modulation.bias, 0)

    def get_timestep_embedding(self, timesteps, dim):
        half = dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half, dtype=torch.float32, device=timesteps.device) / half)
        args = timesteps[:, None].float() * freqs[None]
        return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)

    def forward(self, zt, t, text_tokens, ref_strokes, text_padding_mask, latent_pad_mask=None):
        t_emb = self.time_embed(self.get_timestep_embedding(t, self.d_model))
        global_style, local_style = self.style_encoder(ref_strokes)
        cond_emb = t_emb + global_style
        
        txt_feat = self.text_encoder(text_tokens)
        cross_features = torch.cat([txt_feat, local_style], dim=1)
        
        style_mask = torch.zeros((ref_strokes.size(0), local_style.size(1)), dtype=torch.bool, device=zt.device)
        full_cross_mask = torch.cat([text_padding_mask, style_mask], dim=1)
        
        # Apply Positional Encoding to Latent Sequence
        x = self.pe(self.latent_proj(zt))
        
        for block in self.blocks: 
            x = block(x, cond_emb, cross_features, src_padding_mask=full_cross_mask, self_padding_mask=latent_pad_mask)
            
        return self.final_layer(x)

# ==========================================
# 3. UTILS & GENERATION (CFG INTEGRATED)
# ==========================================
def get_diffusion_schedules(timesteps, device):
    beta = torch.linspace(0.0001, 0.02, timesteps, device=device)
    alpha = 1.0 - beta
    return torch.cumprod(alpha, dim=0)

def plot_strokes(strokes, title="Generated Handwriting"):
    x_pos, y_pos = 0.0, 0.0
    current_x, current_y = [], []
    all_lines = []
    
    for point in strokes:
        dx, dy, pen_lift = point[:3]
        x_pos += dx; y_pos += dy
        current_x.append(x_pos); current_y.append(y_pos)
        
        if pen_lift > 0.8:
            all_lines.append((current_x, current_y))
            current_x, current_y = [], []
            
    if current_x: all_lines.append((current_x, current_y))
        
    fig, ax = plt.subplots(figsize=(10, 2))
    for sx, sy in all_lines:
        if len(sx) > 1: ax.plot(sx, [-y for y in sy], color='black', linewidth=2)
        elif len(sx) == 1: ax.plot(sx, [-y for y in sy], color='black', marker='.', markersize=4)
            
    ax.axis('off')
    plt.title(title)
    plt.tight_layout()
    return fig

def generate_sample_diffusion(vae, dit, text_tokens, ref_strokes, device, cfg, seq_len=600):
    dit.eval()
    with torch.no_grad():
        # Classifier-Free Guidance Prompt Setup
        cond_pad_mask = (text_tokens == 0)
        uncond_tokens = torch.zeros_like(text_tokens) 
        uncond_pad_mask = (uncond_tokens == 0)
        
        latent_len = seq_len // cfg["downsample_factor"]
        zt = torch.randn(1, latent_len, cfg["latent_dim"], device=device)
        latent_pad_mask = torch.zeros((1, latent_len), dtype=torch.bool, device=device)
        
        alpha_bar = get_diffusion_schedules(cfg["diffusion_timesteps"], device)
        betas = torch.linspace(0.0001, 0.02, cfg["diffusion_timesteps"], device=device)
        alphas = 1.0 - betas
        
        for t_step in reversed(range(cfg["diffusion_timesteps"])):
            t = torch.full((1,), t_step, device=device, dtype=torch.long)
            
            # CFG Step: Extrapolate away from unconditional prediction
            uncond_noise = dit(zt, t, uncond_tokens, ref_strokes[:, :, :3], uncond_pad_mask, latent_pad_mask)
            cond_noise = dit(zt, t, text_tokens, ref_strokes[:, :, :3], cond_pad_mask, latent_pad_mask)
            
            predicted_noise = uncond_noise + cfg["cfg_scale"] * (cond_noise - uncond_noise)
            
            alpha_t = alphas[t_step]
            alpha_bar_t = alpha_bar[t_step]
            noise = torch.randn_like(zt) if t_step > 0 else torch.zeros_like(zt)
            
            zt = (1 / torch.sqrt(alpha_t)) * (zt - ((1 - alpha_t) / torch.sqrt(1 - alpha_bar_t)) * predicted_noise) + torch.sqrt(1 - alpha_t) * noise
            
        z0_unscaled = zt / cfg["latent_scale_factor"]
        pi_logits, mu, sigma_raw, rho_raw, pen_logits, eos_logits = vae.decode(z0_unscaled)
        
        generated_strokes = []
        for step in range(seq_len):
            pi_step = F.softmax(pi_logits[0, step, :], dim=-1)
            idx = torch.distributions.Categorical(probs=pi_step).sample().item()
            
            mu_x, mu_y = mu[0, step, idx, 0], mu[0, step, idx, 1]
            sig_x = F.softplus(sigma_raw[0, step, idx, 0]) + cfg['sigma_min']
            sig_y = F.softplus(sigma_raw[0, step, idx, 1]) + cfg['sigma_min']
            rho = cfg['rho_max'] * torch.tanh(rho_raw[0, step, idx])
            
            cov = torch.tensor([[sig_x**2 + 1e-5, rho * sig_x * sig_y], [rho * sig_x * sig_y, sig_y**2 + 1e-5]], device=device)
            sample = torch.distributions.MultivariateNormal(torch.tensor([mu_x, mu_y], device=device), cov).sample()
            
            # FIX: Un-normalize to physical coordinate space
            real_dx = (sample[0].item() * cfg['std_dx']) + cfg['mean_dx']
            real_dy = (sample[1].item() * cfg['std_dy']) + cfg['mean_dy']
            
            pen_prob = torch.sigmoid(pen_logits[0, step, 0]).item()
            is_eos = torch.sigmoid(eos_logits[0, step, 0]).item() > 0.5
            
            generated_strokes.append([real_dx, real_dy, 1.0 if pen_prob > 0.5 else 0.0])
            if is_eos and step > 50: break
            
    return generated_strokes

# ==========================================
# 4. TRAINING LOOP & WANDB LOGGING
# ==========================================
# ==========================================
# 4. TRAINING LOOP & WANDB LOGGING
# ==========================================
