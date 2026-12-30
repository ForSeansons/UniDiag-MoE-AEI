#!/usr/bin/env python3
"""
AEI 2024-2026 Deep Learning Baseline Suite & Modality-Decoupled Physics-Calibrated Frontends
============================================================================================
Implements 11 mainstream & SOTA deep learning / domain-adaptation / naive-shared baselines:
  1. WDCNN               (Zhang et al., Sensors 2017 — canonical wide-kernel 1D CNN)
  2. FFT_WDCNN           (Qaid et al., spectral-domain WDCNN)
  3. ResNet18_1D         (He/Wang et al., 4-stage 1D Residual Network)
  4. DRSN_CW             (Zhao et al., IEEE TII 2020 — Deep Residual Shrinkage Network)
  5. Attn_BiGRU          (Lin et al., AEI 2025 FD-LLM paper temporal attention baseline)
  6. CNN_BiGRU_SKAM      (2024-2026 Valve AE SOTA hybrid: Selective Kernel Attention + BiGRU)
  7. PatchTST_1D         (Patch & Spectral Transformer Encoder baseline in AEI 2025-2026)
  8. SimCLR_CNN          (Self-supervised NT-Xent contrastive pretraining + fine-tuning)
  9. DeepCORAL_ResNet    (Cross-operating-condition subdomain covariance alignment)
  10. BTPAN_TFPyrNet     (Li et al., NDT&E 2026 dual-branch time-frequency pyramid attention)
  11. Shared_Raw_MoE     (Bottom-level multi-scenario shared raw-waveform CNN-MoE control)

Plus our two Modality-Specific Physics-Calibrated Signal Frontends:
  12. CalibClip_SingleAE (Steam Trap 6-class single-channel 15-60 kHz AE frontend: sub-window
                          survival gate, couplant high-frequency roll-off pre-emphasis stream,
                          ADC rail-clipping/slew-rate mask, and {0.6, 0.8, dual} orifice-basis heads)
  13. Decoupled_EnvOrderNet (Bearing frontend: Shaft-Order Demodulated Multi-Band Envelope &
                          Revolution-Lag Autocorrelation Cosine-Prototype Network with decoupled
                          healthy boundary head)
"""

from __future__ import annotations
import math
from typing import Dict, Tuple, Optional
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class SoftThresholdShrinkage1D(nn.Module):
    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        mid = max(channels // reduction, 8)
        self.fc = nn.Sequential(
            nn.Linear(channels, mid, bias=False),
            nn.BatchNorm1d(mid),
            nn.ReLU(inplace=True),
            nn.Linear(mid, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        abs_mean = torch.mean(torch.abs(x), dim=-1)
        alpha = self.fc(abs_mean)
        tau = (alpha * abs_mean).unsqueeze(-1)
        return torch.sign(x) * F.relu(torch.abs(x) - tau)


class ResBlock1D(nn.Module):
    def __init__(self, in_c: int, out_c: int, stride: int = 1, use_shrinkage: bool = False):
        super().__init__()
        self.conv1 = nn.Conv1d(in_c, out_c, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm1d(out_c)
        self.conv2 = nn.Conv1d(out_c, out_c, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm1d(out_c)
        self.shrink = SoftThresholdShrinkage1D(out_c) if use_shrinkage else nn.Identity()
        self.skip = (
            nn.Sequential(nn.Conv1d(in_c, out_c, kernel_size=1, stride=stride, bias=False), nn.BatchNorm1d(out_c))
            if (in_c != out_c or stride != 1)
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        out = self.shrink(out)
        return F.relu(out + self.skip(x), inplace=True)


class SelectiveKernel1D(nn.Module):
    def __init__(self, in_c: int, out_c: int, stride: int = 2):
        super().__init__()
        self.b1 = nn.Sequential(
            nn.Conv1d(in_c, out_c, kernel_size=7, stride=stride, padding=3, bias=False),
            nn.BatchNorm1d(out_c),
            nn.ReLU(inplace=True),
        )
        self.b2 = nn.Sequential(
            nn.Conv1d(in_c, out_c, kernel_size=19, stride=stride, padding=9, bias=False),
            nn.BatchNorm1d(out_c),
            nn.ReLU(inplace=True),
        )
        mid = max(out_c // 4, 8)
        self.attn = nn.Sequential(
            nn.Linear(out_c, mid),
            nn.ReLU(inplace=True),
            nn.Linear(mid, 2 * out_c),
        )
        self.out_c = out_c

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u1 = self.b1(x)
        u2 = self.b2(x)
        s = (u1 + u2).mean(dim=-1)
        w = self.attn(s).view(-1, 2, self.out_c).softmax(dim=1)
        return u1 * w[:, 0, :].unsqueeze(-1) + u2 * w[:, 1, :].unsqueeze(-1)


def _compute_log_fft_torch(x: torch.Tensor, out_bins: int = 256) -> torch.Tensor:
    xz = x - x.mean(dim=-1, keepdim=True)
    win = torch.hann_window(xz.shape[-1], device=xz.device, dtype=xz.dtype)
    mag = torch.abs(torch.fft.rfft(xz * win, dim=-1))[..., 1:]
    mag = torch.log1p(mag)
    return F.adaptive_avg_pool1d(mag, out_bins)


# ---------------------------------------------------------------------------
# 11 Mainstream AEI Baselines
# ---------------------------------------------------------------------------

class WDCNN(nn.Module):
    def __init__(self, in_channels: int, num_classes: int, spectral: bool = False):
        super().__init__()
        self.spectral = spectral
        k0, s0, p0 = (16, 2, 7) if spectral else (64, 16, 24)
        self.features = nn.Sequential(
            nn.Conv1d(in_channels, 16, k0, stride=s0, padding=p0, bias=False),
            nn.BatchNorm1d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
            nn.Conv1d(16, 32, 3, padding=1, bias=False),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, 3, padding=1, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 64, 3, padding=1, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 64, 3, padding=1, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(4),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 100, bias=False),
            nn.BatchNorm1d(100),
            nn.ReLU(inplace=True),
        )
        self.cls = nn.Linear(100, num_classes)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        inp = _compute_log_fft_torch(x, 256) if self.spectral else x
        return self.head(self.features(inp))

    def forward(self, x: torch.Tensor, **kwargs) -> Dict[str, torch.Tensor]:
        z = self.encode(x)
        return {"logits": self.cls(z), "emb": z}


class ResNet18_1D(nn.Module):
    def __init__(self, in_channels: int, num_classes: int, use_shrinkage: bool = False):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, 16, kernel_size=64, stride=16, padding=24, bias=False),
            nn.BatchNorm1d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
        )
        self.layer1 = nn.Sequential(ResBlock1D(16, 16, 1, use_shrinkage), ResBlock1D(16, 16, 1, use_shrinkage))
        self.layer2 = nn.Sequential(ResBlock1D(16, 32, 2, use_shrinkage), ResBlock1D(32, 32, 1, use_shrinkage))
        self.layer3 = nn.Sequential(ResBlock1D(32, 64, 2, use_shrinkage), ResBlock1D(64, 64, 1, use_shrinkage))
        self.layer4 = nn.Sequential(ResBlock1D(64, 128, 2, use_shrinkage), ResBlock1D(128, 128, 1, use_shrinkage))
        self.cls = nn.Linear(128, num_classes)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        h = self.layer4(self.layer3(self.layer2(self.layer1(h))))
        return h.mean(dim=-1)

    def forward(self, x: torch.Tensor, **kwargs) -> Dict[str, torch.Tensor]:
        z = self.encode(x)
        return {"logits": self.cls(z), "emb": z}


class Attn_BiGRU(nn.Module):
    def __init__(self, in_channels: int, num_classes: int):
        super().__init__()
        self.proj = nn.Linear(in_channels * 16, 64)
        self.gru = nn.GRU(64, 64, num_layers=2, batch_first=True, bidirectional=True, dropout=0.1)
        self.attn = nn.Sequential(nn.Linear(128, 32), nn.Tanh(), nn.Linear(32, 1, bias=False))
        self.cls = nn.Linear(128, num_classes)

    def forward(self, x: torch.Tensor, **kwargs) -> Dict[str, torch.Tensor]:
        spec = _compute_log_fft_torch(x, 256)
        B, C, _ = spec.shape
        tokens = spec.view(B, C, 16, 16).permute(0, 2, 1, 3).reshape(B, 16, C * 16)
        h, _ = self.gru(self.proj(tokens))
        w = self.attn(h).softmax(dim=1)
        z = (w * h).sum(dim=1)
        return {"logits": self.cls(z), "emb": z}


class CNN_BiGRU_SKAM(nn.Module):
    def __init__(self, in_channels: int, num_classes: int):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, 24, kernel_size=31, stride=8, padding=15, bias=False),
            nn.BatchNorm1d(24),
            nn.ReLU(inplace=True),
        )
        self.sk1 = SelectiveKernel1D(24, 48, stride=4)
        self.sk2 = SelectiveKernel1D(48, 64, stride=4)
        self.pool = nn.AdaptiveAvgPool1d(24)
        self.gru = nn.GRU(64, 64, num_layers=1, batch_first=True, bidirectional=True)
        self.attn = nn.Sequential(nn.Linear(128, 32), nn.Tanh(), nn.Linear(32, 1))
        self.cls = nn.Linear(128, num_classes)

    def forward(self, x: torch.Tensor, **kwargs) -> Dict[str, torch.Tensor]:
        h = self.pool(self.sk2(self.sk1(self.stem(x)))).transpose(1, 2)
        g, _ = self.gru(h)
        w = self.attn(g).softmax(dim=1)
        z = (w * g).sum(dim=1)
        return {"logits": self.cls(z), "emb": z}


class PatchTST_1D(nn.Module):
    def __init__(self, in_channels: int, num_classes: int):
        super().__init__()
        self.n_patches = 32
        self.wave_proj = nn.Linear(in_channels * 16, 48)
        self.spec_proj = nn.Linear(in_channels * 8, 48)
        self.pos = nn.Parameter(torch.randn(1, self.n_patches, 96) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=96, nhead=4, dim_feedforward=192, dropout=0.1, activation="gelu", batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=3, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(96)
        self.cls = nn.Linear(96, num_classes)

    def forward(self, x: torch.Tensor, **kwargs) -> Dict[str, torch.Tensor]:
        B, C, _ = x.shape
        w_ds = F.adaptive_avg_pool1d(x, self.n_patches * 16).view(B, C, self.n_patches, 16).permute(0, 2, 1, 3).reshape(B, self.n_patches, C * 16)
        s_ds = _compute_log_fft_torch(x, self.n_patches * 8).view(B, C, self.n_patches, 8).permute(0, 2, 1, 3).reshape(B, self.n_patches, C * 8)
        tok = torch.cat([self.wave_proj(w_ds), self.spec_proj(s_ds)], dim=-1) + self.pos
        z = self.norm(self.encoder(tok)).mean(dim=1)
        return {"logits": self.cls(z), "emb": z}


class SimCLR_CNN(nn.Module):
    def __init__(self, in_channels: int, num_classes: int):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv1d(in_channels, 32, 9, stride=2, padding=4, bias=False),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, 5, stride=2, padding=2, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 96, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm1d(96),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
        )
        self.proj_head = nn.Sequential(nn.Linear(96, 64), nn.ReLU(inplace=True), nn.Linear(64, 32))
        self.cls = nn.Linear(96, num_classes)

    def forward(self, x: torch.Tensor, **kwargs) -> Dict[str, torch.Tensor]:
        spec = _compute_log_fft_torch(x, 256)
        z = self.backbone(spec)
        return {"logits": self.cls(z), "emb": z, "proj": F.normalize(self.proj_head(z), dim=-1)}


class BayesianLinear1D(nn.Module):
    """Variational Bayesian Linear Layer for faithful 1D BTPAN (Li et al., NDTE 2026)."""
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.weight_mu = nn.Parameter(torch.empty(out_features, in_features))
        self.weight_rho = nn.Parameter(torch.full((out_features, in_features), -3.5))
        self.bias_mu = nn.Parameter(torch.zeros(out_features))
        self.bias_rho = nn.Parameter(torch.full((out_features,), -3.5))
        nn.init.kaiming_uniform_(self.weight_mu, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        w_sigma = F.softplus(self.weight_rho)
        b_sigma = F.softplus(self.bias_rho)
        if self.training:
            w = self.weight_mu + w_sigma * torch.randn_like(self.weight_mu)
            b = self.bias_mu + b_sigma * torch.randn_like(self.bias_mu)
        else:
            w, b = self.weight_mu, self.bias_mu
        kl = 0.5 * torch.mean(self.weight_mu ** 2 + w_sigma ** 2 - torch.log(w_sigma ** 2 + 1e-8) - 1.0)
        return F.linear(x, w, b), kl


class BTPAN_TFPyrNet(nn.Module):
    """
    Faithful 1D Bayesian Temporal Pyramid Attention Network (BTPAN, Li et al., NDTE 2026):
      1D Multi-Scale CNN (MSCNN) + Improved Residual Block + Temporal Pyramid Pooling (TPP, scales 1/2/4/8)
      + Channel-Temporal Pyramid Attention + Variational Bayesian Classifier Head.
    """
    def __init__(self, in_channels: int, num_classes: int):
        super().__init__()
        self.ms_k7 = nn.Sequential(nn.Conv1d(in_channels, 24, 7, stride=4, padding=3, bias=False), nn.BatchNorm1d(24), nn.GELU())
        self.ms_k15 = nn.Sequential(nn.Conv1d(in_channels, 24, 15, stride=4, padding=7, bias=False), nn.BatchNorm1d(24), nn.GELU())
        self.ms_k31 = nn.Sequential(nn.Conv1d(in_channels, 24, 31, stride=4, padding=15, bias=False), nn.BatchNorm1d(24), nn.GELU())
        self.res_blk = nn.Sequential(
            ResBlock1D(72, 96, stride=4, use_shrinkage=False),
            ResBlock1D(96, 96, stride=2, use_shrinkage=False),
        )
        self.pyr_scales = (1, 2, 4, 8)  # 1+2+4+8 = 15 pyramid bins
        self.pyr_attn = nn.Sequential(
            nn.Linear(96 * 15, 128),
            nn.GELU(),
            nn.Linear(128, 15),
            nn.Softmax(dim=-1),
        )
        self.feat_proj = nn.Sequential(nn.Linear(96, 96), nn.LayerNorm(96), nn.GELU())
        self.bnn_cls = BayesianLinear1D(96, num_classes)

    def forward(self, x: torch.Tensor, **kwargs) -> Dict[str, torch.Tensor]:
        h_ms = torch.cat([self.ms_k7(x), self.ms_k15(x), self.ms_k31(x)], dim=1)
        h = self.res_blk(h_ms)  # [B, 96, T']
        pyr_bins = torch.cat([F.adaptive_avg_pool1d(h, s) for s in self.pyr_scales], dim=-1)  # [B, 96, 15]
        attn_w = self.pyr_attn(pyr_bins.flatten(1)).unsqueeze(1)  # [B, 1, 15]
        z = self.feat_proj((pyr_bins * attn_w).sum(dim=-1))
        logits, kl = self.bnn_cls(z)
        return {"logits": logits, "emb": z, "kl_loss": kl}


class Shared_Raw_MoE(nn.Module):
    def __init__(self, scenario_num_classes: Dict[str, int], n_experts: int = 6):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(2, 24, kernel_size=31, stride=8, padding=15, bias=False),
            nn.BatchNorm1d(24),
            nn.ReLU(inplace=True),
            ResBlock1D(24, 48, stride=4),
            ResBlock1D(48, 64, stride=4),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
        )
        self.router = nn.Linear(64, n_experts)
        self.experts = nn.ModuleList([
            nn.Sequential(nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 64)) for _ in range(n_experts)
        ])
        self.heads = nn.ModuleDict({k: nn.Linear(64, v) for k, v in scenario_num_classes.items()})

    def forward(self, x: torch.Tensor, scenario: str = "powertrap", **kwargs) -> Dict[str, torch.Tensor]:
        x2 = x.repeat(1, 2, 1) if x.shape[1] == 1 else x[:, :2, :]
        x2 = (x2 - x2.mean(dim=-1, keepdim=True)) / (x2.std(dim=-1, keepdim=True) + 1e-5)
        x2 = F.adaptive_avg_pool1d(x2, 2048)
        h = self.stem(x2)
        gate_probs = self.router(h).softmax(dim=-1)
        top_w, top_idx = torch.topk(gate_probs, k=2, dim=-1)
        top_w = top_w / (top_w.sum(dim=-1, keepdim=True) + 1e-9)
        all_exp = torch.stack([e(h) for e in self.experts], dim=1)
        sel = torch.gather(all_exp, 1, top_idx.unsqueeze(-1).expand(-1, -1, 64))
        z = h + (sel * top_w.unsqueeze(-1)).sum(dim=1)
        return {"logits": self.heads[scenario](z), "emb": z, "gate_probs": gate_probs}


# ---------------------------------------------------------------------------
# OUR MODALITY-DECOUPLED PHYSICS-CALIBRATED FRONTENDS (UPGRADED)
# ---------------------------------------------------------------------------

class CalibClip_SingleAE(nn.Module):
    """
    Calibrated Single-Channel Ultrasonic Steam-Trap Frontend (500 kHz sampling, 15-60 kHz piezoelectric AE sensor):
      1. Sub-Window Survival & Clipping-Aware Waveform Stream (8 x 1024 frames = 2.048 ms):
           - Weights each sub-window by data-driven noise/spike survival gate w_{b,m} to isolate intact
             ultrasonic bursts under intermittent single-sensor contact dropout.
           - Encodes [scaled_wave, clip_mask, slew_rate] via soft-threshold shrinkage residual blocks.
      2. 15-60 kHz Passband Spectral & Couplant-Compensated Pre-Emphasis Stream:
           - Computes survival-weighted Welch log-PSD across the 5-65 kHz passband, pairing calibrated
             spectral power with high-frequency pre-emphasis shape normalization gated by ultrasonic
             passband-retention roll-off detection.
      3. Multi-Task Heads:
           - 6-class valve-state head, binary internal-leakage head, and decomposed {0.6mm, 0.8mm, dual}
             physical orifice-attribute heads.
    """
    def __init__(self, num_classes: int = 6, phys_dim: int = 24):
        super().__init__()
        self.n_sub = 8
        self.sub_wave_enc = nn.Sequential(
            nn.Conv1d(3, 24, kernel_size=31, stride=8, padding=15, bias=False),
            nn.BatchNorm1d(24),
            nn.GELU(),
            ResBlock1D(24, 48, stride=4, use_shrinkage=True),
            ResBlock1D(48, 96, stride=4, use_shrinkage=True),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
        )
        self.spec_enc = nn.Sequential(
            nn.Conv1d(2, 32, kernel_size=9, stride=2, padding=4, bias=False),
            nn.BatchNorm1d(32),
            nn.GELU(),
            nn.Conv1d(32, 64, kernel_size=5, stride=2, padding=2, bias=False),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
        )
        self.tf_enc = nn.Sequential(
            nn.Conv2d(1, 20, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(20),
            nn.GELU(),
            nn.Conv2d(20, 48, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.phys_mlp = nn.Sequential(
            nn.Linear(phys_dim, 48),
            nn.LayerNorm(48),
            nn.GELU(),
        )
        # Fuses [z_wave (96), z_spec (64), z_tf (48), z_phys (48)] = 256 -> 128
        self.fusion = nn.Sequential(
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.08),
        )
        self.cls_head = nn.Linear(128, num_classes)
        self.leak_head = nn.Linear(128, 1)
        self.basis_head = nn.Linear(128, 3)
        self.sub_leak_head = nn.Linear(96, 1)
        self.sub_scale_head = nn.Linear(96, 2)

        self.register_buffer("tau_noise_mv", torch.tensor(28.0))
        self.register_buffer("tau_pass_db", torch.tensor(5.5))
        self.register_buffer("tau_slope_db", torch.tensor(-6.2))

    @torch.no_grad()
    def calibrate_integrity_quantiles(self, clean_waves_np: np.ndarray):
        """Calibrates single-channel sub-window survival & passband retention thresholds strictly from intact training windows."""
        w = np.asarray(clean_waves_np, dtype=np.float64)[:, 0, :]
        N, L = w.shape
        sub = w[:, : (L // 8) * 8].reshape(N, 8, L // 8)
        sub_r = np.sqrt(np.mean(sub ** 2, axis=-1) + 1e-6)
        q_noise = float(np.clip(0.35 * np.percentile(sub_r, 1.0), 15.0, 42.0))

        xz = w - np.mean(w, axis=-1, keepdims=True)
        P = np.abs(np.fft.rfft(xz * np.hanning(L)[None, :], axis=-1)) ** 2
        freqs = np.fft.rfftfreq(L, d=1.0 / 500_000.0) / 1000.0
        leak_m = np.sqrt(np.mean(w ** 2, axis=-1)) > 200.0
        P_ref = P[leak_m] if np.any(leak_m) else P
        e_18_60 = np.sum(P_ref[:, (freqs >= 18.0) & (freqs <= 60.0)], axis=-1) + 1e-12
        e_5_18 = np.sum(P_ref[:, (freqs >= 5.0) & (freqs < 18.0)], axis=-1) + 1e-12
        ret_db = 10.0 * np.log10(e_18_60 / e_5_18)
        e_35_60 = np.sum(P_ref[:, (freqs >= 35.0) & (freqs <= 60.0)], axis=-1) + 1e-12
        e_15_30 = np.sum(P_ref[:, (freqs >= 15.0) & (freqs < 30.0)], axis=-1) + 1e-12
        slp_db = 10.0 * np.log10(e_35_60 / e_15_30)

        self.tau_noise_mv.fill_(q_noise)
        self.tau_pass_db.fill_(float(np.clip(np.percentile(ret_db, 5.0) - 2.0, 4.0, 7.5)))
        self.tau_slope_db.fill_(float(np.clip(np.percentile(slp_db, 5.0) - 2.2, -7.5, -4.5)))

    def _lowpass_couplant_dryout_torch(self, sig_1d: torch.Tensor, atten_gain: float) -> torch.Tensor:
        """Simulates physical single-sensor piezoelectric couplant high-frequency (>20 kHz) roll-off + insertion loss."""
        F_sig = torch.fft.rfft(sig_1d.float(), dim=-1)
        freqs = torch.fft.rfftfreq(sig_1d.shape[-1], d=1.0 / 500_000.0, device=sig_1d.device) / 1000.0
        H_mag = 1.0 / (1.0 + (freqs / 19.0) ** 3)
        filt = torch.fft.irfft(F_sig * H_mag, n=sig_1d.shape[-1], dim=-1)
        orig_r = torch.sqrt(torch.mean(sig_1d.float() ** 2) + 1e-6)
        filt_r = torch.sqrt(torch.mean(filt ** 2) + 1e-6)
        out = (filt * (orig_r / filt_r) * atten_gain).to(sig_1d.dtype)
        return out + torch.randn_like(out) * 5.0

    def _stft_1ch(self, x_1ch: torch.Tensor) -> torch.Tensor:
        B, _, L = x_1ch.shape
        n_fft = 256
        hop = 128
        flat = (x_1ch[:, 0, :] - x_1ch[:, 0, :].mean(dim=-1, keepdim=True))
        win = torch.hann_window(n_fft, device=x_1ch.device, dtype=x_1ch.dtype)
        spec = torch.stft(flat, n_fft=n_fft, hop_length=hop, window=win, return_complex=True)
        # Keep bins up to ~70 kHz (first 38 bins of 129 @ 500 kHz / 256-pt STFT)
        mag = torch.log1p(torch.abs(spec[:, :40, :]))
        return mag.unsqueeze(1)

    def forward(
        self,
        x: torch.Tensor,
        phys: Optional[torch.Tensor] = None,
        augment_channel_fault: bool = False,
        use_joint_tf: bool = True,
        use_survival_gate: bool = True,
        use_couplant_gate: bool = True,
        use_clip_mask: bool = True,
        unit_rms_control: bool = False,
        **kwargs,
    ) -> Dict[str, torch.Tensor]:
        x1 = x[:, 0:1, :]
        B, _, L = x1.shape
        if self.training and augment_channel_fault:
            rnd = torch.rand(B, device=x1.device)
            x1 = x1.clone()
            sub_l = L // self.n_sub
            for i in range(B):
                if rnd[i] < 0.14:
                    # Intermittent single-sensor cable contact dropout + contact bounce spikes
                    drop_k = int(torch.randint(3, 6, (1,), device=x1.device).item())
                    drop_ids = torch.randperm(self.n_sub, device=x1.device)[:drop_k]
                    for di in drop_ids:
                        s0 = int(di.item()) * sub_l
                        x1[i, 0, s0 : s0 + sub_l] = torch.randn(sub_l, device=x1.device, dtype=x1.dtype) * 3.0
                    sp_idx = torch.randint(0, L, (4,), device=x1.device)
                    x1[i, 0, sp_idx] = 3200.0
                elif rnd[i] < 0.30:
                    g = 0.20 + 0.36 * float(torch.rand(1, device=x1.device).item())
                    x1[i, 0, :] = self._lowpass_couplant_dryout_torch(x1[i, 0, :], g)

        sub_l = L // self.n_sub
        x_sub = x1[:, 0, : self.n_sub * sub_l].reshape(B, self.n_sub, sub_l)
        sub_rms = torch.sqrt(torch.mean(x_sub ** 2, dim=-1) + 1e-6)  # [B, 8]
        x_sub_z = x_sub - x_sub.mean(dim=-1, keepdim=True)
        sub_crest = (torch.amax(torch.abs(x_sub_z), dim=-1) + 1e-6) / (sub_rms + 1e-3)

        if use_survival_gate:
            w_sub = torch.sigmoid((sub_rms - self.tau_noise_mv) / (0.25 * self.tau_noise_mv + 1.0)) * torch.sigmoid((14.0 - sub_crest) / 2.0)
        else:
            w_sub = torch.ones_like(sub_rms)
        w_norm = w_sub / (w_sub.sum(dim=-1, keepdim=True) + 1e-6)

        if unit_rms_control:
            surv_r = (sub_rms * w_norm).sum(dim=-1, keepdim=True).unsqueeze(-1)
            sub_scaled = x_sub / (surv_r * 3.0 + 1e-3)
            clip_m = torch.zeros_like(sub_scaled)
        else:
            sub_scaled = x_sub / 2500.0
            clip_m = (torch.abs(x_sub) >= 4997.0).to(x1.dtype) if use_clip_mask else torch.zeros_like(sub_scaled)
        slew_m = F.pad(sub_scaled[..., 1:] - sub_scaled[..., :-1], (1, 0))
        sub_in = torch.stack([sub_scaled, clip_m, slew_m], dim=2).reshape(B * self.n_sub, 3, sub_l)
        z_sub = self.sub_wave_enc(sub_in).view(B, self.n_sub, 96)
        z_wave = (z_sub * w_norm.unsqueeze(-1)).sum(dim=1)  # [B, 96]

        # Survival-weighted Welch passband PSD (5-65 kHz) & Couplant Pre-Emphasis Stream
        win_s = torch.hann_window(sub_l, device=x1.device, dtype=x1.dtype)[None, None, :]
        P_sub = torch.abs(torch.fft.rfft(x_sub_z * win_s, dim=-1)) ** 2
        P_welch = (P_sub * w_norm.unsqueeze(-1)).sum(dim=1)  # [B, 513]
        freqs = torch.fft.rfftfreq(sub_l, d=1.0 / 500_000.0, device=x1.device) / 1000.0

        m_5_65 = (freqs >= 5.0) & (freqs <= 65.0)
        P_band = P_welch[:, m_5_65]
        f_band = freqs[m_5_65]
        S_raw = F.adaptive_avg_pool1d(torch.log1p(P_band / 1e4).unsqueeze(1), 128)

        if use_couplant_gate and (not unit_rms_control):
            e_18_60 = P_welch[:, (freqs >= 18.0) & (freqs <= 60.0)].sum(dim=-1, keepdim=True) + 1e-6
            e_5_18 = P_welch[:, (freqs >= 5.0) & (freqs < 18.0)].sum(dim=-1, keepdim=True) + 1e-6
            ret_db = 10.0 * torch.log10(e_18_60 / e_5_18)
            e_35_60 = P_welch[:, (freqs >= 35.0) & (freqs <= 60.0)].sum(dim=-1, keepdim=True) + 1e-6
            e_15_30 = P_welch[:, (freqs >= 15.0) & (freqs < 30.0)].sum(dim=-1, keepdim=True) + 1e-6
            slp_db = 10.0 * torch.log10(e_35_60 / e_15_30)
            g_coup = torch.sigmoid((self.tau_pass_db - ret_db) / 1.5) * torch.sigmoid((self.tau_slope_db - slp_db) / 1.5)
            pre_emph = (1.0 + (f_band / 19.0) ** 3)[None, :]
            S_pe = torch.log1p(P_band * pre_emph)
            S_pe = (S_pe - S_pe.mean(dim=-1, keepdim=True)) / (S_pe.std(dim=-1, keepdim=True) + 1e-5)
            S_comp = F.adaptive_avg_pool1d(S_pe.unsqueeze(1), 128) * g_coup.unsqueeze(-1)
        else:
            S_comp = torch.zeros_like(S_raw)

        z_spec = self.spec_enc(torch.cat([S_raw, S_comp], dim=1))  # [B, 64]

        if use_joint_tf and (not unit_rms_control):
            x_clean = (x_sub * w_sub.unsqueeze(-1)).reshape(B, 1, self.n_sub * sub_l) / 2500.0
            z_tf = self.tf_enc(self._stft_1ch(x_clean))
            z_ph = self.phys_mlp(phys) if phys is not None else torch.zeros(B, 48, device=x1.device, dtype=x1.dtype)
        else:
            z_tf = torch.zeros(B, 48, device=x1.device, dtype=x1.dtype)
            z_ph = torch.zeros(B, 48, device=x1.device, dtype=x1.dtype)

        emb = self.fusion(torch.cat([z_wave, z_spec, z_tf, z_ph], dim=-1))
        logits = self.cls_head(emb)
        fused_leak = self.leak_head(emb)
        sub_leak = self.sub_leak_head(z_wave)
        sub_sc = self.sub_scale_head(z_wave)

        w_alive_mean = w_sub.mean(dim=-1, keepdim=True)
        p_leak_sym = torch.maximum(torch.sigmoid(fused_leak), torch.sigmoid(sub_leak) * w_alive_mean)

        basis_logits = self.basis_head(emb)
        fb_p = torch.sigmoid(basis_logits)
        sc_p = torch.sigmoid(sub_sc) * w_alive_mean
        comp_basis = torch.stack([
            torch.maximum(fb_p[:, 0], sc_p[:, 0]),
            torch.maximum(fb_p[:, 1], sc_p[:, 1]),
            fb_p[:, 2],
        ], dim=-1)

        return {
            "logits": logits,
            "emb": emb,
            "basis_logits": basis_logits,
            "sub_scale_logits": sub_sc,
            "comp_basis_probs": comp_basis,
            "fused_leak_logit": fused_leak,
            "sub_leak_logit": sub_leak,
            "sym_leak_prob": p_leak_sym.squeeze(-1),
            "alive_weights": w_sub,
        }


class Decoupled_EnvOrderNet(nn.Module):
    """
    Our Rotating Auxiliary Machinery Bearing Frontend (for CWRU-19 & Paderborn-17):
      1. Motor-Slip-Invariant Calibrated Log-FFT Structural Resonance Stream (+-4.5% NEMA slip resampling)
      2. Shaft-Order-Aligned Multi-Band Hilbert Envelope & Revolution-Lag Autocorrelation Backbone
         with Order-Positional Pooling (preserves exact kinematic bearing fault order coordinates across
         variable motor speeds/loads: 1797->1730 rpm on CWRU and 1500<->900 rpm on Paderborn!)
      3. Canonical 24-dim Kinematic Order Comb Prominence & DE/FE Localization Fusion
      4. Temperature-Scaled Cosine Prototype Classifier + Decoupled Healthy-Entity Hypersphere Boundary
    """
    def __init__(self, in_channels: int, num_classes: int, phys_dim: int = 24, spec_channels: Optional[int] = None):
        super().__init__()
        self.in_channels = in_channels
        c_spec = spec_channels if spec_channels is not None else (8 if in_channels == 2 else 6)
        self.c_spec = c_spec

        self.fft_backbone = nn.Sequential(
            nn.Conv1d(in_channels, 24, kernel_size=11, stride=2, padding=5, bias=False),
            nn.BatchNorm1d(24),
            nn.GELU(),
            nn.MaxPool1d(2),
            nn.Conv1d(24, 48, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(48),
            nn.GELU(),
            nn.MaxPool1d(2),
            nn.Conv1d(48, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(4),
            nn.Flatten(),
            nn.Linear(64 * 4, 80),
            nn.LayerNorm(80),
            nn.GELU(),
        )
        self.spec_backbone = nn.Sequential(
            nn.Conv1d(c_spec, 48, kernel_size=7, stride=1, padding=3, bias=False),
            nn.BatchNorm1d(48),
            nn.GELU(),
            nn.Conv1d(48, 64, kernel_size=5, stride=2, padding=2, bias=False),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.Conv1d(64, 96, kernel_size=5, stride=2, padding=2, bias=False),
            nn.BatchNorm1d(96),
            nn.GELU(),
            nn.Conv1d(96, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(12),  # Preserves 12 distinct kinematic order/lag zones!
            nn.Flatten(),
            nn.Linear(128 * 12, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.14),
        )
        self.phys_mlp = nn.Sequential(
            nn.Linear(phys_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(64, 64),
            nn.GELU(),
        )
        self.fusion = nn.Sequential(
            nn.Linear(80 + 128 + 64, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.10),
        )
        self.healthy_gate_head = nn.Sequential(nn.Linear(128, 64), nn.GELU(), nn.Linear(64, 1))
        self.proto_head = nn.Linear(128, num_classes, bias=False)
        self.logit_scale = nn.Parameter(torch.tensor(15.0))
        self.healthy_center = nn.Parameter(torch.zeros(128))

    def _slip_jitter_waveform(self, x: torch.Tensor) -> torch.Tensor:
        # Universal NEMA induction-motor slip augmentation (+-4.5% time stretch)
        B, C, L = x.shape
        scale = 0.955 + 0.090 * float(torch.rand(1, device=x.device).item())
        new_L = max(64, int(round(L * scale)))
        xr = F.interpolate(x, size=new_L, mode="linear", align_corners=False)
        if new_L >= L:
            return xr[..., :L]
        return F.pad(xr, (0, L - new_L))

    def forward(
        self,
        x: torch.Tensor,
        spec_repr: Optional[torch.Tensor] = None,
        phys: Optional[torch.Tensor] = None,
        enable_slip_jitter: bool = True,
        **kwargs,
    ) -> Dict[str, torch.Tensor]:
        x_for_fft = self._slip_jitter_waveform(x) if (self.training and enable_slip_jitter) else x
        f_mag = _compute_log_fft_torch(x_for_fft, 128)
        if spec_repr is None:
            f_base = _compute_log_fft_torch(x, 192)
            reps = (self.c_spec + f_base.shape[1] - 1) // f_base.shape[1]
            spec_in = f_base.repeat(1, reps, 1)[:, : self.c_spec, :]
        else:
            spec_in = spec_repr

        if self.training:
            noise_s = 0.03 if enable_slip_jitter else 0.015
            spec_in = spec_in + noise_s * torch.randn_like(spec_in)
            f_mag = f_mag + (0.02 if enable_slip_jitter else 0.01) * torch.randn_like(f_mag)
            if phys is not None:
                phys = phys + (0.02 if enable_slip_jitter else 0.01) * torch.randn_like(phys)

        zf = self.fft_backbone(f_mag)
        zs = self.spec_backbone(spec_in)
        zp = torch.zeros(x.shape[0], 64, device=x.device, dtype=x.dtype) if phys is None else self.phys_mlp(phys)
        emb = self.fusion(torch.cat([zf, zs, zp], dim=-1))

        emb_n = F.normalize(emb, dim=-1)
        w_n = F.normalize(self.proto_head.weight, dim=-1)
        scale = torch.clamp(self.logit_scale, 4.0, 25.0)
        raw_logits = scale * (emb_n @ w_n.T)
        # Detach emb for auxiliary binary healthy boundary so multi-class fine-grained prototypes (19-class CWRU) suffer zero binary collapse!
        fault_logit = self.healthy_gate_head(emb.detach())

        return {
            "logits": raw_logits,
            "raw_logits": raw_logits,
            "fault_logit": fault_logit.squeeze(-1),
            "emb": emb,
            "healthy_dist": torch.sum((emb_n.detach() - F.normalize(self.healthy_center.unsqueeze(0) + 1e-6, dim=-1)) ** 2, dim=-1),
        }


def coral_loss(source_emb: torch.Tensor, target_emb: torch.Tensor) -> torch.Tensor:
    if len(source_emb) < 4 or len(target_emb) < 4:
        return torch.tensor(0.0, device=source_emb.device)
    d = source_emb.shape[1]
    cs = source_emb - source_emb.mean(dim=0, keepdim=True)
    ct = target_emb - target_emb.mean(dim=0, keepdim=True)
    cov_s = (cs.T @ cs) / max(len(source_emb) - 1, 1)
    cov_t = (ct.T @ ct) / max(len(target_emb) - 1, 1)
    return torch.sum((cov_s - cov_t) ** 2) / (4.0 * d * d)


def fit_temperature_scaling(val_logits: np.ndarray, val_labels: np.ndarray) -> float:
    logits_t = torch.tensor(val_logits, dtype=torch.float64)
    labels_t = torch.tensor(val_labels, dtype=torch.long)
    best_T = 1.0
    best_nll = float("inf")
    for T in np.linspace(0.35, 4.0, 150):
        nll = float(F.cross_entropy(logits_t / T, labels_t).item())
        if nll < best_nll:
            best_nll = nll
            best_T = float(T)
    return round(best_T, 4)
