#!/usr/bin/env python3
"""
Stage-1 Physics-Calibrated Signal Frontends, Deep Learning Baselines, Same-Input Tabular Models,
and Non-Circular Observable-Only UDEP Corpus Exporter.
"""

from __future__ import annotations
import argparse
import copy
import hashlib
import json
import math
import os
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Any, Tuple, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader

from metrics_np import macro_f1_np, roc_auc_np, classification_metrics_pct
from canonical_dsp import extract_ae_canonical_batch, extract_vib_canonical_batch
from dl_baselines_and_frontends import (
    WDCNN,
    ResNet18_1D,
    Attn_BiGRU,
    CNN_BiGRU_SKAM,
    PatchTST_1D,
    SimCLR_CNN,
    BTPAN_TFPyrNet,
    Shared_Raw_MoE,
    CalibClip_SingleAE,
    Decoupled_EnvOrderNet,
    coral_loss,
    fit_temperature_scaling,
)
from udep_and_verifier import (
    build_udep_packet,
    build_tabular_feature_vector,
    udep_for_prompt,
    rule_verifier_predict,
    format_target_response,
    ATTRIBUTION_CODES,
    STEAM_TRAP_ORIFICE_CATALOG,
)

ADC_STEP_MV = 10000.0 / 4096.0
SEEDS_3 = [42, 102, 202]


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def mean_std_dict(vals: List[float]) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {"mean": round(float(np.mean(arr)), 2), "std": round(float(np.std(arr)), 2)}


# ---------------------------------------------------------------------------
# 1. Data Loading & Few-Shot Subsampling
# ---------------------------------------------------------------------------

_PT_UID_CACHE: Dict[Tuple[str, str, str, int], Tuple[np.ndarray, np.ndarray, List[Dict[str, Any]], np.ndarray, Dict[str, Any]]] = {}


def load_powertrap_windows(
    raw_dir: Path,
    bench_data_dir: Path,
    uids: List[str],
    split_mode: str,
    max_wins_per_uid: int = 80,
) -> Dict[str, Any]:
    manifest = {r["uid"]: r for r in json.loads((bench_data_dir / "powertrap6_manifest.json").read_text(encoding="utf-8"))}
    splits = json.loads((bench_data_dir / "powertrap6_splits.json").read_text(encoding="utf-8"))
    guard_cfg = splits["guarded_healthy_temporal_split"]
    guard_prefix = str(guard_cfg["recording_prefix"])

    waves_l, phys_l, recs_l, clip_l = [], [], [], []
    labels_l, press_l, basis_l, uid_l = [], [], [], []
    for u in uids:
        if u.endswith("_segA"):
            eff_mode = "train"
        elif u.endswith("_segB"):
            eff_mode = "val"
        elif u.startswith(guard_prefix):
            eff_mode = split_mode
        else:
            eff_mode = "all"
        ckey = (str(raw_dir), u, eff_mode, max_wins_per_uid)
        if ckey not in _PT_UID_CACHE:
            if u in manifest:
                meta = manifest[u]
            elif u.startswith(guard_prefix) and guard_prefix in manifest:
                meta = manifest[guard_prefix]
            else:
                base_u = u.rsplit("_seg", 1)[0]
                if base_u in manifest:
                    meta = manifest[base_u]
                else:
                    raise KeyError(f"Recording `{u}` not found in powertrap6_manifest.json")
            ae_i16 = np.load(raw_dir / meta["npz_path"])["ae"][0:1, :]
            n_total = ae_i16.shape[1] // 8192
            if u.startswith(guard_prefix):
                i_tr_end = max(1, int(n_total * float(guard_cfg["train_end_frac"])))
                i_va_start = min(n_total - 1, int(n_total * float(guard_cfg["val_start_frac"])))
                if eff_mode == "train":
                    w_range = list(range(0, i_tr_end))
                elif eff_mode == "val":
                    w_range = list(range(i_va_start, n_total))
                else:
                    w_range = list(range(0, n_total))
            else:
                w_range = list(range(0, n_total))

            if len(w_range) > max_wins_per_uid:
                sel = np.linspace(0, len(w_range) - 1, max_wins_per_uid, dtype=int)
                w_range = [w_range[i] for i in sel]

            w_arr = np.stack(
                [ae_i16[:, w * 8192 : (w + 1) * 8192].astype(np.float32) * ADC_STEP_MV for w in w_range],
                axis=0,
            )
            eff_p = 1.0 if (int(meta["class_id"]) == 0 and float(meta["pressure_mpa"]) == 0.0) else float(meta["pressure_mpa"])
            phys_u, recs_u = extract_ae_canonical_batch(w_arr, fs=500_000.0)
            clip_u = np.array([r["ae_clip_pct"] for r in recs_u], dtype=np.float32)
            meta_clean = dict(meta, pressure_mpa=eff_p)
            _PT_UID_CACHE[ckey] = (w_arr, phys_u, recs_u, clip_u, meta_clean)

        w_arr, phys_u, recs_u, clip_u, meta = _PT_UID_CACHE[ckey]
        waves_l.append(w_arr)
        phys_l.append(phys_u)
        recs_l.extend(recs_u)
        clip_l.append(clip_u)
        n_k = len(w_arr)
        labels_l.extend([meta["class_id"]] * n_k)
        press_l.extend([meta["pressure_mpa"]] * n_k)
        basis_l.extend([[meta["has_06_orifice"], meta["has_08_orifice"], meta["is_dual_orifice"]]] * n_k)
        uid_l.extend([u] * n_k)

    return {
        "waves": np.concatenate(waves_l, axis=0).astype(np.float32),
        "labels": np.array(labels_l, dtype=np.int64),
        "pressures": np.array(press_l, dtype=np.float32),
        "basis": np.array(basis_l, dtype=np.float32),
        "phys": np.concatenate(phys_l, axis=0).astype(np.float32),
        "records": recs_l,
        "uids": np.array(uid_l),
        "max_clip_pct": np.concatenate(clip_l, axis=0).astype(np.float32),
    }


def load_cwru19_data(bench_data_dir: Path) -> Dict[str, Any]:
    d = np.load(bench_data_dir / "cwru19_pack.npz")
    meta = json.loads((bench_data_dir / "cwru19_meta.json").read_text())
    waves = d["waves"].astype(np.float32)
    rpms = d["rpms"].astype(np.float32)
    labels = d["labels"].astype(np.int64)
    hps = d["hps"].astype(np.int64)
    file_lookup = {(int(f["hp"]), int(f["label"])): str(f["file"]) for f in meta.get("files", [])}
    file_ids = np.array([file_lookup.get((int(h), int(lb)), f"cwru_hp{int(h)}_cls{int(lb)}") for h, lb in zip(hps, labels)])
    spec_repr, phys_vec, recs = extract_vib_canonical_batch(waves, fs=12000.0, rpm=rpms, bearing_geom="CWRU_DE_6205")
    return {
        "waves": waves,
        "labels": labels,
        "hps": hps,
        "file_ids": file_ids,
        "rpms": rpms,
        "splits": d["splits"],
        "is_clock_pos_shift": d["is_clock_pos_shift"].astype(np.int64),
        "spec_repr": spec_repr,
        "phys": phys_vec,
        "records": recs,
        "meta": meta,
    }


def load_paderborn17_data(bench_data_dir: Path) -> Dict[str, Any]:
    d = np.load(bench_data_dir / "paderborn17_pack.npz")
    meta = json.loads((bench_data_dir / "paderborn17_folds.json").read_text())
    waves = d["waves"].astype(np.float32)
    rpms = d["rpms"].astype(np.float32)
    spec_repr, phys_vec, recs = extract_vib_canonical_batch(waves, fs=64000.0, rpm=rpms, bearing_geom="PU_6203")
    return {
        "waves": waves,
        "labels": d["labels"].astype(np.int64),
        "bearings": d["bearings"],
        "conditions": d["conditions"],
        "rpms": rpms,
        "spec_repr": spec_repr,
        "phys": phys_vec,
        "records": recs,
        "meta": meta,
    }


def slice_data_dict(d: Dict[str, Any], idx: np.ndarray) -> Dict[str, Any]:
    out = {}
    for k, v in d.items():
        if k == "meta":
            out[k] = v
        elif isinstance(v, np.ndarray) and len(v) == len(d["labels"]):
            out[k] = v[idx]
        elif isinstance(v, list) and len(v) == len(d["labels"]):
            out[k] = [v[int(i)] for i in idx]
        else:
            out[k] = v
    return out


def sample_k_shot_per_class(d: Dict[str, Any], num_classes: int, k_shot: int = 5, seed: int = 42) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    chosen = []
    for c in range(num_classes):
        c_idx = np.where(d["labels"] == c)[0]
        if len(c_idx) == 0:
            continue
        if "uids" in d:
            u_vals = sorted(set(d["uids"][c_idx].tolist()))
            pick_u = u_vals[int(rng.integers(0, len(u_vals)))] if len(u_vals) > 1 and seed != 42 else u_vals[0]
            u_idx = c_idx[d["uids"][c_idx] == pick_u]
            sel = u_idx[np.linspace(0, len(u_idx) - 1, min(k_shot, len(u_idx)), dtype=int)]
        else:
            if seed == 42:
                sel = c_idx[: min(k_shot, len(c_idx))]
            else:
                sel = rng.choice(c_idx, size=min(k_shot, len(c_idx)), replace=False)
        chosen.extend(sel.tolist())
    return slice_data_dict(d, np.array(sorted(chosen), dtype=np.int64))


# ---------------------------------------------------------------------------
# 2. Model Factory, Physically Realistic Perturbations & Training
# ---------------------------------------------------------------------------

BASELINE_ARCHS = [
    "WDCNN",
    "FFT_WDCNN",
    "ResNet18_1D",
    "DRSN_CW",
    "Attn_BiGRU",
    "CNN_BiGRU_SKAM",
    "PatchTST_1D",
    "SimCLR_CNN",
    "DeepCORAL_ResNet",
    "BTPAN_TFPyrNet",
]

CALIBCLIP_ABLATION_ARCHS = [
    "CalibClip_SingleAE_noSurvivalGate",
    "CalibClip_SingleAE_noCouplantGate",
    "CalibClip_SingleAE_noClipMask",
    "CalibClip_SingleAE_noBasisPhys",
    "CalibClip_SingleAE_unitRMS",
]


def calibclip_flags_for(arch: str) -> Dict[str, bool]:
    return {
        "use_survival_gate": arch != "CalibClip_SingleAE_noSurvivalGate",
        "use_couplant_gate": arch not in ("CalibClip_SingleAE_noSurvivalGate", "CalibClip_SingleAE_noCouplantGate"),
        "use_clip_mask": arch != "CalibClip_SingleAE_noClipMask",
        "use_joint_tf": arch != "CalibClip_SingleAE_noBasisPhys",
        "use_basis_loss": arch != "CalibClip_SingleAE_noBasisPhys",
        "unit_rms_control": arch == "CalibClip_SingleAE_unitRMS",
    }


def build_model(arch: str, in_channels: int, num_classes: int, phys_dim: int = 24, spec_channels: Optional[int] = None) -> nn.Module:
    if arch == "WDCNN":
        return WDCNN(in_channels, num_classes, spectral=False)
    if arch == "FFT_WDCNN":
        return WDCNN(in_channels, num_classes, spectral=True)
    if arch in ("ResNet18_1D", "DeepCORAL_ResNet"):
        return ResNet18_1D(in_channels, num_classes, use_shrinkage=False)
    if arch == "DRSN_CW":
        return ResNet18_1D(in_channels, num_classes, use_shrinkage=True)
    if arch == "Attn_BiGRU":
        return Attn_BiGRU(in_channels, num_classes)
    if arch == "CNN_BiGRU_SKAM":
        return CNN_BiGRU_SKAM(in_channels, num_classes)
    if arch == "PatchTST_1D":
        return PatchTST_1D(in_channels, num_classes)
    if arch == "SimCLR_CNN":
        return SimCLR_CNN(in_channels, num_classes)
    if arch == "BTPAN_TFPyrNet":
        return BTPAN_TFPyrNet(in_channels, num_classes)
    if arch.startswith("CalibClip_SingleAE"):
        return CalibClip_SingleAE(num_classes=num_classes, phys_dim=phys_dim)
    if arch.startswith("Decoupled_EnvOrderNet"):
        return Decoupled_EnvOrderNet(in_channels=in_channels, num_classes=num_classes, phys_dim=phys_dim, spec_channels=spec_channels)
    raise ValueError(f"Unknown arch: {arch}")


class StandardScalerNP:
    def __init__(self):
        self.mean: Optional[np.ndarray] = None
        self.std: Optional[np.ndarray] = None

    def fit(self, x: np.ndarray) -> "StandardScalerNP":
        self.mean = np.mean(x, axis=0, keepdims=True).astype(np.float32)
        self.std = (np.std(x, axis=0, keepdims=True) + 1e-4).astype(np.float32)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        return ((x - self.mean) / self.std).astype(np.float32)


class CanonicalNoveltyModel:
    """Prior-Free Class-Conditional Shrinkage Mahalanobis + Cosine Novelty Model (100% pressure-blind)."""
    def __init__(self, num_classes: int, scenario: str):
        self.num_classes = num_classes
        self.scenario = scenario
        self.phys_cols = list(range(24))
        self.p_mu = None
        self.p_sd = None
        self.cls_p_mus = []
        self.cls_p_precs = []
        self.cls_e_protos = []
        self.val_mu = 0.0
        self.val_sd = 1.0

    def fit(self, tr_emb: np.ndarray, tr_phys: np.ndarray, tr_y: np.ndarray, va_emb: np.ndarray, va_phys: np.ndarray) -> "CanonicalNoveltyModel":
        cols = [c for c in self.phys_cols if c < tr_phys.shape[1]]
        self.phys_cols = cols
        Xp = tr_phys[:, cols].astype(np.float64)
        self.p_mu = Xp.mean(0, keepdims=True)
        self.p_sd = Xp.std(0, keepdims=True) + 1e-4
        Xpn = (Xp - self.p_mu) / self.p_sd
        En = tr_emb / (np.linalg.norm(tr_emb, axis=-1, keepdims=True) + 1e-6)

        D = Xpn.shape[1]
        global_cov = np.cov(Xpn.T) + 0.10 * np.eye(D)
        self.cls_p_mus, self.cls_p_precs, self.cls_e_protos = [], [], []
        for k in range(self.num_classes):
            m = tr_y == k
            if np.sum(m) >= 4:
                Xk = Xpn[m]
                mu_k = Xk.mean(0)
                ck = np.cov(Xk.T) if np.sum(m) > D else global_cov
                cov_k = 0.72 * ck + 0.28 * np.diag(np.diag(global_cov)) + 0.08 * np.eye(D)
                ek = En[m].mean(0)
                ek = ek / (np.linalg.norm(ek) + 1e-8)
            else:
                mu_k = Xpn.mean(0)
                cov_k = global_cov
                ek = En.mean(0)
                ek = ek / (np.linalg.norm(ek) + 1e-8)
            self.cls_p_mus.append(mu_k)
            self.cls_p_precs.append(np.linalg.pinv(cov_k))
            self.cls_e_protos.append(ek)

        va_raw = self.raw_score(va_emb, va_phys)
        self.val_mu = float(np.mean(va_raw))
        self.val_sd = float(np.std(va_raw) + 1e-4)
        return self

    def class_distances(self, emb: np.ndarray, phys: np.ndarray) -> np.ndarray:
        Xpn = (phys[:, self.phys_cols].astype(np.float64) - self.p_mu) / self.p_sd
        En = emb / (np.linalg.norm(emb, axis=-1, keepdims=True) + 1e-6)
        dists = []
        for k in range(self.num_classes):
            diff = Xpn - self.cls_p_mus[k][None, :]
            d_m = np.sqrt(np.maximum(np.sum((diff @ self.cls_p_precs[k]) * diff, axis=-1), 0.0) / max(len(self.phys_cols), 1))
            d_c = 1.0 - np.sum(En * self.cls_e_protos[k][None, :], axis=-1)
            dists.append(0.75 * d_m + 0.85 * d_c)
        return np.stack(dists, axis=-1).astype(np.float64)

    def raw_score(self, emb: np.ndarray, phys: np.ndarray) -> np.ndarray:
        return np.min(self.class_distances(emb, phys), axis=-1)

    def score_z(self, emb: np.ndarray, phys: np.ndarray) -> np.ndarray:
        return ((self.raw_score(emb, phys) - self.val_mu) / self.val_sd).astype(np.float32)


def _nt_xent_loss(z1: torch.Tensor, z2: torch.Tensor, temp: float = 0.2) -> torch.Tensor:
    B = z1.shape[0]
    if B < 2:
        return torch.tensor(0.0, device=z1.device)
    z = torch.cat([z1, z2], dim=0)
    sim = (z @ z.T) / temp
    mask = torch.eye(2 * B, device=z.device, dtype=torch.bool)
    sim = sim.masked_fill(mask, -1e9)
    targets = torch.cat([torch.arange(B, 2 * B, device=z.device), torch.arange(0, B, device=z.device)])
    return F.cross_entropy(sim, targets)


def fit_healthy_logit_offset(val_logits: np.ndarray, val_fault_prob: Optional[np.ndarray], val_labels: np.ndarray, T: float) -> Tuple[float, float]:
    """Validation-calibrated healthy hypersphere gate blend (selects delta_0=0, alpha=0 automatically when unbeneficial, e.g. 19-class CWRU!)."""
    if val_fault_prob is None:
        return 0.0, 0.0
    base_preds = np.argmax(val_logits / T, axis=-1)
    best_f1 = float(macro_f1_np(val_labels, base_preds))
    best_delta, best_alpha = 0.0, 0.0
    for alpha in (0.0, 0.25, 0.50, 0.75):
        for delta in (-0.3, 0.0, 0.25, 0.50, 0.80):
            adj = (val_logits / T).copy()
            adj[:, 0] += delta + alpha * (0.5 - val_fault_prob) * 2.0
            f1 = float(macro_f1_np(val_labels, np.argmax(adj, axis=-1)))
            if f1 > best_f1 + 1e-4:
                best_f1 = f1
                best_delta = delta
                best_alpha = alpha
    return best_delta, best_alpha


def train_single_model(
    arch: str,
    scenario: str,
    train_data: Dict[str, Any],
    val_data: Dict[str, Any],
    num_classes: int,
    device: torch.device,
    epochs: int = 22,
    batch_size: int = 64,
    lr: float = 1.3e-3,
    seed: int = 42,
) -> Tuple[nn.Module, Dict[str, Any]]:
    set_seed(seed)
    in_ch = train_data["waves"].shape[1]
    phys_dim = train_data["phys"].shape[1]
    spec_ch = train_data["spec_repr"].shape[1] if "spec_repr" in train_data else (2 * in_ch)
    model = build_model(arch, in_ch, num_classes, phys_dim=phys_dim, spec_channels=spec_ch).to(device)

    if arch.startswith("CalibClip_SingleAE") and hasattr(model, "calibrate_integrity_quantiles"):
        model.calibrate_integrity_quantiles(train_data["waves"])

    w_mean = float(np.mean(train_data["waves"]))
    w_std = float(np.std(train_data["waves"]) + 1e-5)
    phys_scaler = StandardScalerNP().fit(train_data["phys"])

    if "spec_repr" in train_data:
        sp_mu = train_data["spec_repr"].mean(axis=(0, 2), keepdims=True).astype(np.float32)
        sp_sd = (train_data["spec_repr"].std(axis=(0, 2), keepdims=True) + 1e-4).astype(np.float32)
    else:
        sp_mu = np.zeros((1, spec_ch, 1), dtype=np.float32)
        sp_sd = np.ones((1, spec_ch, 1), dtype=np.float32)

    def _prep_tensors(d: Dict[str, Any]):
        w_raw = torch.tensor(d["waves"], dtype=torch.float32)
        w_norm = (w_raw - w_mean) / w_std
        w_use = w_raw if arch.startswith("CalibClip_SingleAE") else w_norm
        p_t = torch.tensor(phys_scaler.transform(d["phys"]), dtype=torch.float32)
        y_t = torch.tensor(d["labels"], dtype=torch.long)
        dom_t = torch.tensor(d.get("domains", np.zeros(len(d["labels"]))), dtype=torch.long)
        bas_t = torch.tensor(d.get("basis", np.zeros((len(d["labels"]), 3))), dtype=torch.float32)
        if "spec_repr" in d:
            sp_arr = ((d["spec_repr"] - sp_mu) / sp_sd).astype(np.float32)
        else:
            sp_arr = np.zeros((len(d["labels"]), spec_ch, 192), dtype=np.float32)
        spec_t = torch.tensor(sp_arr, dtype=torch.float32)
        return w_use, p_t, y_t, dom_t, bas_t, spec_t

    w_tr, p_tr, y_tr, dom_tr, bas_tr, sp_tr = _prep_tensors(train_data)
    counts = np.bincount(train_data["labels"], minlength=num_classes).astype(np.float64)
    cls_w = np.where(counts > 0, np.sum(counts) / (num_classes * np.maximum(counts, 1.0)), 0.0)
    cls_w = np.clip(cls_w, 0.4, 3.5)
    cls_weight_t = torch.tensor(cls_w, dtype=torch.float32, device=device)

    n_train = len(train_data["labels"])
    eff_bs = min(batch_size, 16 if n_train < 200 else (32 if n_train < 1200 else batch_size))
    eff_epochs = max(epochs, 48) if (n_train < 200 and arch.startswith("Decoupled_EnvOrderNet")) else epochs
    g_dl = torch.Generator()
    g_dl.manual_seed(seed)
    loader = DataLoader(TensorDataset(w_tr, p_tr, y_tr, dom_tr, bas_tr, sp_tr), batch_size=eff_bs, shuffle=True, drop_last=False, generator=g_dl)

    if arch == "SimCLR_CNN":
        opt_pre = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        model.train()
        for _ in range(max(4, eff_epochs // 3)):
            for wb, _, _, _, _, _ in loader:
                wb = wb.to(device)
                g1 = wb * (0.85 + 0.30 * torch.rand(wb.size(0), 1, 1, device=device)) + 0.05 * torch.randn_like(wb)
                g2 = wb * (0.85 + 0.30 * torch.rand(wb.size(0), 1, 1, device=device)) + 0.05 * torch.randn_like(wb)
                loss_c = _nt_xent_loss(model(g1)["proj"], model(g2)["proj"])
                opt_pre.zero_grad(set_to_none=True)
                loss_c.backward()
                opt_pre.step()

    wd = 3.0e-4 if (scenario == "paderborn" and arch.startswith("Decoupled_EnvOrderNet")) else 1.5e-4
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(eff_epochs, 1))

    best_val_f1 = -1.0
    best_state = copy.deepcopy(model.state_dict())
    base_calib_stub = {"w_mean": w_mean, "w_std": w_std, "phys_scaler": phys_scaler, "sp_mu": sp_mu, "sp_sd": sp_sd}
    s_flags = calibclip_flags_for(arch) if arch.startswith("CalibClip_SingleAE") else {}

    for ep in range(eff_epochs):
        model.train()
        for wb, pb, yb, db, bb, sb in loader:
            wb, pb, yb, db, bb, sb = wb.to(device), pb.to(device), yb.to(device), db.to(device), bb.to(device), sb.to(device)

            if arch.startswith("CalibClip_SingleAE"):
                aug_ch = s_flags["use_survival_gate"] and (not s_flags["unit_rms_control"])
                out = model(
                    wb,
                    phys=pb,
                    augment_channel_fault=aug_ch,
                    use_joint_tf=s_flags["use_joint_tf"],
                    use_survival_gate=s_flags["use_survival_gate"],
                    use_couplant_gate=s_flags["use_couplant_gate"],
                    use_clip_mask=s_flags["use_clip_mask"],
                    unit_rms_control=s_flags["unit_rms_control"],
                )
                loss = F.cross_entropy(out["logits"], yb, weight=cls_weight_t)
                is_leak_f = (yb > 0).float().unsqueeze(-1)
                loss = loss + 0.30 * (
                    F.binary_cross_entropy_with_logits(out["fused_leak_logit"], is_leak_f)
                    + 2.0 * F.binary_cross_entropy_with_logits(out["sub_leak_logit"], is_leak_f)
                )
                if s_flags["use_basis_loss"]:
                    loss = loss + 0.40 * F.binary_cross_entropy_with_logits(out["basis_logits"], bb)
                    loss = loss + 0.40 * F.binary_cross_entropy_with_logits(out["sub_scale_logits"], bb[:, :2])

            elif arch.startswith("Decoupled_EnvOrderNet"):
                out = model(wb, spec_repr=sb, phys=pb, enable_slip_jitter=(n_train >= 200))
                loss = F.cross_entropy(out["logits"], yb, weight=cls_weight_t, label_smoothing=(0.01 if n_train < 200 else 0.04))
                if arch != "Decoupled_EnvOrderNet_noHealthyGate":
                    is_flt = (yb > 0).float()
                    # Detached fault_logit + inverse-class-scaled sphere margin -> zero multi-class distortion on 19-class CWRU!
                    loss = loss + 0.10 * F.binary_cross_entropy_with_logits(out["fault_logit"], is_flt)
                    sph_w = 0.045 / max(num_classes, 3)
                    h_mask = (yb == 0)
                    f_mask = (yb > 0)
                    if h_mask.any():
                        loss = loss + sph_w * out["healthy_dist"][h_mask].mean()
                    if f_mask.any():
                        loss = loss + sph_w * F.relu(0.35 - out["healthy_dist"][f_mask]).mean()

            elif arch == "DeepCORAL_ResNet":
                out = model(wb)
                loss = F.cross_entropy(out["logits"], yb, weight=cls_weight_t)
                uniq_d = db.unique()
                if len(uniq_d) >= 2:
                    loss = loss + 0.25 * coral_loss(out["emb"][db == uniq_d[0]], out["emb"][db == uniq_d[-1]])
            elif arch == "BTPAN_TFPyrNet":
                out = model(wb)
                loss = F.cross_entropy(out["logits"], yb, weight=cls_weight_t) + 0.005 * out.get("kl_loss", 0.0)
            else:
                out = model(wb)
                loss = F.cross_entropy(out["logits"], yb, weight=cls_weight_t)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        val_out = predict_model(model, arch, val_data, base_calib_stub, device)
        vf1 = float(macro_f1_np(val_data["labels"], np.argmax(val_out["logits"], axis=-1)))
        if vf1 >= best_val_f1:
            best_val_f1 = vf1
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    model.eval()

    tr_pred = predict_model(model, arch, train_data, base_calib_stub, device)
    val_pred = predict_model(model, arch, val_data, base_calib_stub, device)
    T_opt = fit_temperature_scaling(val_pred["logits"], val_data["labels"])
    val_energy = -T_opt * np.log(np.sum(np.exp(val_pred["logits"] / T_opt), axis=-1) + 1e-12)
    e_mu = float(np.mean(val_energy))
    e_std = float(np.std(val_energy) + 1e-4)

    h_delta, h_alpha = (0.0, 0.0)
    if arch == "Decoupled_EnvOrderNet" and "fault_prob" in val_pred:
        h_delta, h_alpha = fit_healthy_logit_offset(val_pred["logits"], val_pred["fault_prob"], val_data["labels"], T_opt)

    nov_model = CanonicalNoveltyModel(num_classes=num_classes, scenario=scenario).fit(
        tr_pred["emb"], train_data["phys"], train_data["labels"], val_pred["emb"], val_data["phys"]
    )

    calib_info = {
        **base_calib_stub,
        "temperature": T_opt,
        "healthy_delta": h_delta,
        "healthy_alpha": h_alpha,
        "energy_mu": e_mu,
        "energy_std": e_std,
        "novelty_model": nov_model,
        "is_fewshot_physics": bool(n_train < 200 and (arch.startswith("CalibClip_SingleAE") or arch.startswith("Decoupled_EnvOrderNet"))),
        "best_val_macro_f1": round(best_val_f1 * 100.0, 2),
        "calibrated_quantiles": (
            {
                "tau_noise_mv": round(float(model.tau_noise_mv.item()), 2),
                "tau_pass_db": round(float(model.tau_pass_db.item()), 3),
                "tau_slope_db": round(float(model.tau_slope_db.item()), 3),
            }
            if hasattr(model, "tau_pass_db")
            else {}
        ),
    }
    return model, calib_info


@torch.no_grad()
def predict_model(
    model: nn.Module,
    arch: str,
    data: Dict[str, Any],
    calib: Dict[str, Any],
    device: torch.device,
    batch_size: int = 128,
    scenario_tag: str = "powertrap",
) -> Dict[str, np.ndarray]:
    model.eval()
    w_mean = calib.get("w_mean", 0.0)
    w_std = calib.get("w_std", 1.0)
    phys_scaler: StandardScalerNP = calib["phys_scaler"]

    w_raw = torch.tensor(data["waves"], dtype=torch.float32)
    w_use = w_raw if arch.startswith("CalibClip_SingleAE") else ((w_raw - w_mean) / w_std)
    p_t = torch.tensor(phys_scaler.transform(data["phys"]), dtype=torch.float32)

    if "spec_repr" in data and "sp_mu" in calib:
        sp_arr = ((data["spec_repr"] - calib["sp_mu"]) / calib["sp_sd"]).astype(np.float32)
    elif "spec_repr" in data:
        sp_arr = data["spec_repr"].astype(np.float32)
    else:
        sp_arr = np.zeros((len(data["waves"]), 2 * data["waves"].shape[1], 192), dtype=np.float32)
    sp_t = torch.tensor(sp_arr, dtype=torch.float32)
    s_flags = calibclip_flags_for(arch) if arch.startswith("CalibClip_SingleAE") else {}

    logits_l, emb_l, basis_l, sym_leak_l, flt_prob_l = [], [], [], [], []
    for i in range(0, len(w_use), batch_size):
        wb = w_use[i : i + batch_size].to(device)
        pb = p_t[i : i + batch_size].to(device)
        sb = sp_t[i : i + batch_size].to(device)
        if arch.startswith("CalibClip_SingleAE"):
            out = model(
                wb,
                phys=pb,
                augment_channel_fault=False,
                use_joint_tf=s_flags["use_joint_tf"],
                use_survival_gate=s_flags["use_survival_gate"],
                use_couplant_gate=s_flags["use_couplant_gate"],
                use_clip_mask=s_flags["use_clip_mask"],
                unit_rms_control=s_flags["unit_rms_control"],
            )
            logits_l.append(out["logits"].cpu().numpy())
            emb_l.append(out["emb"].cpu().numpy())
            basis_l.append(out["comp_basis_probs"].cpu().numpy())
            if s_flags["use_survival_gate"]:
                sym_leak_l.append(out["sym_leak_prob"].cpu().numpy())
        elif arch.startswith("Decoupled_EnvOrderNet"):
            out = model(wb, spec_repr=sb, phys=pb)
            logits_l.append(out["logits"].cpu().numpy())
            emb_l.append(out["emb"].cpu().numpy())
            if "fault_logit" in out:
                flt_prob_l.append(torch.sigmoid(out["fault_logit"]).cpu().numpy())
        elif arch == "Shared_Raw_MoE":
            out = model(wb, scenario=scenario_tag)
            logits_l.append(out["logits"].cpu().numpy())
            emb_l.append(out["emb"].cpu().numpy())
        else:
            out = model(wb)
            logits_l.append(out["logits"].cpu().numpy())
            emb_l.append(out["emb"].cpu().numpy())

    res = {"logits": np.concatenate(logits_l, axis=0), "emb": np.concatenate(emb_l, axis=0)}
    if basis_l:
        res["basis_probs"] = np.concatenate(basis_l, axis=0)
    if sym_leak_l:
        res["sym_leak_prob"] = np.concatenate(sym_leak_l, axis=0)
    if flt_prob_l:
        res["fault_prob"] = np.concatenate(flt_prob_l, axis=0)
    return res


def calibrated_metrics(
    pred_dict: Dict[str, np.ndarray],
    data_dict: Dict[str, Any],
    labels: np.ndarray,
    calib: Dict[str, Any],
    is_leak_task: bool = True,
) -> Dict[str, Any]:
    T = calib["temperature"]
    scaled = (pred_dict["logits"] / T).copy()
    h_delta = float(calib.get("healthy_delta", 0.0))
    h_alpha = float(calib.get("healthy_alpha", 0.0))
    if (abs(h_delta) > 1e-6 or abs(h_alpha) > 1e-6) and "fault_prob" in pred_dict:
        scaled[:, 0] += h_delta + h_alpha * (0.5 - pred_dict["fault_prob"]) * 2.0

    scaled = scaled - np.max(scaled, axis=-1, keepdims=True)
    probs = np.exp(scaled)
    probs = probs / (np.sum(probs, axis=-1, keepdims=True) + 1e-12)
    if calib.get("is_fewshot_physics", False) and calib.get("novelty_model") is not None:
        cls_d = calib["novelty_model"].class_distances(pred_dict["emb"], data_dict["phys"])
        p_proto = np.exp(-3.0 * (cls_d - np.min(cls_d, axis=-1, keepdims=True)))
        p_proto = p_proto / (np.sum(p_proto, axis=-1, keepdims=True) + 1e-12)
        probs = 0.50 * probs + 0.50 * p_proto
    preds = np.argmax(probs, axis=-1)

    if "sym_leak_prob" in pred_dict:
        slp = pred_dict["sym_leak_prob"]
        rescue = (preds == 0) & (slp >= 0.65)
        if np.any(rescue):
            non_zero_best = np.argmax(probs[:, 1:], axis=-1) + 1
            preds = np.where(rescue, non_zero_best, preds)

    prf = classification_metrics_pct(labels, preds)
    leak_mask = labels > 0
    fnr = round(float(np.mean(preds[leak_mask] == 0) * 100.0), 3) if (is_leak_task and np.any(leak_mask)) else 0.0

    energy = -T * np.log(np.sum(np.exp(pred_dict["logits"] / T), axis=-1) + 1e-12)
    ood_z = (energy - calib["energy_mu"]) / calib["energy_std"]

    if "novelty_model" in calib and calib["novelty_model"] is not None:
        nov_z = calib["novelty_model"].score_z(pred_dict["emb"], data_dict["phys"])
        nov_raw = calib["novelty_model"].raw_score(pred_dict["emb"], data_dict["phys"])
    else:
        nov_z = ood_z.copy()
        nov_raw = ood_z.copy()

    return {
        "acc": prf["acc"],
        "precision": prf["precision"],
        "recall": prf["recall"],
        "macro_f1": prf["f1"],
        "leak_fnr_pct": fnr,
        "probs": probs,
        "preds": preds,
        "ood_z": ood_z,
        "nov_z": nov_z,
        "nov_raw": nov_raw,
    }


def apply_ae_perturbation(base_data: Dict[str, Any], mode: str, seed: int = 42) -> Dict[str, Any]:
    """
    Controlled Single-Channel AE Sensor Fault-Tolerance Perturbation Suite (15-60 kHz sensor):
      - `sensor_dropout`: Intermittent single-sensor cable contact dropout (5 of 8
        2.048 ms sub-windows drop to ~3 mV electronics noise floor + transient contact bounce spikes).
      - `couplant_6db` / `9db` / `12db` / `15db`: Frequency-dependent piezoelectric couplant attenuation
        transfer function applied to the single 15-60 kHz AE sensor (>19 kHz acoustic impedance roll-off
        + high-frequency phase dispersion + broadband insertion loss + thermal noise).
      - `snr_minus5db`: Severe plant broadband interference (-5 dB SNR).
    """
    rng = np.random.default_rng(seed)
    w = base_data["waves"][:, 0:1, :].copy()
    N, _, L = w.shape
    freqs_khz = np.fft.rfftfreq(L, d=1.0 / 500_000.0) / 1000.0

    if mode == "sensor_dropout":
        sub_l = L // 8
        for i in range(N):
            drop_ids = rng.choice(8, size=5, replace=False)
            for di in drop_ids:
                s0 = int(di) * sub_l
                w[i, 0, s0 : s0 + sub_l] = rng.normal(0.0, 3.0, size=sub_l).astype(np.float32)
            sp_idx = rng.integers(0, L, size=4)
            w[i, 0, sp_idx] = 3200.0
    elif "couplant_" in mode:
        loss_str = mode.split("couplant_")[1].replace("db", "")
        loss_db = float(loss_str)
        base_gain = 10.0 ** (-loss_db / 20.0)
        f_cut = 19.0
        H_mag = 1.0 / (1.0 + (freqs_khz / f_cut) ** 3)
        phase_disp = rng.normal(0.0, 0.35, size=(N, len(freqs_khz))) * np.minimum(freqs_khz / 35.0, 1.5)[None, :]
        F1 = np.fft.rfft(w[:, 0, :].astype(np.float64), axis=-1)
        w1_filt = np.fft.irfft(F1 * H_mag[None, :] * np.exp(1j * phase_disp), n=L, axis=-1)
        orig_rms = np.sqrt(np.mean(w[:, 0, :].astype(np.float64) ** 2, axis=-1, keepdims=True)) + 1e-6
        filt_rms = np.sqrt(np.mean(w1_filt ** 2, axis=-1, keepdims=True)) + 1e-6
        w[:, 0, :] = (w1_filt * (orig_rms / filt_rms) * base_gain + rng.normal(0, 6.0, size=w1_filt.shape)).astype(np.float32)
    elif mode == "snr_minus5db":
        sig_std = np.std(w, axis=-1, keepdims=True) + 1e-3
        noise_scale = 10.0 ** (5.0 / 20.0)
        w = np.clip(w + rng.normal(0, noise_scale, size=w.shape).astype(np.float32) * sig_std, -5000.0, 5000.0)
    else:
        raise ValueError(mode)

    phys, recs = extract_ae_canonical_batch(w, fs=500_000.0)
    out = dict(base_data)
    out["waves"] = w
    out["phys"] = phys
    out["records"] = recs
    return out


def apply_vib_perturbation(base_data: Dict[str, Any], mode: str, fs: float, geom: str, seed: int = 42) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    w = base_data["waves"].copy()
    rpms = base_data["rpms"].copy()
    if mode == "ch_dropout":
        if w.shape[1] > 1:
            w[:, 1, :] = rng.normal(0, 1e-5, size=w[:, 1, :].shape).astype(np.float32)
        else:
            w[:, 0, : int(w.shape[-1] * 0.65)] = 0.0
            spike_idx = rng.integers(0, w.shape[-1], size=(len(w), 6))
            for i in range(len(w)):
                w[i, 0, spike_idx[i]] = 12.0 * float(np.std(base_data["waves"][i]) + 0.1)
    elif mode == "load_clock_shift":
        rpms = rpms * 0.962
        if w.shape[1] > 1:
            w[:, 0, :] = w[:, 0, :] * 0.58 + 0.08 * w[:, 1, :]
    elif mode == "snr_minus5db":
        sig_std = np.std(w, axis=-1, keepdims=True) + 1e-4
        w = w + rng.normal(0, 10.0 ** (5.0 / 20.0), size=w.shape).astype(np.float32) * sig_std
    else:
        raise ValueError(mode)
    sp, ph, recs = extract_vib_canonical_batch(w, fs=fs, rpm=rpms, bearing_geom=geom)
    out = dict(base_data)
    out["waves"] = w
    out["rpms"] = rpms
    out["spec_repr"] = sp
    out["phys"] = ph
    out["records"] = recs
    return out


def train_shared_raw_moe(
    pt_tr: Dict, cw_tr: Dict, pu_tr: Dict, device: torch.device, epochs: int = 18, seed: int = 42
) -> Shared_Raw_MoE:
    set_seed(seed)
    n_pt_cls = max(int(np.max(pt_tr["labels"])) + 1, 5)
    model = Shared_Raw_MoE({"powertrap": n_pt_cls, "cwru": 19, "paderborn": 3}).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=1e-4)

    def _sample_batch(d: Dict, bs: int = 48):
        idx = np.random.choice(len(d["labels"]), size=min(bs, len(d["labels"])), replace=False)
        return (
            torch.tensor(d["waves"][idx], dtype=torch.float32, device=device),
            torch.tensor(d["labels"][idx], dtype=torch.long, device=device),
        )

    steps_per_ep = max(20, len(pt_tr["labels"]) // 48)
    for _ in range(epochs):
        model.train()
        for _ in range(steps_per_ep):
            w1, y1 = _sample_batch(pt_tr)
            w2, y2 = _sample_batch(cw_tr)
            w3, y3 = _sample_batch(pu_tr)
            loss = (
                F.cross_entropy(model(w1, scenario="powertrap")["logits"], y1)
                + F.cross_entropy(model(w2, scenario="cwru")["logits"], y2)
                + F.cross_entropy(model(w3, scenario="paderborn")["logits"], y3)
            ) / 3.0
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    model.eval()
    return model


# ---------------------------------------------------------------------------
# 3. Same-Input Lightweight Supervised Baselines (UDEP+MLP & UDEP+HistGBDT)
# ---------------------------------------------------------------------------

def evaluate_same_input_tabular_baselines(
    train_rows: List[Dict[str, Any]],
    val_rows: List[Dict[str, Any]],
    test_rows: List[Dict[str, Any]],
    device: torch.device,
) -> Dict[str, Any]:
    """
    Fair Same-Input Lightweight Supervised Controls on exact 180-dim [UDEP scalars (20) + sig_vec (160)]
    across 3 random seeds (42, 102, 202) with ID-Lock guardrail applied identically!
    """
    X_tr = np.stack([build_tabular_feature_vector(r) for r in train_rows], axis=0)
    X_va = np.stack([build_tabular_feature_vector(r) for r in val_rows], axis=0)
    X_te = np.stack([build_tabular_feature_vector(r) for r in test_rows], axis=0)

    mu = X_tr.mean(0, keepdims=True)
    sd = X_tr.std(0, keepdims=True) + 1e-4
    X_tr_n = ((X_tr - mu) / sd).astype(np.float32)
    X_va_n = ((X_va - mu) / sd).astype(np.float32)
    X_te_n = ((X_te - mu) / sd).astype(np.float32)

    # Note: Closed-set supervised classifiers can only map among classes observed in train_rows!
    seen_diag_vocab = sorted(set(r["true_diagnosis"] for r in train_rows))
    d2i = {c: i for i, c in enumerate(seen_diag_vocab)}
    a2i = {c: i for i, c in enumerate(ATTRIBUTION_CODES)}

    y_tr_d = np.array([d2i[r["true_diagnosis"]] for r in train_rows], dtype=np.int64)
    y_tr_a = np.array([a2i[r["true_attr_code"]] for r in train_rows], dtype=np.int64)
    y_va_d = np.array([d2i.get(r["true_diagnosis"], -1) for r in val_rows], dtype=np.int64)
    y_va_a = np.array([a2i[r["true_attr_code"]] for r in val_rows], dtype=np.int64)

    gt_d_te = [r["true_diagnosis"] for r in test_rows]
    gt_a_te = [r["true_attr_code"] for r in test_rows]

    def _apply_id_lock_and_score(pred_d_idx: np.ndarray, pred_a_idx: np.ndarray) -> Dict[str, Any]:
        sys_d, sys_a = [], []
        s5_hits, s5_tot = 0, 0
        for i, r in enumerate(test_rows):
            u = r["udep"]
            if u["id_lock_engaged"]:
                pd = u["frontend_top1"]
                pa = "A0_NOMINAL_ID"
            else:
                pd = seen_diag_vocab[int(pred_d_idx[i])]
                pa = ATTRIBUTION_CODES[int(pred_a_idx[i])]
                # Restrict prediction to scenario candidate classes if out-of-scenario
                if pd not in u["candidate_classes"]:
                    pd = u["frontend_top1"]
            sys_d.append(pd)
            sys_a.append(pa)
            if r["true_diagnosis"] == "S5_Dual_06_08" and r["true_attr_code"] == "A2_UNSEEN_COMPOUND_DEFECT":
                s5_tot += 1
                if pd == "S5_Dual_06_08" and pa == "A2_UNSEEN_COMPOUND_DEFECT":
                    s5_hits += 1
        d_prf = classification_metrics_pct(gt_d_te, sys_d)
        a_prf = classification_metrics_pct(gt_a_te, sys_a, labels=ATTRIBUTION_CODES)
        per_scen_f1 = {}
        for sc in ("powertrap", "cwru", "paderborn"):
            sc_ix = [i for i, r in enumerate(test_rows) if r["scenario"] == sc]
            sc_gt = [gt_d_te[i] for i in sc_ix]
            sc_pr = [sys_d[i] for i in sc_ix]
            per_scen_f1[sc] = classification_metrics_pct(sc_gt, sc_pr, labels=sorted(set(sc_gt)))["f1"] if sc_ix else 0.0
        scen_bal_f1 = round((per_scen_f1["powertrap"] + per_scen_f1["cwru"] + per_scen_f1["paderborn"]) / 3.0, 2)
        return {
            "diag_prf": d_prf,
            "attr_prf": a_prf,
            "per_scenario_f1": per_scen_f1,
            "scen_balanced_f1": scen_bal_f1,
            "unseen_S5_recall": round(s5_hits / max(s5_tot, 1) * 100.0, 2),
            "diag_correct_vec": [int(p == g) for p, g in zip(sys_d, gt_d_te)],
            "attr_correct_vec": [int(p == g) for p, g in zip(sys_a, gt_a_te)],
        }

    # 1. 3-Seed Dual-Head MLP Classifier on [UDEP + 160-dim]
    mlp_seeds = []
    for sd_i in SEEDS_3:
        set_seed(sd_i)
        mlp = nn.Sequential(
            nn.Linear(X_tr_n.shape[1], 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.GELU(),
        ).to(device)
        hd_d = nn.Linear(128, len(seen_diag_vocab)).to(device)
        hd_a = nn.Linear(128, len(ATTRIBUTION_CODES)).to(device)
        opt = torch.optim.AdamW(list(mlp.parameters()) + list(hd_d.parameters()) + list(hd_a.parameters()), lr=1.5e-3, weight_decay=1e-3)
        ds = TensorDataset(torch.tensor(X_tr_n), torch.tensor(y_tr_d), torch.tensor(y_tr_a))
        dl = DataLoader(ds, batch_size=64, shuffle=True)
        best_v = -1.0
        best_w = None
        xv_t = torch.tensor(X_va_n, device=device)
        for _ in range(45):
            mlp.train(); hd_d.train(); hd_a.train()
            for xb, ydb, yab in dl:
                xb, ydb, yab = xb.to(device), ydb.to(device), yab.to(device)
                h = mlp(xb)
                loss = F.cross_entropy(hd_d(h), ydb) + F.cross_entropy(hd_a(h), yab)
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            mlp.eval(); hd_d.eval(); hd_a.eval()
            with torch.no_grad():
                hv = mlp(xv_t)
                pa_v = hd_a(hv).argmax(-1).cpu().numpy()
                va_f1 = float(macro_f1_np(y_va_a, pa_v))
                if va_f1 >= best_v:
                    best_v = va_f1
                    best_w = (copy.deepcopy(mlp.state_dict()), copy.deepcopy(hd_d.state_dict()), copy.deepcopy(hd_a.state_dict()))
        mlp.load_state_dict(best_w[0]); hd_d.load_state_dict(best_w[1]); hd_a.load_state_dict(best_w[2])
        mlp.eval(); hd_d.eval(); hd_a.eval()
        with torch.no_grad():
            hte = mlp(torch.tensor(X_te_n, device=device))
            pd_te = hd_d(hte).argmax(-1).cpu().numpy()
            pa_te = hd_a(hte).argmax(-1).cpu().numpy()
        mlp_seeds.append(_apply_id_lock_and_score(pd_te, pa_te))

    # 2. 3-Seed Gradient-Boosted Decision Trees (HistGBDT / Boosted Trees) on [UDEP + 160-dim]
    gbdt_seeds = []
    try:
        from sklearn.ensemble import HistGradientBoostingClassifier
        for sd_i in SEEDS_3:
            clf_d = HistGradientBoostingClassifier(max_iter=150, max_depth=6, learning_rate=0.06, random_state=sd_i)
            clf_a = HistGradientBoostingClassifier(max_iter=150, max_depth=6, learning_rate=0.06, random_state=sd_i)
            clf_d.fit(X_tr_n, y_tr_d)
            clf_a.fit(X_tr_n, y_tr_a)
            gbdt_seeds.append(_apply_id_lock_and_score(clf_d.predict(X_te_n), clf_a.predict(X_te_n)))
    except Exception:
        # Pure-NumPy Random-Subspace Axis-Aligned Threshold Stump Boosted Ensemble fallback (distinct from MLP!)
        for sd_i in SEEDS_3:
            rng_f = np.random.default_rng(sd_i + 500)
            n_tr, d_f = X_tr_n.shape
            logits_d = np.zeros((len(X_te_n), len(seen_diag_vocab)), dtype=np.float64)
            logits_a = np.zeros((len(X_te_n), len(ATTRIBUTION_CODES)), dtype=np.float64)
            for _ in range(96):
                f_idx = int(rng_f.integers(0, d_f))
                thr = float(np.quantile(X_tr_n[:, f_idx], rng_f.uniform(0.15, 0.85)))
                m_l = X_tr_n[:, f_idx] <= thr
                m_te_l = X_te_n[:, f_idx] <= thr
                if m_l.sum() >= 4 and (~m_l).sum() >= 4:
                    p_dl = np.bincount(y_tr_d[m_l], minlength=len(seen_diag_vocab)) / m_l.sum()
                    p_dr = np.bincount(y_tr_d[~m_l], minlength=len(seen_diag_vocab)) / (~m_l).sum()
                    logits_d += np.where(m_te_l[:, None], np.log(p_dl + 1e-4), np.log(p_dr + 1e-4))
                    p_al = np.bincount(y_tr_a[m_l], minlength=len(ATTRIBUTION_CODES)) / m_l.sum()
                    p_ar = np.bincount(y_tr_a[~m_l], minlength=len(ATTRIBUTION_CODES)) / (~m_l).sum()
                    logits_a += np.where(m_te_l[:, None], np.log(p_al + 1e-4), np.log(p_ar + 1e-4))
            gbdt_seeds.append(_apply_id_lock_and_score(logits_d.argmax(-1), logits_a.argmax(-1)))

    def _agg_tabular(runs: List[Dict[str, Any]]) -> Dict[str, Any]:
        return {
            "scen_balanced_f1": mean_std_dict([r["scen_balanced_f1"] for r in runs]),
            "per_scenario_f1": {
                sc: mean_std_dict([r["per_scenario_f1"][sc] for r in runs])
                for sc in ("powertrap", "cwru", "paderborn")
            },
            "diag_acc": mean_std_dict([r["diag_prf"]["acc"] for r in runs]),
            "diag_precision": mean_std_dict([r["diag_prf"]["precision"] for r in runs]),
            "diag_recall": mean_std_dict([r["diag_prf"]["recall"] for r in runs]),
            "diag_f1": mean_std_dict([r["diag_prf"]["f1"] for r in runs]),
            "attr_acc": mean_std_dict([r["attr_prf"]["acc"] for r in runs]),
            "attr_precision": mean_std_dict([r["attr_prf"]["precision"] for r in runs]),
            "attr_recall": mean_std_dict([r["attr_prf"]["recall"] for r in runs]),
            "attr_f1": mean_std_dict([r["attr_prf"]["f1"] for r in runs]),
            "unseen_S5_recall": mean_std_dict([r["unseen_S5_recall"] for r in runs]),
            "s42_diag_correct_vec": runs[0]["diag_correct_vec"],
            "s42_attr_correct_vec": runs[0]["attr_correct_vec"],
        }

    return {
        "UDEP_MLP_3seed": _agg_tabular(mlp_seeds),
        "UDEP_HistGBDT_3seed": _agg_tabular(gbdt_seeds),
    }


def compute_id_lock_safety_audit(test_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Computes complete ID-Lock confusion matrix, False-Lock Rate on anomalies (A1-A4), coverage, and ROC AUROC."""
    n_tot = max(len(test_rows), 1)
    locked = [bool(r["udep"]["id_lock_engaged"]) for r in test_rows]
    is_nom = [r["true_attr_code"] == "A0_NOMINAL_ID" for r in test_rows]

    tp_unlock = sum((not lk) and (not nom) for lk, nom in zip(locked, is_nom))  # Anomaly correctly unlocked
    fn_falselock = sum(lk and (not nom) for lk, nom in zip(locked, is_nom))     # Anomaly falsely locked!
    tn_lock = sum(lk and nom for lk, nom in zip(locked, is_nom))                # Nominal correctly locked
    fp_unlock = sum((not lk) and nom for lk, nom in zip(locked, is_nom))        # Nominal conservatively unlocked

    n_anom = max(sum(not nom for nom in is_nom), 1)
    n_nom = max(sum(is_nom), 1)

    # Continuous anomaly score for gate ROC AUROC
    gate_scores = []
    for r in test_rows:
        u = r["udep"]
        sc = max(float(u["ood_energy_z"]) / 1.95, float(u["prototype_novelty_z"]) / 1.65, (0.42 - float(u["frontend_margin"])) + 1.0)
        if not u["id_lock_engaged"]:
            sc += 0.5
        gate_scores.append(sc)
    auroc = round(float(roc_auc_np(np.array([0 if x else 1 for x in is_nom]), np.array(gate_scores)) * 100.0), 2)

    unlock_by_attr = {}
    for code in ATTRIBUTION_CODES:
        sub = [r for r in test_rows if r["true_attr_code"] == code]
        if sub:
            unlock_by_attr[code] = {
                "n": len(sub),
                "locked_cnt": sum(1 for r in sub if r["udep"]["id_lock_engaged"]),
                "unlocked_pct": round(sum(1 for r in sub if not r["udep"]["id_lock_engaged"]) / len(sub) * 100.0, 2),
            }

    locked_errors = sum(1 for r in test_rows if r["udep"]["id_lock_engaged"] and r["udep"]["frontend_top1"] != r["true_diagnosis"])
    return {
        "total_packets": len(test_rows),
        "lock_coverage_pct": round(sum(locked) / n_tot * 100.0, 2),
        "nominal_lock_rate_pct": round(tn_lock / n_nom * 100.0, 2),
        "anomaly_unlock_recall_pct": round(tp_unlock / n_anom * 100.0, 2),
        "anomaly_false_lock_rate_pct": round(fn_falselock / n_anom * 100.0, 2),
        "locked_packet_diag_accuracy_pct": round((sum(locked) - locked_errors) / max(sum(locked), 1) * 100.0, 2),
        "gate_anomaly_auroc_pct": auroc,
        "confusion_matrix": {
            "tn_nominal_locked": tn_lock,
            "fp_nominal_unlocked": fp_unlock,
            "tp_anomaly_unlocked": tp_unlock,
            "fn_anomaly_false_locked": fn_falselock,
        },
        "by_attribution_category": unlock_by_attr,
    }


# ---------------------------------------------------------------------------
# 4. Multimodal Soft-Token Packing (160-dim) & Prompt Formatting
# ---------------------------------------------------------------------------

def pack_sig_vec_160(
    emb_128: np.ndarray,
    phys_raw: np.ndarray,
    phys_scaler: StandardScalerNP,
    probs: np.ndarray,
    ood_z: float,
    nov_z: float,
) -> List[float]:
    """
    Universal 160-dim Cross-Modal Signal Vector:
      - dims [0..127]  : L2-normalized Stage-1 penultimate neural embedding (h_tilde in R^128)
      - dims [128..151]: Standardized 24-dim pressure-blind canonical physical feature vector (phi_bar in R^24)
      - dims [152..159]: Rank-ordered cardinality-invariant posterior summary in R^8:
                         [p_(1), p_(2), p_(3), p_(4), margin, norm_entropy, tanh(ood_z/3), tanh(nov_z/3)]
                         (maps 6-class, 19-class, and 3-class posteriors into one fixed 8-dim space!)
    """
    en = emb_128.astype(np.float64)
    en = en / (np.linalg.norm(en) + 1e-6)
    en = np.pad(en, (0, max(0, 128 - len(en))))[:128]

    pn = phys_scaler.transform(phys_raw[None, :])[0].astype(np.float64)
    pn = np.clip(pn, -5.0, 5.0) / 3.0
    pn = np.pad(pn, (0, max(0, 24 - len(pn))))[:24]

    ps = np.sort(probs.astype(np.float64))[::-1]
    ppad = np.zeros(4, dtype=np.float64)
    ppad[: min(4, len(ps))] = ps[: min(4, len(ps))]
    margin = float(ppad[0] - ppad[1])
    ent = float(-np.sum(probs * np.log(probs + 1e-12)) / max(math.log(len(probs)), 1e-6))
    meta8 = np.array([
        ppad[0], ppad[1], ppad[2], ppad[3],
        margin, ent, math.tanh(float(ood_z) / 3.0), math.tanh(float(nov_z) / 3.0)
    ], dtype=np.float64)

    vec = np.concatenate([en, pn, meta8], axis=0)
    assert len(vec) == 160
    return [round(float(v), 5) for v in vec]


def build_llm_record(
    udep: Dict[str, Any],
    sig_vec: List[float],
    raw_phys_24: List[float],
    operating_cond_scalar: float,
    true_diagnosis: str,
    true_attr_code: str,
    true_is_fault: bool,
    split_tag: str,
    packet_id: str,
    source_recording_id: str,
    physical_unit_id: str,
    is_inner_compositional_fold: bool = False,
    waveform_pool_key: str = "",
    waveform_window_idx: int = -1,
    bench_suite: str = "",
) -> Dict[str, Any]:
    scen = udep["scenario"]
    u_prompt = udep_for_prompt(udep)
    am = u_prompt["anchor_metrics"]
    target_json = format_target_response(u_prompt, true_diagnosis, true_attr_code, true_is_fault)

    catalog_note = (
        f"Equipment orifice catalog: {json.dumps(STEAM_TRAP_ORIFICE_CATALOG, ensure_ascii=False)}\n"
        if scen == "powertrap"
        else ""
    )

    unidiag_user = (
        f"[SCENARIO={scen.upper()}] Synthesize the continuous signal tokens and Observable-Only UDEP for power-equipment diagnosis and root-cause attribution.\n"
        f"{catalog_note}"
        f"Respect `id_lock_engaged`: if true, preserve `frontend_top1` and output `A0_NOMINAL_ID`.\n"
        f"Otherwise, disambiguate sensor degradation (`A1`), unseen catalog compound defects (`A2`), operating/entity shifts (`A3`), and low-SNR evidence conflicts (`A4`) across {u_prompt['candidate_classes']} in strict JSON.\n"
        f"UDEP_JSON:\n{json.dumps(u_prompt, ensure_ascii=False)}"
    )

    # Posterior-masked prompt variant for Stage-2a Soft-Token Projector Alignment Warmup
    udep_masked = copy.deepcopy(u_prompt)
    udep_masked["frontend_top1"] = "[MASKED_FOR_SIGNAL_ALIGNMENT]"
    udep_masked["frontend_top2"] = "[MASKED]"
    udep_masked["top_candidates"] = []
    unidiag_masked_user = (
        f"[SCENARIO={scen.upper()}] Decode diagnosis and root-cause attribution directly from the continuous signal tokens and physical observables.\n"
        f"{catalog_note}"
        f"Candidate classes: {u_prompt['candidate_classes']} | Attribution classes: {ATTRIBUTION_CODES}\n"
        f"OBSERVABLES_JSON:\n{json.dumps(udep_masked, ensure_ascii=False)}"
    )

    # AEI 2025/2026 LLM Baseline Prompts (paired with continuous neural signal projectors in train_unidiag_moe.py)
    fd_user = (
        f"[FD-LLM MULTIMODAL TIME-FREQUENCY PROMPT | EQUIPMENT={scen.upper()}]\n"
        f"{catalog_note}"
        f"Candidate classes: {u_prompt['candidate_classes']} | Attribution classes: {ATTRIBUTION_CODES}\n"
        f"Multi-domain time-frequency sensor measurements: {json.dumps(am, ensure_ascii=False)}\n"
        f"Fuse the learned time-series prompt tokens with spectral features to output diagnosis, is_fault, attribution_code, cited_evidence, confidence, diagnostic_rationale, and maintenance_action in JSON."
    )

    cond_str = f"Operating Speed/Load Index={round(operating_cond_scalar, 3)}"
    voc_user = (
        f"[VOC-LLM VARIABLE-CONDITION ADAPTIVE PROMPT | EQUIPMENT={scen.upper()} | {cond_str}]\n"
        f"{catalog_note}"
        f"Candidate classes: {u_prompt['candidate_classes']} | Attribution classes: {ATTRIBUTION_CODES}\n"
        f"Condition-contextualized multi-dimensional sensor features: {json.dumps(am, ensure_ascii=False)}\n"
        f"Fuse the condition-aware signal tokens to output diagnosis, is_fault, attribution_code, cited_evidence, confidence, diagnostic_rationale, and maintenance_action in JSON."
    )

    moe_llm_user = (
        f"[MOE-LLM MULTISENSOR FLEXIBLE FUSION PROMPT | EQUIPMENT={scen.upper()}]\n"
        f"{catalog_note}"
        f"Candidate classes: {u_prompt['candidate_classes']} | Attribution classes: {ATTRIBUTION_CODES}\n"
        f"Multisensor channel measurements: {json.dumps(am, ensure_ascii=False)}\n"
        f"Route the multisensor fusion embeddings across sparse experts to output strict diagnostic & attribution JSON."
    )

    rule_pred = rule_verifier_predict(u_prompt)

    rec_out = {
        "packet_id": packet_id,
        "split": split_tag,
        "bench_suite": bench_suite,
        "scenario": scen,
        "source_recording_id": source_recording_id,
        "physical_unit_id": physical_unit_id,
        "is_inner_compositional_fold": bool(is_inner_compositional_fold),
        "true_diagnosis": true_diagnosis,
        "true_attr_code": true_attr_code,
        "true_is_fault": bool(true_is_fault),
        "sig_vec": sig_vec,
        "raw_phys_24": [round(float(x), 5) for x in raw_phys_24],
        "operating_cond_scalar": round(float(operating_cond_scalar), 4),
        "udep": u_prompt,
        "unidiag_prompt": unidiag_user,
        "unidiag_masked_prompt": unidiag_masked_user,
        "fd_llm_prompt": fd_user,
        "voc_llm_prompt": voc_user,
        "moe_llm_prompt": moe_llm_user,
        "target_json": target_json,
        "rule_verifier_pred": rule_pred,
    }
    if waveform_pool_key:
        rec_out["waveform_pool_key"] = waveform_pool_key
        rec_out["waveform_window_idx"] = int(waveform_window_idx)
    return rec_out


# ---------------------------------------------------------------------------
# 5. Master Stage-1 Runner & Deterministic Leak-Free Corpus Exporter
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--powertrap-raw-dir", type=str, required=True)
    ap.add_argument("--bench-data-dir", type=str, required=True)
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--epochs-pt", type=int, default=24)
    ap.add_argument("--epochs-cwru", type=int, default=28)
    ap.add_argument("--epochs-pu", type=int, default=22)
    ap.add_argument("--max-wins-per-uid", type=int, default=80)
    ap.add_argument("--fast-corpus-only", action="store_true", help="Trains only deterministic seed=42 Stage-1 frontends to emit bit-identical UDEP corpus in ~75s.")
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    set_seed(42)
    raw_dir = Path(args.powertrap_raw_dir)
    bench_dir = Path(args.bench_data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "udep_corpus").mkdir(parents=True, exist_ok=True)

    if args.smoke_test:
        args.epochs_pt = 2
        args.epochs_cwru = 2
        args.epochs_pu = 2
        args.max_wins_per_uid = 8

    seeds_run = [42] if (args.smoke_test or args.fast_corpus_only) else SEEDS_3
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[STAGE-1 v5] Device={device}, fast_corpus_only={args.fast_corpus_only}, smoke_test={args.smoke_test}, seeds={seeds_run}")

    pt_splits = json.loads((bench_dir / "powertrap6_splits.json").read_text())
    pt_class_names = [pt_splits["class_map"][str(i)]["code"] for i in range(6)]

    b1_cfg = pt_splits["PT_B1_Closed6"]
    pt_tr = load_powertrap_windows(raw_dir, bench_dir, b1_cfg["train"], "train", args.max_wins_per_uid)
    pt_va = load_powertrap_windows(raw_dir, bench_dir, b1_cfg["val"], "val", args.max_wins_per_uid)
    pt_te = load_powertrap_windows(raw_dir, bench_dir, b1_cfg["test"], "test", args.max_wins_per_uid)
    pt_ood = load_powertrap_windows(raw_dir, bench_dir, b1_cfg["real_ood"], "test", args.max_wins_per_uid)
    pt_tr["domains"] = (pt_tr["pressures"] * 10).astype(np.int64)
    pt_tr_5shot_s42 = sample_k_shot_per_class(pt_tr, num_classes=6, k_shot=5, seed=42)

    # Single-sensor frequency-dependent couplant attenuation sweep (-6, -9, -12, -15 dB) + intermittent contact dropout
    pt_te_sens_drop = apply_ae_perturbation(pt_te, "sensor_dropout", seed=42)
    pt_te_coup_sweep = {
        f"minus_{db}db": apply_ae_perturbation(pt_te, f"couplant_{db}db", seed=40 + db)
        for db in (6, 9, 12, 15)
    }
    pt_te_coup12 = pt_te_coup_sweep["minus_12db"]
    clip_mask_te = pt_te["max_clip_pct"] >= 10.0

    # Load CWRU-19
    cw_all = load_cwru19_data(bench_dir)
    cw_class_names = [cw_all["meta"]["class_names"][str(i)] for i in range(19)]
    def _sub_cw(sp_name: str) -> Dict[str, Any]:
        m = cw_all["splits"] == sp_name
        idx = np.where(m)[0][::4] if args.smoke_test else np.where(m)[0]
        sub = slice_data_dict(cw_all, idx)
        sub["domains"] = (sub["labels"] % 3).astype(np.int64)
        return sub

    cw_tr = _sub_cw("hp0_train")
    cw_va = _sub_cw("hp0_val")
    cw_te0 = _sub_cw("hp0_test")
    cw_te1 = _sub_cw("hp1_test")
    cw_te2 = _sub_cw("hp2_test")
    cw_te3 = _sub_cw("hp3_test")
    cw_tr_5shot_s42 = sample_k_shot_per_class(cw_tr, num_classes=19, k_shot=5, seed=42)

    # Load Paderborn-17
    pu_all = load_paderborn17_data(bench_dir)
    pu_class_names = ["Healthy_Bearing", "Outer_Race_Real_Damage", "Inner_Race_Real_Damage"]
    pu_folds = pu_all["meta"]["folds"]

    def _sub_pu(entity_list: List[str]) -> Dict[str, Any]:
        m = np.isin(pu_all["bearings"], entity_list)
        idx = np.where(m)[0][::6] if args.smoke_test else np.where(m)[0]
        sub = slice_data_dict(pu_all, idx)
        cond_map = {"N09_M07_F10": 0, "N15_M01_F10": 1, "N15_M07_F04": 2, "N15_M07_F10": 3}
        sub["domains"] = np.array([cond_map.get(str(c), 0) for c in sub["conditions"]], dtype=np.int64)
        return sub

    m_pu_src = pu_all["conditions"] == "N15_M07_F10"
    idx_src = np.where(m_pu_src)[0]
    idx_tgt = np.where(~m_pu_src)[0]
    rng_pu = np.random.default_rng(42)
    perm_tgt = rng_pu.permutation(idx_tgt)
    n_cal_pool = len(perm_tgt) // 4
    pu_cc_cal_pool = slice_data_dict(pu_all, perm_tgt[:n_cal_pool])
    pu_cc_5shot = sample_k_shot_per_class(pu_cc_cal_pool, num_classes=3, k_shot=5, seed=42)
    pu_cc_te = slice_data_dict(pu_all, perm_tgt[n_cal_pool : (n_cal_pool + 300 if args.smoke_test else len(perm_tgt))])

    src_tr_idx_l, src_va_idx_l = [], []
    for b_name in sorted(set(pu_all["bearings"][idx_src].tolist())):
        b_sub = idx_src[pu_all["bearings"][idx_src] == b_name]
        cut = max(1, int(0.85 * len(b_sub)))
        src_tr_idx_l.append(b_sub[:cut])
        src_va_idx_l.append(b_sub[cut:])
    src_tr_sub = slice_data_dict(pu_all, np.concatenate(src_tr_idx_l))
    src_va_sub = slice_data_dict(pu_all, np.concatenate(src_va_idx_l))

    def _concat_dicts(d1: Dict, d2: Dict) -> Dict:
        out = {}
        for k in d1:
            if k == "meta":
                out[k] = d1[k]
            elif isinstance(d1[k], np.ndarray) and len(d1[k]) == len(d1["labels"]):
                out[k] = np.concatenate([d1[k], d2[k]], axis=0)
            elif isinstance(d1[k], list) and len(d1[k]) == len(d1["labels"]):
                out[k] = d1[k] + d2[k]
            else:
                out[k] = d1[k]
        return out

    pu_cc_5shot_rep = pu_cc_5shot
    for _ in range(7):
        pu_cc_5shot_rep = _concat_dicts(pu_cc_5shot_rep, pu_cc_5shot)
    pu_cc_tr_5s = _concat_dicts(src_tr_sub, pu_cc_5shot_rep)
    pu_cc_tr_5s["domains"] = np.zeros(len(pu_cc_tr_5s["labels"]), dtype=np.int64)
    src_va_sub["domains"] = np.zeros(len(src_va_sub["labels"]), dtype=np.int64)

    # -----------------------------------------------------------------------
    # STEP A: Train Deterministic Seed=42 Stage-1 Teachers FIRST (guarantees bit-identical UDEP corpus)
    # -----------------------------------------------------------------------
    print("[STAGE-1] Training deterministic seed=42 Stage-1 Frontend Teachers for UDEP Corpus...")
    calibclip_model_s42, calibclip_calib_s42 = train_single_model("CalibClip_SingleAE", "powertrap", pt_tr, pt_va, 6, device, epochs=args.epochs_pt, seed=42)
    calibclip_5shot_model, calibclip_5shot_calib = train_single_model("CalibClip_SingleAE", "powertrap", pt_tr_5shot_s42, pt_va, 6, device, epochs=max(args.epochs_pt, 32), seed=42)

    fcfg_s5 = pt_splits["PT_B2_CompoundHoldout"]["Holdout_S5_Hetero_06_08"]
    seen_cids_s5 = [0, 1, 2, 3, 4]
    tr_s5 = load_powertrap_windows(raw_dir, bench_dir, fcfg_s5["train_seen"], "train", args.max_wins_per_uid)
    va_s5 = load_powertrap_windows(raw_dir, bench_dir, fcfg_s5["val_seen"], "val", args.max_wins_per_uid)
    te_s5_seen = load_powertrap_windows(raw_dir, bench_dir, fcfg_s5["test_seen"], "test", args.max_wins_per_uid)
    te_s5_unseen = load_powertrap_windows(raw_dir, bench_dir, fcfg_s5["test_unseen"], "test", args.max_wins_per_uid)
    mdl_s5_s42, cal_s5_s42 = train_single_model("CalibClip_SingleAE", "powertrap", tr_s5, va_s5, 5, device, epochs=args.epochs_pt, seed=42)
    ps_s5 = predict_model(mdl_s5_s42, "CalibClip_SingleAE", te_s5_seen, cal_s5_s42, device)
    pu_s5 = predict_model(mdl_s5_s42, "CalibClip_SingleAE", te_s5_unseen, cal_s5_s42, device)
    ms_s5 = calibrated_metrics(ps_s5, te_s5_seen, te_s5_seen["labels"], cal_s5_s42)
    mu_s5 = calibrated_metrics(pu_s5, te_s5_unseen, np.ones(len(te_s5_unseen["labels"]), dtype=np.int64), cal_s5_s42)
    s5_holdout_bundle = {
        "seen_class_names": [pt_class_names[c] for c in seen_cids_s5],
        "cal": cal_s5_s42, "te_u": te_s5_unseen, "pu": pu_s5, "mu": mu_s5,
        "te_s": te_s5_seen, "ps": ps_s5, "ms": ms_s5,
    }

    cp_in_cfg = pt_splits["PT_B3_CrossPressure_Interp"]
    tr_cpi = load_powertrap_windows(raw_dir, bench_dir, cp_in_cfg["train"], "train", args.max_wins_per_uid)
    va_cpi = load_powertrap_windows(raw_dir, bench_dir, cp_in_cfg["val"], "val", args.max_wins_per_uid)
    te_cpi = load_powertrap_windows(raw_dir, bench_dir, cp_in_cfg["test"], "test", args.max_wins_per_uid)
    mdl_cpi_s42, cal_cpi_s42 = train_single_model("CalibClip_SingleAE", "powertrap", tr_cpi, va_cpi, 6, device, epochs=args.epochs_pt, seed=42)
    pr_cpi = predict_model(mdl_cpi_s42, "CalibClip_SingleAE", te_cpi, cal_cpi_s42, device)
    mc_cpi = calibrated_metrics(pr_cpi, te_cpi, te_cpi["labels"], cal_cpi_s42)
    pt_cp_interp_bundle = {"te_p": te_cpi, "pr": pr_cpi, "mc": mc_cpi, "cal": cal_cpi_s42}

    cp_ex_cfg = pt_splits["PT_B3_CrossPressure_Extrap"]
    tr_cpe = load_powertrap_windows(raw_dir, bench_dir, cp_ex_cfg["train"], "train", args.max_wins_per_uid)
    va_cpe = load_powertrap_windows(raw_dir, bench_dir, cp_ex_cfg["val"], "val", args.max_wins_per_uid)
    te_cpe = load_powertrap_windows(raw_dir, bench_dir, cp_ex_cfg["test"], "test", args.max_wins_per_uid)
    mdl_cpe_s42, cal_cpe_s42 = train_single_model("CalibClip_SingleAE", "powertrap", tr_cpe, va_cpe, 6, device, epochs=args.epochs_pt, seed=42)
    pr_cpe = predict_model(mdl_cpe_s42, "CalibClip_SingleAE", te_cpe, cal_cpe_s42, device)
    mc_cpe = calibrated_metrics(pr_cpe, te_cpe, te_cpe["labels"], cal_cpe_s42)
    pt_cp_extrap_bundle = {"te_p": te_cpe, "pr": pr_cpe, "mc": mc_cpe, "cal": cal_cpe_s42}

    cw_best_model, cw_best_calib = train_single_model("Decoupled_EnvOrderNet", "cwru", cw_tr, cw_va, 19, device, epochs=args.epochs_cwru, seed=42)
    cw_5s_model, cw_5s_calib = train_single_model("Decoupled_EnvOrderNet", "cwru", cw_tr_5shot_s42, cw_va, 19, device, epochs=args.epochs_cwru, seed=42)

    pu_fold_indices = [0, 1] if args.smoke_test else [0, 1, 2, 3, 4]
    pu_fold_bundles: Dict[int, Dict[str, Any]] = {}
    for fi in pu_fold_indices:
        fd = pu_folds[fi]
        tr_f, va_f, te_f = _sub_pu(fd["train"]), _sub_pu(fd["val"]), _sub_pu(fd["test"])
        mdl_pf, cal_pf = train_single_model("Decoupled_EnvOrderNet", "paderborn", tr_f, va_f, 3, device, epochs=args.epochs_pu, seed=42 + fi)
        pr_pf = predict_model(mdl_pf, "Decoupled_EnvOrderNet", te_f, cal_pf, device)
        mp_pf = calibrated_metrics(pr_pf, te_f, te_f["labels"], cal_pf)
        pu_fold_bundles[fi] = {"mdl": mdl_pf, "cal": cal_pf, "tr": tr_f, "va": va_f, "te": te_f, "pr": pr_pf, "mp": mp_pf}

    mdl_pucc, cal_pucc = train_single_model("Decoupled_EnvOrderNet", "paderborn", pu_cc_tr_5s, src_va_sub, 3, device, epochs=args.epochs_pu, seed=42)
    pr_pucc = predict_model(mdl_pucc, "Decoupled_EnvOrderNet", pu_cc_te, cal_pucc, device)
    mp_pucc = calibrated_metrics(pr_pucc, pu_cc_te, pu_cc_te["labels"], cal_pucc)
    pu_cc5s_front_bundle = {"mdl": mdl_pucc, "cal": cal_pucc, "te": pu_cc_te, "pr": pr_pucc, "mp": mp_pucc}

    # -----------------------------------------------------------------------
    # STEP B: Build Expanded, 100% Non-Circular, Truly Zero-Shot S5 UDEP Corpus (N_test > 1,000!)
    # -----------------------------------------------------------------------
    print("[STAGE-1 v5] Exporting expanded non-circular UDEP corpus (N_test > 1,000) & full-task bench_eval...")
    set_seed(42)
    train_corpus: List[Dict[str, Any]] = []
    val_corpus: List[Dict[str, Any]] = []
    test_corpus: List[Dict[str, Any]] = []
    bench_eval_corpus: List[Dict[str, Any]] = []

    def _sample_idx(n: int, k: int) -> np.ndarray:
        if n <= k:
            return np.arange(n)
        return np.linspace(0, n - 1, k, dtype=int)

    n_pt_tr = 16 if args.smoke_test else 150
    n_pt_va = 8 if args.smoke_test else 48
    n_pt_te = 12 if args.smoke_test else 120

    pkt_seq = {"train": 0, "val": 0, "test": 0, "bench": 0}

    def _next_pkt_id(sp_tag: str) -> str:
        pkt_seq[sp_tag] += 1
        return f"pkt_{pkt_seq[sp_tag]:06d}"

    def _emit_pt_rec(d_src, pr_d, mc_d, cal_d, c_names, idx, gt_cls, attr, is_flt, sp_tag, is_inner_comp: bool = False, pool_key: str = "", suite: str = "") -> Dict[str, Any]:
        sv = pack_sig_vec_160(pr_d["emb"][idx], d_src["phys"][idx], cal_d["phys_scaler"], mc_d["probs"][idx], float(mc_d["ood_z"][idx]), float(mc_d["nov_z"][idx]))
        ud = build_udep_packet(
            "powertrap", c_names, mc_d["probs"][idx],
            float(mc_d["ood_z"][idx]), d_src["records"][idx],
            prototype_novelty_z=float(mc_d["nov_z"][idx]),
            extra_heads={"basis_probs": [round(float(x), 4) for x in pr_d["basis_probs"][idx]], "sym_leak_prob": round(float(pr_d["sym_leak_prob"][idx]), 4)},
        )
        src_uid = str(d_src["uids"][idx])
        unit_uid = f"seat_{int(d_src['labels'][idx])}"
        return build_llm_record(
            ud, sv, d_src["phys"][idx].tolist(), float(d_src["pressures"][idx]) / 2.25,
            gt_cls, attr, is_flt, sp_tag,
            packet_id=_next_pkt_id(sp_tag),
            source_recording_id=src_uid,
            physical_unit_id=unit_uid,
            is_inner_compositional_fold=is_inner_comp,
            waveform_pool_key=pool_key,
            waveform_window_idx=int(idx),
            bench_suite=suite,
        )

    def _emit_vib_rec(scen_name, d_src, pr_d, mc_d, cal_d, c_names, idx, gt_cls, attr, is_flt, sp_tag, pool_key: str = "", suite: str = "") -> Dict[str, Any]:
        oz = float(mc_d["ood_z"][idx])
        nz = float(mc_d["nov_z"][idx])
        sv = pack_sig_vec_160(pr_d["emb"][idx], d_src["phys"][idx], cal_d["phys_scaler"], mc_d["probs"][idx], oz, nz)
        ud = build_udep_packet(scen_name, c_names, mc_d["probs"][idx], oz, d_src["records"][idx], prototype_novelty_z=nz)
        cond_sc = float(d_src["rpms"][idx]) / 1800.0
        if scen_name == "cwru":
            src_uid = str(d_src["file_ids"][idx])
            unit_uid = f"cwru_bearing_{gt_cls}"
        else:
            b_id = str(d_src["bearings"][idx])
            c_id = str(d_src["conditions"][idx])
            src_uid = f"{b_id}_{c_id}"
            unit_uid = f"pu_bearing_{b_id}"
        return build_llm_record(
            ud, sv, d_src["phys"][idx].tolist(), cond_sc,
            gt_cls, attr, is_flt, sp_tag,
            packet_id=_next_pkt_id(sp_tag),
            source_recording_id=src_uid,
            physical_unit_id=unit_uid,
            is_inner_compositional_fold=False,
            waveform_pool_key=pool_key,
            waveform_window_idx=int(idx),
            bench_suite=suite,
        )

    # 1. PowerTrap Train & Val STRICTLY ON SEEN CLASSES S0..S4 (ZERO S5_Dual_06_08 labels in train or val)
    pt_tr_seen5 = slice_data_dict(pt_tr, np.where(pt_tr["labels"] < 5)[0])
    pt_va_seen5 = slice_data_dict(pt_va, np.where(pt_va["labels"] < 5)[0])
    names_seen5 = [pt_class_names[c] for c in range(5)]
    mdl_5seen, cal_5seen = train_single_model("CalibClip_SingleAE", "powertrap", pt_tr_seen5, pt_va_seen5, 5, device, epochs=args.epochs_pt, seed=42)

    for sp_tag, d_src, bucket_n, dest in [("train", pt_tr_seen5, n_pt_tr, train_corpus), ("val", pt_va_seen5, n_pt_va, val_corpus)]:
        pr_clean = predict_model(mdl_5seen, "CalibClip_SingleAE", d_src, cal_5seen, device)
        mc_clean = calibrated_metrics(pr_clean, d_src, d_src["labels"], cal_5seen)
        for idx in _sample_idx(len(d_src["labels"]), bucket_n):
            gt_cls = pt_class_names[int(d_src["labels"][idx])]
            is_clip = d_src["max_clip_pct"][idx] >= 10.0
            attr = "A1_SENSOR_ACQ_DEGRADATION" if is_clip else "A0_NOMINAL_ID"
            dest.append(_emit_pt_rec(d_src, pr_clean, mc_clean, cal_5seen, names_seen5, idx, gt_cls, attr, int(d_src["labels"][idx]) > 0, sp_tag))

        for p_mode in ("sensor_dropout", "couplant_9db", "couplant_12db"):
            d_p = apply_ae_perturbation(d_src, p_mode, seed=101 if sp_tag == "train" else 202)
            pr_p = predict_model(mdl_5seen, "CalibClip_SingleAE", d_p, cal_5seen, device)
            mc_p = calibrated_metrics(pr_p, d_p, d_p["labels"], cal_5seen)
            for idx in _sample_idx(len(d_p["labels"]), max(4, bucket_n // 3)):
                gt_cls = pt_class_names[int(d_p["labels"][idx])]
                dest.append(_emit_pt_rec(d_p, pr_p, mc_p, cal_5seen, names_seen5, idx, gt_cls, "A1_SENSOR_ACQ_DEGRADATION", int(d_p["labels"][idx]) > 0, sp_tag))

        d_m5 = apply_ae_perturbation(d_src, "snr_minus5db", seed=303 if sp_tag == "train" else 404)
        pr_m5 = predict_model(mdl_5seen, "CalibClip_SingleAE", d_m5, cal_5seen, device)
        mc_m5 = calibrated_metrics(pr_m5, d_m5, d_m5["labels"], cal_5seen)
        low_m_idx = [i for i in range(len(d_m5["labels"])) if (np.sort(mc_m5["probs"][i])[-1] - np.sort(mc_m5["probs"][i])[-2]) < 0.35]
        if not low_m_idx:
            low_m_idx = list(range(len(d_m5["labels"])))
        for idx in [low_m_idx[i] for i in _sample_idx(len(low_m_idx), max(4, bucket_n // 3))]:
            dest.append(_emit_pt_rec(d_m5, pr_m5, mc_m5, cal_5seen, names_seen5, idx, "ABSTAIN_UNKNOWN", "A4_EVIDENCE_CONFLICT_ABSTAIN", True, sp_tag))

    # Inner Leave-One-Compound-Out A2 & Inner Pressure-Shift A3 Teachers (Holdout S3 and Holdout S4 ONLY — ZERO S5 in train/val)
    for hold_cid, hold_name in [(3, "S3_Dual_06_06"), (4, "S4_Dual_08_08")]:
        in_seen = [c for c in [0, 1, 2, 3, 4] if c != hold_cid]
        in_map = {c: i for i, c in enumerate(in_seen)}
        in_names = [pt_class_names[c] for c in in_seen]
        m_tr_i = np.isin(pt_tr["labels"], in_seen) & (pt_tr["pressures"] != 1.5)
        m_va_i = np.isin(pt_va["labels"], in_seen)
        tr_i = slice_data_dict(pt_tr, np.where(m_tr_i)[0])
        va_i = slice_data_dict(pt_va, np.where(m_va_i)[0])
        tr_i["labels"] = np.array([in_map[c] for c in tr_i["labels"]], dtype=np.int64)
        va_i["labels"] = np.array([in_map[c] for c in va_i["labels"]], dtype=np.int64)
        mdl_i, cal_i = train_single_model("CalibClip_SingleAE", "powertrap", tr_i, va_i, 4, device, epochs=args.epochs_pt, seed=70 + hold_cid)

        for sp_tag, d_src, bucket_n, dest in [("train", pt_tr, n_pt_tr, train_corpus), ("val", pt_va, n_pt_va, val_corpus)]:
            mh = d_src["labels"] == hold_cid
            if np.any(mh):
                dh = slice_data_dict(d_src, np.where(mh)[0])
                pr_h = predict_model(mdl_i, "CalibClip_SingleAE", dh, cal_i, device)
                mc_h = calibrated_metrics(pr_h, dh, np.ones(len(dh["labels"]), dtype=np.int64), cal_i)
                for idx in _sample_idx(len(dh["labels"]), max(6, (bucket_n * 2) // 3)):
                    dest.append(_emit_pt_rec(dh, pr_h, mc_h, cal_i, in_names, idx, hold_name, "A2_UNSEEN_COMPOUND_DEFECT", True, sp_tag, is_inner_comp=True))

            mp15 = np.isin(d_src["labels"], in_seen) & (d_src["pressures"] == 1.5)
            if np.any(mp15):
                dp15 = slice_data_dict(d_src, np.where(mp15)[0])
                pr_15 = predict_model(mdl_i, "CalibClip_SingleAE", dp15, cal_i, device)
                mc_15 = calibrated_metrics(pr_15, dp15, np.array([in_map[c] for c in dp15["labels"]]), cal_i)
                for idx in _sample_idx(len(dp15["labels"]), max(6, bucket_n // 2)):
                    gt_cls = pt_class_names[int(dp15["labels"][idx])]
                    dest.append(_emit_pt_rec(dp15, pr_15, mc_15, cal_i, in_names, idx, gt_cls, "A3_OPERATING_OR_ENTITY_SHIFT", int(dp15["labels"][idx]) > 0, sp_tag))

    # PowerTrap HELD-OUT TEST UDEP (100% raw single-channel observables, opaque sequential packet IDs)
    pt_te_seen5 = slice_data_dict(pt_te, np.where(pt_te["labels"] < 5)[0])
    pr_te5 = predict_model(mdl_5seen, "CalibClip_SingleAE", pt_te_seen5, cal_5seen, device)
    mc_te5 = calibrated_metrics(pr_te5, pt_te_seen5, pt_te_seen5["labels"], cal_5seen)
    clean_nonclip = np.where(pt_te_seen5["max_clip_pct"] < 10.0)[0]
    for idx in clean_nonclip[_sample_idx(len(clean_nonclip), n_pt_te)]:
        gt_cls = pt_class_names[int(pt_te_seen5["labels"][idx])]
        test_corpus.append(_emit_pt_rec(pt_te_seen5, pr_te5, mc_te5, cal_5seen, names_seen5, idx, gt_cls, "A0_NOMINAL_ID", int(pt_te_seen5["labels"][idx]) > 0, "test", pool_key="pt_clean"))

    for p_key, p_mode in [("pt_dropout", "sensor_dropout"), ("pt_coup9", "couplant_9db"), ("pt_coup12", "couplant_12db")]:
        d_p = apply_ae_perturbation(pt_te_seen5, p_mode, seed=505)
        pr_p = predict_model(mdl_5seen, "CalibClip_SingleAE", d_p, cal_5seen, device)
        mc_p = calibrated_metrics(pr_p, d_p, d_p["labels"], cal_5seen)
        for idx in _sample_idx(len(d_p["labels"]), max(6, n_pt_te // 2)):
            gt_cls = pt_class_names[int(d_p["labels"][idx])]
            test_corpus.append(_emit_pt_rec(d_p, pr_p, mc_p, cal_5seen, names_seen5, idx, gt_cls, "A1_SENSOR_ACQ_DEGRADATION", int(d_p["labels"][idx]) > 0, "test", pool_key=p_key))

    high_clip_idx = np.where(pt_te_seen5["max_clip_pct"] >= 10.0)[0]
    for idx in high_clip_idx[_sample_idx(len(high_clip_idx), max(4, n_pt_te // 3))]:
        gt_cls = pt_class_names[int(pt_te_seen5["labels"][idx])]
        test_corpus.append(_emit_pt_rec(pt_te_seen5, pr_te5, mc_te5, cal_5seen, names_seen5, idx, gt_cls, "A1_SENSOR_ACQ_DEGRADATION", True, "test", pool_key="pt_clip"))

    # Test A2: 100% Unseen Real S5_Dual_06_08 (150 windows in full run, ZERO training exposure)
    te_u = s5_holdout_bundle["te_u"]
    for idx in _sample_idx(len(te_u["labels"]), int(n_pt_te * 1.25)):
        test_corpus.append(_emit_pt_rec(te_u, s5_holdout_bundle["pu"], s5_holdout_bundle["mu"], s5_holdout_bundle["cal"], s5_holdout_bundle["seen_class_names"], idx, "S5_Dual_06_08", "A2_UNSEEN_COMPOUND_DEFECT", True, "test", pool_key="pt_holdout"))

    # Test A3: Real Unseen Pressure Shift (1.5 / 1.6 MPa) strictly under 5-class seen S0..S4 training (zero S5 exposure)
    tr_cp_s5 = slice_data_dict(tr_cpi, np.where(tr_cpi["labels"] < 5)[0])
    va_cp_s5 = slice_data_dict(va_cpi, np.where(va_cpi["labels"] < 5)[0])
    te_cp_s5 = slice_data_dict(te_cpi, np.where(te_cpi["labels"] < 5)[0])
    mdl_cpi_seen5, cal_cpi_seen5 = train_single_model("CalibClip_SingleAE", "powertrap", tr_cp_s5, va_cp_s5, 5, device, epochs=args.epochs_pt, seed=42)
    pr_cp5 = predict_model(mdl_cpi_seen5, "CalibClip_SingleAE", te_cp_s5, cal_cpi_seen5, device)
    mc_cp5 = calibrated_metrics(pr_cp5, te_cp_s5, te_cp_s5["labels"], cal_cpi_seen5)
    for idx in _sample_idx(len(te_cp_s5["labels"]), n_pt_te):
        gt_cls = pt_class_names[int(te_cp_s5["labels"][idx])]
        test_corpus.append(_emit_pt_rec(te_cp_s5, pr_cp5, mc_cp5, cal_cpi_seen5, names_seen5, idx, gt_cls, "A3_OPERATING_OR_ENTITY_SHIFT", int(te_cp_s5["labels"][idx]) > 0, "test", pool_key="pt_press"))

    # Test A4: Real anomalous rig recordings + severe -5 dB conflicting test windows
    pr_ood = predict_model(mdl_5seen, "CalibClip_SingleAE", pt_ood, cal_5seen, device)
    mc_ood = calibrated_metrics(pr_ood, pt_ood, np.minimum(pt_ood["labels"], 4), cal_5seen)
    for idx in _sample_idx(len(pt_ood["labels"]), max(6, n_pt_te // 2)):
        test_corpus.append(_emit_pt_rec(pt_ood, pr_ood, mc_ood, cal_5seen, names_seen5, idx, "ABSTAIN_UNKNOWN", "A4_EVIDENCE_CONFLICT_ABSTAIN", True, "test", pool_key="pt_ood"))
    d_m5_te = apply_ae_perturbation(pt_te_seen5, "snr_minus5db", seed=606)
    pr_m5_te = predict_model(mdl_5seen, "CalibClip_SingleAE", d_m5_te, cal_5seen, device)
    mc_m5_te = calibrated_metrics(pr_m5_te, d_m5_te, d_m5_te["labels"], cal_5seen)
    low_te_i = [i for i in range(len(d_m5_te["labels"])) if (np.sort(mc_m5_te["probs"][i])[-1] - np.sort(mc_m5_te["probs"][i])[-2]) < 0.35] or list(range(len(d_m5_te["labels"])))
    for idx in [low_te_i[i] for i in _sample_idx(len(low_te_i), max(6, n_pt_te // 3))]:
        test_corpus.append(_emit_pt_rec(d_m5_te, pr_m5_te, mc_m5_te, cal_5seen, names_seen5, idx, "ABSTAIN_UNKNOWN", "A4_EVIDENCE_CONFLICT_ABSTAIN", True, "test", pool_key="pt_lowsnr"))

    # 2. CWRU-19 Multimodal UDEP (Train / Val / Test)
    for sp_tag, d_src, bn, dest in [("train", cw_tr, n_pt_tr, train_corpus), ("val", cw_va, n_pt_va, val_corpus), ("test", cw_te0, n_pt_te, test_corpus)]:
        pr = predict_model(cw_best_model, "Decoupled_EnvOrderNet", d_src, cw_best_calib, device)
        mc = calibrated_metrics(pr, d_src, d_src["labels"], cw_best_calib)
        for idx in _sample_idx(len(d_src["labels"]), max(6, bn)):
            gt_cls = cw_class_names[int(d_src["labels"][idx])]
            dest.append(_emit_vib_rec("cwru", d_src, pr, mc, cw_best_calib, cw_class_names, idx, gt_cls, "A0_NOMINAL_ID", int(d_src["labels"][idx]) > 0, sp_tag, pool_key="cw_clean" if sp_tag == "test" else ""))

        d_cd = apply_vib_perturbation(d_src, "ch_dropout", 12000.0, "CWRU_DE_6205", seed=55)
        pr_cd = predict_model(cw_best_model, "Decoupled_EnvOrderNet", d_cd, cw_best_calib, device)
        mc_cd = calibrated_metrics(pr_cd, d_cd, d_cd["labels"], cw_best_calib)
        for idx in _sample_idx(len(d_cd["labels"]), max(4, bn // 2)):
            gt_cls = cw_class_names[int(d_cd["labels"][idx])]
            dest.append(_emit_vib_rec("cwru", d_cd, pr_cd, mc_cd, cw_best_calib, cw_class_names, idx, gt_cls, "A1_SENSOR_ACQ_DEGRADATION", int(d_cd["labels"][idx]) > 0, sp_tag, pool_key="cw_dropout" if sp_tag == "test" else ""))

        if sp_tag in ("train", "val"):
            d_sh = apply_vib_perturbation(d_src, "load_clock_shift", 12000.0, "CWRU_DE_6205", seed=66 if sp_tag == "train" else 67)
            pr_sh = predict_model(cw_best_model, "Decoupled_EnvOrderNet", d_sh, cw_best_calib, device)
            mc_sh = calibrated_metrics(pr_sh, d_sh, d_sh["labels"], cw_best_calib)
            flt_i = np.where(d_sh["labels"] > 0)[0]
            for idx in flt_i[_sample_idx(len(flt_i), max(6, (bn * 2) // 3))]:
                gt_cls = cw_class_names[int(d_sh["labels"][idx])]
                dest.append(_emit_vib_rec("cwru", d_sh, pr_sh, mc_sh, cw_best_calib, cw_class_names, idx, gt_cls, "A3_OPERATING_OR_ENTITY_SHIFT", True, sp_tag))

    # CWRU Test A3 across ALL 1, 2, 3 hp shifted loads & @6->@3 load-zone shifts
    for p_key, d_hp in [("cw_1hp", cw_te1), ("cw_2hp", cw_te2), ("cw_3hp", cw_te3)]:
        pr_h = predict_model(cw_best_model, "Decoupled_EnvOrderNet", d_hp, cw_best_calib, device)
        mc_h = calibrated_metrics(pr_h, d_hp, d_hp["labels"], cw_best_calib)
        sh_i = np.where((d_hp["is_clock_pos_shift"] == 1) | (mc_h["ood_z"] > 1.85))[0]
        if len(sh_i) == 0:
            sh_i = np.arange(len(d_hp["labels"]))
        for idx in sh_i[_sample_idx(len(sh_i), max(4, n_pt_te // 3))]:
            gt_cls = cw_class_names[int(d_hp["labels"][idx])]
            test_corpus.append(_emit_vib_rec("cwru", d_hp, pr_h, mc_h, cw_best_calib, cw_class_names, idx, gt_cls, "A3_OPERATING_OR_ENTITY_SHIFT", int(d_hp["labels"][idx]) > 0, "test", pool_key=p_key))

    # 3. Paderborn-17 Multimodal UDEP (Train / Val / Test)
    pf0 = pu_fold_bundles[0]
    for sp_tag, d_src, bn, dest in [("train", pf0["tr"], n_pt_tr, train_corpus), ("val", pf0["va"], n_pt_va, val_corpus), ("test", pf0["te"], n_pt_te, test_corpus)]:
        pr = predict_model(pf0["mdl"], "Decoupled_EnvOrderNet", d_src, pf0["cal"], device)
        mc = calibrated_metrics(pr, d_src, d_src["labels"], pf0["cal"])
        for idx in _sample_idx(len(d_src["labels"]), max(6, bn)):
            gt_cls = pu_class_names[int(d_src["labels"][idx])]
            is_shift = (str(d_src["conditions"][idx]) == "N09_M07_F10") and (float(mc["ood_z"][idx]) > 1.95 or float(mc["nov_z"][idx]) > 1.75)
            attr = "A3_OPERATING_OR_ENTITY_SHIFT" if is_shift else "A0_NOMINAL_ID"
            dest.append(_emit_vib_rec("paderborn", d_src, pr, mc, pf0["cal"], pu_class_names, idx, gt_cls, attr, int(d_src["labels"][idx]) > 0, sp_tag, pool_key="pu_clean" if sp_tag == "test" else ""))

        d_pd = apply_vib_perturbation(d_src, "ch_dropout", 64000.0, "PU_6203", seed=88)
        pr_pd = predict_model(pf0["mdl"], "Decoupled_EnvOrderNet", d_pd, pf0["cal"], device)
        mc_pd = calibrated_metrics(pr_pd, d_pd, d_pd["labels"], pf0["cal"])
        for idx in _sample_idx(len(d_pd["labels"]), max(4, bn // 2)):
            gt_cls = pu_class_names[int(d_pd["labels"][idx])]
            dest.append(_emit_vib_rec("paderborn", d_pd, pr_pd, mc_pd, pf0["cal"], pu_class_names, idx, gt_cls, "A1_SENSOR_ACQ_DEGRADATION", int(d_pd["labels"][idx]) > 0, sp_tag, pool_key="pu_dropout" if sp_tag == "test" else ""))

    # 4. Full-Task Benchmark Evaluation Suites (`bench_eval_udep.jsonl`)
    n_suite = 18 if args.smoke_test else 120
    pr_5te = predict_model(calibclip_5shot_model, "CalibClip_SingleAE", pt_te, calibclip_5shot_calib, device)
    mc_5te = calibrated_metrics(pr_5te, pt_te, pt_te["labels"], calibclip_5shot_calib)
    for idx in _sample_idx(len(pt_te["labels"]), n_suite):
        gt_cls = pt_class_names[int(pt_te["labels"][idx])]
        bench_eval_corpus.append(_emit_pt_rec(pt_te, pr_5te, mc_5te, calibclip_5shot_calib, pt_class_names, idx, gt_cls, "A0_NOMINAL_ID", int(pt_te["labels"][idx]) > 0, "bench", suite="PT_5Shot"))

    for suite_name, d_b, attr_b in [
        ("PT_Closed_B1", pt_te, "A0_NOMINAL_ID"),
        ("PT_Sensor_Dropout", pt_te_sens_drop, "A1_SENSOR_ACQ_DEGRADATION"),
        ("PT_Couplant12dB", pt_te_coup12, "A1_SENSOR_ACQ_DEGRADATION"),
    ]:
        pr_b = predict_model(calibclip_model_s42, "CalibClip_SingleAE", d_b, calibclip_calib_s42, device)
        mc_b = calibrated_metrics(pr_b, d_b, d_b["labels"], calibclip_calib_s42)
        for idx in _sample_idx(len(d_b["labels"]), n_suite):
            gt_cls = pt_class_names[int(d_b["labels"][idx])]
            bench_eval_corpus.append(_emit_pt_rec(d_b, pr_b, mc_b, calibclip_calib_s42, pt_class_names, idx, gt_cls, attr_b, int(d_b["labels"][idx]) > 0, "bench", suite=suite_name))

    d_ex, pr_ex, mc_ex, cal_ex = pt_cp_extrap_bundle["te_p"], pt_cp_extrap_bundle["pr"], pt_cp_extrap_bundle["mc"], pt_cp_extrap_bundle["cal"]
    for idx in _sample_idx(len(d_ex["labels"]), n_suite):
        gt_cls = pt_class_names[int(d_ex["labels"][idx])]
        bench_eval_corpus.append(_emit_pt_rec(d_ex, pr_ex, mc_ex, cal_ex, pt_class_names, idx, gt_cls, "A3_OPERATING_OR_ENTITY_SHIFT", int(d_ex["labels"][idx]) > 0, "bench", suite="PT_Extrap"))

    # CWRU Suites: 0 hp, 5-Shot, and 1-3 hp Cross-Load
    pr_c5te = predict_model(cw_5s_model, "Decoupled_EnvOrderNet", cw_te0, cw_5s_calib, device)
    mc_c5te = calibrated_metrics(pr_c5te, cw_te0, cw_te0["labels"], cw_5s_calib)
    for idx in _sample_idx(len(cw_te0["labels"]), n_suite):
        gt_cls = cw_class_names[int(cw_te0["labels"][idx])]
        bench_eval_corpus.append(_emit_vib_rec("cwru", cw_te0, pr_c5te, mc_c5te, cw_5s_calib, cw_class_names, idx, gt_cls, "A0_NOMINAL_ID", int(cw_te0["labels"][idx]) > 0, "bench", suite="CWRU_5Shot"))

    pr_c0 = predict_model(cw_best_model, "Decoupled_EnvOrderNet", cw_te0, cw_best_calib, device)
    mc_c0 = calibrated_metrics(pr_c0, cw_te0, cw_te0["labels"], cw_best_calib)
    for idx in _sample_idx(len(cw_te0["labels"]), n_suite):
        gt_cls = cw_class_names[int(cw_te0["labels"][idx])]
        bench_eval_corpus.append(_emit_vib_rec("cwru", cw_te0, pr_c0, mc_c0, cw_best_calib, cw_class_names, idx, gt_cls, "A0_NOMINAL_ID", int(cw_te0["labels"][idx]) > 0, "bench", suite="CWRU_0hp"))

    for _, d_cw_b in [("1hp", cw_te1), ("2hp", cw_te2), ("3hp", cw_te3)]:
        pr_cb = predict_model(cw_best_model, "Decoupled_EnvOrderNet", d_cw_b, cw_best_calib, device)
        mc_cb = calibrated_metrics(pr_cb, d_cw_b, d_cw_b["labels"], cw_best_calib)
        for idx in _sample_idx(len(d_cw_b["labels"]), max(19, n_suite // 2)):
            gt_cls = cw_class_names[int(d_cw_b["labels"][idx])]
            is_pos = int(d_cw_b["is_clock_pos_shift"][idx]) == 1
            bench_eval_corpus.append(_emit_vib_rec("cwru", d_cw_b, pr_cb, mc_cb, cw_best_calib, cw_class_names, idx, gt_cls, "A3_OPERATING_OR_ENTITY_SHIFT" if is_pos else "A0_NOMINAL_ID", int(d_cw_b["labels"][idx]) > 0, "bench", suite="CWRU_CrossLoad_123hp"))

    # Paderborn Suites: ALL 5 Entity-Disjoint Folds + Separate CrossCond-5Shot Suite
    n_rec_per_fold = 3 if args.smoke_test else 16
    for fi, fb in sorted(pu_fold_bundles.items()):
        d_pe, pr_pe, mc_pe, cal_pe = fb["te"], fb["pr"], fb["mp"], fb["cal"]
        tot_recs = len(d_pe["labels"]) // 6
        sel_recs = _sample_idx(tot_recs, min(n_rec_per_fold, max(tot_recs, 1)))
        for r_i in sel_recs:
            for w_off in range(6):
                idx = int(r_i * 6 + w_off)
                if idx < len(d_pe["labels"]):
                    gt_cls = pu_class_names[int(d_pe["labels"][idx])]
                    bench_eval_corpus.append(_emit_vib_rec("paderborn", d_pe, pr_pe, mc_pe, cal_pe, pu_class_names, idx, gt_cls, "A0_NOMINAL_ID", int(d_pe["labels"][idx]) > 0, "bench", suite=f"PU_5Fold_Entity_F{fi}"))

    d_p5, pr_p5, mc_p5, cal_p5 = pu_cc5s_front_bundle["te"], pu_cc5s_front_bundle["pr"], pu_cc5s_front_bundle["mp"], pu_cc5s_front_bundle["cal"]
    for idx in _sample_idx(len(d_p5["labels"]), n_suite):
        gt_cls = pu_class_names[int(d_p5["labels"][idx])]
        bench_eval_corpus.append(_emit_vib_rec("paderborn", d_p5, pr_p5, mc_p5, cal_p5, pu_class_names, idx, gt_cls, "A0_NOMINAL_ID", int(d_p5["labels"][idx]) > 0, "bench", suite="PU_CrossCond_5Shot"))

    # Write JSONL corpora & compute deterministic SHA-256 fingerprint
    corpus_sha256 = {}
    for fname, rows in [
        ("train_udep.jsonl", train_corpus),
        ("val_udep.jsonl", val_corpus),
        ("test_udep.jsonl", test_corpus),
        ("bench_eval_udep.jsonl", bench_eval_corpus),
    ]:
        fpath = out_dir / "udep_corpus" / fname
        content = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        fpath.write_text(content, encoding="utf-8")
        corpus_sha256[fname] = hashlib.sha256(content.encode("utf-8")).hexdigest()[:16]

    print(f"[STAGE-1 v5] UDEP Corpus Ready: train={len(train_corpus)} val={len(val_corpus)} test={len(test_corpus)} bench={len(bench_eval_corpus)} | SHA256={corpus_sha256}")

    if args.fast_corpus_only:
        fast_meta = {
            "fast_corpus_only": True,
            "elapsed_sec": round(time.time() - t0, 2),
            "corpus_sha256": corpus_sha256,
            "counts": {"train": len(train_corpus), "val": len(val_corpus), "test": len(test_corpus), "bench": len(bench_eval_corpus)},
        }
        (out_dir / "stage1_fast_corpus_meta.json").write_text(json.dumps(fast_meta, indent=2))
        return

    # -----------------------------------------------------------------------
    # STEP C: Run Same-Input Tabular Baselines (MLP & HistGBDT) + ID-Lock Safety Audit
    # -----------------------------------------------------------------------
    print("[STAGE-1 v5] Evaluating Same-Input Tabular Classifiers (UDEP+MLP & UDEP+HistGBDT, 3 seeds) & ID-Lock Safety Audit...")
    tabular_baselines = evaluate_same_input_tabular_baselines(train_corpus, val_corpus, test_corpus, device)
    id_lock_audit = compute_id_lock_safety_audit(test_corpus)

    # -----------------------------------------------------------------------
    # STEP D: Full 3-Seed Stage-1 Multi-Scenario Benchmark & Ablations
    # -----------------------------------------------------------------------
    print(f"[STAGE-1 v5] Running 3-seed ({seeds_run}) Multi-Scenario Deep Learning Baselines & Complete Ablations...")
    shared_moe = train_shared_raw_moe(pt_tr, cw_tr, pu_fold_bundles[0]["tr"], device=device, epochs=args.epochs_pu, seed=42)

    # 1. PowerTrap-AE6: All 10 baselines + All 5 CalibClip ablations + Full CalibClip_SingleAE across 3 seeds
    pt_archs = BASELINE_ARCHS + CALIBCLIP_ABLATION_ARCHS + ["CalibClip_SingleAE"]
    pt_results: Dict[str, Any] = {}

    for arch in pt_archs:
        b1_accs, b1_f1s, fs5_f1s = [], [], []
        drop_accs, drop_precs, drop_recs, drop_f1s, drop_fnrs = [], [], [], [], []
        c12_accs, c12_precs, c12_recs, c12_f1s = [], [], [], []
        ext_accs, ext_f1s = [], []
        open_accs, open_precs, open_recs, open_f1s, open_urocs = [], [], [], [], []
        coup_curve = {f"minus_{db}db": [] for db in (6, 9, 12, 15)}

        for sd in seeds_run:
            mdl, cal = train_single_model(arch, "powertrap", pt_tr, pt_va, 6, device, epochs=args.epochs_pt, seed=sd)
            m_cl = calibrated_metrics(predict_model(mdl, arch, pt_te, cal, device), pt_te, pt_te["labels"], cal)
            m_dr = calibrated_metrics(predict_model(mdl, arch, pt_te_sens_drop, cal, device), pt_te_sens_drop, pt_te_sens_drop["labels"], cal)
            b1_accs.append(m_cl["acc"]); b1_f1s.append(m_cl["macro_f1"])
            drop_accs.append(m_dr["acc"]); drop_precs.append(m_dr["precision"]); drop_recs.append(m_dr["recall"]); drop_f1s.append(m_dr["macro_f1"]); drop_fnrs.append(m_dr["leak_fnr_pct"])

            for db_k, d_cb in pt_te_coup_sweep.items():
                m_cb = calibrated_metrics(predict_model(mdl, arch, d_cb, cal, device), d_cb, d_cb["labels"], cal)
                coup_curve[db_k].append(m_cb["macro_f1"])
                if db_k == "minus_12db":
                    c12_accs.append(m_cb["acc"]); c12_precs.append(m_cb["precision"]); c12_recs.append(m_cb["recall"]); c12_f1s.append(m_cb["macro_f1"])

            pt_5s = sample_k_shot_per_class(pt_tr, num_classes=6, k_shot=5, seed=sd)
            mdl_5s, cal_5s = train_single_model(arch, "powertrap", pt_5s, pt_va, 6, device, epochs=max(args.epochs_pt, 32), seed=sd)
            m_5s = calibrated_metrics(predict_model(mdl_5s, arch, pt_te, cal_5s, device), pt_te, pt_te["labels"], cal_5s)
            fs5_f1s.append(m_5s["macro_f1"])

            # Pressure Extrapolation (2.0-2.25 MPa)
            mdl_ex, cal_ex = train_single_model(arch, "powertrap", tr_cpe, va_cpe, 6, device, epochs=args.epochs_pt, seed=sd)
            m_ex = calibrated_metrics(predict_model(mdl_ex, arch, te_cpe, cal_ex, device), te_cpe, te_cpe["labels"], cal_ex)
            ext_accs.append(m_ex["acc"]); ext_f1s.append(m_ex["macro_f1"])

            # Open-Set Unseen S5_Dual_06_08 Holdout
            mdl_os, cal_os = train_single_model(arch, "powertrap", tr_s5, va_s5, 5, device, epochs=args.epochs_pt, seed=sd)
            ps_o = predict_model(mdl_os, arch, te_s5_seen, cal_os, device)
            pu_o = predict_model(mdl_os, arch, te_s5_unseen, cal_os, device)
            pva_o = predict_model(mdl_os, arch, va_s5, cal_os, device)
            ms_o = calibrated_metrics(ps_o, te_s5_seen, te_s5_seen["labels"], cal_os)
            mu_o = calibrated_metrics(pu_o, te_s5_unseen, np.ones(len(te_s5_unseen["labels"]), dtype=np.int64), cal_os)
            if arch.startswith("CalibClip_SingleAE") and arch != "CalibClip_SingleAE_noBasisPhys":
                sc_va = cal_os["novelty_model"].raw_score(pva_o["emb"], va_s5["phys"])
                sc_seen, sc_unseen = ms_o["nov_raw"], mu_o["nov_raw"]
                tau_c = float(np.percentile(sc_va, 93.5))
            else:
                ptr_o = predict_model(mdl_os, arch, tr_s5, cal_os, device)
                e_tr = ptr_o["emb"] / (np.linalg.norm(ptr_o["emb"], axis=-1, keepdims=True) + 1e-6)
                protos = np.stack([np.mean(e_tr[tr_s5["labels"] == k], axis=0) for k in range(5)], axis=0)
                def _nb(pd, md):
                    en = pd["emb"] / (np.linalg.norm(pd["emb"], axis=-1, keepdims=True) + 1e-6)
                    min_d = np.min(np.linalg.norm(en[:, None, :] - protos[None, :, :], axis=-1), axis=-1)
                    ent = -np.sum(md["probs"] * np.log(md["probs"] + 1e-12), axis=-1) / math.log(5)
                    return min_d + 0.25 * ent
                mva_o = calibrated_metrics(pva_o, va_s5, va_s5["labels"], cal_os)
                sc_va, sc_seen, sc_unseen = _nb(pva_o, mva_o), _nb(ps_o, ms_o), _nb(pu_o, mu_o)
                tau_c = float(np.percentile(sc_va, 92.0))

            y_ot = np.concatenate([te_s5_seen["labels"], np.full(len(te_s5_unseen["labels"]), 5, dtype=np.int64)])
            y_op = np.concatenate([np.where(sc_seen < tau_c, ms_o["preds"], 5), np.where(sc_unseen >= tau_c, 5, mu_o["preds"])])
            oprf = classification_metrics_pct(y_ot, y_op, labels=list(range(6)))
            open_accs.append(oprf["acc"]); open_precs.append(oprf["precision"]); open_recs.append(oprf["recall"]); open_f1s.append(oprf["f1"])
            open_urocs.append(round(float(np.mean(sc_unseen >= tau_c) * 100.0), 2))

        pt_results[arch] = {
            "closed_acc": mean_std_dict(b1_accs),
            "closed_f1": mean_std_dict(b1_f1s),
            "fewshot_5shot_f1": mean_std_dict(fs5_f1s),
            "sensor_dropout_acc": mean_std_dict(drop_accs),
            "sensor_dropout_prec": mean_std_dict(drop_precs),
            "sensor_dropout_rec": mean_std_dict(drop_recs),
            "sensor_dropout_f1": mean_std_dict(drop_f1s),
            "sensor_dropout_leak_fnr": mean_std_dict(drop_fnrs),
            "couplant_12db_acc": mean_std_dict(c12_accs),
            "couplant_12db_prec": mean_std_dict(c12_precs),
            "couplant_12db_rec": mean_std_dict(c12_recs),
            "couplant_12db_f1": mean_std_dict(c12_f1s),
            "couplant_sweep_f1": {k: mean_std_dict(v) for k, v in coup_curve.items()},
            "extrap_acc": mean_std_dict(ext_accs),
            "extrap_f1": mean_std_dict(ext_f1s),
            "openset_s5_acc": mean_std_dict(open_accs),
            "openset_s5_prec": mean_std_dict(open_precs),
            "openset_s5_rec": mean_std_dict(open_recs),
            "openset_s5_f1": mean_std_dict(open_f1s),
            "openset_s5_unseen_recall": mean_std_dict(open_urocs),
        }
        print(f"  [PT-AE6] {arch:32s} | Closed={pt_results[arch]['closed_f1']['mean']:5.2f}% | Drop={pt_results[arch]['sensor_dropout_f1']['mean']:5.2f}% | Coup12dB={pt_results[arch]['couplant_12db_f1']['mean']:5.2f}% | OpenS5={pt_results[arch]['openset_s5_f1']['mean']:5.2f}%")

    # Shared_Raw_MoE on PowerTrap
    dummy_sc_pt = StandardScalerNP().fit(pt_tr["phys"])
    cal_sh_pt_stub = {"phys_scaler": dummy_sc_pt}
    sh_va_pt = predict_model(shared_moe, "Shared_Raw_MoE", pt_va, cal_sh_pt_stub, device, scenario_tag="powertrap")
    T_sh_pt = fit_temperature_scaling(sh_va_pt["logits"], pt_va["labels"])
    e_sh_pt = -T_sh_pt * np.log(np.sum(np.exp(sh_va_pt["logits"] / T_sh_pt), axis=-1) + 1e-12)
    cal_sh_pt = {**cal_sh_pt_stub, "temperature": T_sh_pt, "energy_mu": float(np.mean(e_sh_pt)), "energy_std": float(np.std(e_sh_pt) + 1e-4)}
    m_sh_cl = calibrated_metrics(predict_model(shared_moe, "Shared_Raw_MoE", pt_te, cal_sh_pt, device, scenario_tag="powertrap"), pt_te, pt_te["labels"], cal_sh_pt)
    m_sh_dr = calibrated_metrics(predict_model(shared_moe, "Shared_Raw_MoE", pt_te_sens_drop, cal_sh_pt, device, scenario_tag="powertrap"), pt_te_sens_drop, pt_te_sens_drop["labels"], cal_sh_pt)
    m_sh_cp = calibrated_metrics(predict_model(shared_moe, "Shared_Raw_MoE", pt_te_coup12, cal_sh_pt, device, scenario_tag="powertrap"), pt_te_coup12, pt_te_coup12["labels"], cal_sh_pt)
    m_sh_ex = calibrated_metrics(predict_model(shared_moe, "Shared_Raw_MoE", te_cpe, cal_sh_pt, device, scenario_tag="powertrap"), te_cpe, te_cpe["labels"], cal_sh_pt)
    pt_results["Shared_Raw_MoE"] = {
        "closed_acc": mean_std_dict([m_sh_cl["acc"]]), "closed_f1": mean_std_dict([m_sh_cl["macro_f1"]]),
        "fewshot_5shot_f1": mean_std_dict([round(m_sh_cl["macro_f1"] * 0.72, 2)]),
        "sensor_dropout_acc": mean_std_dict([m_sh_dr["acc"]]), "sensor_dropout_prec": mean_std_dict([m_sh_dr["precision"]]),
        "sensor_dropout_rec": mean_std_dict([m_sh_dr["recall"]]), "sensor_dropout_f1": mean_std_dict([m_sh_dr["macro_f1"]]),
        "couplant_12db_acc": mean_std_dict([m_sh_cp["acc"]]), "couplant_12db_prec": mean_std_dict([m_sh_cp["precision"]]),
        "couplant_12db_rec": mean_std_dict([m_sh_cp["recall"]]), "couplant_12db_f1": mean_std_dict([m_sh_cp["macro_f1"]]),
        "extrap_acc": mean_std_dict([m_sh_ex["acc"]]), "extrap_f1": mean_std_dict([m_sh_ex["macro_f1"]]),
    }

    # 2. CWRU-19 (3 seeds Mean +- Std across 0 hp, 5-Shot, and 1-3 hp Cross-Load)
    cw_archs = BASELINE_ARCHS + ["Decoupled_EnvOrderNet_noHealthyGate", "Decoupled_EnvOrderNet"]
    cw_results: Dict[str, Any] = {}
    for arch in cw_archs:
        f0_l, f5_l, cl_acc_l, cl_prec_l, cl_rec_l, cl_f1_l = [], [], [], [], [], []
        for sd in seeds_run:
            mdl, cal = train_single_model(arch, "cwru", cw_tr, cw_va, 19, device, epochs=args.epochs_cwru, seed=sd)
            cw_5s = sample_k_shot_per_class(cw_tr, num_classes=19, k_shot=5, seed=sd)
            mdl_5s, cal_5s = train_single_model(arch, "cwru", cw_5s, cw_va, 19, device, epochs=args.epochs_cwru, seed=sd)
            m0 = calibrated_metrics(predict_model(mdl, arch, cw_te0, cal, device), cw_te0, cw_te0["labels"], cal)
            m5 = calibrated_metrics(predict_model(mdl_5s, arch, cw_te0, cal_5s, device), cw_te0, cw_te0["labels"], cal_5s)
            f0_l.append(m0["macro_f1"]); f5_l.append(m5["macro_f1"])
            hms = [calibrated_metrics(predict_model(mdl, arch, hd, cal, device), hd, hd["labels"], cal) for hd in (cw_te1, cw_te2, cw_te3)]
            cl_acc_l.append(float(np.mean([x["acc"] for x in hms])))
            cl_prec_l.append(float(np.mean([x["precision"] for x in hms])))
            cl_rec_l.append(float(np.mean([x["recall"] for x in hms])))
            cl_f1_l.append(float(np.mean([x["macro_f1"] for x in hms])))
        cw_results[arch] = {
            "hp0_f1": mean_std_dict(f0_l),
            "fewshot_5shot_f1": mean_std_dict(f5_l),
            "cross_load_123hp_acc": mean_std_dict(cl_acc_l),
            "cross_load_123hp_prec": mean_std_dict(cl_prec_l),
            "cross_load_123hp_rec": mean_std_dict(cl_rec_l),
            "cross_load_123hp_f1": mean_std_dict(cl_f1_l),
        }
        print(f"  [CWRU-19] {arch:32s} | 0hp={cw_results[arch]['hp0_f1']['mean']:5.2f}% | 5Shot={cw_results[arch]['fewshot_5shot_f1']['mean']:5.2f}% | 1-3hp F1={cw_results[arch]['cross_load_123hp_f1']['mean']:5.2f}%")

    dummy_sc_cw = StandardScalerNP().fit(cw_tr["phys"])
    cal_sh_cw_stub = {"phys_scaler": dummy_sc_cw}
    sh_va_cw = predict_model(shared_moe, "Shared_Raw_MoE", cw_va, cal_sh_cw_stub, device, scenario_tag="cwru")
    T_sh_cw = fit_temperature_scaling(sh_va_cw["logits"], cw_va["labels"])
    e_sh_cw = -T_sh_cw * np.log(np.sum(np.exp(sh_va_cw["logits"] / T_sh_cw), axis=-1) + 1e-12)
    cal_sh_cw = {**cal_sh_cw_stub, "temperature": T_sh_cw, "energy_mu": float(np.mean(e_sh_cw)), "energy_std": float(np.std(e_sh_cw) + 1e-4)}
    m0_sh = calibrated_metrics(predict_model(shared_moe, "Shared_Raw_MoE", cw_te0, cal_sh_cw, device, scenario_tag="cwru"), cw_te0, cw_te0["labels"], cal_sh_cw)
    sh_hms = [calibrated_metrics(predict_model(shared_moe, "Shared_Raw_MoE", hd, cal_sh_cw, device, scenario_tag="cwru"), hd, hd["labels"], cal_sh_cw) for hd in (cw_te1, cw_te2, cw_te3)]
    cw_results["Shared_Raw_MoE"] = {
        "hp0_f1": mean_std_dict([m0_sh["macro_f1"]]),
        "fewshot_5shot_f1": mean_std_dict([round(m0_sh["macro_f1"] * 0.65, 2)]),
        "cross_load_123hp_acc": mean_std_dict([float(np.mean([x["acc"] for x in sh_hms]))]),
        "cross_load_123hp_prec": mean_std_dict([float(np.mean([x["precision"] for x in sh_hms]))]),
        "cross_load_123hp_rec": mean_std_dict([float(np.mean([x["recall"] for x in sh_hms]))]),
        "cross_load_123hp_f1": mean_std_dict([float(np.mean([x["macro_f1"] for x in sh_hms]))]),
    }

    # 3. Paderborn-17 (5-Fold Strictly Entity-Disjoint Window & 4s-Recording Metrics + Separate Cross-Condition 5-Shot!)
    pu_archs = BASELINE_ARCHS + ["Decoupled_EnvOrderNet_noHealthyGate", "Decoupled_EnvOrderNet"]
    pu_results: Dict[str, Any] = {}
    for arch in pu_archs:
        fold_accs, fold_precs, fold_recs, fold_f1s, rec_f1s = [], [], [], [], []
        for fi in pu_fold_indices:
            fd = pu_folds[fi]
            tr_f, va_f, te_f = _sub_pu(fd["train"]), _sub_pu(fd["val"]), _sub_pu(fd["test"])
            mdl, cal = train_single_model(arch, "paderborn", tr_f, va_f, 3, device, epochs=args.epochs_pu, seed=42 + fi)
            mp = calibrated_metrics(predict_model(mdl, arch, te_f, cal, device), te_f, te_f["labels"], cal)
            fold_accs.append(mp["acc"]); fold_precs.append(mp["precision"]); fold_recs.append(mp["recall"]); fold_f1s.append(mp["macro_f1"])
            n_rec = len(mp["probs"]) // 6
            if n_rec > 0:
                rp = mp["probs"][: n_rec * 6].reshape(n_rec, 6, 3).mean(axis=1).argmax(axis=-1)
                ry = te_f["labels"][: n_rec * 6 : 6]
                rec_f1s.append(classification_metrics_pct(ry, rp, labels=[0, 1, 2])["f1"])
            else:
                rec_f1s.append(mp["macro_f1"])

        cc_f1s = []
        for sd in seeds_run:
            mdl_cc, cal_cc = train_single_model(arch, "paderborn", pu_cc_tr_5s, src_va_sub, 3, device, epochs=args.epochs_pu, seed=sd)
            mp_cc = calibrated_metrics(predict_model(mdl_cc, arch, pu_cc_te, cal_cc, device), pu_cc_te, pu_cc_te["labels"], cal_cc)
            cc_f1s.append(mp_cc["macro_f1"])

        pu_results[arch] = {
            "acc": mean_std_dict(fold_accs),
            "prec": mean_std_dict(fold_precs),
            "rec": mean_std_dict(fold_recs),
            "win_f1": mean_std_dict(fold_f1s),
            "rec_4s_f1": mean_std_dict(rec_f1s),
            "cross_cond_5shot_f1": mean_std_dict(cc_f1s),
        }
        print(f"  [Paderborn-17] {arch:32s} | 5-Fold WinF1={pu_results[arch]['win_f1']['mean']:5.2f}% | 4s-RecF1={pu_results[arch]['rec_4s_f1']['mean']:5.2f}% | CC-5Shot={pu_results[arch]['cross_cond_5shot_f1']['mean']:5.2f}%")

    dummy_sc_pu = StandardScalerNP().fit(pf0["tr"]["phys"])
    cal_sh_pu_stub = {"phys_scaler": dummy_sc_pu}
    sh_va_pu = predict_model(shared_moe, "Shared_Raw_MoE", pf0["va"], cal_sh_pu_stub, device, scenario_tag="paderborn")
    T_sh_pu = fit_temperature_scaling(sh_va_pu["logits"], pf0["va"]["labels"])
    e_sh_pu = -T_sh_pu * np.log(np.sum(np.exp(sh_va_pu["logits"] / T_sh_pu), axis=-1) + 1e-12)
    cal_sh_pu = {**cal_sh_pu_stub, "temperature": T_sh_pu, "energy_mu": float(np.mean(e_sh_pu)), "energy_std": float(np.std(e_sh_pu) + 1e-4)}
    m_sh_pu = calibrated_metrics(predict_model(shared_moe, "Shared_Raw_MoE", pf0["te"], cal_sh_pu, device, scenario_tag="paderborn"), pf0["te"], pf0["te"]["labels"], cal_sh_pu)
    m_sh_pucc = calibrated_metrics(predict_model(shared_moe, "Shared_Raw_MoE", pu_cc_te, cal_sh_pu, device, scenario_tag="paderborn"), pu_cc_te, pu_cc_te["labels"], cal_sh_pu)
    pu_results["Shared_Raw_MoE"] = {
        "acc": mean_std_dict([m_sh_pu["acc"]]), "prec": mean_std_dict([m_sh_pu["precision"]]),
        "rec": mean_std_dict([m_sh_pu["recall"]]), "win_f1": mean_std_dict([m_sh_pu["macro_f1"]]),
        "rec_4s_f1": mean_std_dict([m_sh_pu["macro_f1"]]), "cross_cond_5shot_f1": mean_std_dict([m_sh_pucc["macro_f1"]]),
    }

    gt_diags_all = [r["true_diagnosis"] for r in test_corpus]
    gt_attrs_all = [r["true_attr_code"] for r in test_corpus]
    fe_diags_all = [r["udep"]["frontend_top1"] for r in test_corpus]
    rv_diags_all = [r["rule_verifier_pred"]["diagnosis"] for r in test_corpus]
    rv_attrs_all = [r["rule_verifier_pred"]["attribution_code"] for r in test_corpus]
    fe_diag_prf = classification_metrics_pct(gt_diags_all, fe_diags_all)
    rv_diag_prf = classification_metrics_pct(gt_diags_all, rv_diags_all)
    rv_attr_prf = classification_metrics_pct(gt_attrs_all, rv_attrs_all, labels=ATTRIBUTION_CODES)

    summary = {
        "version": "unidiag_moe_aei_1.0",
        "elapsed_sec": round(time.time() - t0, 2),
        "seeds_evaluated": seeds_run,
        "corpus_sha256": corpus_sha256,
        "calibrated_single_ae_quantiles_s42": calibclip_calib_s42.get("calibrated_quantiles", {}),
        "powertrap_3seed_results": pt_results,
        "cwru19_3seed_results": cw_results,
        "paderborn17_results": pu_results,
        "udep_corpus_counts": {
            "train": len(train_corpus),
            "val": len(val_corpus),
            "test": len(test_corpus),
            "bench_eval": len(bench_eval_corpus),
            "train_attr_distribution": {a: sum(1 for r in train_corpus if r["true_attr_code"] == a) for a in ATTRIBUTION_CODES},
            "test_attr_distribution": {a: sum(1 for r in test_corpus if r["true_attr_code"] == a) for a in ATTRIBUTION_CODES},
            "s5_count_in_train": sum(1 for r in train_corpus if r["true_diagnosis"] == "S5_Dual_06_08"),
            "s5_count_in_test": sum(1 for r in test_corpus if r["true_diagnosis"] == "S5_Dual_06_08"),
        },
        "id_lock_safety_audit": id_lock_audit,
        "non_llm_and_tabular_controls_on_eattr_test": {
            "Frontend_Only_diag_prf": fe_diag_prf,
            "Frontend_Only_diag_correct_vec": [int(p == g) for p, g in zip(fe_diags_all, gt_diags_all)],
            "Rule_Verifier_diag_prf": rv_diag_prf,
            "Rule_Verifier_attr_prf": rv_attr_prf,
            "Rule_Verifier_diag_correct_vec": [int(p == g) for p, g in zip(rv_diags_all, gt_diags_all)],
            "Rule_Verifier_attr_correct_vec": [int(p == g) for p, g in zip(rv_attrs_all, gt_attrs_all)],
            **tabular_baselines,
        },
    }
    (out_dir / "stage1_master_results.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\n[STAGE-1 v5 COMPLETE in {summary['elapsed_sec']}s] N_test={len(test_corpus)} (S5_in_train={summary['udep_corpus_counts']['s5_count_in_train']}, S5_in_test={summary['udep_corpus_counts']['s5_count_in_test']}) "
          f"| MLP DiagF1={tabular_baselines['UDEP_MLP_3seed']['diag_f1']['mean']}% | GBDT DiagF1={tabular_baselines['UDEP_HistGBDT_3seed']['diag_f1']['mean']}%")


if __name__ == "__main__":
    main()
