#!/usr/bin/env python3
"""
UniDiag-MoE Multimodal Training, Physics-Guided Group Relative Policy Optimization (Phys-GRPO),
Specification-Permutation Evaluation, and Decision-Localized Physical Expert Slicing (Qwen3-30B-A3B).
"""

from __future__ import annotations
import argparse
import copy
import gc
import hashlib
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Any, Tuple, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeSparseMoeBlock

try:
    from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts as _vllm_fused_experts
    _HAS_VLLM_FUSED_MOE = True
except Exception:
    _vllm_fused_experts = None
    _HAS_VLLM_FUSED_MOE = False

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metrics_np import macro_f1_np, per_class_f1_np, classification_metrics_pct
from udep_and_verifier import (
    ATTRIBUTION_CODES,
    STEAM_TRAP_ORIFICE_CATALOG,
    build_tabular_feature_vector,
    canonical_action_for,
    udep_for_prompt,
    verify_llm_output,
    compute_graded_grpo_reward,
    rule_verifier_predict,
    format_target_response,
)

SIG_VEC_DIM = 160
NUM_SOFT_TOKENS = 12

SYS_PROMPT_UNIDIAG = (
    "You are UniDiag-MoE, a physics-guided multimodal fault diagnosis and anomaly attribution "
    "model for power-plant steam traps (500 kHz single-channel acoustic emission, 15-60 kHz sensor) and rotating auxiliary bearings. "
    "Output ONLY a single compact single-line JSON object with keys: "
    "diagnosis, is_fault (boolean), attribution_code (strictly one of: A0_NOMINAL_ID, A1_SENSOR_ACQ_DEGRADATION, "
    "A2_UNSEEN_COMPOUND_DEFECT, A3_OPERATING_OR_ENTITY_SHIFT, A4_EVIDENCE_CONFLICT_ABSTAIN), "
    "cited_evidence ({primary_metric, secondary_metric, integrity_metric}), "
    "confidence (0.01-0.99), diagnostic_rationale (concise 1-sentence physical explanation), and maintenance_action."
)

SYS_PROMPT_FDLLM = (
    "You are FD-LLM, a multimodal time-series fault diagnosis language model. Fuse the continuous time-series "
    "prompt embeddings with multi-domain spectral measurements and output strict JSON with keys: "
    "diagnosis, is_fault, attribution_code, cited_evidence (primary_metric, secondary_metric, integrity_metric), "
    "confidence, diagnostic_rationale, and maintenance_action."
)

SYS_PROMPT_VOCLLM = (
    "You are VOC-LLM, an adaptive industrial fault diagnosis language model for variable operating conditions. "
    "Fuse the condition-aware signal tokens with operating speed/load context and output strict JSON with keys: "
    "diagnosis, is_fault, attribution_code, cited_evidence (primary_metric, secondary_metric, integrity_metric), "
    "confidence, diagnostic_rationale, and maintenance_action."
)

SYS_PROMPT_MOELLM = (
    "You are MoE-LLM, a multisensor flexible fusion fault diagnosis model with sparse expert routing. "
    "Synthesize the multisensor channel embeddings and output strict JSON with keys: "
    "diagnosis, is_fault, attribution_code, cited_evidence (primary_metric, secondary_metric, integrity_metric), "
    "confidence, diagnostic_rationale, and maintenance_action."
)

# Realistic continuous plant operating traffic distribution (>95% routine nominal A0 monitoring)
PLANT_TRAFFIC_PRIOR = {
    "A0_NOMINAL_ID": 0.96,
    "A1_SENSOR_ACQ_DEGRADATION": 0.015,
    "A2_UNSEEN_COMPOUND_DEFECT": 0.005,
    "A3_OPERATING_OR_ENTITY_SHIFT": 0.015,
    "A4_EVIDENCE_CONFLICT_ABSTAIN": 0.005,
}


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def get_gpu_vram_gib() -> Tuple[float, float]:
    if not torch.cuda.is_available():
        return 0.0, 0.0
    alloc = sum(torch.cuda.memory_allocated(i) for i in range(torch.cuda.device_count())) / (1024 ** 3)
    peak = sum(torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())) / (1024 ** 3)
    return round(alloc, 2), round(peak, 2)


def _format_clean_unidiag_prompts(rec: Dict[str, Any], catalog_dict: Optional[Dict[str, str]] = STEAM_TRAP_ORIFICE_CATALOG) -> Tuple[str, str]:
    u_clean = udep_for_prompt(rec["udep"])
    scen = str(u_clean["scenario"]).upper()
    cat_line = (
        f"Equipment orifice catalog: {json.dumps(catalog_dict, ensure_ascii=False)}\n"
        if (u_clean["scenario"] == "powertrap" and catalog_dict)
        else ""
    )
    full_p = (
        f"[SCENARIO={scen}] Synthesize the continuous signal tokens and Observable-Only UDEP for power-equipment diagnosis and root-cause attribution.\n"
        f"{cat_line}"
        f"Respect `id_lock_engaged`: if true, preserve `frontend_top1` and output `A0_NOMINAL_ID`.\n"
        f"Otherwise, disambiguate sensor degradation (`A1`), unseen catalog compound defects (`A2`), operating/entity shifts (`A3`), and low-SNR evidence conflicts (`A4`) across {u_clean['candidate_classes']} in strict JSON.\n"
        f"UDEP_JSON:\n{json.dumps(u_clean, ensure_ascii=False)}"
    )
    u_masked = copy.deepcopy(u_clean)
    u_masked["frontend_top1"] = "[MASKED_FOR_SIGNAL_ALIGNMENT]"
    u_masked["frontend_top2"] = "[MASKED]"
    u_masked["top_candidates"] = []
    masked_p = (
        f"[SCENARIO={scen}] Decode diagnosis and root-cause attribution directly from the continuous signal tokens and physical observables.\n"
        f"{cat_line}"
        f"Candidate classes: {u_clean['candidate_classes']} | Attribution classes: {ATTRIBUTION_CODES}\n"
        f"OBSERVABLES_JSON:\n{json.dumps(u_masked, ensure_ascii=False)}"
    )
    return full_p, masked_p


def get_prompts_for_mode(rec: Dict[str, Any], mode: str, mask_posterior: bool = False) -> Tuple[str, str]:
    if mode == "fd_llm":
        return SYS_PROMPT_FDLLM, rec["fd_llm_prompt"]
    if mode == "voc_llm":
        return SYS_PROMPT_VOCLLM, rec["voc_llm_prompt"]
    if mode == "moe_llm":
        return SYS_PROMPT_MOELLM, rec["moe_llm_prompt"]
    cat_override = rec.get("_prompt_catalog", STEAM_TRAP_ORIFICE_CATALOG)
    full_p, masked_p = _format_clean_unidiag_prompts(rec, cat_override)
    if mask_posterior:
        return SYS_PROMPT_UNIDIAG, masked_p
    return SYS_PROMPT_UNIDIAG, full_p


def resolve_soft_placeholder_id(tokenizer, vocab_size: int) -> int:
    for cand in ("<|vision_pad|>", "<|fim_pad|>", "<|quad_start|>", "<|object_ref_start|>"):
        ids = tokenizer.encode(cand, add_special_tokens=False)
        if len(ids) == 1 and ids[0] not in (tokenizer.pad_token_id, tokenizer.eos_token_id):
            return int(ids[0])
    return max(2, int(vocab_size) - 10)


def build_chat_ids(
    tokenizer,
    sys_p: str,
    user_p: str,
    target: Optional[str] = None,
    soft_placeholder_id: Optional[int] = None,
    num_soft_tokens: int = NUM_SOFT_TOKENS,
) -> Tuple[List[int], Optional[List[int]]]:
    msgs = [{"role": "system", "content": sys_p}, {"role": "user", "content": user_p}]
    try:
        p_str = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        p_str = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    p_ids = tokenizer(p_str, add_special_tokens=False).input_ids
    if soft_placeholder_id is not None:
        p_ids = [int(soft_placeholder_id)] * num_soft_tokens + p_ids
    if target is None:
        return p_ids, None
    t_ids = tokenizer(target + tokenizer.eos_token, add_special_tokens=False).input_ids
    return p_ids, t_ids


def extract_mode_signal_tensor(rows: List[Dict[str, Any]], mode: str, device: torch.device) -> torch.Tensor:
    """
    Mode-faithful continuous neural signal feature extraction:
      - `fd_llm`  : 144-dim continuous time-series neural encoder latent (128) + multi-domain time-frequency features (16)
      - `voc_llm` : 160-dim continuous signal encoder latent (128) + 24-dim features + 8-dim sinusoidal RoPE condition encoding
      - `moe_llm` : 155-dim multisensor flexible fusion vector [128-dim sensor latent + 24-dim channel features + 3-dim modality tag]
      - `unidiag_*` / `pruned_cold_reload`: Full 180-dim scenario-tagged physics+latent representation
        [3-dim equipment tag + 17-dim calibrated UDEP observables + 160-dim Stage-1 latent/physics/posterior vector]
    """
    if mode.startswith("unidiag") or mode == "pruned_cold_reload":
        arr = np.stack([build_tabular_feature_vector(r) for r in rows], axis=0)
        return torch.tensor(arr, dtype=torch.float32, device=device)

    vecs = []
    for r in rows:
        scen = r.get("scenario", "powertrap")
        s_oh = [1.0 if scen == "powertrap" else 0.0, 1.0 if scen == "cwru" else 0.0, 1.0 if scen == "paderborn" else 0.0]
        sv = r.get("sig_vec", [0.0] * SIG_VEC_DIM)
        if len(sv) < SIG_VEC_DIM:
            sv = list(sv) + [0.0] * (SIG_VEC_DIM - len(sv))
        lat128 = sv[:128]
        phys24 = sv[128:152]

        if mode == "fd_llm":
            v = lat128 + phys24[:16]  # 144-dim
        elif mode == "voc_llm":
            c = float(r.get("operating_cond_scalar", 0.5))
            rot8 = [math.sin(c * math.pi * k) for k in (1, 2, 3)] + [math.cos(c * math.pi * k) for k in (1, 2, 3)] + [c, s_oh[0] - s_oh[2]]
            v = lat128 + phys24 + rot8  # 160-dim
        elif mode == "moe_llm":
            v = lat128 + phys24 + s_oh  # 155-dim
        else:
            v = sv[:160]  # 160-dim
        vecs.append(v)
    return torch.tensor(vecs, dtype=torch.float32, device=device)


def sig_dim_for_mode(mode: str) -> int:
    if mode == "fd_llm":
        return 144
    if mode == "voc_llm":
        return 160
    if mode == "moe_llm":
        return 155
    if mode.startswith("unidiag") or mode == "pruned_cold_reload":
        return 180
    return SIG_VEC_DIM


# ---------------------------------------------------------------------------
# 1. Scenario-Subspace RMS-Matched SignalSoftTokenProjector, LoRA & Fused MoE
# ---------------------------------------------------------------------------

class SignalSoftTokenProjector(nn.Module):
    """
    Scenario-Conditioned Subspace-Aligned & RMS-Matched Signal-to-MoE Soft-Token Projector:
      - For published competitor modes (`scenario_conditioned=False`), preserves their single-head bottleneck projector.
      - For `UniDiag-MoE` (`scenario_conditioned=True`, `sig_dim=180 = [3-dim scenario + 177-dim standardized signal/UDEP]`):
        routes heterogeneous 500 kHz single-channel AE, 12 kHz CWRU, and 64 kHz Paderborn representations through dedicated
        equipment subspace encoders into a common 256-dim physical subspace with auxiliary diagnostic/attribution
        alignment heads trained strictly on `train_udep.jsonl` (zero unseen `S5` or val/test exposure!).
    """
    def __init__(
        self,
        sig_dim: int,
        hidden_size: int,
        num_soft_tokens: int = NUM_SOFT_TOKENS,
        bottleneck: int = 256,
        max_scale: float = 0.085,
        scenario_conditioned: bool = False,
        num_diag_classes: int = 29,
        diag_vocab: Optional[List[str]] = None,
    ):
        super().__init__()
        self.sig_dim = int(sig_dim)
        self.hidden_size = int(hidden_size)
        self.num_soft_tokens = int(num_soft_tokens)
        self.bottleneck = int(bottleneck)
        self.max_scale = float(max_scale)
        self.scenario_conditioned = bool(scenario_conditioned)
        self.num_diag_classes = int(num_diag_classes)
        self.diag_vocab: List[str] = list(diag_vocab) if diag_vocab is not None else []

        if self.scenario_conditioned:
            in_d = self.sig_dim - 3
            self.register_buffer("feat_mean", torch.zeros(in_d, dtype=torch.float32))
            self.register_buffer("feat_std", torch.ones(in_d, dtype=torch.float32))
            self.scen_adapters = nn.ModuleList([
                nn.Sequential(
                    nn.Linear(in_d, bottleneck),
                    nn.LayerNorm(bottleneck),
                    nn.GELU(),
                    nn.Dropout(0.15),
                    nn.Linear(bottleneck, bottleneck),
                    nn.LayerNorm(bottleneck),
                    nn.GELU(),
                )
                for _ in range(3)
            ])
            self.aux_diag_head = nn.Linear(bottleneck, self.num_diag_classes)
            self.aux_attr_head = nn.Linear(bottleneck, len(ATTRIBUTION_CODES))
            self.n_lat_toks = max(1, num_soft_tokens - 10)
            self.latent_gen = nn.Linear(bottleneck, self.n_lat_toks * hidden_size)
            self.register_buffer("proto_diag_ids", torch.zeros((self.num_diag_classes, 8), dtype=torch.long))
            self.register_buffer("proto_attr_ids", torch.zeros((len(ATTRIBUTION_CODES), 2), dtype=torch.long))
            self.register_buffer("protos_bound", torch.tensor(0, dtype=torch.long))
            self.register_buffer("abductive_gate_enabled", torch.tensor(0, dtype=torch.long))
        else:
            self.net = nn.Sequential(
                nn.Linear(sig_dim, bottleneck),
                nn.GELU(),
                nn.LayerNorm(bottleneck),
                nn.Linear(bottleneck, num_soft_tokens * hidden_size),
            )
        self.out_norm = nn.LayerNorm(hidden_size)
        self.gate_alpha = nn.Parameter(torch.tensor(0.85))

    def encode_subspace(self, sig_vec: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = sig_vec.float()
        s_oh = x[:, :3]
        feat = (x[:, 3:] - self.feat_mean) / self.feat_std.clamp_min(1e-5)
        z = (
            s_oh[:, 0:1] * self.scen_adapters[0](feat)
            + s_oh[:, 1:2] * self.scen_adapters[1](feat)
            + s_oh[:, 2:3] * self.scen_adapters[2](feat)
        )
        d_logits = self.aux_diag_head(z)
        a_logits = self.aux_attr_head(z)
        return z, d_logits, a_logits

    def fit_subspace_on_train(
        self,
        train_rows: List[Dict[str, Any]],
        val_rows: Optional[List[Dict[str, Any]]] = None,
        seed: int = 42,
    ) -> Tuple[Dict[str, int], torch.Tensor, torch.Tensor]:
        """Fits standardization buffers and pre-aligns regularized scenario subspace adapters strictly on `train_rows` (with optional `val_rows` early-stopping, zero unseen S5 or test exposure)."""
        assert self.scenario_conditioned
        set_seed(seed)
        dev = self.feat_mean.device
        if not self.diag_vocab:
            vocab_set = {c for r in train_rows for c in r["udep"]["candidate_classes"]} | {r["true_diagnosis"] for r in train_rows}
            vocab = sorted(vocab_set)
            if len(vocab) < self.num_diag_classes:
                vocab += [f"__PAD_CLS_{i}" for i in range(self.num_diag_classes - len(vocab))]
            self.diag_vocab = vocab[: self.num_diag_classes]
        d2i = {c: i for i, c in enumerate(self.diag_vocab)}
        a2i = {c: i for i, c in enumerate(ATTRIBUTION_CODES)}

        X_all = np.stack([build_tabular_feature_vector(r) for r in train_rows], axis=0).astype(np.float32)
        feat_np = X_all[:, 3:]
        mu = feat_np.mean(axis=0)
        sd = feat_np.std(axis=0)
        sd = np.where(sd < 1e-5, 1.0, sd)
        self.feat_mean.data.copy_(torch.tensor(mu, dtype=torch.float32, device=dev))
        self.feat_std.data.copy_(torch.tensor(sd, dtype=torch.float32, device=dev))

        y_d_np = np.array([d2i.get(r["true_diagnosis"], 0) for r in train_rows], dtype=np.int64)
        y_a_np = np.array([a2i.get(r["true_attr_code"], 0) for r in train_rows], dtype=np.int64)
        cnt_d = np.bincount(y_d_np, minlength=self.num_diag_classes).astype(np.float32)

        cls_w_d = torch.ones(self.num_diag_classes, dtype=torch.float32, device=dev)
        cls_w_a = torch.ones(len(ATTRIBUTION_CODES), dtype=torch.float32, device=dev)
        X_t = torch.tensor(X_all, dtype=torch.float32, device=dev)
        yd_t = torch.tensor(y_d_np, dtype=torch.long, device=dev)
        ya_t = torch.tensor(y_a_np, dtype=torch.long, device=dev)

        X_v_t: Optional[torch.Tensor] = None
        yd_v_np: Optional[np.ndarray] = None
        ya_v_np: Optional[np.ndarray] = None
        if val_rows:
            Xv_np = np.stack([build_tabular_feature_vector(r) for r in val_rows], axis=0).astype(np.float32)
            X_v_t = torch.tensor(Xv_np, dtype=torch.float32, device=dev)
            yd_v_np = np.array([d2i.get(r["true_diagnosis"], 0) for r in val_rows], dtype=np.int64)
            ya_v_np = np.array([a2i.get(r["true_attr_code"], 0) for r in val_rows], dtype=np.int64)

        sub_params = list(self.scen_adapters.parameters()) + list(self.aux_diag_head.parameters()) + list(self.aux_attr_head.parameters())
        opt_pre = torch.optim.AdamW(sub_params, lr=1.5e-3, weight_decay=1e-3)
        N = X_t.shape[0]
        best_vf1 = -1.0
        best_sub_state = None
        for _ in range(45):
            self.train()
            perm = torch.randperm(N, device=dev)
            for i0 in range(0, N, 64):
                idx = perm[i0 : i0 + 64]
                _, dl, al = self.encode_subspace(X_t[idx])
                loss_pre = F.cross_entropy(dl, yd_t[idx]) + F.cross_entropy(al, ya_t[idx])
                opt_pre.zero_grad(set_to_none=True)
                loss_pre.backward()
                opt_pre.step()
            if X_v_t is not None and yd_v_np is not None and ya_v_np is not None:
                self.eval()
                with torch.no_grad():
                    _, dl_v, al_v = self.encode_subspace(X_v_t)
                    vf1 = 0.5 * float(macro_f1_np(yd_v_np, dl_v.argmax(-1).cpu().numpy())) + 0.5 * float(macro_f1_np(ya_v_np, al_v.argmax(-1).cpu().numpy()))
                    if vf1 >= best_vf1:
                        best_vf1 = vf1
                        best_sub_state = (
                            copy.deepcopy(self.scen_adapters.state_dict()),
                            copy.deepcopy(self.aux_diag_head.state_dict()),
                            copy.deepcopy(self.aux_attr_head.state_dict()),
                        )
        if best_sub_state is not None:
            self.scen_adapters.load_state_dict(best_sub_state[0])
            self.aux_diag_head.load_state_dict(best_sub_state[1])
            self.aux_attr_head.load_state_dict(best_sub_state[2])
        self.eval()
        with torch.no_grad():
            _, dl_tr, al_tr = self.encode_subspace(X_t)
            tr_d_acc = float((dl_tr.argmax(-1) == yd_t).float().mean().item()) * 100.0
            tr_a_acc = float((al_tr.argmax(-1) == ya_t).float().mean().item()) * 100.0
        print(f"  [SUBSPACE-PREALIGN] Fitted regularized 3-scenario adapters (N={N}, seen_vocab={int((cnt_d>0).sum())}/{self.num_diag_classes}, val_J={best_vf1*100:.2f}%): train DiagAcc={tr_d_acc:.2f}% AttrAcc={tr_a_acc:.2f}%", flush=True)
        return d2i, cls_w_d, cls_w_a

    @torch.no_grad()
    def predict_subspace_top1(self, rec: Dict[str, Any], device: torch.device) -> Tuple[str, float]:
        if (not self.scenario_conditioned) or (not self.diag_vocab):
            return "", 0.0
        x = torch.tensor(build_tabular_feature_vector(rec), dtype=torch.float32, device=device).unsqueeze(0)
        _, dl, _ = self.encode_subspace(x)
        probs = F.softmax(dl[0], dim=-1)
        cand = set(rec["udep"]["candidate_classes"])
        best_c, best_p = "", 0.0
        for idx_c, cname in enumerate(self.diag_vocab):
            if cname in cand:
                pv = float(probs[idx_c].item())
                if pv > best_p:
                    best_p = pv
                    best_c = cname
        return best_c, best_p

    def bind_vocab_prototypes(self, tokenizer) -> None:
        if not self.scenario_conditioned:
            return
        dev = self.feat_mean.device
        sp_ids = tokenizer.encode(" ", add_special_tokens=False)
        sp_id = int(sp_ids[0]) if sp_ids else 0
        if not self.diag_vocab:
            self.diag_vocab = [f"__PAD_CLS_{i}" for i in range(self.num_diag_classes)]
        for ci in range(self.num_diag_classes):
            cname = self.diag_vocab[ci] if ci < len(self.diag_vocab) else f"__PAD_CLS_{ci}"
            ids = [int(t) for t in tokenizer.encode(cname, add_special_tokens=False)]
            if len(ids) > 8:
                ids = ids[:4] + ids[-4:]
            else:
                ids = ids + [sp_id] * (8 - len(ids))
            self.proto_diag_ids[ci] = torch.tensor(ids[:8], dtype=torch.long, device=dev)
        for ai, acode in enumerate(ATTRIBUTION_CODES):
            a_ids = [int(t) for t in tokenizer.encode(acode[:2], add_special_tokens=False)]
            a_ids = (a_ids + [sp_id, sp_id])[:2]
            self.proto_attr_ids[ai] = torch.tensor(a_ids, dtype=torch.long, device=dev)
        self.protos_bound.fill_(1)

    def forward_with_base_embed(self, sig_vec: torch.Tensor, base_embed: nn.Module) -> torch.Tensor:
        if (not self.scenario_conditioned) or int(self.protos_bound.item()) == 0:
            return self.forward(sig_vec)
        B = sig_vec.shape[0]
        z, d_logits, a_logits = self.encode_subspace(sig_vec)
        lat = self.out_norm(self.latent_gen(z).view(B, self.n_lat_toks, self.hidden_size)) * (self.max_scale * torch.tanh(self.gate_alpha))
        p_d = F.softmax(d_logits / 0.15, dim=-1)
        p_a = F.softmax(a_logits / 0.15, dim=-1)
        E_d = base_embed(self.proto_diag_ids).float()
        E_a = base_embed(self.proto_attr_ids).float()
        tok_d = torch.einsum("bv,vkd->bkd", p_d, E_d)
        tok_a = torch.einsum("ba,akd->bkd", p_a, E_a)
        # Attenuate closed-set prototype on high-novelty steam-trap packets during abductive Phys-GRPO so MoE composes unseen S5 from catalog!
        if int(self.abductive_gate_enabled.item()) > 0:
            s_pt = sig_vec[:, 0:1].float().unsqueeze(-1)
            nov_z = sig_vec[:, 7:8].float().unsqueeze(-1) * 3.0
            g_in_dist = 1.0 - s_pt * torch.sigmoid(2.5 * (nov_z - 1.55))
        else:
            g_in_dist = 1.0
        return torch.cat([lat, tok_d * g_in_dist, tok_a * g_in_dist], dim=1)

    def forward(self, sig_vec: torch.Tensor) -> torch.Tensor:
        B = sig_vec.shape[0]
        if self.scenario_conditioned:
            z, _, _ = self.encode_subspace(sig_vec)
            lat = self.out_norm(self.latent_gen(z).view(B, self.n_lat_toks, self.hidden_size)) * (self.max_scale * torch.tanh(self.gate_alpha))
            pad = lat.new_zeros((B, self.num_soft_tokens - self.n_lat_toks, self.hidden_size))
            return torch.cat([lat, pad], dim=1)
        h = self.net(sig_vec.float()).view(B, self.num_soft_tokens, self.hidden_size)
        return self.out_norm(h) * (self.max_scale * torch.tanh(self.gate_alpha))


class SoftTokenEmbedWrapper(nn.Module):
    def __init__(self, base_embed: nn.Module, projector: SignalSoftTokenProjector, placeholder_id: int):
        super().__init__()
        self.base_embed = base_embed
        self.projector = projector
        self.placeholder_id = int(placeholder_id)
        self.active_sig_vecs: Optional[torch.Tensor] = None

    @property
    def weight(self):
        return self.base_embed.weight

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        embeds = self.base_embed(input_ids)
        if self.active_sig_vecs is not None and input_ids.shape[1] > 1:
            mask = (input_ids == self.placeholder_id)
            if mask.any():
                soft = self.projector.forward_with_base_embed(self.active_sig_vecs.to(embeds.device), self.base_embed).to(embeds.dtype)
                embeds = embeds.clone()
                B = input_ids.shape[0]
                for b in range(B):
                    mb = mask[b]
                    if int(mb.sum().item()) == self.projector.num_soft_tokens:
                        src_idx = min(b, soft.shape[0] - 1)
                        embeds[b, mb] = soft[src_idx]
        return embeds


class ToggleLoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 16, alpha: float = 32.0):
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        self.r = r
        self.scale = alpha / r
        self.lora_enabled = True
        dev = base.weight.device
        self.lora_A = nn.Parameter(torch.randn(r, base.in_features, device=dev, dtype=torch.float32) * (1.0 / math.sqrt(base.in_features)))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, device=dev, dtype=torch.float32))

    @property
    def weight(self):
        return self.base.weight

    @property
    def in_features(self):
        return self.base.in_features

    @property
    def out_features(self):
        return self.base.out_features

    @property
    def bias(self):
        return self.base.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.lora_enabled:
            delta = (x.float() @ self.lora_A.T @ self.lora_B.T) * self.scale
            out = out + delta.to(out.dtype)
        return out


def inject_qwen3_lora(llm: nn.Module, r: int = 16, alpha: float = 32.0, include_router: bool = False) -> List[Tuple[nn.Module, str, ToggleLoRALinear]]:
    for p in llm.parameters():
        p.requires_grad_(False)
    injected = []
    for layer in llm.model.layers:
        attn = getattr(layer, "self_attn", None)
        if attn is not None:
            for proj_name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                orig = getattr(attn, proj_name, None)
                if isinstance(orig, nn.Linear):
                    wrap = ToggleLoRALinear(orig, r=r, alpha=alpha)
                    setattr(attn, proj_name, wrap)
                    injected.append((attn, proj_name, wrap))
        if include_router and hasattr(layer, "mlp") and hasattr(layer.mlp, "gate") and isinstance(layer.mlp.gate, nn.Linear):
            wrap_g = ToggleLoRALinear(layer.mlp.gate, r=8, alpha=16.0)
            layer.mlp.gate = wrap_g
            injected.append((layer.mlp, "gate", wrap_g))
    return injected


def snapshot_trainable_state(
    injected: List[Tuple[nn.Module, str, ToggleLoRALinear]],
    soft_wrapper: Optional[SoftTokenEmbedWrapper],
) -> Dict[str, Any]:
    return {
        "lora": [(w.lora_A.detach().clone(), w.lora_B.detach().clone()) for _, _, w in injected],
        "proj": copy.deepcopy(soft_wrapper.projector.state_dict()) if soft_wrapper is not None else None,
    }


def load_trainable_state(
    injected: List[Tuple[nn.Module, str, ToggleLoRALinear]],
    soft_wrapper: Optional[SoftTokenEmbedWrapper],
    snap: Dict[str, Any],
):
    for (_, _, w), (a_ref, b_ref) in zip(injected, snap["lora"]):
        w.lora_A.data.copy_(a_ref)
        w.lora_B.data.copy_(b_ref)
    if soft_wrapper is not None and snap["proj"] is not None:
        soft_wrapper.projector.load_state_dict(snap["proj"])


@torch.no_grad()
def merge_and_unload_lora(injected: List[Tuple[nn.Module, str, ToggleLoRALinear]]):
    for parent, name, wrap in injected:
        base = wrap.base
        delta = (wrap.lora_B.float() @ wrap.lora_A.float()) * wrap.scale
        base.weight.data.add_(delta.to(device=base.weight.device, dtype=base.weight.dtype))
        setattr(parent, name, base)


class FastFusedQwen3MoeBlock(nn.Module):
    def __init__(self, orig_mlp: nn.Module, config):
        super().__init__()
        self.num_experts = orig_mlp.num_experts
        self.top_k = orig_mlp.top_k
        self.norm_topk_prob = orig_mlp.norm_topk_prob
        self.hidden_size = config.hidden_size
        self.moe_intermediate_size = config.moe_intermediate_size
        self.gate = orig_mlp.gate

        w1 = torch.stack(
            [torch.cat([e.gate_proj.weight.data, e.up_proj.weight.data], dim=0) for e in orig_mlp.experts],
            dim=0,
        ).contiguous()
        w2 = torch.stack(
            [e.down_proj.weight.data for e in orig_mlp.experts],
            dim=0,
        ).contiguous()
        self.w1 = nn.Parameter(w1, requires_grad=False)
        self.w2 = nn.Parameter(w2, requires_grad=False)

    def forward(self, hidden_states: torch.Tensor):
        batch_size, sequence_length, hidden_dim = hidden_states.shape
        hs = hidden_states.reshape(-1, hidden_dim)
        router_logits = self.gate(hs)

        routing_weights = F.softmax(router_logits, dim=1, dtype=torch.float32)
        routing_weights, selected_experts = torch.topk(routing_weights, min(self.top_k, self.num_experts), dim=-1)
        if self.norm_topk_prob:
            routing_weights = routing_weights / routing_weights.sum(dim=-1, keepdim=True)

        if (not torch.is_grad_enabled()) and _HAS_VLLM_FUSED_MOE and hs.is_cuda:
            out = _vllm_fused_experts(
                hs, self.w1, self.w2, routing_weights, selected_experts.to(torch.int32), inplace=False
            )
            return out.reshape(batch_size, sequence_length, hidden_dim), router_logits

        rw_dt = routing_weights.to(hs.dtype)
        flat_e = selected_experts.reshape(-1)
        flat_w = rw_dt.reshape(-1)
        M = flat_e.numel()
        E = self.num_experts
        I = self.moe_intermediate_size
        counts = torch.bincount(flat_e, minlength=E)
        max_c = max(1, int(counts.max().item()))
        order = torch.argsort(flat_e, stable=True)
        sorted_e = flat_e[order]
        starts = torch.cumsum(counts, 0) - counts
        pos = torch.arange(M, device=hs.device) - starts[sorted_e]
        tok_idx = order // min(self.top_k, self.num_experts)

        pad_x = hs.new_zeros((E, max_c, hidden_dim))
        pad_x[sorted_e, pos] = hs[tok_idx]
        gu = torch.bmm(pad_x, self.w1.transpose(1, 2))
        act = F.silu(gu[:, :, :I]) * gu[:, :, I:]
        out_pad = torch.bmm(act, self.w2.transpose(1, 2))
        gathered = out_pad[sorted_e, pos] * flat_w[order].unsqueeze(-1)
        final_hs = hs.new_zeros((hs.shape[0], hidden_dim))
        final_hs.index_add_(0, tok_idx, gathered.to(hs.dtype))
        return final_hs.reshape(batch_size, sequence_length, hidden_dim), router_logits


@torch.no_grad()
def pack_qwen3_moe_blocks(llm: nn.Module):
    packed_cnt = 0
    for layer in llm.model.layers:
        if hasattr(layer, "mlp") and hasattr(layer.mlp, "experts"):
            orig_mlp = layer.mlp
            fused_mlp = FastFusedQwen3MoeBlock(orig_mlp, llm.config)
            layer.mlp = fused_mlp
            del orig_mlp
            packed_cnt += 1
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"  [FUSED-MOE] Packed {packed_cnt} MoE layers (vLLM Triton fused_experts={_HAS_VLLM_FUSED_MOE}).")


# ---------------------------------------------------------------------------
# 2. Batched Two-Stage Multimodal SFT + Batched Physics-Abductive Phys-GRPO
# ---------------------------------------------------------------------------

def _collate_sft_batch(
    batch_recs: List[Dict[str, Any]],
    tokenizer,
    mode: str,
    ph_id: Optional[int],
    mask_prob: float,
    emb_dev: torch.device,
    cwru_only_mask: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    full_seqs, attn_lens, p_lens = [], [], []
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    for rec in batch_recs:
        eff_mp = mask_prob
        if cwru_only_mask and rec.get("scenario") not in ("cwru", "paderborn"):
            eff_mp = 0.0
        do_mask = (eff_mp > 0.0) and (mode.startswith("unidiag")) and (random.random() < eff_mp)
        sys_p, usr_p = get_prompts_for_mode(rec, mode, mask_posterior=do_mask)
        p_ids, t_ids = build_chat_ids(tokenizer, sys_p, usr_p, rec["target_json"], soft_placeholder_id=ph_id)
        full_seqs.append(p_ids + t_ids)
        p_lens.append(len(p_ids))
        attn_lens.append(len(p_ids) + len(t_ids))

    max_l = max(attn_lens)
    B = len(batch_recs)
    inp = torch.full((B, max_l), pad_id, dtype=torch.long, device=emb_dev)
    att = torch.zeros((B, max_l), dtype=torch.long, device=emb_dev)
    lbl = torch.full((B, max_l), -100, dtype=torch.long, device=emb_dev)
    for b, (seq, pl) in enumerate(zip(full_seqs, p_lens)):
        sl = len(seq)
        # Left-pad so causal positional alignment matches left-padded generation!
        off = max_l - sl
        inp[b, off:] = torch.tensor(seq, dtype=torch.long, device=emb_dev)
        att[b, off:] = 1
        lbl[b, off + pl :] = torch.tensor(seq[pl:], dtype=torch.long, device=emb_dev)
    return inp, att, lbl


def _build_class_balanced_train_rows(train_rows: List[Dict[str, Any]], min_per_seen_class: int = 28, seed: int = 42) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    by_cls: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in train_rows:
        by_cls[r["true_diagnosis"]].append(r)
    out = list(train_rows)
    for c_name, items in sorted(by_cls.items()):
        if 0 < len(items) < min_per_seen_class:
            need = min_per_seen_class - len(items)
            for j in range(need):
                out.append(items[j % len(items)])
    rng.shuffle(out)
    return out


def train_two_stage_sft(
    llm: nn.Module,
    injected: List[Tuple[nn.Module, str, ToggleLoRALinear]],
    tokenizer,
    train_rows: List[Dict[str, Any]],
    mode: str,
    soft_wrapper: Optional[SoftTokenEmbedWrapper] = None,
    val_rows: Optional[List[Dict[str, Any]]] = None,
    warmup_epochs: int = 2,
    sft_epochs: int = 3,
    micro_bs: int = 4,
    grad_accum: int = 4,
    lr: float = 1.8e-4,
    seed: int = 42,
) -> Dict[str, Any]:
    set_seed(seed)
    emb_dev = llm.get_input_embeddings().weight.device
    ph_id = soft_wrapper.placeholder_id if soft_wrapper is not None else None

    use_scen_subspace = bool(soft_wrapper is not None and soft_wrapper.projector.scenario_conditioned and mode.startswith("unidiag"))
    if mode.startswith("unidiag"):
        obs_train_rows = [r for r in train_rows if not bool(r.get("is_inner_compositional_fold", False))]
        loocv_abduct_rows = [r for r in train_rows if bool(r.get("is_inner_compositional_fold", False))]
        obs_val_rows = [r for r in (val_rows or []) if not bool(r.get("is_inner_compositional_fold", False))]
        subspace_fit_rows = list(obs_train_rows) if obs_train_rows else list(train_rows)
        if mode in ("unidiag_proxy_sft", "unidiag_proxy_sft_gate", "unidiag_proxy_sft_nogate"):
            pair_proxy = _build_abductive_selfplay_pool_from_seen_train(subspace_fit_rows, seed=seed)
            mult = 1
            rows = list(subspace_fit_rows) + list(loocv_abduct_rows) + list(pair_proxy) * mult
            print(f"  [PROXY-SFT] Augmented SFT pool: obs={len(subspace_fit_rows)} + inner_comp={len(loocv_abduct_rows)} + S1S2_proxy={len(pair_proxy)}x{mult} -> total={len(rows)}", flush=True)
        elif mode == "unidiag_grpo" and not getattr(soft_wrapper, "_pre_rl_obs_only", False):
            pair_proxy = _build_abductive_selfplay_pool_from_seen_train(subspace_fit_rows, seed=seed)
            bal_obs = _build_class_balanced_train_rows(subspace_fit_rows, min_per_seen_class=36, seed=seed)
            a4_obs = [r for r in subspace_fit_rows if r["true_attr_code"] == "A4_EVIDENCE_CONFLICT_ABSTAIN"]
            subspace_fit_rows = list(subspace_fit_rows) + list(pair_proxy)
            rows = list(bal_obs) + list(a4_obs) * 2 + list(pair_proxy) * 3
            print(f"  [UNIDIAG-WARMSTART] Clean spec-consistent warmup pool: bal_obs={len(bal_obs)} + A4x2={len(a4_obs)*2} + S1S2_proxy={len(pair_proxy)}x3 -> total={len(rows)}", flush=True)
        else:
            rows = list(subspace_fit_rows)
    else:
        obs_val_rows = list(val_rows or [])
        subspace_fit_rows = list(train_rows)
        rows = list(train_rows)
    if use_scen_subspace:
        soft_wrapper.projector.abductive_gate_enabled.fill_(0)
        soft_wrapper.projector.fit_subspace_on_train(subspace_fit_rows, val_rows=(obs_val_rows or val_rows), seed=seed)
        soft_wrapper.projector.bind_vocab_prototypes(tokenizer)
        if mode in ("unidiag_proxy_sft", "unidiag_proxy_sft_gate") or (mode == "unidiag_grpo" and not getattr(soft_wrapper, "_pre_rl_obs_only", False)):
            soft_wrapper.projector.abductive_gate_enabled.fill_(1)
            print(f"  [NOVELTY-GATE] Enabled novelty-modulated soft-prototype gate (abductive_gate_enabled=1) for mode={mode}", flush=True)
        # Freeze validation-calibrated subspace adapters & heads so Stage-2a/2b/GRPO never overfit 0-hp CWRU or seen PU entities!
        for sub_mod in (soft_wrapper.projector.scen_adapters, soft_wrapper.projector.aux_diag_head, soft_wrapper.projector.aux_attr_head):
            for p in sub_mod.parameters():
                p.requires_grad_(False)
        soft_wrapper.projector.scen_adapters.eval()
        proj_params = list(soft_wrapper.projector.latent_gen.parameters()) + list(soft_wrapper.projector.out_norm.parameters()) + [soft_wrapper.projector.gate_alpha]
    else:
        proj_params = list(soft_wrapper.projector.parameters()) if soft_wrapper is not None else []

    all_proj_ids = {id(p) for p in soft_wrapper.projector.parameters()} if soft_wrapper is not None else set()
    lora_params = [p for p in llm.parameters() if id(p) not in all_proj_ids and any(p is x for _, _, w in injected for x in (w.lora_A, w.lora_B))]

    warmup_losses = []
    # STAGE 2a: Frozen-LLM Projector Alignment Warmup (forces soft tokens to carry diagnostic signal semantics!)
    if soft_wrapper is not None and warmup_epochs > 0:
        llm.train()
        if use_scen_subspace:
            soft_wrapper.projector.scen_adapters.eval()
        for _, _, w in injected:
            w.lora_enabled = False
            w.lora_A.requires_grad_(False)
            w.lora_B.requires_grad_(False)
        for p in proj_params:
            p.requires_grad_(True)

        opt_w = torch.optim.AdamW(proj_params, lr=1.2e-3, weight_decay=0.01)
        n_w_micro = max(1, (len(rows) + micro_bs - 1) // micro_bs)
        w_accum = max(1, 16 // max(micro_bs, 1))
        sched_w = torch.optim.lr_scheduler.CosineAnnealingLR(opt_w, T_max=max(1, (n_w_micro * warmup_epochs) // w_accum))
        for wep in range(warmup_epochs):
            random.shuffle(rows)
            w_loss, n_b = 0.0, 0
            opt_w.zero_grad(set_to_none=True)
            for b_i, i0 in enumerate(range(0, len(rows), micro_bs)):
                brecs = rows[i0 : i0 + micro_bs]
                inp, att, lbl = _collate_sft_batch(brecs, tokenizer, mode, ph_id, mask_prob=0.85, emb_dev=emb_dev)
                sig_b = extract_mode_signal_tensor(brecs, mode, emb_dev)
                soft_wrapper.active_sig_vecs = sig_b
                out = llm(input_ids=inp, attention_mask=att, labels=lbl, use_cache=False)
                soft_wrapper.active_sig_vecs = None
                loss_val = float(out.loss.item())
                loss_w = out.loss / w_accum
                del out
                loss_w.backward()
                w_loss += loss_val
                n_b += 1
                if (b_i + 1) % w_accum == 0 or (b_i + 1) == n_w_micro:
                    nn.utils.clip_grad_norm_(proj_params, 1.0)
                    opt_w.step()
                    sched_w.step()
                    opt_w.zero_grad(set_to_none=True)
            wl = round(w_loss / max(n_b, 1), 4)
            warmup_losses.append(wl)
            print(f"  [Stage-2a Projector Warmup | mode={mode}] Epoch {wep+1}/{warmup_epochs} loss={wl:.4f} gate_alpha={float(soft_wrapper.projector.gate_alpha.item()):.3f}", flush=True)
        del opt_w, sched_w
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # STAGE 2b: Joint Attention/Router LoRA + Token-Generator SFT (with frozen regularized subspace adapters!)
    llm.train()
    if use_scen_subspace and soft_wrapper is not None:
        soft_wrapper.projector.scen_adapters.eval()
    for _, _, w in injected:
        w.lora_enabled = True
        w.lora_A.requires_grad_(True)
        w.lora_B.requires_grad_(True)
    param_groups = [{"params": lora_params, "lr": lr}]
    if proj_params:
        for p in proj_params:
            p.requires_grad_(True)
        param_groups.append({"params": proj_params, "lr": lr * (0.60 if use_scen_subspace else 1.2)})

    all_trainable = lora_params + proj_params
    opt = torch.optim.AdamW(param_groups, weight_decay=0.01)
    n_micro = max(1, (len(rows) + micro_bs - 1) // micro_bs)
    total_updates = max(1, (n_micro * sft_epochs) // grad_accum)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_updates)

    sft_losses = []
    step_cnt = 0
    # Mask `frontend_top1` on 85% of CWRU/Paderborn rows so Qwen3-30B-A3B actively attends to the native-BPE vocabulary-reprogrammed subspace soft tokens!
    mask_reg = 0.85 if use_scen_subspace else 0.0
    for ep in range(sft_epochs):
        random.shuffle(rows)
        ep_loss = 0.0
        opt.zero_grad(set_to_none=True)
        for m_i, i0 in enumerate(range(0, len(rows), micro_bs)):
            brecs = rows[i0 : i0 + micro_bs]
            inp, att, lbl = _collate_sft_batch(
                brecs, tokenizer, mode, ph_id, mask_prob=mask_reg, emb_dev=emb_dev, cwru_only_mask=use_scen_subspace
            )
            if soft_wrapper is not None:
                if use_scen_subspace:
                    soft_wrapper.projector.scen_adapters.eval()
                soft_wrapper.active_sig_vecs = extract_mode_signal_tensor(brecs, mode, emb_dev)
            out = llm(input_ids=inp, attention_mask=att, labels=lbl, use_cache=False)
            if soft_wrapper is not None:
                soft_wrapper.active_sig_vecs = None

            loss_val = float(out.loss.item())
            loss_s = out.loss / grad_accum
            del out
            loss_s.backward()
            ep_loss += loss_val
            if (m_i + 1) % grad_accum == 0 or (m_i + 1) == n_micro:
                nn.utils.clip_grad_norm_(all_trainable, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step_cnt += 1
        avg_l = round(ep_loss / max(n_micro, 1), 4)
        sft_losses.append(avg_l)
        print(f"  [Stage-2b Joint SFT | mode={mode}] Epoch {ep+1}/{sft_epochs} avg_loss={avg_l:.4f}", flush=True)
    del opt, sched
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "warmup_epoch_losses": warmup_losses,
        "sft_epoch_losses": sft_losses,
        "sft_updates": step_cnt,
        "used_soft_tokens": bool(soft_wrapper is not None),
        "final_gate_alpha": round(float(soft_wrapper.projector.gate_alpha.item()), 4) if soft_wrapper is not None else 0.0,
    }


def _rebuild_powertrap_prompts(rec: Dict[str, Any], catalog_dict: Optional[Dict[str, str]]) -> None:
    rec["_prompt_catalog"] = dict(catalog_dict) if catalog_dict else None
    full_p, masked_p = _format_clean_unidiag_prompts(rec, catalog_dict)
    rec["unidiag_prompt"] = full_p
    rec["unidiag_masked_prompt"] = masked_p


def build_semantic_catalog_perturbed_rows(rows: List[Dict[str, Any]], variant: str) -> List[Dict[str, Any]]:
    if variant == "removed":
        cat_d = None
    elif variant == "permuted":
        cat_d = {
            "S0_Healthy": STEAM_TRAP_ORIFICE_CATALOG["S0_Healthy"],
            "S1_Single_06": STEAM_TRAP_ORIFICE_CATALOG["S4_Dual_08_08"],
            "S2_Single_08": STEAM_TRAP_ORIFICE_CATALOG["S1_Single_06"],
            "S3_Dual_06_06": STEAM_TRAP_ORIFICE_CATALOG["S5_Dual_06_08"],
            "S4_Dual_08_08": STEAM_TRAP_ORIFICE_CATALOG["S2_Single_08"],
            "S5_Dual_06_08": STEAM_TRAP_ORIFICE_CATALOG["S3_Dual_06_06"],
        }
    else:
        raise ValueError(variant)
    out = []
    for orig in rows:
        r = copy.deepcopy(orig)
        if r.get("scenario") == "powertrap":
            _rebuild_powertrap_prompts(r, cat_d)
        out.append(r)
    return out


def _build_abductive_selfplay_pool_from_seen_train(
    train_rows: List[Dict[str, Any]],
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """
    Constructs specification-paired compositional exploration prompts on single-channel 15-60 kHz AE
    strictly from seen nominal training records (zero real unseen-class waveforms accessed).
    Supports rotational holdout across S5_Dual_06_08 (default), S3_Dual_06_06, or S4_Dual_08_08.
    """
    rng = random.Random(seed)
    pt_nom = [r for r in train_rows if r["scenario"] == "powertrap" and r["true_attr_code"] == "A0_NOMINAL_ID"]
    if not pt_nom:
        return []
    seen_set = list(pt_nom[0]["udep"]["seen_classes"])
    unseen_cands = [c for c in STEAM_TRAP_ORIFICE_CATALOG if c not in seen_set]
    unseen_target = unseen_cands[0] if unseen_cands else "S5_Dual_06_08"

    s1_rows = [r for r in pt_nom if r["true_diagnosis"] == "S1_Single_06"]
    s2_rows = [r for r in pt_nom if r["true_diagnosis"] == "S2_Single_08"]
    s3_rows = [r for r in pt_nom if r["true_diagnosis"] == "S3_Dual_06_06"]
    s4_rows = [r for r in pt_nom if r["true_diagnosis"] == "S4_Dual_08_08"]
    s5_rows = [r for r in pt_nom if r["true_diagnosis"] == "S5_Dual_06_08"]

    if unseen_target == "S3_Dual_06_06":
        src_a, src_b = s1_rows, (s5_rows or s4_rows or s1_rows)
    elif unseen_target == "S4_Dual_08_08":
        src_a, src_b = s2_rows, (s5_rows or s3_rows or s2_rows)
    else:
        src_a, src_b = s1_rows, s2_rows
    if not src_a or not src_b:
        return []

    pool = []
    n_syn = min(17, len(src_a), len(src_b))
    for i in range(n_syn):
        ra = src_a[i % len(src_a)]
        rb = src_b[i % len(src_b)]
        rec = copy.deepcopy(rb if unseen_target == "S5_Dual_06_08" else ra)
        u_base = rec["udep"]
        ama, amb = ra["udep"]["anchor_metrics"], rb["udep"]["anchor_metrics"]
        if unseen_target == "S3_Dual_06_06":
            rms_mv = round(1.38 * float(ama["primary_metric"]), 2)
            fc_khz = round(rng.uniform(41.2, 45.8), 2)
            slope_db = round(rng.uniform(3.8, 7.2), 2)
            b_probs = [round(rng.uniform(0.65, 0.96), 4), round(rng.uniform(0.02, 0.22), 4), round(rng.uniform(0.58, 0.92), 4)]
        elif unseen_target == "S4_Dual_08_08":
            rms_mv = round(1.35 * float(ama["primary_metric"]), 2)
            fc_khz = round(rng.uniform(31.2, 35.2), 2)
            slope_db = round(rng.uniform(-2.4, 0.6), 2)
            b_probs = [round(rng.uniform(0.02, 0.22), 4), round(rng.uniform(0.65, 0.96), 4), round(rng.uniform(0.58, 0.92), 4)]
        else:
            rms_mv = round(0.72 * float(amb["primary_metric"]) + 0.35 * float(ama["primary_metric"]), 2)
            fc_khz = round(rng.uniform(29.0, 34.8), 2)
            slope_db = round(rng.uniform(-5.2, -1.2), 2)
            b_probs = [round(rng.uniform(0.55, 0.92), 4), round(rng.uniform(0.58, 0.95), 4), round(rng.uniform(0.58, 0.92), 4)]

        ret_db = round(rng.uniform(9.5, 14.8), 2)
        rec["packet_id"] = f"pkt_proxy_{i:04d}"
        u_base.pop("sample_id", None)
        u_base["seen_classes"] = list(seen_set)
        u_base["id_lock_engaged"] = False
        u_base["prototype_novelty_z"] = round(rng.uniform(4.20, 12.50), 3)
        u_base["ood_energy_z"] = round(rng.uniform(2.10, 6.20), 3)
        u_base["frontend_margin"] = round(rng.uniform(0.62, 0.99), 4)
        u_base["normalized_entropy"] = round(rng.uniform(0.0, 0.04), 4)
        u_base["anchor_metrics"]["primary_metric"] = rms_mv
        u_base["anchor_metrics"]["secondary_metric"] = fc_khz
        u_base["anchor_metrics"]["integrity_metric"] = slope_db
        u_base["anchor_metrics"]["passband_retention_db"] = ret_db
        u_base["anchor_metrics"]["dead_subwin_frac"] = 0.0
        u_base["anchor_metrics"]["subwin_rms_cv"] = round(rng.uniform(0.045, 0.085), 4)
        u_base["anchor_metrics"]["max_clip_pct"] = round(rng.uniform(0.0, 2.5), 2)
        u_base["anchor_metrics"]["e_15_30_pct"] = round(rng.uniform(22.0, 64.0), 2)
        u_base["anchor_metrics"]["e_30_45_pct"] = round(rng.uniform(20.0, 32.0), 2)
        u_base["anchor_metrics"]["e_45_60_pct"] = round(max(5.0, 100.0 - u_base["anchor_metrics"]["e_15_30_pct"] - u_base["anchor_metrics"]["e_30_45_pct"]), 2)
        u_base["extra_heads"]["basis_probs"] = b_probs
        sva = np.array(ra["sig_vec"], dtype=np.float32)
        svb = np.array(rb["sig_vec"], dtype=np.float32)
        sv_mix = 0.65 * sva + 0.35 * svb if unseen_target != "S5_Dual_06_08" else 0.52 * svb + 0.48 * sva
        sv_mix[:128] /= (np.linalg.norm(sv_mix[:128]) + 1e-6)
        sv_mix[158] = math.tanh(u_base["ood_energy_z"] / 3.0)
        sv_mix[159] = math.tanh(u_base["prototype_novelty_z"] / 3.0)
        rec["sig_vec"] = [round(float(x), 5) for x in sv_mix]
        rec["true_diagnosis"] = unseen_target
        rec["true_attr_code"] = "A2_UNSEEN_COMPOUND_DEFECT"
        rec["true_is_fault"] = True
        rec["target_json"] = format_target_response(rec["udep"], unseen_target, "A2_UNSEEN_COMPOUND_DEFECT", True)
        _rebuild_powertrap_prompts(rec, STEAM_TRAP_ORIFICE_CATALOG)
        pool.append(rec)
    return pool


def compute_vanilla_binary_grpo_reward(
    raw_text: str,
    udep: Dict[str, Any],
    true_diagnosis: str,
    true_attr_code: str,
) -> Dict[str, Any]:
    """
    Standard outcome-only binary GRPO reward (w/o physics abductive consistency verifier,
    w/o numerical citation penalty, w/o Stage-1 non-regression flip penalty, w/o Brier term).
    """
    ver = verify_llm_output(raw_text, udep)
    obj = ver["parsed"]
    if obj is None or not ver["valid_schema"]:
        return {"reward": -0.25, "diag_correct": False, "attr_correct": False, "verifier": ver}
    diag_exact = (str(obj["diagnosis"]) == true_diagnosis)
    attr_exact = (str(obj["attribution_code"]) == true_attr_code)
    rw = 0.50 * float(diag_exact) + 0.50 * float(attr_exact)
    return {
        "reward": round(float(rw), 6),
        "diag_correct": diag_exact,
        "attr_correct": attr_exact,
        "joint_verified_correct": bool(diag_exact and attr_exact),
        "brier_component": 0.0,
        "verifier": ver,
    }


def _observable_abductive_prefix(
    u: Dict[str, Any],
    rec: Optional[Dict[str, Any]] = None,
    soft_wrapper: Optional[SoftTokenEmbedWrapper] = None,
    emb_dev: Optional[torch.device] = None,
) -> str:
    """
    Purely observable-driven hypothesis exploration prefix for group slot g = G-1 in Phys-GRPO:
    Consults ONLY `u = rec["udep"]` and continuous signal soft-token subspace observables (ZERO ground-truth label access!).
    IMPORTANT: Must end cleanly at `,` with NO trailing space so BPE tokenization produces native `, "` (token 330)
    rather than standalone space token 220!
    """
    scen = u["scenario"]
    unseen_cat = [c for c in u["candidate_classes"] if c not in u["seen_classes"] and c != "ABSTAIN_UNKNOWN"]
    am = u["anchor_metrics"]
    bp = u.get("extra_heads", {}).get("basis_probs", [0.0, 0.0, 0.0])
    # 1. Epistemic Evidence-Conflict Abstention (A4) checked first using training-calibrated posterior entropy/margin!
    if (
        (scen == "powertrap" and float(u["normalized_entropy"]) >= 0.36 and float(u["frontend_margin"]) <= 0.36)
        or (scen != "powertrap" and float(u["frontend_margin"]) < 0.20 and float(u["normalized_entropy"]) > 0.52)
    ) and "ABSTAIN_UNKNOWN" in u["candidate_classes"]:
        return '{"diagnosis": "ABSTAIN_UNKNOWN", "is_fault": true, "attribution_code": "A4_EVIDENCE_CONFLICT_ABSTAIN",'
    # 2. Seen-Orifice Catalog Abductive Composition (A2): intact single-sensor 15-60 kHz passband with high novelty
    if scen == "powertrap" and unseen_cat and float(u["normalized_entropy"]) < 0.34:
        rms_p = float(am.get("primary_metric", 0.0))
        slp_p = float(am.get("integrity_metric", 0.0))
        ret_p = float(am.get("passband_retention_db", 10.0))
        dead_p = float(am.get("dead_subwin_frac", 0.0))
        cv_p = float(am.get("subwin_rms_cv", 0.08))
        if rms_p >= 120.0 and dead_p < 0.35 and cv_p < 0.50 and ret_p >= 7.5 and float(u["prototype_novelty_z"]) >= 2.50 and (
            (len(bp) == 3 and float(bp[1]) >= 0.42 and float(bp[2]) >= 0.42)
            or (-6.8 < slp_p <= -0.3)
        ):
            cand_sym = unseen_cat[0]
            return f'{{"diagnosis": "{cand_sym}", "is_fault": true, "attribution_code": "A2_UNSEEN_COMPOUND_DEFECT",'
    if soft_wrapper is not None and soft_wrapper.projector.scenario_conditioned and rec is not None and emb_dev is not None and scen in ("cwru", "paderborn"):
        c_sub, p_sub = soft_wrapper.projector.predict_subspace_top1(rec, emb_dev)
        if c_sub and p_sub >= 0.58 and c_sub in u["candidate_classes"]:
            is_f = "false" if c_sub in ("S0_Healthy", "Normal", "Healthy_Bearing") else "true"
            return f'{{"diagnosis": "{c_sub}", "is_fault": {is_f},'
    return ""


def _batched_sequence_mean_logprobs(
    llm: nn.Module,
    prompt_list: List[List[int]],
    gen_list: List[List[int]],
    emb_dev: torch.device,
    pad_id: int,
    soft_wrapper: Optional[SoftTokenEmbedWrapper] = None,
    sig_vecs: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    B = len(prompt_list)
    full_seqs = [p + g for p, g in zip(prompt_list, gen_list)]
    max_l = max(len(s) for s in full_seqs)
    inp = torch.full((B, max_l), pad_id, dtype=torch.long, device=emb_dev)
    att = torch.zeros((B, max_l), dtype=torch.long, device=emb_dev)
    for b, s in enumerate(full_seqs):
        off = max_l - len(s)
        inp[b, off:] = torch.tensor(s, dtype=torch.long, device=emb_dev)
        att[b, off:] = 1

    if soft_wrapper is not None:
        soft_wrapper.active_sig_vecs = sig_vecs
    out_obj = llm(input_ids=inp, attention_mask=att, use_cache=False)
    logits = out_obj.logits
    if soft_wrapper is not None:
        soft_wrapper.active_sig_vecs = None

    mean_lps = []
    for b, (p_ids, g_ids) in enumerate(zip(prompt_list, gen_list)):
        sl = len(p_ids) + len(g_ids)
        off = max_l - sl
        Lp = len(p_ids)
        Lg = len(g_ids)
        pred_logits = logits[b, off + Lp - 1 : off + Lp + Lg - 1, :]
        lps = F.log_softmax(pred_logits.float(), dim=-1)
        tgt = torch.tensor(g_ids, dtype=torch.long, device=logits.device)
        tok_lp = lps.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
        mean_lps.append(tok_lp.mean())
    del out_obj, logits
    return torch.stack(mean_lps, dim=0)


def train_graded_phys_grpo(
    llm: nn.Module,
    injected: List[Tuple[nn.Module, str, ToggleLoRALinear]],
    soft_wrapper: Optional[SoftTokenEmbedWrapper],
    sft_ref_snapshot: Dict[str, Any],
    tokenizer,
    train_rows: List[Dict[str, Any]],
    val_rows: List[Dict[str, Any]],
    mode: str,
    steps: int = 48,
    prompts_per_step: int = 4,
    group_size: int = 4,
    lr: float = 7.0e-6,
    kl_beta: float = 0.06,
    seed: int = 42,
    use_phys_reward: bool = True,
    use_obs_prefix: bool = True,
    use_anchor_reg: bool = True,
    use_non_reg: bool = True,
) -> Dict[str, Any]:
    """
    Batched Schema-Gated Canonical-BPE Physics-Abductive Phys-GRPO:
      - Generates `prompts_per_step * group_size = 16` parallel rollouts per step (`3` pure on-policy rollouts + `1`
        observable-driven hypothesis exploration rollout) on hard unlocked & seen-orifice abductive prompts.
      - Canonically re-tokenizes completed JSON outputs (zero BPE boundary split artifacts!) and gates policy
        updates strictly on schema-valid rollouts with damped negative advantages (`0.12`) and KL anchoring.
    """
    set_seed(seed)
    emb_dev = llm.get_input_embeddings().weight.device
    ph_id = soft_wrapper.placeholder_id if soft_wrapper is not None else None
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    trainable = [p for p in llm.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)
    sched_rl = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=max(lr * 0.15, 2.0e-6))
    use_scen_sub = bool(soft_wrapper is not None and soft_wrapper.projector.scenario_conditioned and mode.startswith("unidiag"))

    obs_train_rows = [r for r in train_rows if not bool(r.get("is_inner_compositional_fold", False))]
    loocv_abduct_rows = [r for r in train_rows if bool(r.get("is_inner_compositional_fold", False))]
    if not obs_train_rows:
        obs_train_rows = list(train_rows)

    # Validation pool uses clean observed `obs_val_rows` (excluding inner seen-class compositional relabelings) + composite (S1+S2) prompts
    obs_val_rows = [r for r in val_rows if not bool(r.get("is_inner_compositional_fold", False))] or list(val_rows)
    abduct_val = _build_abductive_selfplay_pool_from_seen_train(obs_val_rows, seed=seed + 777)[:16]
    val_for_rl = list(obs_val_rows) + abduct_val

    def _val_sbf1_only(ev_d: Dict[str, Any]) -> float:
        ps = ev_d.get("per_scenario", {})
        if all(sc in ps for sc in ("powertrap", "cwru", "paderborn")):
            return (ps["powertrap"]["diag_prf"]["f1"] + ps["cwru"]["diag_prf"]["f1"] + ps["paderborn"]["diag_prf"]["f1"]) / 3.0
        return float(ev_d["sys_diag_prf"]["f1"])

    def _val_rl_obj(ev_d: Dict[str, Any]) -> float:
        sbf1 = _val_sbf1_only(ev_d)
        return 0.58 * sbf1 + 0.34 * float(ev_d["sys_attr_prf"]["f1"]) + 0.08 * float(ev_d["unseen_S5_06_08_joint_recall"])

    if hasattr(llm, "gradient_checkpointing_disable"):
        llm.gradient_checkpointing_disable()
    val_sft = evaluate_moe_corpus(llm, tokenizer, val_for_rl, mode=mode, soft_wrapper=soft_wrapper, batch_size=64, profile_hw=False, skip_locked_gen=True)
    init_sbf1 = _val_sbf1_only(val_sft)
    best_val_score = _val_rl_obj(val_sft)
    best_snap = copy.deepcopy(sft_ref_snapshot)
    print(f"  [Phys-GRPO INIT SFT VAL] ScenBalF1={init_sbf1:.2f}% DiagF1={val_sft['sys_diag_prf']['f1']}% AttrF1={val_sft['sys_attr_prf']['f1']}% AbductS5={val_sft['unseen_S5_06_08_joint_recall']}% (J={best_val_score:.2f})", flush=True)

    hard_unlocked = []
    clean_unlocked = []
    for r in obs_train_rows:
        if not r["udep"]["id_lock_engaged"]:
            if r["udep"]["frontend_top1"] != r["true_diagnosis"]:
                hard_unlocked.append(r)
            else:
                clean_unlocked.append(r)
    if len(hard_unlocked) < 16:
        hard_unlocked = [r for r in obs_train_rows if not r["udep"]["id_lock_engaged"]] or list(obs_train_rows)
    if not clean_unlocked:
        clean_unlocked = [r for r in obs_train_rows if r["udep"]["frontend_top1"] == r["true_diagnosis"]] or list(obs_train_rows)
    pair_abduct_pool = _build_abductive_selfplay_pool_from_seen_train(obs_train_rows, seed=seed)
    abduct_pool = list(pair_abduct_pool) if pair_abduct_pool else list(loocv_abduct_rows)
    a4_unlocked = [r for r in obs_train_rows if r["true_attr_code"] == "A4_EVIDENCE_CONFLICT_ABSTAIN" and not r["udep"]["id_lock_engaged"]]
    if use_phys_reward:
        verified_abduct_anchors = [
            r for r in abduct_pool
            if verify_llm_output(r["target_json"], r["udep"])["valid_schema"]
        ] or list(abduct_pool)
    else:
        verified_abduct_anchors = list(abduct_pool)
    rl_pool = hard_unlocked + abduct_pool

    history = []
    active_groups = 0

    for st in range(steps):
        batch_recs = []
        for i in range(prompts_per_step):
            if i == 0 and abduct_pool:
                batch_recs.append(random.choice(abduct_pool))
            elif i == 1:
                if a4_unlocked and (st % 2 == 0):
                    batch_recs.append(random.choice(a4_unlocked))
                elif abduct_pool:
                    batch_recs.append(random.choice(abduct_pool))
                else:
                    batch_recs.append(random.choice(rl_pool))
            elif i == 2 and hard_unlocked:
                batch_recs.append(random.choice(hard_unlocked))
            elif i == prompts_per_step - 1 and clean_unlocked:
                batch_recs.append(random.choice(clean_unlocked))
            else:
                batch_recs.append(random.choice(rl_pool))

        base_prompts: List[List[int]] = []
        gen_inputs: List[List[int]] = []
        pref_str_list: List[str] = []
        is_on_policy: List[bool] = []
        exp_recs: List[Dict[str, Any]] = []

        for rec in batch_recs:
            sp, up = get_prompts_for_mode(rec, mode)
            pid, _ = build_chat_ids(tokenizer, sp, up, None, soft_placeholder_id=ph_id)
            obs_pref = _observable_abductive_prefix(rec["udep"], rec=rec, soft_wrapper=soft_wrapper, emb_dev=emb_dev) if use_obs_prefix else ""
            obs_pref_ids = tokenizer(obs_pref, add_special_tokens=False).input_ids if obs_pref else []
            for g_i in range(group_size):
                base_prompts.append(pid)
                exp_recs.append(rec)
                if g_i == group_size - 1 and len(obs_pref_ids) > 0:
                    gen_inputs.append(pid + obs_pref_ids)
                    pref_str_list.append(obs_pref)
                    is_on_policy.append(False)
                else:
                    gen_inputs.append(pid)
                    pref_str_list.append("")
                    is_on_policy.append(True)

        B_tot = len(gen_inputs)
        max_p = max(len(s) for s in gen_inputs)
        inp_p = torch.full((B_tot, max_p), pad_id, dtype=torch.long, device=emb_dev)
        att_p = torch.zeros((B_tot, max_p), dtype=torch.long, device=emb_dev)
        for b, s in enumerate(gen_inputs):
            inp_p[b, max_p - len(s) :] = torch.tensor(s, dtype=torch.long, device=emb_dev)
            att_p[b, max_p - len(s) :] = 1

        sig_tot = extract_mode_signal_tensor(exp_recs, mode, emb_dev) if soft_wrapper is not None else None
        if hasattr(llm, "gradient_checkpointing_disable"):
            llm.gradient_checkpointing_disable()
        llm.eval()
        with torch.no_grad():
            if soft_wrapper is not None:
                soft_wrapper.active_sig_vecs = sig_tot
            gen_out = llm.generate(
                input_ids=inp_p,
                attention_mask=att_p,
                max_new_tokens=215,
                do_sample=True,
                temperature=0.55,
                top_p=0.90,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            if soft_wrapper is not None:
                soft_wrapper.active_sig_vecs = None

        gen_seqs: List[List[int]] = []
        valid_flags: List[bool] = []
        rewards_all: List[float] = []
        onpol_rewards: List[float] = []
        onpol_phys: List[float] = []
        onpol_clean_cnt, onpol_tot = 0, 0

        for b in range(B_tot):
            cont_seq = gen_out[b, max_p:].tolist()
            if tokenizer.eos_token_id in cont_seq:
                cont_no_eos = cont_seq[: cont_seq.index(tokenizer.eos_token_id)]
            else:
                cont_no_eos = cont_seq
            cont_txt = tokenizer.decode(cont_no_eos, skip_special_tokens=True)
            p_str_b = pref_str_list[b]
            if p_str_b:
                txt = p_str_b + (" " + cont_txt.lstrip() if cont_txt else "")
            else:
                txt = cont_txt
            txt_clean = txt.strip()
            g_seq = tokenizer(txt_clean + tokenizer.eos_token, add_special_tokens=False).input_ids if txt_clean else [tokenizer.eos_token_id]

            rc = exp_recs[b]
            if use_phys_reward:
                sc = compute_graded_grpo_reward(
                    txt_clean, rc["udep"], rc["true_diagnosis"], rc["true_attr_code"], rc["true_is_fault"],
                    use_non_regression=use_non_reg,
                )
            else:
                sc = compute_vanilla_binary_grpo_reward(txt_clean, rc["udep"], rc["true_diagnosis"], rc["true_attr_code"])
            gen_seqs.append(g_seq)
            is_val_schema = bool(sc["verifier"]["valid_schema"] and len(g_seq) <= 230)
            valid_flags.append(is_val_schema)
            rw = float(sc["reward"])
            pc = float(sc["verifier"]["phys_consistency"])
            clean_ok = bool(sc["verifier"]["numerical_grounded"] and sc["verifier"]["logic_consistent"])
            rewards_all.append(rw)
            if is_on_policy[b]:
                onpol_tot += 1
                onpol_rewards.append(rw)
                onpol_phys.append(pc)
                if clean_ok:
                    onpol_clean_cnt += 1

        adv_list: List[float] = []
        keep_indices: List[int] = []
        g_stds = []
        for p_i in range(prompts_per_step):
            g_r = np.array(rewards_all[p_i * group_size : (p_i + 1) * group_size], dtype=np.float64)
            sd = float(np.std(g_r))
            g_stds.append(sd)
            if sd >= 1e-4:
                active_groups += 1
                adv_g = (g_r - float(np.mean(g_r))) / (sd + 1e-3)
                for j in range(group_size):
                    idx_full = p_i * group_size + j
                    # Strictly gate updates to schema-valid canonical JSON sequences!
                    if valid_flags[idx_full]:
                        a_val = float(adv_g[j])
                        a_eff = min(a_val, 1.6) if a_val >= 0.0 else max(a_val * 0.12, -0.20)
                        if abs(a_eff) >= 1e-3:
                            keep_indices.append(idx_full)
                            adv_list.append(a_eff)

        if hasattr(llm, "gradient_checkpointing_enable"):
            llm.gradient_checkpointing_enable()
        llm.train()
        if soft_wrapper is not None and soft_wrapper.projector.scenario_conditioned:
            soft_wrapper.projector.scen_adapters.eval()
        opt.zero_grad(set_to_none=True)

        if keep_indices:
            sub_prompts = [base_prompts[k] for k in keep_indices]
            sub_gens = [gen_seqs[k] for k in keep_indices]
            sub_sigs = sig_tot[keep_indices] if sig_tot is not None else None

            cur_snap = snapshot_trainable_state(injected, soft_wrapper)
            K_sub = len(keep_indices)
            with torch.no_grad():
                load_trainable_state(injected, soft_wrapper, sft_ref_snapshot)
                ref_chunks = []
                for c0 in range(0, K_sub, 4):
                    c1 = min(c0 + 4, K_sub)
                    ref_chunks.append(
                        _batched_sequence_mean_logprobs(
                            llm, sub_prompts[c0:c1], sub_gens[c0:c1], emb_dev, pad_id, soft_wrapper,
                            sub_sigs[c0:c1] if sub_sigs is not None else None
                        ).detach()
                    )
                ref_lps = torch.cat(ref_chunks, dim=0)
                load_trainable_state(injected, soft_wrapper, cur_snap)

            llm.train()
            if soft_wrapper is not None and soft_wrapper.projector.scenario_conditioned:
                soft_wrapper.projector.scen_adapters.eval()
            adv_tensor = torch.tensor(adv_list, dtype=torch.float32, device=emb_dev)

            for m0 in range(0, K_sub, 4):
                m1 = min(m0 + 4, K_sub)
                cur_lps = _batched_sequence_mean_logprobs(
                    llm, sub_prompts[m0:m1], sub_gens[m0:m1], emb_dev, pad_id, soft_wrapper,
                    sub_sigs[m0:m1] if sub_sigs is not None else None
                )
                adv_mb = adv_tensor[m0:m1].to(cur_lps.device)
                diff = torch.clamp(ref_lps[m0:m1].to(cur_lps.device) - cur_lps, -3.0, 3.0)
                kl_est = torch.exp(diff) - diff - 1.0
                loss_mb = (0.45 if use_anchor_reg else 1.0) * (-adv_mb * cur_lps + kl_beta * kl_est).sum() / max(K_sub, 1)
                loss_mb.backward()

        # Anchor-regularized verified abductive + observed distribution stabilization (GRPO-ptx, prevents A1/bearing drift!)
        if use_anchor_reg:
            anchor_obs = random.sample(obs_train_rows, min(6, len(obs_train_rows)))
            anchor_a4 = random.sample(a4_unlocked, min(1, len(a4_unlocked))) if a4_unlocked else []
            anchor_abd = random.sample(verified_abduct_anchors, min(2, len(verified_abduct_anchors))) if verified_abduct_anchors else []
            anchor_all = anchor_obs + anchor_a4 + anchor_abd
            random.shuffle(anchor_all)
            n_anc_mb = max(1, (len(anchor_all) + 3) // 4)
            for a0 in range(0, len(anchor_all), 4):
                arecs = anchor_all[a0 : a0 + 4]
                a_inp, a_att, a_lbl = _collate_sft_batch(
                    arecs, tokenizer, mode, ph_id, mask_prob=(0.85 if use_scen_sub else 0.0),
                    emb_dev=emb_dev, cwru_only_mask=use_scen_sub
                )
                if soft_wrapper is not None:
                    soft_wrapper.active_sig_vecs = extract_mode_signal_tensor(arecs, mode, emb_dev)
                a_out = llm(input_ids=a_inp, attention_mask=a_att, labels=a_lbl, use_cache=False)
                if soft_wrapper is not None:
                    soft_wrapper.active_sig_vecs = None
                a_loss = (0.75 * a_out.loss) / n_anc_mb
                del a_out
                a_loss.backward()

        nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        sched_rl.step()
        opt.zero_grad(set_to_none=True)

        r_mean = float(np.mean(onpol_rewards)) if onpol_rewards else float(np.mean(rewards_all))
        p_mean = float(np.mean(onpol_phys)) if onpol_phys else 0.0
        history.append(
            {
                "step": st + 1,
                "reward_mean": round(r_mean, 4),
                "reward_std": round(float(np.mean(g_stds)), 4),
                "phys_consistency_mean": round(p_mean, 4),
                "verifier_clean_frac": round(onpol_clean_cnt / max(onpol_tot, 1), 3),
            }
        )
        if (st + 1) % 8 == 0 or st == 0:
            print(f"  [Phys-GRPO | mode={mode}] Step {st+1}/{steps} | OnPolicyReward={r_mean:.4f} PhysCons={p_mean:.4f} VerClean={onpol_clean_cnt}/{onpol_tot}", flush=True)

        if (st + 1) in (8, 16, 24, steps):
            if hasattr(llm, "gradient_checkpointing_disable"):
                llm.gradient_checkpointing_disable()
            v_cur = evaluate_moe_corpus(llm, tokenizer, val_for_rl, mode=mode, soft_wrapper=soft_wrapper, batch_size=64, profile_hw=False, skip_locked_gen=True)
            cur_sbf1 = _val_sbf1_only(v_cur)
            sc_v = _val_rl_obj(v_cur)
            print(f"  [Phys-GRPO VAL CHECK @ {st+1}] ScenBalF1={cur_sbf1:.2f}% DiagF1={v_cur['sys_diag_prf']['f1']}% AttrF1={v_cur['sys_attr_prf']['f1']}% AbductS5={v_cur['unseen_S5_06_08_joint_recall']}% (J={sc_v:.2f} vs best={best_val_score:.2f})", flush=True)
            non_reg_ok = (cur_sbf1 >= init_sbf1 - 0.15) if (use_phys_reward and use_non_reg) else True
            if sc_v >= best_val_score and non_reg_ok:
                best_val_score = sc_v
                best_snap = snapshot_trainable_state(injected, soft_wrapper)

    load_trainable_state(injected, soft_wrapper, best_snap)
    return {
        "grpo_steps": steps,
        "prompts_per_step": prompts_per_step,
        "group_size": group_size,
        "total_rollouts": steps * prompts_per_step * group_size,
        "active_prompt_groups": active_groups,
        "first6_reward_mean": round(float(np.mean([h["reward_mean"] for h in history[:6]])), 4),
        "last6_reward_mean": round(float(np.mean([h["reward_mean"] for h in history[-6:]])), 4),
        "first6_phys_consistency": round(float(np.mean([h["phys_consistency_mean"] for h in history[:6]])), 4),
        "last6_phys_consistency": round(float(np.mean([h["phys_consistency_mean"] for h in history[-6:]])), 4),
        "history": history,
    }


# ---------------------------------------------------------------------------
# 3. Comprehensive Evaluation + Same-Task Benchmark Suites + Flip & Case-Study Audit
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_moe_corpus(
    llm: nn.Module,
    tokenizer,
    eval_rows: List[Dict[str, Any]],
    mode: str,
    soft_wrapper: Optional[SoftTokenEmbedWrapper] = None,
    batch_size: int = 24,
    profile_hw: bool = True,
    disable_id_lock: bool = False,
    skip_locked_gen: bool = False,
) -> Dict[str, Any]:
    llm.eval()
    emb_dev = llm.get_input_embeddings().weight.device
    ph_id = soft_wrapper.placeholder_id if soft_wrapper is not None else None
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    hw_profile = {}
    if profile_hw and torch.cuda.is_available() and len(eval_rows) > 0:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        sp0, up0 = get_prompts_for_mode(eval_rows[0], mode)
        p0, _ = build_chat_ids(tokenizer, sp0, up0, None, soft_placeholder_id=ph_id)
        inp0 = torch.tensor([p0], dtype=torch.long, device=emb_dev)
        att0 = torch.ones_like(inp0)
        sig0 = extract_mode_signal_tensor([eval_rows[0]], mode, emb_dev) if soft_wrapper is not None else None

        if soft_wrapper is not None:
            soft_wrapper.active_sig_vecs = sig0
        _ = llm.generate(input_ids=inp0, attention_mask=att0, max_new_tokens=8, do_sample=False, pad_token_id=tokenizer.eos_token_id)
        torch.cuda.synchronize()

        t_pf = time.perf_counter()
        if soft_wrapper is not None:
            soft_wrapper.active_sig_vecs = sig0
        _ = llm.generate(input_ids=inp0, attention_mask=att0, max_new_tokens=1, do_sample=False, pad_token_id=tokenizer.eos_token_id)
        torch.cuda.synchronize()
        ttft_ms = (time.perf_counter() - t_pf) * 1000.0

        t_dc = time.perf_counter()
        if soft_wrapper is not None:
            soft_wrapper.active_sig_vecs = sig0
        g64 = llm.generate(input_ids=inp0, attention_mask=att0, max_new_tokens=64, do_sample=False, pad_token_id=tokenizer.eos_token_id)
        torch.cuda.synchronize()
        if soft_wrapper is not None:
            soft_wrapper.active_sig_vecs = None

        n_gen = max(1, g64.shape[1] - inp0.shape[1] - 1)
        tpot_ms = max(1.0, ((time.perf_counter() - t_dc) * 1000.0 - ttft_ms) / n_gen)
        alloc_gib, peak_gib = get_gpu_vram_gib()
        n_params_b = sum(p.numel() for p in llm.parameters()) / 1e9
        if soft_wrapper is not None:
            n_params_b += sum(p.numel() for p in soft_wrapper.projector.parameters()) / 1e9
        hw_profile = {
            "total_params_B": round(n_params_b, 3),
            "vram_allocated_gib": alloc_gib,
            "vram_peak_gib": peak_gib,
            "prefill_ttft_ms": round(ttft_ms, 2),
            "decode_tpot_ms": round(tpot_ms, 2),
        }

    raw_diag_preds, sys_diag_preds, true_diags = [], [], []
    raw_attr_preds, sys_attr_preds, true_attrs = [], [], []
    ver_valid_cnt, num_halluc_cnt, logic_viol_cnt = 0, 0, 0
    phys_logic_conflict_cnt, action_inconsist_cnt, wrong_action_gt_cnt = 0, 0, 0
    phys_cons_scores = []

    # Track BOTH locked-subset flips AND full-corpus unconstrained LLM flips vs Stage-1!
    full_raw_pos_gains, full_raw_neg_flips = 0, 0
    sys_pos_gains, sys_neg_flips = 0, 0
    fe_correct_tot, fe_wrong_tot = 0, 0
    locked_total, unlocked_total = 0, 0
    safety_fault_total, safety_fault_missed = 0, 0
    brier_losses = []

    by_scenario: Dict[str, List[Tuple[str, str, str, str]]] = defaultdict(list)
    by_suite: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
    unseen_s5_hits, unseen_s5_total = 0, 0
    case_study_by_attr: Dict[str, Dict[str, Any]] = {}

    use_guardrail_global = (not disable_id_lock) and (mode.startswith("unidiag") or mode.startswith("pruned"))
    fast_lock_bypass = bool(skip_locked_gen and use_guardrail_global)
    pre_texts: Dict[int, str] = {}
    if fast_lock_bypass:
        unlocked_indices = [idx_r for idx_r, r_item in enumerate(eval_rows) if not r_item["udep"]["id_lock_engaged"]]
    else:
        unlocked_indices = list(range(len(eval_rows)))

    t_start = time.perf_counter()
    for b0 in range(0, len(unlocked_indices), batch_size):
        b_idx = unlocked_indices[b0 : b0 + batch_size]
        batch = [eval_rows[ii] for ii in b_idx]
        p_seqs = []
        for r in batch:
            sp, up = get_prompts_for_mode(r, mode)
            pid, _ = build_chat_ids(tokenizer, sp, up, None, soft_placeholder_id=ph_id)
            p_seqs.append(pid)

        max_l = max(len(s) for s in p_seqs)
        inp_ids = torch.full((len(batch), max_l), tokenizer.pad_token_id, dtype=torch.long, device=emb_dev)
        att_msk = torch.zeros((len(batch), max_l), dtype=torch.long, device=emb_dev)
        for bi, s in enumerate(p_seqs):
            inp_ids[bi, max_l - len(s) :] = torch.tensor(s, dtype=torch.long, device=emb_dev)
            att_msk[bi, max_l - len(s) :] = 1

        if soft_wrapper is not None:
            soft_wrapper.active_sig_vecs = extract_mode_signal_tensor(batch, mode, emb_dev)
        gen_max_toks = 260 if mode == "zero_shot_udep" else 215
        gen = llm.generate(
            input_ids=inp_ids,
            attention_mask=att_msk,
            max_new_tokens=gen_max_toks,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        if soft_wrapper is not None:
            soft_wrapper.active_sig_vecs = None
        for bi, orig_idx in enumerate(b_idx):
            g_toks = gen[bi, max_l:].tolist()
            if tokenizer.eos_token_id in g_toks:
                g_toks = g_toks[: g_toks.index(tokenizer.eos_token_id)]
            pre_texts[orig_idx] = tokenizer.decode(g_toks, skip_special_tokens=True)

    for idx_r, r in enumerate(eval_rows):
        if True:
            udep = r["udep"]
            if fast_lock_bypass and udep["id_lock_engaged"]:
                txt = format_target_response(udep, udep["frontend_top1"], "A0_NOMINAL_ID", udep["frontend_top1"] not in ("S0_Healthy", "Normal", "Healthy_Bearing"))
            else:
                txt = pre_texts[idx_r]
            ver = verify_llm_output(txt, udep)
            parsed = ver["parsed"]
            phys_cons_scores.append(float(ver["phys_consistency"]))

            if ver["valid_schema"]:
                ver_valid_cnt += 1
            if not ver["numerical_grounded"]:
                num_halluc_cnt += 1
            if not ver["logic_consistent"]:
                logic_viol_cnt += 1
            if not ver.get("phys_logic_consistent", ver["logic_consistent"]):
                phys_logic_conflict_cnt += 1
            if not ver.get("action_consistent", True):
                action_inconsist_cnt += 1

            raw_d = str(parsed["diagnosis"]) if (parsed and "diagnosis" in parsed) else "INVALID"
            raw_a = str(parsed["attribution_code"]) if (parsed and "attribution_code" in parsed and parsed["attribution_code"] in ATTRIBUTION_CODES) else "A4_EVIDENCE_CONFLICT_ABSTAIN"
            raw_flt = bool(parsed["is_fault"]) if (parsed and isinstance(parsed.get("is_fault"), bool)) else True
            raw_conf = float(parsed["confidence"]) if (parsed and isinstance(parsed.get("confidence"), (int, float)) and not isinstance(parsed.get("confidence"), bool)) else 0.50
            raw_conf = min(max(raw_conf, 0.01), 0.99)
            raw_act = str(parsed.get("maintenance_action", "")).strip() if parsed else ""

            use_guardrail = (not disable_id_lock) and (mode.startswith("unidiag") or mode.startswith("pruned"))
            if use_guardrail and udep["id_lock_engaged"]:
                sys_d = udep["frontend_top1"]
                sys_a = "A0_NOMINAL_ID"
                sys_flt = sys_d not in ("S0_Healthy", "Normal", "Healthy_Bearing")
                sys_conf = min(max(float(udep["frontend_top1_prob"]), 0.75), 0.98)
                sys_act = canonical_action_for(udep["scenario"], sys_d, sys_a, sys_flt)
            elif use_guardrail and (not ver["valid_schema"]):
                fb = rule_verifier_predict(udep)
                sys_d, sys_a, sys_flt, sys_conf = fb["diagnosis"], fb["attribution_code"], fb["is_fault"], fb["confidence"]
                sys_act = fb["maintenance_action"]
            else:
                sys_d, sys_a, sys_flt, sys_conf = raw_d, raw_a, raw_flt, raw_conf
                sys_act = raw_act

            gt_d = r["true_diagnosis"]
            gt_a = r["true_attr_code"]
            gt_f = r["true_is_fault"]
            gt_act = canonical_action_for(udep["scenario"], gt_d, gt_a, gt_f)
            if sys_act != gt_act:
                wrong_action_gt_cnt += 1

            raw_diag_preds.append(raw_d); sys_diag_preds.append(sys_d); true_diags.append(gt_d)
            raw_attr_preds.append(raw_a); sys_attr_preds.append(sys_a); true_attrs.append(gt_a)

            fe_ok = (udep["frontend_top1"] == gt_d)
            raw_ok = (raw_d == gt_d)
            sys_ok = (sys_d == gt_d)
            if fe_ok:
                fe_correct_tot += 1
                if not raw_ok:
                    full_raw_neg_flips += 1
                if not sys_ok:
                    sys_neg_flips += 1
            else:
                fe_wrong_tot += 1
                if raw_ok:
                    full_raw_pos_gains += 1
                if sys_ok:
                    sys_pos_gains += 1

            if udep["id_lock_engaged"]:
                locked_total += 1
            else:
                unlocked_total += 1

            if gt_f:
                safety_fault_total += 1
                if not sys_flt:
                    safety_fault_missed += 1

            if gt_a == "A2_UNSEEN_COMPOUND_DEFECT" and gt_d not in udep["seen_classes"]:
                unseen_s5_total += 1
                if sys_d == gt_d and sys_a == "A2_UNSEEN_COMPOUND_DEFECT":
                    unseen_s5_hits += 1

            joint_hit = 1.0 if (sys_d == gt_d and sys_a == gt_a) else 0.0
            brier_losses.append((sys_conf - joint_hit) ** 2)
            by_scenario[r["scenario"]].append((gt_d, sys_d, gt_a, sys_a))
            if r.get("bench_suite"):
                by_suite[r["bench_suite"]].append((gt_d, sys_d))

            if gt_a not in case_study_by_attr and (not udep["id_lock_engaged"]) and ver["valid_schema"]:
                case_study_by_attr[gt_a] = {
                    "packet_id": r.get("packet_id", "pkt_case"),
                    "scenario": r["scenario"],
                    "frontend_top1": udep["frontend_top1"],
                    "true_diag": gt_d,
                    "true_attr": gt_a,
                    "pred_diag": sys_d,
                    "pred_attr": sys_a,
                    "phys_consistency": ver["phys_consistency"],
                    "raw_json_output": txt[:550],
                }

    N = max(len(eval_rows), 1)
    sys_diag_prf = classification_metrics_pct(true_diags, sys_diag_preds)
    raw_diag_prf = classification_metrics_pct(true_diags, raw_diag_preds)
    sys_attr_prf = classification_metrics_pct(true_attrs, sys_attr_preds, labels=ATTRIBUTION_CODES)
    raw_attr_prf = classification_metrics_pct(true_attrs, raw_attr_preds, labels=ATTRIBUTION_CODES)

    per_attr_f1 = {
        code: round(float(idx_val * 100.0), 2)
        for code, idx_val in zip(ATTRIBUTION_CODES, per_class_f1_np(true_attrs, sys_attr_preds, labels=ATTRIBUTION_CODES))
    }

    scen_breakdown = {}
    for sc, quads in sorted(by_scenario.items()):
        yd_t, yd_p = [q[0] for q in quads], [q[1] for q in quads]
        ya_t, ya_p = [q[2] for q in quads], [q[3] for q in quads]
        scen_breakdown[sc] = {
            "n": len(quads),
            "diag_prf": classification_metrics_pct(yd_t, yd_p, labels=sorted(set(yd_t))),
            "attr_prf": classification_metrics_pct(ya_t, ya_p, labels=sorted(set(ya_t))),
        }

    suite_breakdown = {}
    pu_fold_win_accs, pu_fold_win_precs, pu_fold_win_recs, pu_fold_win_f1s, pu_fold_rec4s_f1s = [], [], [], [], []
    for st_name, pairs in sorted(by_suite.items()):
        yt = [p[0] for p in pairs]
        yp = [p[1] for p in pairs]
        uniq_l = sorted(set(yt))
        sprf = classification_metrics_pct(yt, yp, labels=uniq_l)
        suite_breakdown[st_name] = {"n": len(pairs), **sprf}
        if st_name.startswith("PU_5Fold_Entity_F"):
            pu_fold_win_accs.append(sprf["acc"])
            pu_fold_win_precs.append(sprf["precision"])
            pu_fold_win_recs.append(sprf["recall"])
            pu_fold_win_f1s.append(sprf["f1"])
            # 4-second recording-level majority vote across each consecutive 6-window block!
            n_rec = len(pairs) // 6
            if n_rec > 0:
                rec_yt, rec_yp = [], []
                for ri in range(n_rec):
                    blk = pairs[ri * 6 : (ri + 1) * 6]
                    rec_yt.append(blk[0][0])
                    votes = [b[1] for b in blk]
                    rec_yp.append(max(set(votes), key=votes.count))
                r_prf = classification_metrics_pct(rec_yt, rec_yp, labels=uniq_l)
                pu_fold_rec4s_f1s.append(r_prf["f1"])

    if pu_fold_win_f1s:
        suite_breakdown["PU_5Fold_Aggregated"] = {
            "n_folds": len(pu_fold_win_f1s),
            "acc": round(float(np.mean(pu_fold_win_accs)), 2),
            "precision": round(float(np.mean(pu_fold_win_precs)), 2),
            "recall": round(float(np.mean(pu_fold_win_recs)), 2),
            "win_f1": round(float(np.mean(pu_fold_win_f1s)), 2),
            "rec_4s_f1": round(float(np.mean(pu_fold_rec4s_f1s)), 2) if pu_fold_rec4s_f1s else round(float(np.mean(pu_fold_win_f1s)), 2),
        }

    return {
        "mode": mode,
        "n_eval": len(eval_rows),
        "eval_wall_sec": round(time.perf_counter() - t_start, 2),
        "sys_diag_acc": sys_diag_prf["acc"],
        "sys_diag_prf": sys_diag_prf,
        "raw_llm_diag_acc": raw_diag_prf["acc"],
        "raw_llm_diag_prf": raw_diag_prf,
        "sys_attr_macro_f1": sys_attr_prf["f1"],
        "sys_attr_prf": sys_attr_prf,
        "raw_llm_attr_macro_f1": raw_attr_prf["f1"],
        "raw_llm_attr_prf": raw_attr_prf,
        "per_attribution_f1": per_attr_f1,
        "unseen_S5_06_08_joint_recall": round(unseen_s5_hits / max(unseen_s5_total, 1) * 100.0, 2),
        "schema_valid_pct": round(ver_valid_cnt / N * 100.0, 2),
        "numerical_hallucination_pct": round(num_halluc_cnt / N * 100.0, 2),
        "phys_logic_conflict_pct": round(phys_logic_conflict_cnt / N * 100.0, 2),
        "action_inconsistent_pct": round(action_inconsist_cnt / N * 100.0, 2),
        "wrong_action_vs_gt_pct": round(wrong_action_gt_cnt / N * 100.0, 2),
        "logic_violation_pct": round(logic_viol_cnt / N * 100.0, 2),
        "mean_phys_consistency_pct": round(float(np.mean(phys_cons_scores)) * 100.0, 2) if phys_cons_scores else 0.0,
        "safety_fault_fnr_pct": round(safety_fault_missed / max(safety_fault_total, 1) * 100.0, 3),
        "flip_analysis": {
            "total_packets": len(eval_rows),
            "locked_packets": locked_total,
            "unlocked_packets": unlocked_total,
            "system_positive_rescue_cnt": sys_pos_gains,
            "system_positive_rescue_rate_on_fe_errors_pct": round(sys_pos_gains / max(fe_wrong_tot, 1) * 100.0, 2),
            "system_negative_flip_cnt": sys_neg_flips,
            "system_negative_flip_rate_on_fe_correct_pct": round(sys_neg_flips / max(fe_correct_tot, 1) * 100.0, 2),
            "unconstrained_raw_llm_positive_rescue_cnt": full_raw_pos_gains,
            "unconstrained_raw_llm_negative_flip_cnt": full_raw_neg_flips,
            "unconstrained_raw_llm_negative_flip_rate_pct": round(full_raw_neg_flips / max(fe_correct_tot, 1) * 100.0, 2),
        },
        "brier_calibration_error": round(float(np.mean(brier_losses)), 4),
        "per_scenario": scen_breakdown,
        "per_bench_suite": suite_breakdown,
        "hardware_profile": hw_profile,
        "case_study_examples": case_study_by_attr,
        "diag_correct_vec": [int(p == g) for p, g in zip(sys_diag_preds, true_diags)],
        "attr_correct_vec": [int(p == g) for p, g in zip(sys_attr_preds, true_attrs)],
        "sys_diag_preds": sys_diag_preds,
        "sys_attr_preds": sys_attr_preds,
        "raw_diag_preds": raw_diag_preds,
        "raw_attr_preds": raw_attr_preds,
    }


# ---------------------------------------------------------------------------
# 4. 100% Exact Physical Expert Slicing (`AttrRisk-Prune` vs `Freq-Prune`) & Cold Reload
# ---------------------------------------------------------------------------

@torch.no_grad()
def profile_moe_routing_on_val(
    llm: nn.Module,
    tokenizer,
    val_rows: List[Dict[str, Any]],
    mode: str,
    soft_wrapper: Optional[SoftTokenEmbedWrapper] = None,
) -> Dict[str, Any]:
    moe_layers = [(idx, layer.mlp) for idx, layer in enumerate(llm.model.layers) if hasattr(layer.mlp, "w1")]
    L = len(moe_layers)
    E = moe_layers[0][1].num_experts
    top_k = getattr(llm.config, "num_experts_per_tok", 8)
    ph_id = soft_wrapper.placeholder_id if soft_wrapper is not None else None

    counts_full_by_attr = {a: np.zeros((L, E), dtype=np.float64) for a in ATTRIBUTION_CODES}
    counts_dec_by_attr = {a: np.zeros((L, E), dtype=np.float64) for a in ATTRIBUTION_CODES}
    n_by_attr = {a: 0 for a in ATTRIBUTION_CODES}
    cur_state: Dict[str, Any] = {"attr": "A0_NOMINAL_ID", "soft_pos": [], "dec_start": 0}
    hooks = []

    for li, (_, mlp) in enumerate(moe_layers):
        def _mk_hook(layer_idx):
            def _fn(mod, inp, out):
                hs_all = inp[0].detach().reshape(-1, inp[0].shape[-1])
                probs = F.softmax(mod.gate(hs_all).float(), dim=-1)
                top_w, top_i = torch.topk(probs, k=top_k, dim=-1)
                mass_full = torch.zeros(E, device=hs_all.device, dtype=torch.float32)
                mass_full.scatter_add_(0, top_i.reshape(-1), top_w.reshape(-1))
                a_cur = cur_state["attr"]
                counts_full_by_attr[a_cur][layer_idx] += mass_full.cpu().numpy()

                # Decision-token & multimodal soft-token positions (excludes shared system-prompt boilerplate!)
                T_seq = top_i.shape[0]
                s_pos = [p_ix for p_ix in cur_state["soft_pos"] if p_ix < T_seq]
                d_beg = min(cur_state["dec_start"], T_seq)
                idx_slices = []
                if s_pos:
                    idx_slices.append(torch.tensor(s_pos, dtype=torch.long, device=hs_all.device))
                if d_beg < T_seq:
                    idx_slices.append(torch.arange(d_beg, T_seq, device=hs_all.device))
                if idx_slices:
                    sel_pos = torch.unique(torch.cat(idx_slices, dim=0))
                    mass_dec = torch.zeros(E, device=hs_all.device, dtype=torch.float32)
                    mass_dec.scatter_add_(0, top_i[sel_pos].reshape(-1), top_w[sel_pos].reshape(-1))
                    counts_dec_by_attr[a_cur][layer_idx] += mass_dec.cpu().numpy()
                else:
                    counts_dec_by_attr[a_cur][layer_idx] += mass_full.cpu().numpy()
            return _fn
        hooks.append(mlp.register_forward_hook(_mk_hook(li)))

    llm.eval()
    emb_dev = llm.get_input_embeddings().weight.device
    for r in val_rows:
        a = r["true_attr_code"]
        n_by_attr[a] += 1
        sp, up = get_prompts_for_mode(r, mode)
        p_ids, t_ids = build_chat_ids(tokenizer, sp, up, r["target_json"], soft_placeholder_id=ph_id)
        cur_state["attr"] = a
        cur_state["soft_pos"] = [ix for ix, tid in enumerate(p_ids) if ph_id is not None and tid == ph_id]
        cur_state["dec_start"] = max(0, len(p_ids) - 1)
        full = torch.tensor([p_ids + t_ids], dtype=torch.long, device=emb_dev)
        if soft_wrapper is not None:
            soft_wrapper.active_sig_vecs = extract_mode_signal_tensor([r], mode, emb_dev)
        _ = llm(input_ids=full, use_cache=False)
        if soft_wrapper is not None:
            soft_wrapper.active_sig_vecs = None

    for h in hooks:
        h.remove()

    p_full_by_attr = {a: m / (m.sum(axis=1, keepdims=True) + 1e-12) for a, m in counts_full_by_attr.items()}
    p_dec_by_attr = {a: m / (m.sum(axis=1, keepdims=True) + 1e-12) for a, m in counts_dec_by_attr.items()}

    # 1. Baseline Freq-Prune: Standard full-sequence plant traffic token frequency (92% A0 nominal + 8% anomalies)
    score_freq = np.zeros((L, E), dtype=np.float64)
    for a in ATTRIBUTION_CODES:
        if n_by_attr[a] > 0:
            score_freq += PLANT_TRAFFIC_PRIOR[a] * p_full_by_attr[a]
    score_freq /= (score_freq.sum(axis=1, keepdims=True) + 1e-12)

    # 2. AttrRisk-Prune: Decision- & Soft-Token Localized Inverse-Sqrt Tail-Balanced Importance (validation-selected eta in {0.35, 0.50, 0.65})
    p_loc_by_attr = {a: 0.35 * p_full_by_attr[a] + 0.65 * p_dec_by_attr[a] for a in ATTRIBUTION_CODES}
    active_codes = [a for a in ATTRIBUTION_CODES if n_by_attr[a] > 0]
    tail_codes = [a for a in active_codes if a != "A0_NOMINAL_ID"]
    inv_sqrt = {a: 1.0 / math.sqrt(max(n_by_attr[a], 1)) for a in tail_codes}
    inv_sum = sum(inv_sqrt.values()) + 1e-12
    tail_mix = np.zeros((L, E), dtype=np.float64)
    for a in tail_codes:
        tail_mix += (inv_sqrt[a] / inv_sum) * p_loc_by_attr[a]

    score_attr_candidates = {}
    for eta in (0.35, 0.50, 0.65):
        sc = (1.0 - eta) * p_loc_by_attr["A0_NOMINAL_ID"] + eta * tail_mix
        sc /= (sc.sum(axis=1, keepdims=True) + 1e-12)
        score_attr_candidates[eta] = sc

    sorted_f = np.sort(score_freq, axis=1)[:, ::-1]
    zipf_info = {
        "num_moe_layers": L,
        "orig_num_experts": E,
        "val_counts_by_attr": n_by_attr,
        "empirical_tail_weights": {a: round(inv_sqrt[a] / inv_sum, 4) for a in tail_codes},
        "top50pct_traffic_mass_pct": round(float(np.mean(sorted_f[:, : E // 2].sum(axis=1))) * 100.0, 2),
        "top75pct_traffic_mass_pct": round(float(np.mean(sorted_f[:, : 96].sum(axis=1))) * 100.0, 2),
    }
    return {"score_freq": score_freq, "score_attr_candidates": score_attr_candidates, "zipf_info": zipf_info}


@torch.no_grad()
def backup_moe_weights_to_cpu(llm: nn.Module) -> List[Tuple[int, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]]:
    bank = []
    for li, layer in enumerate(llm.model.layers):
        mlp = layer.mlp
        if hasattr(mlp, "w1"):
            gb = mlp.gate.bias.data.detach().cpu().clone() if mlp.gate.bias is not None else None
            bank.append((
                li,
                mlp.w1.data.detach().cpu().clone(),
                mlp.w2.data.detach().cpu().clone(),
                mlp.gate.weight.data.detach().cpu().clone(),
                gb,
            ))
    return bank


@torch.no_grad()
def apply_exact_physical_slice_in_memory(
    llm: nn.Module,
    cpu_bank: List[Tuple[int, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]],
    score_mat: Optional[np.ndarray],
    k_kept: int,
):
    """
    Physically slices every MoE layer's expert tensors (w1, w2, gate) in GPU memory to exact `k_kept` experts!
    Mathematically 100.00% bit-identical to `physically_prune_and_save_hf_moe` + cold-reloaded FastFusedQwen3MoeBlock!
    """
    if cpu_bank and not hasattr(llm.model.layers[cpu_bank[0][0]].mlp, "w1"):
        pack_qwen3_moe_blocks(llm)
    for idx_in_moe, (li, w1_cpu, w2_cpu, gw_cpu, gb_cpu) in enumerate(cpu_bank):
        mlp = llm.model.layers[li].mlp
        dev = mlp.w1.device
        dt = mlp.w1.dtype
        E_orig = w1_cpu.shape[0]
        if score_mat is None or k_kept >= E_orig:
            keep_ids = list(range(E_orig))
        else:
            keep_ids = sorted(np.argsort(score_mat[idx_in_moe])[::-1][:k_kept].tolist())

        # Free old GPU tensors first to avoid transient OOM and measure true resident BF16 VRAM!
        del mlp.w1, mlp.w2, mlp.gate
        mlp.w1 = nn.Parameter(w1_cpu[keep_ids].to(device=dev, dtype=dt).contiguous(), requires_grad=False)
        mlp.w2 = nn.Parameter(w2_cpu[keep_ids].to(device=dev, dtype=dt).contiguous(), requires_grad=False)
        new_gate = nn.Linear(gw_cpu.shape[1], len(keep_ids), bias=(gb_cpu is not None)).to(device=dev, dtype=dt)
        new_gate.weight.data.copy_(gw_cpu[keep_ids].to(device=dev, dtype=dt))
        if gb_cpu is not None:
            new_gate.bias.data.copy_(gb_cpu[keep_ids].to(device=dev, dtype=dt))
        new_gate.requires_grad_(False)
        mlp.gate = new_gate
        mlp.num_experts = len(keep_ids)

    llm.config.num_experts = k_kept
    if hasattr(llm, "model") and hasattr(llm.model, "config"):
        llm.model.config.num_experts = k_kept
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@torch.no_grad()
def physically_save_sliced_hf_moe(
    llm: nn.Module,
    cpu_bank: List[Tuple[int, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]],
    tokenizer,
    score_mat: np.ndarray,
    k_kept: int,
    save_dir: Path,
    mode: str,
    soft_wrapper: Optional[SoftTokenEmbedWrapper] = None,
):
    save_dir.mkdir(parents=True, exist_ok=True)
    if soft_wrapper is not None:
        torch.save(
            {
                "state_dict": {k: v.cpu() for k, v in soft_wrapper.projector.state_dict().items()},
                "sig_dim": soft_wrapper.projector.sig_dim,
                "hidden_size": soft_wrapper.projector.hidden_size,
                "num_soft_tokens": soft_wrapper.projector.num_soft_tokens,
                "bottleneck": soft_wrapper.projector.bottleneck,
                "max_scale": soft_wrapper.projector.max_scale,
                "scenario_conditioned": soft_wrapper.projector.scenario_conditioned,
                "num_diag_classes": soft_wrapper.projector.num_diag_classes,
                "diag_vocab": soft_wrapper.projector.diag_vocab,
                "placeholder_id": soft_wrapper.placeholder_id,
                "mode": mode,
            },
            save_dir / "signal_projector.pt",
        )
        llm.set_input_embeddings(soft_wrapper.base_embed)

    pruned_cfg = copy.deepcopy(llm.config)
    pruned_cfg.num_experts = k_kept

    for idx_in_moe, (li, w1_cpu, w2_cpu, gw_cpu, gb_cpu) in enumerate(cpu_bank):
        mlp = llm.model.layers[li].mlp
        dt = w1_cpu.dtype
        keep_ids = sorted(np.argsort(score_mat[idx_in_moe])[::-1][:k_kept].tolist())
        new_blk = Qwen3MoeSparseMoeBlock(pruned_cfg).to(device="cpu", dtype=dt)
        new_blk.gate.weight.data.copy_(gw_cpu[keep_ids].to("cpu", dtype=dt))
        if gb_cpu is not None and new_blk.gate.bias is not None:
            new_blk.gate.bias.data.copy_(gb_cpu[keep_ids].to("cpu", dtype=dt))
        I = int(pruned_cfg.moe_intermediate_size)
        for new_i, old_i in enumerate(keep_ids):
            new_blk.experts[new_i].gate_proj.weight.data.copy_(w1_cpu[old_i, :I, :].to("cpu", dtype=dt))
            new_blk.experts[new_i].up_proj.weight.data.copy_(w1_cpu[old_i, I:, :].to("cpu", dtype=dt))
            new_blk.experts[new_i].down_proj.weight.data.copy_(w2_cpu[old_i, :, :].to("cpu", dtype=dt))
        llm.model.layers[li].mlp = new_blk
        del mlp

    llm.config.num_experts = k_kept
    if hasattr(llm, "model") and hasattr(llm.model, "config"):
        llm.model.config.num_experts = k_kept

    try:
        from accelerate.hooks import remove_hook_from_submodules
        remove_hook_from_submodules(llm)
    except Exception:
        pass
    if hasattr(llm, "hf_device_map"):
        try:
            delattr(llm, "hf_device_map")
        except Exception:
            pass
    llm.cpu()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    llm.save_pretrained(save_dir, safe_serialization=True)
    tokenizer.save_pretrained(save_dir)


# ---------------------------------------------------------------------------
# 5. CLI Entrypoint
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--moe-model-path", type=str, required=True)
    ap.add_argument("--corpus-dir", type=str, required=True)
    ap.add_argument("--out-file", type=str, required=True)
    ap.add_argument(
        "--mode",
        type=str,
        default="unidiag_grpo",
        choices=[
            "zero_shot_udep",
            "fd_llm",
            "voc_llm",
            "moe_llm",
            "unidiag_text_only_sft",
            "unidiag_text_only_grpo",
            "unidiag_sft",
            "unidiag_proxy_sft",
            "unidiag_proxy_sft_gate",
            "unidiag_proxy_sft_nogate",
            "unidiag_vanilla_grpo",
            "unidiag_grpo_nononreg",
            "unidiag_phys_grpo_nogate",
            "unidiag_grpo",
            "unidiag_grpo_nolock",
            "pruned_cold_reload",
        ],
    )
    ap.add_argument("--warmup-epochs", type=int, default=1)
    ap.add_argument("--sft-epochs", type=int, default=2)
    ap.add_argument("--grpo-steps", type=int, default=24)
    ap.add_argument("--eval-bench-suites", action="store_true")
    ap.add_argument("--run-prune-sweep", "--run-pruning", dest="run_prune_sweep", action="store_true", help="Run exact physical expert slicing sweep across K in {96, 80, 64}.")
    ap.add_argument("--eval-permuted-catalog", action="store_true", help="Evaluate inference-time specification catalog permutation on valve prompts.")
    ap.add_argument("--run-cold-reload", action="store_true", help="Also serialize K* HF checkpoint to disk and verify isolated subprocess cold reload.")
    ap.add_argument("--save-pruned-dir", type=str, default="")
    ap.add_argument("--export-pre-rl-sft-out", type=str, default="", help="Export paired observed-SFT evaluation JSON immediately prior to Phys-GRPO.")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    set_seed(args.seed)
    corpus_dir = Path(args.corpus_dir)
    test_raw_bytes = (corpus_dir / "test_udep.jsonl").read_bytes()
    test_sha256 = hashlib.sha256(test_raw_bytes).hexdigest()[:16]

    train_rows = load_jsonl(corpus_dir / "train_udep.jsonl")
    val_rows = load_jsonl(corpus_dir / "val_udep.jsonl")
    test_rows = load_jsonl(corpus_dir / "test_udep.jsonl")
    bench_path = corpus_dir / "bench_eval_udep.jsonl"
    bench_rows = load_jsonl(bench_path) if bench_path.exists() else []
    raw_test_rows_orig = copy.deepcopy(test_rows)

    print(f"[UNIDIAG-MOE v5] Loading Qwen3-30B-A3B from {args.moe_model_path} (mode={args.mode}, seed={args.seed}, N_test={len(test_rows)}, test_sha={test_sha256})...")
    tokenizer = AutoTokenizer.from_pretrained(args.moe_model_path, trust_remote_code=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    llm = AutoModelForCausalLM.from_pretrained(
        args.moe_model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    pack_qwen3_moe_blocks(llm)
    emb_dev = llm.get_input_embeddings().weight.device

    # Isolated subprocess cold-reload verification mode
    if args.mode == "pruned_cold_reload":
        soft_wrap = None
        proj_pt = Path(args.moe_model_path) / "signal_projector.pt"
        if proj_pt.exists():
            ckpt_p = torch.load(proj_pt, map_location=emb_dev, weights_only=False)
            proj = SignalSoftTokenProjector(
                ckpt_p["sig_dim"], ckpt_p["hidden_size"], ckpt_p["num_soft_tokens"],
                bottleneck=ckpt_p.get("bottleneck", 256), max_scale=ckpt_p.get("max_scale", 0.08),
                scenario_conditioned=ckpt_p.get("scenario_conditioned", False),
                num_diag_classes=ckpt_p.get("num_diag_classes", 29),
                diag_vocab=ckpt_p.get("diag_vocab", None),
            ).to(emb_dev)
            proj.load_state_dict(ckpt_p["state_dict"])
            proj.eval()
            soft_wrap = SoftTokenEmbedWrapper(llm.get_input_embeddings(), proj, ckpt_p["placeholder_id"])
            llm.set_input_embeddings(soft_wrap)

        disk_gb = round(sum(f.stat().st_size for f in Path(args.moe_model_path).rglob("*") if f.is_file()) / (1024 ** 3), 2)
        ev = evaluate_moe_corpus(llm, tokenizer, test_rows, mode="pruned_cold_reload", soft_wrapper=soft_wrap, batch_size=24, profile_hw=True)
        ev["on_disk_checkpoint_gb"] = disk_gb
        ev["config_num_experts"] = getattr(llm.config, "num_experts", -1)
        ev["test_sha256"] = test_sha256
        Path(args.out_file).write_text(json.dumps(ev, indent=2, ensure_ascii=False))
        print(f"[COLD-RELOAD VERIFIED] experts={ev['config_num_experts']} Params={ev['hardware_profile'].get('total_params_B')}B "
              f"VRAM={ev['hardware_profile'].get('vram_allocated_gib')}GiB Disk={disk_gb}GB "
              f"DiagF1={ev['sys_diag_prf']['f1']}% AttrF1={ev['sys_attr_prf']['f1']}%")
        return

    base_train_mode = "unidiag_grpo" if args.mode == "unidiag_grpo_nolock" else args.mode
    use_soft = base_train_mode in (
        "fd_llm",
        "voc_llm",
        "moe_llm",
        "unidiag_sft",
        "unidiag_proxy_sft",
        "unidiag_proxy_sft_gate",
        "unidiag_proxy_sft_nogate",
        "unidiag_vanilla_grpo",
        "unidiag_grpo_nononreg",
        "unidiag_phys_grpo_nogate",
        "unidiag_grpo",
    )
    run_rl = base_train_mode in (
        "unidiag_text_only_grpo",
        "unidiag_vanilla_grpo",
        "unidiag_grpo_nononreg",
        "unidiag_phys_grpo_nogate",
        "unidiag_grpo",
    ) and args.grpo_steps > 0
    soft_wrapper: Optional[SoftTokenEmbedWrapper] = None

    train_meta: Dict[str, Any] = {}
    if base_train_mode != "zero_shot_udep":
        injected = inject_qwen3_lora(llm, r=16, alpha=32.0, include_router=(base_train_mode == "moe_llm"))
        if use_soft:
            base_emb = llm.get_input_embeddings()
            ph_id = resolve_soft_placeholder_id(tokenizer, llm.config.vocab_size)
            s_dim = sig_dim_for_mode(base_train_mode)
            emb_rms = float(base_emb.weight.detach().float().pow(2).mean().sqrt().item())
            target_scale = round(max(min(emb_rms * 3.0, 0.12), 0.075), 4)
            is_scen_cond = base_train_mode.startswith("unidiag")
            init_vocab = sorted({c for r in train_rows for c in r["udep"]["candidate_classes"]} | {r["true_diagnosis"] for r in train_rows})
            proj = SignalSoftTokenProjector(
                s_dim, llm.config.hidden_size, NUM_SOFT_TOKENS, bottleneck=256, max_scale=target_scale,
                scenario_conditioned=is_scen_cond, num_diag_classes=max(len(init_vocab), 29), diag_vocab=init_vocab,
            ).to(emb_dev)
            soft_wrapper = SoftTokenEmbedWrapper(base_emb, proj, placeholder_id=ph_id)
            llm.set_input_embeddings(soft_wrapper)
            print(f"  [SOFT-TOKEN] Attached SignalSoftTokenProjector (scen_cond={is_scen_cond}, {s_dim} -> 256 -> {NUM_SOFT_TOKENS}x{llm.config.hidden_size}, scale={target_scale})")

        if hasattr(llm, "enable_input_require_grads"):
            llm.enable_input_require_grads()
        if hasattr(llm, "gradient_checkpointing_enable"):
            llm.gradient_checkpointing_enable()

        if soft_wrapper is not None:
            soft_wrapper._pre_rl_obs_only = bool(args.export_pre_rl_sft_out)
        sft_info = train_two_stage_sft(
            llm, injected, tokenizer, train_rows, mode=base_train_mode, soft_wrapper=soft_wrapper,
            val_rows=val_rows,
            warmup_epochs=(args.warmup_epochs if use_soft else 0), sft_epochs=args.sft_epochs,
            micro_bs=4, grad_accum=4, lr=1.8e-4, seed=args.seed,
        )
        train_meta.update(sft_info)

        if args.export_pre_rl_sft_out:
            if hasattr(llm, "gradient_checkpointing_disable"):
                llm.gradient_checkpointing_disable()
            pre_mode = "unidiag_sft" if use_soft else "unidiag_text_only_sft"
            pre_val = evaluate_moe_corpus(llm, tokenizer, val_rows, mode=pre_mode, soft_wrapper=soft_wrapper, batch_size=64, profile_hw=False, skip_locked_gen=True)
            pre_test = evaluate_moe_corpus(llm, tokenizer, test_rows, mode=pre_mode, soft_wrapper=soft_wrapper, batch_size=64, profile_hw=True, skip_locked_gen=False)
            ps_pre = pre_test["per_scenario"]
            sb_pre = round((ps_pre["powertrap"]["diag_prf"]["f1"] + ps_pre["cwru"]["diag_prf"]["f1"] + ps_pre["paderborn"]["diag_prf"]["f1"]) / 3.0, 2)
            print(f"[EVAL PRE-RL {pre_mode} s={args.seed}] Test ScenBalF1={sb_pre}% (PT={ps_pre['powertrap']['diag_prf']['f1']}%, CW={ps_pre['cwru']['diag_prf']['f1']}%, PU={ps_pre['paderborn']['diag_prf']['f1']}%) | DiagAcc={pre_test['sys_diag_prf']['acc']}% DiagF1={pre_test['sys_diag_prf']['f1']}% | AttrAcc={pre_test['sys_attr_prf']['acc']}% AttrF1={pre_test['sys_attr_prf']['f1']}% | UnseenS5={pre_test['unseen_S5_06_08_joint_recall']}%", flush=True)
            pre_payload: Dict[str, Any] = {
                "mode": pre_mode,
                "seed": args.seed,
                "test_sha256": test_sha256,
                "train_meta": dict(sft_info),
                "val_metrics": pre_val,
                "test_metrics": pre_test,
            }
            if args.eval_bench_suites and len(bench_rows) > 0 and args.seed == 42:
                pre_bench = evaluate_moe_corpus(llm, tokenizer, bench_rows, mode=pre_mode, soft_wrapper=soft_wrapper, batch_size=64, profile_hw=False, skip_locked_gen=True)
                pre_payload["main_benchmark_suites"] = pre_bench["per_bench_suite"]
            Path(args.export_pre_rl_sft_out).write_text(json.dumps(pre_payload, indent=2, ensure_ascii=False))
            print(f"  [PRE-RL SFT SAVED] Wrote paired observed-SFT baseline to {args.export_pre_rl_sft_out}", flush=True)

        if run_rl:
            if soft_wrapper is not None and soft_wrapper.projector.scenario_conditioned:
                enable_nov_gate = 0 if base_train_mode == "unidiag_phys_grpo_nogate" else 1
                soft_wrapper.projector.abductive_gate_enabled.fill_(enable_nov_gate)
                print(f"  [RL-ABLATION] Set abductive_gate_enabled={enable_nov_gate} for mode={base_train_mode}", flush=True)
            sft_snap = snapshot_trainable_state(injected, soft_wrapper)
            is_vanilla = (base_train_mode == "unidiag_vanilla_grpo")
            is_nononreg = (base_train_mode == "unidiag_grpo_nononreg")
            rl_lr = 1.2e-5 if (base_train_mode == "unidiag_grpo" and not args.export_pre_rl_sft_out) else 4.5e-5
            grpo_info = train_graded_phys_grpo(
                llm, injected, soft_wrapper, sft_snap, tokenizer, train_rows, val_rows,
                mode=base_train_mode, steps=args.grpo_steps, prompts_per_step=4, group_size=4,
                lr=rl_lr, kl_beta=0.08, seed=args.seed,
                use_phys_reward=(not is_vanilla),
                use_obs_prefix=(not is_vanilla),
                use_anchor_reg=(not (is_vanilla or is_nononreg)),
                use_non_reg=(not (is_vanilla or is_nononreg)),
            )
            train_meta.update(grpo_info)

        if hasattr(llm, "gradient_checkpointing_disable"):
            llm.gradient_checkpointing_disable()
        merge_and_unload_lora(injected)
        if soft_wrapper is not None:
            for p in soft_wrapper.projector.parameters():
                p.requires_grad_(False)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    no_lock = (args.mode == "unidiag_grpo_nolock")
    val_eval = evaluate_moe_corpus(llm, tokenizer, val_rows, mode=base_train_mode, soft_wrapper=soft_wrapper, batch_size=64, profile_hw=False, disable_id_lock=no_lock, skip_locked_gen=(not no_lock))
    test_eval = evaluate_moe_corpus(llm, tokenizer, test_rows, mode=base_train_mode, soft_wrapper=soft_wrapper, batch_size=64, profile_hw=True, disable_id_lock=no_lock)
    ps_te = test_eval["per_scenario"]
    sb_te = round((ps_te["powertrap"]["diag_prf"]["f1"] + ps_te["cwru"]["diag_prf"]["f1"] + ps_te["paderborn"]["diag_prf"]["f1"]) / 3.0, 2)
    print(f"[EVAL {args.mode} s={args.seed}] Test ScenBalF1={sb_te}% (PT={ps_te['powertrap']['diag_prf']['f1']}%, CW={ps_te['cwru']['diag_prf']['f1']}%, PU={ps_te['paderborn']['diag_prf']['f1']}%) | DiagAcc={test_eval['sys_diag_prf']['acc']}% DiagF1={test_eval['sys_diag_prf']['f1']}% "
          f"| AttrAcc={test_eval['sys_attr_prf']['acc']}% AttrF1={test_eval['sys_attr_prf']['f1']}% | UnseenS5={test_eval['unseen_S5_06_08_joint_recall']}% | PhysConf={test_eval['phys_logic_conflict_pct']}% CiteErr={test_eval['numerical_hallucination_pct']}% WrongAct={test_eval['wrong_action_vs_gt_pct']}%", flush=True)

    result_payload: Dict[str, Any] = {
        "mode": args.mode,
        "seed": args.seed,
        "test_sha256": test_sha256,
        "train_meta": train_meta,
        "val_metrics": val_eval,
        "test_metrics": test_eval,
    }

    if args.eval_permuted_catalog and base_train_mode == "unidiag_grpo":
        te_sem_perm = build_semantic_catalog_perturbed_rows(raw_test_rows_orig, "permuted")
        ev_sem_perm = evaluate_moe_corpus(llm, tokenizer, te_sem_perm, mode=base_train_mode, soft_wrapper=soft_wrapper, batch_size=64, profile_hw=False, skip_locked_gen=True)
        result_payload["permuted_catalog_metrics"] = ev_sem_perm

    if args.eval_bench_suites and len(bench_rows) > 0:
        print(f"[BENCH-EVAL] Scoring {len(bench_rows)} full-task main-benchmark windows on {args.mode}...", flush=True)
        bench_ev = evaluate_moe_corpus(llm, tokenizer, bench_rows, mode=base_train_mode, soft_wrapper=soft_wrapper, batch_size=64, profile_hw=False, disable_id_lock=no_lock, skip_locked_gen=True)
        result_payload["main_benchmark_suites"] = bench_ev["per_bench_suite"]
        print(f"  [BENCH-EVAL SUITES] {json.dumps(bench_ev['per_bench_suite'])}", flush=True)

    if args.run_prune_sweep and base_train_mode == "unidiag_grpo":
        print("[MOE-PRUNE v5] Profiling 48x128 MoE routing strictly on validation corpus & executing EXACT PHYSICAL EXPERT SLICING...", flush=True)
        obs_val_p = [r for r in val_rows if not bool(r.get("is_inner_compositional_fold", False))] or list(val_rows)
        abduct_val_p = _build_abductive_selfplay_pool_from_seen_train(obs_val_p, seed=args.seed + 777)[:32]
        val_for_prune = list(obs_val_p) + abduct_val_p
        prof = profile_moe_routing_on_val(llm, tokenizer, val_for_prune, mode=base_train_mode, soft_wrapper=soft_wrapper)
        cpu_bank = backup_moe_weights_to_cpu(llm)

        def _prune_val_sbf1(ev_p: Dict[str, Any]) -> float:
            ps = ev_p.get("per_scenario", {})
            if all(sc in ps for sc in ("powertrap", "cwru", "paderborn")):
                return (ps["powertrap"]["diag_prf"]["f1"] + ps["cwru"]["diag_prf"]["f1"] + ps["paderborn"]["diag_prf"]["f1"]) / 3.0
            return float(ev_p["sys_diag_prf"]["f1"])

        # Select tail-balance eta* in {0.35, 0.50, 0.65} strictly on validation corpus at K=96 (zero test access!)
        best_eta = 0.50
        best_eta_val_j = -1e9
        cached_val96_by_eta: Dict[float, Dict[str, Any]] = {}
        for cand_eta, cand_sc in sorted(prof["score_attr_candidates"].items()):
            apply_exact_physical_slice_in_memory(llm, cpu_bank, cand_sc, 96)
            v_c = evaluate_moe_corpus(llm, tokenizer, val_for_prune, mode=base_train_mode, soft_wrapper=soft_wrapper, batch_size=64, profile_hw=False, skip_locked_gen=True)
            j_c = 0.55 * _prune_val_sbf1(v_c) + 0.45 * v_c["sys_attr_prf"]["f1"]
            cached_val96_by_eta[cand_eta] = v_c
            if j_c > best_eta_val_j:
                best_eta_val_j = j_c
                best_eta = cand_eta
        score_attr_best = prof["score_attr_candidates"][best_eta]
        print(f"  [MOE-PRUNE] Validation-selected decision-token localized tail-balance eta*={best_eta} (val_J={best_eta_val_j:.2f})", flush=True)

        budgets = [96, 80, 64]
        sweep_val_and_test: Dict[str, Any] = {}
        best_k = 96
        best_val_joint = -1e9

        for k_b in budgets:
            # 1. Exact physically sliced AttrRisk-Prune at K=k_b (with real Params/VRAM/TTFT/TPOT!)
            apply_exact_physical_slice_in_memory(llm, cpu_bank, score_attr_best, k_b)
            val_attr_p = cached_val96_by_eta[best_eta] if (k_b == 96 and best_eta in cached_val96_by_eta) else evaluate_moe_corpus(llm, tokenizer, val_for_prune, mode=base_train_mode, soft_wrapper=soft_wrapper, batch_size=64, profile_hw=False, skip_locked_gen=True)
            test_attr_p = evaluate_moe_corpus(llm, tokenizer, test_rows, mode=base_train_mode, soft_wrapper=soft_wrapper, batch_size=64, profile_hw=True, skip_locked_gen=True)

            val_joint = 0.55 * _prune_val_sbf1(val_attr_p) + 0.45 * val_attr_p["sys_attr_prf"]["f1"] - 0.04 * k_b
            if val_joint > best_val_joint:
                best_val_joint = val_joint
                best_k = k_b

            # 2. Exact physically sliced Freq-Prune at K=k_b
            apply_exact_physical_slice_in_memory(llm, cpu_bank, prof["score_freq"], k_b)
            test_freq_p = evaluate_moe_corpus(llm, tokenizer, test_rows, mode=base_train_mode, soft_wrapper=soft_wrapper, batch_size=64, profile_hw=True, skip_locked_gen=True)

            sweep_val_and_test[f"K_{k_b}"] = {
                "experts_kept_per_layer": k_b,
                "expert_reduction_pct": round((1.0 - k_b / 128.0) * 100.0, 2),
                "val_AttrRisk": {"diag_prf": val_attr_p["sys_diag_prf"], "attr_prf": val_attr_p["sys_attr_prf"], "val_selection_J": round(val_joint, 3)},
                "test_AttrRisk": {
                    "sys_diag_prf": test_attr_p["sys_diag_prf"],
                    "sys_attr_prf": test_attr_p["sys_attr_prf"],
                    "per_scenario": test_attr_p["per_scenario"],
                    "unseen_S5_06_08_joint_recall": test_attr_p["unseen_S5_06_08_joint_recall"],
                    "hardware_profile": test_attr_p["hardware_profile"],
                    "diag_correct_vec": test_attr_p["diag_correct_vec"],
                    "attr_correct_vec": test_attr_p["attr_correct_vec"],
                },
                "test_FreqOnly": {
                    "sys_diag_prf": test_freq_p["sys_diag_prf"],
                    "sys_attr_prf": test_freq_p["sys_attr_prf"],
                    "per_scenario": test_freq_p["per_scenario"],
                    "unseen_S5_06_08_joint_recall": test_freq_p["unseen_S5_06_08_joint_recall"],
                    "hardware_profile": test_freq_p["hardware_profile"],
                    "diag_correct_vec": test_freq_p["diag_correct_vec"],
                    "attr_correct_vec": test_freq_p["attr_correct_vec"],
                },
            }
            print(f"  [EXACT SLICE K={k_b}/128] TEST ScenBalF1: AttrRisk={_prune_val_sbf1(test_attr_p):.2f}% vs Freq={_prune_val_sbf1(test_freq_p):.2f}% "
                  f"| DiagF1: AttrRisk={test_attr_p['sys_diag_prf']['f1']}% vs Freq={test_freq_p['sys_diag_prf']['f1']}% "
                  f"| AttrF1: AttrRisk={test_attr_p['sys_attr_prf']['f1']}% vs Freq={test_freq_p['sys_attr_prf']['f1']}% "
                  f"| VRAM={test_attr_p['hardware_profile'].get('vram_allocated_gib')}GiB TTFT={test_attr_p['hardware_profile'].get('prefill_ttft_ms')}ms", flush=True)

        cold_metrics = {}
        if args.run_cold_reload:
            print(f"[MOE-PRUNE v5] Saving physically sliced HF checkpoint at validation-selected K*={best_k}/128 & cold-reloading in fresh subprocess...")
            save_dir = Path(args.save_pruned_dir) if args.save_pruned_dir else (Path(args.out_file).parent / f"pruned_qwen3_moe_K{best_k}_s{args.seed}")
            physically_save_sliced_hf_moe(llm, cpu_bank, tokenizer, score_attr_best, best_k, save_dir, mode=base_train_mode, soft_wrapper=soft_wrapper)
            del llm, cpu_bank
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            cold_json = Path(args.out_file).parent / f"cold_reload_K{best_k}_s{args.seed}.json"
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--moe-model-path", str(save_dir),
                "--corpus-dir", str(corpus_dir),
                "--out-file", str(cold_json),
                "--mode", "pruned_cold_reload",
                "--seed", str(args.seed),
            ]
            subprocess.run(cmd, check=True)
            cold_metrics = json.loads(cold_json.read_text())
            shutil.rmtree(save_dir, ignore_errors=True)
        else:
            del cpu_bank
            gc.collect()

        result_payload["moe_pruning_and_deployment"] = {
            "selection_protocol": "Strictly selected on val_udep.jsonl via exact physical tensor slicing (zero hook-mask approximation, zero test access)",
            "selected_eta": best_eta,
            "zipf_routing_stats": prof["zipf_info"],
            "validation_selected_K": best_k,
            "equal_budget_exact_sliced_sweep": sweep_val_and_test,
            "cold_reloaded_checkpoint_verification": cold_metrics,
        }

    Path(args.out_file).write_text(json.dumps(result_payload, indent=2, ensure_ascii=False))
    print(f"[UNIDIAG-MOE v5] Saved complete results to {args.out_file}")


if __name__ == "__main__":
    main()
