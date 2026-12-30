#!/usr/bin/env python3
"""
Paired Statistical Significance & Physical-Cluster Bootstrap Suite (statistical_tests.py)
=========================================================================================
Implements:
  1. Exact physical source-recording (C_rec = 122) and physical equipment-unit (C_ent = 67)
     cluster grouping across the multi-cause test corpus (N_test = 1,171), keeping all
     clean and perturbed windows derived from the same physical recording or bearing unit
     inside the same resampling cluster.
  2. 10,000-iteration paired cluster bootstrap directly on Scenario-Balanced Mean Macro-F1
     and Scenario-Balanced Macro-Recall (1/3 weight per equipment benchmark).
  3. Continuity-corrected paired McNemar chi^2 test with exact two-sided binomial p-value.
"""

from __future__ import annotations
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def exact_mcnemar_test(vec_a: List[int], vec_b: List[int]) -> Dict[str, Any]:
    """
    Paired McNemar test comparing binary correctness vectors `vec_a` vs. `vec_b`.
    Returns continuity-corrected chi^2 and exact two-sided binomial p-value.
    """
    a = np.asarray(vec_a, dtype=np.int64)
    b = np.asarray(vec_b, dtype=np.int64)
    assert len(a) == len(b) and len(a) > 0
    n10 = int(np.sum((a == 1) & (b == 0)))
    n01 = int(np.sum((a == 0) & (b == 1)))
    n_disc = n10 + n01
    if n_disc == 0:
        return {"n10_a_only": 0, "n01_b_only": 0, "net_packet_gain": 0, "chi2_cc": 0.0, "p_value": 1.0}

    chi2_cc = ((abs(n10 - n01) - 1.0) ** 2) / n_disc if abs(n10 - n01) > 0 else 0.0
    k = min(n10, n01)
    log_half_n = -n_disc * math.log(2.0)
    tail = 0.0
    for i in range(k + 1):
        log_c = math.lgamma(n_disc + 1) - math.lgamma(i + 1) - math.lgamma(n_disc - i + 1)
        tail += math.exp(log_c + log_half_n)
    p_val = min(1.0, 2.0 * tail)
    return {
        "n10_a_only": n10,
        "n01_b_only": n01,
        "net_packet_gain": n10 - n01,
        "chi2_cc": round(chi2_cc, 3),
        "p_value": float(f"{p_val:.3e}"),
    }


def build_physical_clusters(
    test_rows: List[Dict[str, Any]],
) -> Dict[str, Dict[str, List[int]]]:
    """
    Groups test-corpus indices strictly by explicit physical source recording (`source_recording_id`,
    C_rec = 122) and physical equipment unit (`physical_unit_id`, C_ent = 67), ensuring all clean
    and perturbed windows derived from the same physical recording or bearing unit remain inside
    the exact same bootstrap resampling cluster.
    """
    rec_clusters: Dict[str, List[int]] = defaultdict(list)
    entity_clusters: Dict[str, List[int]] = defaultdict(list)

    for idx, row in enumerate(test_rows):
        u = row.get("udep", row)
        scen = str(row.get("scenario") or u.get("scenario", "powertrap"))
        if "source_recording_id" not in row or "physical_unit_id" not in row:
            raise ValueError(
                f"Test record at index {idx} is missing explicit `source_recording_id` or `physical_unit_id`; "
                "heuristic cluster guessing from packet IDs is disallowed."
            )
        r_key = f"{scen}::{row['source_recording_id']}"
        e_key = f"{scen}::{row['physical_unit_id']}"
        rec_clusters[r_key].append(idx)
        entity_clusters[e_key].append(idx)

    return {"rec_clusters": dict(rec_clusters), "entity_clusters": dict(entity_clusters)}


def cluster_bootstrap_balanced_f1(
    test_rows: List[Dict[str, Any]],
    preds_a_seeds: List[List[str]],
    preds_b_seeds: List[List[str]],
    cluster_dict: Dict[str, List[int]],
    n_boot: int = 10000,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    10,000-iteration paired cluster bootstrap directly on Scenario-Balanced Mean Macro-F1
    (1/3 equal weight across PowerTrap, CWRU, and Paderborn).
    """
    keys = sorted(cluster_dict.keys())
    idx_lists = [np.asarray(cluster_dict[k], dtype=np.int64) for k in keys]
    C = len(idx_lists)

    sc_names = ("powertrap", "cwru", "paderborn")
    gt_str = [r["true_diagnosis"] for r in test_rows]
    sc_str = [r["scenario"] for r in test_rows]

    sc_labels = {sc: sorted({gt_str[i] for i in range(len(test_rows)) if sc_str[i] == sc}) for sc in sc_names}
    all_vocab = sorted(set(gt_str) | {p for ps in (preds_a_seeds + preds_b_seeds) for p in ps})
    v2i = {c: i for i, c in enumerate(all_vocab)}
    V = len(all_vocab)

    gt_i = np.array([v2i[c] for c in gt_str], dtype=np.int64)
    sc_i = np.array([sc_names.index(s) for s in sc_str], dtype=np.int64)
    sc_lbl_idx = {si: np.array([v2i[c] for c in sc_labels[sc]], dtype=np.int64) for si, sc in enumerate(sc_names)}

    def _build_cluster_scen_stats(preds_seeds: List[List[str]]) -> np.ndarray:
        S = len(preds_seeds)
        mat = np.zeros((S, C, 3, V, 3), dtype=np.float64)
        for sd_idx, p_list in enumerate(preds_seeds):
            pi = np.array([v2i[c] for c in p_list], dtype=np.int64)
            for ci, idxs in enumerate(idx_lists):
                for j in idxs:
                    si_j, g_v, p_v = sc_i[j], gt_i[j], pi[j]
                    if g_v == p_v:
                        mat[sd_idx, ci, si_j, g_v, 0] += 1.0
                    mat[sd_idx, ci, si_j, g_v, 1] += 1.0
                    mat[sd_idx, ci, si_j, p_v, 2] += 1.0
        return mat

    def _bal_f1_from_stats(st_s3v3: np.ndarray) -> np.ndarray:
        scen_f1s = []
        for si in range(3):
            l_idx = sc_lbl_idx[si]
            sub = st_s3v3[..., si, l_idx, :]
            tp, true_sum, pred_sum = sub[..., 0], sub[..., 1], sub[..., 2]
            denom = pred_sum + true_sum
            f1_cls = np.where(denom > 0, 2.0 * tp / np.maximum(denom, 1e-12), 0.0)
            present = (true_sum > 0).astype(np.float64)
            f1_sc = (f1_cls * present).sum(axis=-1) / np.maximum(present.sum(axis=-1), 1.0)
            scen_f1s.append(f1_sc * 100.0)
        return ((scen_f1s[0] + scen_f1s[1] + scen_f1s[2]) / 3.0).mean(axis=-1)

    mat_a = _build_cluster_scen_stats(preds_a_seeds)
    mat_b = _build_cluster_scen_stats(preds_b_seeds)
    obs_a = float(_bal_f1_from_stats(mat_a.sum(axis=1)))
    obs_b = float(_bal_f1_from_stats(mat_b.sum(axis=1)))

    rng = np.random.default_rng(seed)
    diffs = []
    Sa, Sb = mat_a.shape[0], mat_b.shape[0]
    ma_flat = mat_a.transpose(1, 0, 2, 3, 4).reshape(C, -1)
    mb_flat = mat_b.transpose(1, 0, 2, 3, 4).reshape(C, -1)
    for b0 in range(0, n_boot, 1000):
        nb = min(1000, n_boot - b0)
        draws = rng.integers(0, C, size=(nb, C))
        w = np.zeros((nb, C), dtype=np.float64)
        np.add.at(w, (np.repeat(np.arange(nb), C), draws.ravel()), 1.0)
        ca = (w @ ma_flat).reshape(nb, Sa, 3, V, 3)
        cb = (w @ mb_flat).reshape(nb, Sb, 3, V, 3)
        diffs.append(_bal_f1_from_stats(ca) - _bal_f1_from_stats(cb))
    all_diffs = np.concatenate(diffs, axis=0)
    p_two = min(1.0, 2.0 * min(float(np.mean(all_diffs <= 0.0)), float(np.mean(all_diffs >= 0.0))))
    return {
        "n_clusters": C,
        "obs_a_bal_f1": round(obs_a, 2),
        "obs_b_bal_f1": round(obs_b, 2),
        "obs_diff_bal_f1_pp": round(obs_a - obs_b, 2),
        "ci95_low_pp": round(float(np.percentile(all_diffs, 2.5)), 2),
        "ci95_high_pp": round(float(np.percentile(all_diffs, 97.5)), 2),
        "p_two_sided": round(max(p_two, 1.0 / n_boot), 4),
    }


def cluster_bootstrap_balanced_recall(
    test_rows: List[Dict[str, Any]],
    corr_a_seeds: List[List[int]],
    corr_b_seeds: List[List[int]],
    cluster_dict: Dict[str, List[int]],
    n_boot: int = 10000,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    10,000-iteration paired cluster bootstrap on Scenario-Balanced Macro-Recall
    (applicable directly to binary per-packet correctness vectors).
    """
    keys = sorted(cluster_dict.keys())
    idx_lists = [np.asarray(cluster_dict[k], dtype=np.int64) for k in keys]
    C = len(idx_lists)

    sc_names = ("powertrap", "cwru", "paderborn")
    gt_str = [r["true_diagnosis"] for r in test_rows]
    sc_str = [r["scenario"] for r in test_rows]
    sc_labels = {sc: sorted({gt_str[i] for i in range(len(test_rows)) if sc_str[i] == sc}) for sc in sc_names}
    all_v = sorted(set(gt_str))
    v2i = {c: i for i, c in enumerate(all_v)}
    V = len(all_v)
    gt_i = np.array([v2i[c] for c in gt_str], dtype=np.int64)
    sc_i = np.array([sc_names.index(s) for s in sc_str], dtype=np.int64)
    sc_lbl = {si: np.array([v2i[c] for c in sc_labels[sc]], dtype=np.int64) for si, sc in enumerate(sc_names)}

    def _mat(corrs: List[List[int]]) -> np.ndarray:
        S = len(corrs)
        m = np.zeros((S, C, 3, V, 2), dtype=np.float64)
        for s_ix, cv in enumerate(corrs):
            for ci, idxs in enumerate(idx_lists):
                for j in idxs:
                    m[s_ix, ci, sc_i[j], gt_i[j], 0] += float(cv[j])
                    m[s_ix, ci, sc_i[j], gt_i[j], 1] += 1.0
        return m

    def _rec(st: np.ndarray) -> np.ndarray:
        recs = []
        for si in range(3):
            sub = st[..., si, sc_lbl[si], :]
            tp, tot = sub[..., 0], sub[..., 1]
            r_c = np.where(tot > 0, tp / np.maximum(tot, 1e-12), 0.0)
            pres = (tot > 0).astype(np.float64)
            recs.append((r_c * pres).sum(axis=-1) / np.maximum(pres.sum(axis=-1), 1.0) * 100.0)
        return ((recs[0] + recs[1] + recs[2]) / 3.0).mean(axis=-1)

    ma, mb = _mat(corr_a_seeds), _mat(corr_b_seeds)
    oa, ob = float(_rec(ma.sum(axis=1))), float(_rec(mb.sum(axis=1)))
    rng = np.random.default_rng(seed)
    diffs = []
    Sa, Sb = ma.shape[0], mb.shape[0]
    ma_flat = ma.transpose(1, 0, 2, 3, 4).reshape(C, -1)
    mb_flat = mb.transpose(1, 0, 2, 3, 4).reshape(C, -1)
    for b0 in range(0, n_boot, 1000):
        nb = min(1000, n_boot - b0)
        dr = rng.integers(0, C, size=(nb, C))
        w = np.zeros((nb, C), dtype=np.float64)
        np.add.at(w, (np.repeat(np.arange(nb), C), dr.ravel()), 1.0)
        ca = (w @ ma_flat).reshape(nb, Sa, 3, V, 2)
        cb = (w @ mb_flat).reshape(nb, Sb, 3, V, 2)
        diffs.append(_rec(ca) - _rec(cb))
    ad = np.concatenate(diffs)
    p_two = min(1.0, 2.0 * min(float(np.mean(ad <= 0.0)), float(np.mean(ad >= 0.0))))
    return {
        "n_clusters": C,
        "obs_a_bal_rec": round(oa, 2),
        "obs_b_bal_rec": round(ob, 2),
        "obs_diff_bal_rec_pp": round(oa - ob, 2),
        "ci95_low_pp": round(float(np.percentile(ad, 2.5)), 2),
        "ci95_high_pp": round(float(np.percentile(ad, 97.5)), 2),
        "p_two_sided": round(max(p_two, 1.0 / n_boot), 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Run paired McNemar and physical-cluster bootstrap significance tests.")
    ap.add_argument("--test-corpus", type=str, required=True, help="Path to test_udep.jsonl")
    ap.add_argument("--run-a", type=str, nargs="+", required=True, help="One or more seed JSON files for Method A")
    ap.add_argument("--run-b", type=str, nargs="+", required=True, help="One or more seed JSON files for Method B")
    ap.add_argument("--n-boot", type=int, default=10000)
    args = ap.parse_args()

    te_rows = [json.loads(line) for line in Path(args.test_corpus).read_text(encoding="utf-8").splitlines() if line.strip()]
    clusters = build_physical_clusters(te_rows)
    runs_a = [json.loads(Path(p).read_text(encoding="utf-8"))["test_metrics"] for p in args.run_a]
    runs_b = [json.loads(Path(p).read_text(encoding="utf-8"))["test_metrics"] for p in args.run_b]

    out: Dict[str, Any] = {
        "mcnemar_seed0": exact_mcnemar_test(runs_a[0]["diag_correct_vec"], runs_b[0]["diag_correct_vec"]),
        "cluster_boot_rec_recall": cluster_bootstrap_balanced_recall(
            te_rows, [r["diag_correct_vec"] for r in runs_a], [r["diag_correct_vec"] for r in runs_b], clusters["rec_clusters"], n_boot=args.n_boot
        ),
        "cluster_boot_unit_recall": cluster_bootstrap_balanced_recall(
            te_rows, [r["diag_correct_vec"] for r in runs_a], [r["diag_correct_vec"] for r in runs_b], clusters["entity_clusters"], n_boot=args.n_boot
        ),
    }
    if all("sys_diag_preds" in r for r in (runs_a + runs_b)):
        out["cluster_boot_rec_bal_f1"] = cluster_bootstrap_balanced_f1(
            te_rows, [r["sys_diag_preds"] for r in runs_a], [r["sys_diag_preds"] for r in runs_b], clusters["rec_clusters"], n_boot=args.n_boot
        )
        out["cluster_boot_unit_bal_f1"] = cluster_bootstrap_balanced_f1(
            te_rows, [r["sys_diag_preds"] for r in runs_a], [r["sys_diag_preds"] for r in runs_b], clusters["entity_clusters"], n_boot=args.n_boot
        )
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
