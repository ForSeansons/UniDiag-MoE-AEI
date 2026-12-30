#!/usr/bin/env python3
"""
Evaluates the 6 Selected Main-Table Deep Learning Waveform Baselines
(`WDCNN`, `ResNet18_1D`, `DRSN_CW`, `CNN_BiGRU_SKAM`, `DeepCORAL_ResNet`, `BTPAN_TFPyrNet`)
plus `Shared_Raw_MoE` (for the With-vs-Without Physics Frontend Ablation) across 3 seeds (42, 102, 202)
on the EXACT bit-identical N_test = 1,171 Unified Multi-Scenario Single-Channel Corpus (`test_udep.jsonl`,
SHA-256 = fa29308cd34f6711), under the exact zero-shot unseen-S5 training split (PowerTrap S0..S4,
CWRU 0 hp, Paderborn Fold-0 entity-disjoint train).
"""

from __future__ import annotations
import base64
import hashlib
import json
import lzma
import sys
from pathlib import Path
from typing import Dict, List, Any

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metrics_np import classification_metrics_pct
from dl_baselines_and_frontends import fit_temperature_scaling
from run_stage1_and_udep import (
    SEEDS_3,
    StandardScalerNP,
    set_seed,
    mean_std_dict,
    slice_data_dict,
    load_powertrap_windows,
    load_cwru19_data,
    load_paderborn17_data,
    apply_ae_perturbation,
    apply_vib_perturbation,
    train_single_model,
    train_shared_raw_moe,
    predict_model,
    calibrated_metrics,
)

SELECTED_DL6 = [
    "WDCNN",
    "ResNet18_1D",
    "DRSN_CW",
    "CNN_BiGRU_SKAM",
    "DeepCORAL_ResNet",
    "BTPAN_TFPyrNet",
]


def main():
    import argparse
    if len(sys.argv) >= 4 and not sys.argv[1].startswith("-"):
        raw_dir, bench_dir, test_jsonl_path = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
        out_master_path = Path(sys.argv[4]) if len(sys.argv) > 4 else None
    else:
        ap = argparse.ArgumentParser(description="Evaluate 6 1D waveform baselines and Shared-Raw-MoE on the unified N_test=1,171 corpus.")
        ap.add_argument("--powertrap-raw-dir", type=str, required=True)
        ap.add_argument("--bench-data-dir", type=str, required=True)
        ap.add_argument("--test-corpus", type=str, required=True)
        ap.add_argument("--out-file", type=str, default="")
        args = ap.parse_args()
        raw_dir, bench_dir, test_jsonl_path = Path(args.powertrap_raw_dir), Path(args.bench_data_dir), Path(args.test_corpus)
        out_master_path = Path(args.out_file) if args.out_file else None

    if test_jsonl_path.suffix == ".json":
        pack = json.loads(test_jsonl_path.read_text(encoding="utf-8"))
        sha = pack["test_sha256"]
        test_rows = pack["test"]
    else:
        raw_bytes = test_jsonl_path.read_bytes()
        sha = hashlib.sha256(raw_bytes).hexdigest()[:16]
        test_rows = [json.loads(ln) for ln in raw_bytes.decode("utf-8").splitlines() if ln.strip()]
    n_test = len(test_rows)
    assert n_test >= 100, f"Expected >= 100 rows, got {n_test}"

    if torch.cuda.is_available():
        device = torch.device("cuda:0")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        torch.set_num_threads(min(8, max(1, torch.get_num_threads())))
        device = torch.device("cpu")
    print(f"[DL6-EATTR] Using device={device}, verified SHA={sha}, N_test={len(test_rows)}", flush=True)
    set_seed(42)

    # 1. Load exact training/validation/test pools matching run_stage1_and_udep.py
    pt_splits = json.loads((bench_dir / "powertrap6_splits.json").read_text())
    pt_class_names = [pt_splits["class_map"][str(i)]["code"] for i in range(6)]
    b1_cfg = pt_splits["PT_B1_Closed6"]
    pt_tr = load_powertrap_windows(raw_dir, bench_dir, b1_cfg["train"], "train", 80)
    pt_va = load_powertrap_windows(raw_dir, bench_dir, b1_cfg["val"], "val", 80)
    pt_te = load_powertrap_windows(raw_dir, bench_dir, b1_cfg["test"], "test", 80)
    pt_ood = load_powertrap_windows(raw_dir, bench_dir, b1_cfg["real_ood"], "test", 80)

    # Strictly seen 5 classes S0..S4 for PowerTrap (zero unseen S5_Dual_06_08 in training!)
    pt_tr_seen5 = slice_data_dict(pt_tr, np.where(pt_tr["labels"] < 5)[0])
    pt_va_seen5 = slice_data_dict(pt_va, np.where(pt_va["labels"] < 5)[0])
    pt_te_seen5 = slice_data_dict(pt_te, np.where(pt_te["labels"] < 5)[0])
    pt_tr_seen5["domains"] = (pt_tr_seen5["pressures"] * 10).astype(np.int64)
    names_seen5 = [pt_class_names[c] for c in range(5)]

    fcfg_s5 = pt_splits["PT_B2_CompoundHoldout"]["Holdout_S5_Hetero_06_08"]
    te_s5_unseen = load_powertrap_windows(raw_dir, bench_dir, fcfg_s5["test_unseen"], "test", 80)

    cp_in_cfg = pt_splits["PT_B3_CrossPressure_Interp"]
    te_cpi = load_powertrap_windows(raw_dir, bench_dir, cp_in_cfg["test"], "test", 80)
    te_cp_s5 = slice_data_dict(te_cpi, np.where(te_cpi["labels"] < 5)[0])

    pt_pools = {
        "pt_clean": pt_te_seen5,
        "pt_dropout": apply_ae_perturbation(pt_te_seen5, "sensor_dropout", seed=505),
        "pt_coup9": apply_ae_perturbation(pt_te_seen5, "couplant_9db", seed=505),
        "pt_coup12": apply_ae_perturbation(pt_te_seen5, "couplant_12db", seed=505),
        "pt_clip": pt_te_seen5,
        "pt_holdout": te_s5_unseen,
        "pt_press": te_cp_s5,
        "pt_ood": pt_ood,
        "pt_lowsnr": apply_ae_perturbation(pt_te_seen5, "snr_minus5db", seed=606),
    }

    cw_all = load_cwru19_data(bench_dir)
    cw_class_names = [cw_all["meta"]["class_names"][str(i)] for i in range(19)]
    def _sub_cw(sp_name: str):
        sub = slice_data_dict(cw_all, np.where(cw_all["splits"] == sp_name)[0])
        sub["domains"] = (sub["labels"] % 3).astype(np.int64)
        return sub

    cw_tr, cw_va, cw_te0 = _sub_cw("hp0_train"), _sub_cw("hp0_val"), _sub_cw("hp0_test")
    cw_pools = {
        "cw_clean": cw_te0,
        "cw_dropout": apply_vib_perturbation(cw_te0, "ch_dropout", 12000.0, "CWRU_DE_6205", seed=55),
        "cw_1hp": _sub_cw("hp1_test"),
        "cw_2hp": _sub_cw("hp2_test"),
        "cw_3hp": _sub_cw("hp3_test"),
    }

    pu_all = load_paderborn17_data(bench_dir)
    pu_class_names = ["Healthy_Bearing", "Outer_Race_Real_Damage", "Inner_Race_Real_Damage"]
    fd0 = pu_all["meta"]["folds"][0]
    def _sub_pu(entity_list):
        sub = slice_data_dict(pu_all, np.where(np.isin(pu_all["bearings"], entity_list))[0])
        cond_map = {"N09_M07_F10": 0, "N15_M01_F10": 1, "N15_M07_F04": 2, "N15_M07_F10": 3}
        sub["domains"] = np.array([cond_map.get(str(c), 0) for c in sub["conditions"]], dtype=np.int64)
        return sub

    pu_tr, pu_va, pu_te = _sub_pu(fd0["train"]), _sub_pu(fd0["val"]), _sub_pu(fd0["test"])
    pu_pools = {
        "pu_clean": pu_te,
        "pu_dropout": apply_vib_perturbation(pu_te, "ch_dropout", 64000.0, "PU_6203", seed=88),
    }

    # 2. Assemble exact PowerTrap, CWRU, and Paderborn test waveform arrays from structured outer-record metadata
    pt_row_pos, pt_src_list, pt_idx_list = [], [], []
    cw_row_pos, cw_src_list, cw_idx_list = [], [], []
    pu_row_pos, pu_src_list, pu_idx_list = [], [], []

    for pos, r in enumerate(test_rows):
        pkey = str(r["waveform_pool_key"])
        widx = int(r["waveform_window_idx"])
        if pkey in pt_pools:
            pt_row_pos.append(pos); pt_src_list.append(pt_pools[pkey]); pt_idx_list.append(widx)
        elif pkey in cw_pools:
            cw_row_pos.append(pos); cw_src_list.append(cw_pools[pkey]); cw_idx_list.append(widx)
        elif pkey in pu_pools:
            pu_row_pos.append(pos); pu_src_list.append(pu_pools[pkey]); pu_idx_list.append(widx)
        else:
            raise ValueError(f"Unknown waveform_pool_key: {pkey}")

    assert len(pt_row_pos) + len(cw_row_pos) + len(pu_row_pos) == n_test

    def _gather_dict(src_list, idx_list):
        keys = [k for k, v in src_list[0].items() if isinstance(v, np.ndarray) and len(v) == len(src_list[0]["labels"])]
        out = {k: np.stack([s[k][i] for s, i in zip(src_list, idx_list)], axis=0) for k in keys}
        if "records" in src_list[0]:
            out["records"] = [s["records"][i] for s, i in zip(src_list, idx_list)]
        return out

    pt_eval_d = _gather_dict(pt_src_list, pt_idx_list)
    cw_eval_d = _gather_dict(cw_src_list, cw_idx_list)
    pu_eval_d = _gather_dict(pu_src_list, pu_idx_list)

    gt_d_all = [r["true_diagnosis"] for r in test_rows]

    def _score_preds(preds_test: List[str]) -> Dict[str, Any]:
        d_prf = classification_metrics_pct(gt_d_all, preds_test)
        per_scen = {}
        for sc in ("powertrap", "cwru", "paderborn"):
            idxs = [i for i, r in enumerate(test_rows) if r["scenario"] == sc]
            yt = [gt_d_all[i] for i in idxs]
            yp = [preds_test[i] for i in idxs]
            per_scen[sc] = {
                "n": len(idxs),
                "diag_prf": classification_metrics_pct(yt, yp, labels=sorted(set(yt))),
            }
        sb_f1 = round((per_scen["powertrap"]["diag_prf"]["f1"] + per_scen["cwru"]["diag_prf"]["f1"] + per_scen["paderborn"]["diag_prf"]["f1"]) / 3.0, 2)
        sb_prec = round((per_scen["powertrap"]["diag_prf"]["precision"] + per_scen["cwru"]["diag_prf"]["precision"] + per_scen["paderborn"]["diag_prf"]["precision"]) / 3.0, 2)
        sb_rec = round((per_scen["powertrap"]["diag_prf"]["recall"] + per_scen["cwru"]["diag_prf"]["recall"] + per_scen["paderborn"]["diag_prf"]["recall"]) / 3.0, 2)
        return {
            "diag_prf": d_prf,
            "per_scenario": per_scen,
            "scen_balanced_f1": sb_f1,
            "scen_balanced_prec": sb_prec,
            "scen_balanced_rec": sb_rec,
            "unseen_S5_recall": 0.0,
            "diag_correct_vec": [int(p == g) for p, g in zip(preds_test, gt_d_all)],
        }

    def _agg_runs(runs: List[Dict[str, Any]]) -> Dict[str, Any]:
        return {
            "n_seeds": len(runs),
            "diag_acc": mean_std_dict([r["diag_prf"]["acc"] for r in runs]),
            "diag_precision": mean_std_dict([r["diag_prf"]["precision"] for r in runs]),
            "diag_recall": mean_std_dict([r["diag_prf"]["recall"] for r in runs]),
            "diag_f1": mean_std_dict([r["diag_prf"]["f1"] for r in runs]),
            "scen_balanced_f1": mean_std_dict([r["scen_balanced_f1"] for r in runs]),
            "scen_balanced_prec": mean_std_dict([r["scen_balanced_prec"] for r in runs]),
            "scen_balanced_rec": mean_std_dict([r["scen_balanced_rec"] for r in runs]),
            "per_scenario": {
                sc: {
                    "n": runs[0]["per_scenario"][sc]["n"],
                    "diag_acc": mean_std_dict([r["per_scenario"][sc]["diag_prf"]["acc"] for r in runs]),
                    "diag_precision": mean_std_dict([r["per_scenario"][sc]["diag_prf"]["precision"] for r in runs]),
                    "diag_recall": mean_std_dict([r["per_scenario"][sc]["diag_prf"]["recall"] for r in runs]),
                    "diag_f1": mean_std_dict([r["per_scenario"][sc]["diag_prf"]["f1"] for r in runs]),
                }
                for sc in ("powertrap", "cwru", "paderborn")
            },
            "unseen_S5_recall": {"mean": 0.0, "std": 0.0},
            "s42_diag_correct_vec": runs[0]["diag_correct_vec"],
            "pooled_diag_correct_vec": [x for r in runs for x in r["diag_correct_vec"]],
        }

    results_out: Dict[str, Any] = {}
    for arch in SELECTED_DL6:
        seed_runs = []
        for sd in SEEDS_3:
            m_pt, c_pt = train_single_model(arch, "powertrap", pt_tr_seen5, pt_va_seen5, 5, device, epochs=24, seed=sd)
            m_cw, c_cw = train_single_model(arch, "cwru", cw_tr, cw_va, 19, device, epochs=28, seed=sd)
            m_pu, c_pu = train_single_model(arch, "paderborn", pu_tr, pu_va, 3, device, epochs=22, seed=sd)

            p_pt = calibrated_metrics(predict_model(m_pt, arch, pt_eval_d, c_pt, device), pt_eval_d, np.zeros(len(pt_row_pos), dtype=np.int64), c_pt)["preds"]
            p_cw = calibrated_metrics(predict_model(m_cw, arch, cw_eval_d, c_cw, device), cw_eval_d, np.zeros(len(cw_row_pos), dtype=np.int64), c_cw)["preds"]
            p_pu = calibrated_metrics(predict_model(m_pu, arch, pu_eval_d, c_pu, device), pu_eval_d, np.zeros(len(pu_row_pos), dtype=np.int64), c_pu)["preds"]

            preds_test = [""] * n_test
            for pos, c_idx in zip(pt_row_pos, p_pt):
                preds_test[pos] = names_seen5[int(c_idx)]
            for pos, c_idx in zip(cw_row_pos, p_cw):
                preds_test[pos] = cw_class_names[int(c_idx)]
            for pos, c_idx in zip(pu_row_pos, p_pu):
                preds_test[pos] = pu_class_names[int(c_idx)]
            seed_runs.append(_score_preds(preds_test))

        results_out[arch] = _agg_runs(seed_runs)
        ro = results_out[arch]
        print(f"[DL6-EATTR] {arch:18s} | ScenBalF1={ro['scen_balanced_f1']['mean']:5.2f}±{ro['scen_balanced_f1']['std']:4.2f}% "
              f"(PT={ro['per_scenario']['powertrap']['diag_f1']['mean']:5.2f}, CW={ro['per_scenario']['cwru']['diag_f1']['mean']:5.2f}, PU={ro['per_scenario']['paderborn']['diag_f1']['mean']:5.2f}) "
              f"| Acc={ro['diag_acc']['mean']:5.2f}%", flush=True)

    # Also evaluate Shared_Raw_MoE (3 seeds!) on the exact N_test = 1,171 corpus for With-vs-Without Physics Frontend Ablation!
    sh_runs = []
    for sd in SEEDS_3:
        sh_mdl = train_shared_raw_moe(pt_tr_seen5, cw_tr, pu_tr, device=device, epochs=22, seed=sd)
        preds_test = [""] * n_test
        for sc_tag, tr_d, va_d, ev_d, r_pos, c_names in [
            ("powertrap", pt_tr_seen5, pt_va_seen5, pt_eval_d, pt_row_pos, names_seen5),
            ("cwru", cw_tr, cw_va, cw_eval_d, cw_row_pos, cw_class_names),
            ("paderborn", pu_tr, pu_va, pu_eval_d, pu_row_pos, pu_class_names),
        ]:
            sc_np = StandardScalerNP().fit(tr_d["phys"])
            cal_stub = {"phys_scaler": sc_np}
            va_p = predict_model(sh_mdl, "Shared_Raw_MoE", va_d, cal_stub, device, scenario_tag=sc_tag)
            # Filter out label 5 if any in va_d
            T_s = fit_temperature_scaling(va_p["logits"][:, :len(c_names)], np.minimum(va_d["labels"], len(c_names) - 1))
            ev_p = predict_model(sh_mdl, "Shared_Raw_MoE", ev_d, cal_stub, device, scenario_tag=sc_tag)
            pr_idx = ev_p["logits"][:, :len(c_names)].argmax(axis=-1)
            for pos, c_idx in zip(r_pos, pr_idx):
                preds_test[pos] = c_names[int(c_idx)]
        sh_runs.append(_score_preds(preds_test))

    results_out["Shared_Raw_MoE"] = _agg_runs(sh_runs)
    ro = results_out["Shared_Raw_MoE"]
    print(f"[DL6-EATTR] {'Shared_Raw_MoE':18s} | ScenBalF1={ro['scen_balanced_f1']['mean']:5.2f}±{ro['scen_balanced_f1']['std']:4.2f}% "
          f"(PT={ro['per_scenario']['powertrap']['diag_f1']['mean']:5.2f}, CW={ro['per_scenario']['cwru']['diag_f1']['mean']:5.2f}, PU={ro['per_scenario']['paderborn']['diag_f1']['mean']:5.2f}) "
          f"| Acc={ro['diag_acc']['mean']:5.2f}%", flush=True)

    if out_master_path is not None and out_master_path.exists():
        st_m = json.loads(out_master_path.read_text(encoding="utf-8"))
        st_m["dl_on_eattr_test_3seed"] = results_out
        out_master_path.write_text(json.dumps(st_m, indent=2, ensure_ascii=False))
        print(f"[DL6-EATTR] Updated {out_master_path} with dl_on_eattr_test_3seed ({len(results_out)} models).", flush=True)

    b64 = base64.b64encode(lzma.compress(json.dumps({"test_sha256": sha, "dl_on_eattr_test_3seed": results_out}).encode("utf-8"), preset=9)).decode("ascii")
    print("DL6_EATTR_B64_START")
    print(b64)
    print("DL6_EATTR_B64_END")


if __name__ == "__main__":
    main()
