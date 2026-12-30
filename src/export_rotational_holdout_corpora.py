#!/usr/bin/env python3
"""
Exports strict zero-exposure single-channel 15-60 kHz AE UDEP corpora for rotational
dual-orifice compound holdout folds:
  - Holdout_S3_Dual_06_06 (2x0.6 mm unseen; S0, S1, S2, S4, S5 seen)
  - Holdout_S4_Dual_08_08 (2x0.8 mm unseen; S0, S1, S2, S3, S5 seen)
Re-trains Stage-1 frontend strictly on the 5 seen classes of each fold with zero unseen-class waveforms.
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path
from typing import Dict, List, Any
import numpy as np
import torch

from run_stage1_and_udep import (
    set_seed,
    slice_data_dict,
    load_powertrap_windows,
    apply_ae_perturbation,
    train_single_model,
    predict_model,
    calibrated_metrics,
    pack_sig_vec_160,
    build_llm_record,
)
from udep_and_verifier import build_udep_packet


def export_fold(
    fold_tag: str,
    unseen_cid: int,
    raw_dir: Path,
    bench_dir: Path,
    base_corpus_dir: Path,
    out_corpus_dir: Path,
    device: torch.device,
    epochs_pt: int = 24,
) -> Dict[str, Any]:
    set_seed(42 + unseen_cid)
    out_corpus_dir.mkdir(parents=True, exist_ok=True)
    pt_splits = json.loads((bench_dir / "powertrap6_splits.json").read_text())
    pt_class_names = [pt_splits["class_map"][str(i)]["code"] for i in range(6)]
    unseen_code = pt_class_names[unseen_cid]
    seen_cids = [c for c in range(6) if c != unseen_cid]
    cid_to_local = {c: i for i, c in enumerate(seen_cids)}
    seen_names = [pt_class_names[c] for c in seen_cids]

    fcfg = pt_splits["PT_B2_CompoundHoldout"][fold_tag]
    tr_seen = load_powertrap_windows(raw_dir, bench_dir, fcfg["train_seen"], "train", 80)
    va_seen = load_powertrap_windows(raw_dir, bench_dir, fcfg["val_seen"], "val", 80)
    te_seen = load_powertrap_windows(raw_dir, bench_dir, fcfg["test_seen"], "test", 80)
    te_unseen = load_powertrap_windows(raw_dir, bench_dir, fcfg["test_unseen"], "test", 80)

    tr_seen["labels"] = np.array([cid_to_local[int(c)] for c in tr_seen["labels"]], dtype=np.int64)
    va_seen["labels"] = np.array([cid_to_local[int(c)] for c in va_seen["labels"]], dtype=np.int64)
    te_seen["labels"] = np.array([cid_to_local[int(c)] for c in te_seen["labels"]], dtype=np.int64)

    mdl_5, cal_5 = train_single_model("CalibClip_SingleAE", "powertrap", tr_seen, va_seen, 5, device, epochs=epochs_pt, seed=42)

    def _sample_idx(n: int, k: int) -> np.ndarray:
        return np.arange(n) if n <= k else np.linspace(0, n - 1, k, dtype=int)

    seq_counter = {"train": 0, "val": 0, "test": 0}

    def _emit_pt(d_src, pr_d, mc_d, cal_d, c_names, idx, gt_cls, attr, is_flt, sp_tag, is_inner_comp: bool = False) -> Dict[str, Any]:
        seq_counter[sp_tag] += 1
        pkt_id = f"pkt_{seq_counter[sp_tag]:06d}"
        sv = pack_sig_vec_160(
            pr_d["emb"][idx], d_src["phys"][idx], cal_d["phys_scaler"],
            mc_d["probs"][idx], float(mc_d["ood_z"][idx]), float(mc_d["nov_z"][idx])
        )
        ud = build_udep_packet(
            "powertrap", c_names, mc_d["probs"][idx],
            float(mc_d["ood_z"][idx]), d_src["records"][idx],
            prototype_novelty_z=float(mc_d["nov_z"][idx]),
            extra_heads={
                "basis_probs": [round(float(x), 4) for x in pr_d["basis_probs"][idx]],
                "sym_leak_prob": round(float(pr_d["sym_leak_prob"][idx]), 4),
            },
        )
        return build_llm_record(
            ud, sv, d_src["phys"][idx].tolist(), float(d_src["pressures"][idx]) / 2.25,
            gt_cls, attr, is_flt, sp_tag,
            packet_id=pkt_id,
            source_recording_id=str(d_src["uids"][idx]),
            physical_unit_id=f"seat_{gt_cls}",
            is_inner_compositional_fold=is_inner_comp,
        )

    # Reuse bearing rows from base_corpus_dir so cross-equipment training remains identical
    def _non_pt_rows(fname: str) -> List[Dict[str, Any]]:
        rows = [json.loads(ln) for ln in (base_corpus_dir / fname).read_text(encoding="utf-8").splitlines() if ln.strip()]
        return [r for r in rows if r["scenario"] != "powertrap"]

    tr_out, va_out, te_out = [], [], []
    for sp_tag, d_src, bn, dest in [("train", tr_seen, 150, tr_out), ("val", va_seen, 48, va_out)]:
        pr_c = predict_model(mdl_5, "CalibClip_SingleAE", d_src, cal_5, device)
        mc_c = calibrated_metrics(pr_c, d_src, d_src["labels"], cal_5)
        for idx in _sample_idx(len(d_src["labels"]), bn):
            gt_cls = seen_names[int(d_src["labels"][idx])]
            attr = "A1_SENSOR_ACQ_DEGRADATION" if d_src["max_clip_pct"][idx] >= 10.0 else "A0_NOMINAL_ID"
            dest.append(_emit_pt(d_src, pr_c, mc_c, cal_5, seen_names, idx, gt_cls, attr, gt_cls != "S0_Healthy", sp_tag))
        for p_mode in ("sensor_dropout", "couplant_9db", "couplant_12db"):
            d_p = apply_ae_perturbation(d_src, p_mode, seed=101 if sp_tag == "train" else 202)
            pr_p = predict_model(mdl_5, "CalibClip_SingleAE", d_p, cal_5, device)
            mc_p = calibrated_metrics(pr_p, d_p, d_p["labels"], cal_5)
            for idx in _sample_idx(len(d_p["labels"]), max(4, bn // 3)):
                gt_cls = seen_names[int(d_p["labels"][idx])]
                dest.append(_emit_pt(d_p, pr_p, mc_p, cal_5, seen_names, idx, gt_cls, "A1_SENSOR_ACQ_DEGRADATION", gt_cls != "S0_Healthy", sp_tag))
        d_m5 = apply_ae_perturbation(d_src, "snr_minus5db", seed=303 if sp_tag == "train" else 404)
        pr_m5 = predict_model(mdl_5, "CalibClip_SingleAE", d_m5, cal_5, device)
        mc_m5 = calibrated_metrics(pr_m5, d_m5, d_m5["labels"], cal_5)
        for idx in _sample_idx(len(d_m5["labels"]), max(4, bn // 3)):
            dest.append(_emit_pt(d_m5, pr_m5, mc_m5, cal_5, seen_names, idx, "ABSTAIN_UNKNOWN", "A4_EVIDENCE_CONFLICT_ABSTAIN", True, sp_tag))

    # Inner leave-one-compound-out over the remaining 2 seen dual-orifice classes
    inner_dual_cids = [c for c in (3, 4, 5) if c != unseen_cid]
    for h_orig in inner_dual_cids:
        h_loc = cid_to_local[h_orig]
        h_name = pt_class_names[h_orig]
        in_locs = [i for i in range(5) if i != h_loc]
        in_map = {loc: j for j, loc in enumerate(in_locs)}
        in_names = [seen_names[loc] for loc in in_locs]
        tr_i = slice_data_dict(tr_seen, np.where(np.isin(tr_seen["labels"], in_locs))[0])
        va_i = slice_data_dict(va_seen, np.where(np.isin(va_seen["labels"], in_locs))[0])
        tr_i["labels"] = np.array([in_map[int(c)] for c in tr_i["labels"]], dtype=np.int64)
        va_i["labels"] = np.array([in_map[int(c)] for c in va_i["labels"]], dtype=np.int64)
        mdl_i, cal_i = train_single_model("CalibClip_SingleAE", "powertrap", tr_i, va_i, 4, device, epochs=epochs_pt, seed=70 + h_orig)
        for sp_tag, d_src, bn, dest in [("train", tr_seen, 150, tr_out), ("val", va_seen, 48, va_out)]:
            mh = d_src["labels"] == h_loc
            if np.any(mh):
                dh = slice_data_dict(d_src, np.where(mh)[0])
                pr_h = predict_model(mdl_i, "CalibClip_SingleAE", dh, cal_i, device)
                mc_h = calibrated_metrics(pr_h, dh, np.ones(len(dh["labels"]), dtype=np.int64), cal_i)
                for idx in _sample_idx(len(dh["labels"]), max(6, (bn * 2) // 3)):
                    dest.append(_emit_pt(dh, pr_h, mc_h, cal_i, in_names, idx, h_name, "A2_UNSEEN_COMPOUND_DEFECT", True, sp_tag, is_inner_comp=True))

    # Test packets: seen A0 + seen A1 + 150 unseen dual-orifice A2
    pr_ts = predict_model(mdl_5, "CalibClip_SingleAE", te_seen, cal_5, device)
    mc_ts = calibrated_metrics(pr_ts, te_seen, te_seen["labels"], cal_5)
    for idx in _sample_idx(len(te_seen["labels"]), 120):
        gt_cls = seen_names[int(te_seen["labels"][idx])]
        te_out.append(_emit_pt(te_seen, pr_ts, mc_ts, cal_5, seen_names, idx, gt_cls, "A0_NOMINAL_ID", gt_cls != "S0_Healthy", "test"))
    for p_mode in ("sensor_dropout", "couplant_9db", "couplant_12db"):
        d_p = apply_ae_perturbation(te_seen, p_mode, seed=505)
        pr_p = predict_model(mdl_5, "CalibClip_SingleAE", d_p, cal_5, device)
        mc_p = calibrated_metrics(pr_p, d_p, d_p["labels"], cal_5)
        for idx in _sample_idx(len(d_p["labels"]), 60):
            gt_cls = seen_names[int(d_p["labels"][idx])]
            te_out.append(_emit_pt(d_p, pr_p, mc_p, cal_5, seen_names, idx, gt_cls, "A1_SENSOR_ACQ_DEGRADATION", gt_cls != "S0_Healthy", "test"))
    pr_tu = predict_model(mdl_5, "CalibClip_SingleAE", te_unseen, cal_5, device)
    mc_tu = calibrated_metrics(pr_tu, te_unseen, np.ones(len(te_unseen["labels"]), dtype=np.int64), cal_5)
    for idx in _sample_idx(len(te_unseen["labels"]), 150):
        te_out.append(_emit_pt(te_unseen, pr_tu, mc_tu, cal_5, seen_names, idx, unseen_code, "A2_UNSEEN_COMPOUND_DEFECT", True, "test"))

    tr_full = tr_out + _non_pt_rows("train_udep.jsonl")
    va_full = va_out + _non_pt_rows("val_udep.jsonl")
    te_full = te_out + _non_pt_rows("test_udep.jsonl")
    for fn, rows in [("train_udep.jsonl", tr_full), ("val_udep.jsonl", va_full), ("test_udep.jsonl", te_full)]:
        (out_corpus_dir / fn).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return {"fold_tag": fold_tag, "unseen_code": unseen_code, "counts": {"train": len(tr_full), "val": len(va_full), "test": len(te_full)}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--powertrap-raw-dir", type=str, required=True)
    ap.add_argument("--bench-data-dir", type=str, required=True)
    ap.add_argument("--base-corpus-dir", type=str, required=True)
    ap.add_argument("--out-root", type=str, required=True)
    args = ap.parse_args()
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    meta = {}
    for f_tag, u_cid in [("Holdout_S3_Dual_06_06", 3), ("Holdout_S4_Dual_08_08", 4)]:
        meta[f_tag] = export_fold(
            f_tag, u_cid, Path(args.powertrap_raw_dir), Path(args.bench_data_dir),
            Path(args.base_corpus_dir), Path(args.out_root) / f_tag, dev
        )
        print("[ROTATIONAL-CORPUS]", meta[f_tag], flush=True)
    (Path(args.out_root) / "rotational_meta.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
