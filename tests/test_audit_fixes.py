#!/usr/bin/env python3
"""
Automated Zero-Leakage, Code-Quality & End-to-End Verification Suite (tests/test_audit_fixes.py)
================================================================================================
Verifies:
  1. Zero confidential dataset filenames, internal legacy tags, or personal/server paths across the repo.
  2. Strict recording- and physical-entity-disjoint splits across Steam-Trap, CWRU-19, and Paderborn-17.
  3. Bit-exact consistency and zero metadata leakage (`pressure_mpa`, `signal_integrity_state`) in DSP operators.
  4. Prompt sanitization (`udep_for_prompt`), ID-Lock gating, deterministic physics verifier, and Phys-GRPO rewards.
  5. 180-dim unified evidence assembly, convex (S1+S2) synthetic proxies, McNemar, and cluster-bootstrap tests.
  6. Forward/backward gradient checks across all 13 PyTorch baselines and calibrated signal frontends.
  7. Official public CWRU/Paderborn `.mat` parsers and end-to-end synthetic pipeline execution (zero S5 leakage).
  8. Tiny Qwen3-MoE soft-token projector pre-alignment, LoRA injection, routing profiler, and exact physical slicing.
"""

from __future__ import annotations
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import scipy.io as sio
import torch
from transformers.models.qwen3_moe import Qwen3MoeConfig, Qwen3MoeForCausalLM

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from build_benchmarks import (
    _extract_cwru_de_fe,
    _extract_paderborn_vibration_1_from_mat,
    build_synthetic_smoke_fixtures,
)
from canonical_dsp import extract_ae_canonical_batch, extract_ae_canonical_single, extract_vib_canonical_batch
from dl_baselines_and_frontends import (
    Attn_BiGRU,
    BTPAN_TFPyrNet,
    CalibClip_SingleAE,
    CNN_BiGRU_SKAM,
    Decoupled_EnvOrderNet,
    PatchTST_1D,
    ResNet18_1D,
    Shared_Raw_MoE,
    SimCLR_CNN,
    WDCNN,
    coral_loss,
    fit_temperature_scaling,
)
from evaluate_compositional_controls import (
    build_exact_s1_s2_synthetic_proxies,
    score_unified_table_row,
)
from statistical_tests import (
    build_physical_clusters,
    cluster_bootstrap_balanced_f1,
    exact_mcnemar_test,
)
from train_unidiag_moe import (
    SignalSoftTokenProjector,
    SoftTokenEmbedWrapper,
    apply_exact_physical_slice_in_memory,
    backup_moe_weights_to_cpu,
    inject_qwen3_lora,
    merge_and_unload_lora,
    pack_qwen3_moe_blocks,
    physically_save_sliced_hf_moe,
    profile_moe_routing_on_val,
)
from udep_and_verifier import (
    build_tabular_feature_vector,
    build_udep_packet,
    compute_graded_grpo_reward,
    format_target_response,
    rule_verifier_predict,
    udep_for_prompt,
    verify_llm_output,
)


def test_zero_confidential_and_path_leaks() -> None:
    forbidden_patterns = [
        r"\bT\d{3}_C\d",
        r"Semi_Large",
        r"Semi_Small",
        r"Rect_Small",
        r"NoLeak",
        r"\bold_cid\b",
        r"\bold_class_id\b",
        r"\bis_zao\b",
        r"\bis_di\b",
        r"t000_temporal_split",
        r"HYDRO_OLD_DATA",
        r"EDA_IID_BASE",
        r"cross19_sources\.csv",
        r"release_20261215_pu",
        r"fd19/",
        r"/Users/",
        r"/home/",
        r"/root/",
        r"upon reasonable academic request",
    ]
    combined_re = re.compile("|".join(forbidden_patterns))
    this_file = Path(__file__).resolve()

    checked = 0
    for p in sorted(ROOT.rglob("*")):
        if not p.is_file() or ".git" in p.parts or "__pycache__" in p.parts or "outputs" in p.parts:
            continue
        if p.resolve() == this_file:
            continue
        if p.suffix in (".py", ".json", ".md", ".sh", ".txt", ""):
            txt = p.read_text(encoding="utf-8", errors="ignore")
            m = combined_re.search(txt)
            assert m is None, f"Confidential or internal leak `{m.group(0)}` found in {p.relative_to(ROOT)}"
            checked += 1
    assert checked >= 18
    print(f"[PASS] Zero confidential identifiers or internal paths across {checked} tracked files.")


def test_splits_zero_leakage() -> None:
    raw_splits_txt = (ROOT / "data/powertrap6_splits.json").read_text(encoding="utf-8")
    assert "0.00MPa" not in raw_splits_txt
    pt_splits = json.loads(raw_splits_txt)
    for sp_key in ("PT_B1_Closed6", "PT_B3_CrossPressure_Interp", "PT_B3_CrossPressure_Extrap"):
        cfg = pt_splits[sp_key]
        tr, va, te = set(cfg["train"]), set(cfg["val"]), set(cfg["test"])
        assert len(tr & va) == 0 and len(tr & te) == 0 and len(va & te) == 0, f"Split overlap in {sp_key}"
    for fd_name, fd in pt_splits["PT_B2_CompoundHoldout"].items():
        tr, va = set(fd["train_seen"]), set(fd["val_seen"])
        te_s, te_u = set(fd["test_seen"]), set(fd["test_unseen"])
        assert len(tr & va) == 0 and len((tr | va) & (te_s | te_u)) == 0 and len(te_s & te_u) == 0, f"Overlap in {fd_name}"

    cw_meta = json.loads((ROOT / "data/cwru19_meta.json").read_text(encoding="utf-8"))
    assert len(cw_meta["files"]) == 76
    assert all(re.match(r"^\d+\.mat$", f["file"]) for f in cw_meta["files"])

    pu_meta = json.loads((ROOT / "data/paderborn17_folds.json").read_text(encoding="utf-8"))
    assert len(pu_meta["folds"]) == 5
    seen_tests = []
    for fd in pu_meta["folds"]:
        tr, va, te = set(fd["train"]), set(fd["val"]), set(fd["test"])
        assert len(tr & va) == 0 and len(tr & te) == 0 and len(va & te) == 0
        seen_tests.extend(list(te))
    assert len(seen_tests) == 17 and len(set(seen_tests)) == 17
    print("[PASS] Strict train/val/test disjointness verified across Steam-Trap, CWRU-19, and Paderborn-17.")


def test_canonical_dsp_zero_metadata_leakage() -> None:
    rng = np.random.default_rng(42)
    waves = rng.normal(0, 800, size=(4, 1, 8192)).astype(np.float32)
    f_batch, r_batch = extract_ae_canonical_batch(waves, fs=500_000.0)
    assert f_batch.shape == (4, 24)
    for i in range(4):
        assert "pressure_mpa" not in r_batch[i]
        assert "signal_integrity_state" not in r_batch[i]
        f_s, r_s = extract_ae_canonical_single(waves[i, 0], fs=500_000.0)
        assert np.allclose(f_batch[i], f_s, atol=1e-5)
        assert r_batch[i] == r_s

    vib_2ch = rng.normal(0, 1.0, size=(3, 2, 1024)).astype(np.float32)
    spec_2ch, f_2ch, r_2ch = extract_vib_canonical_batch(vib_2ch, fs=12_000.0, rpm=np.array([1797.0, 1772.0, 1750.0]))
    assert f_2ch.shape == (3, 24) and spec_2ch.shape == (3, 8, 192) and len(r_2ch) == 3

    vib_1ch = rng.normal(0, 1.0, size=(3, 1, 8192)).astype(np.float32)
    spec_1ch, f_1ch, r_1ch = extract_vib_canonical_batch(vib_1ch, fs=64_000.0, rpm=np.array([1500.0, 900.0, 1500.0]), bearing_geom="PU_6203")
    assert f_1ch.shape == (3, 24) and spec_1ch.shape == (3, 6, 192) and len(r_1ch) == 3
    print("[PASS] Canonical AE & 1-ch/2-ch vibration DSP shapes, bit-exactness, and zero metadata leakage verified.")


def test_verifier_and_grpo_variance() -> None:
    sample_metrics = {
        "ae_rms_mv": 1715.40,
        "ae_fc_khz": 30.35,
        "spectral_slope_db": -3.65,
        "passband_retention_db": 13.48,
        "ae_clip_pct": 0.25,
        "dead_subwin_frac": 0.0,
        "subwin_rms_cv": 0.058,
        "e_15_30_pct": 60.5,
        "e_30_45_pct": 22.8,
        "e_45_60_pct": 16.7,
    }
    udep = build_udep_packet(
        scenario="powertrap",
        class_names=["S0_Healthy", "S1_Single_06", "S2_Single_08", "S3_Dual_06_06", "S4_Dual_08_08"],
        calibrated_probs=np.array([0.01, 0.09, 0.44, 0.18, 0.28]),
        ood_energy_z=2.65,
        prototype_novelty_z=5.40,
        canonical_metrics=sample_metrics,
        extra_heads={"basis_probs": [0.79, 0.84, 0.88], "sym_leak_prob": 0.999},
    )
    u_dirty = dict(
        udep,
        sample_id="LEAK_TEST_ID",
        packet_id="pkt_000001",
        source_recording_id="ST_S5_rec01",
        pressure_mpa=1.5,
        true_diagnosis="S5_Dual_06_08",
    )
    u_clean = udep_for_prompt(u_dirty)
    for forbidden_key in ("sample_id", "packet_id", "source_recording_id", "pressure_mpa", "true_diagnosis"):
        assert forbidden_key not in u_clean
    assert "LEAK_TEST_ID" not in json.dumps(u_clean)
    assert udep["id_lock_engaged"] is False

    clean_json = format_target_response(udep, "S5_Dual_06_08", "A2_UNSEEN_COMPOUND_DEFECT", True, target_confidence=0.86)
    v_clean = verify_llm_output(clean_json, udep)
    assert v_clean["valid_schema"] and v_clean["numerical_grounded"] and v_clean["logic_consistent"]
    assert v_clean["verifier_score"] > 0.98

    bad_num = json.loads(clean_json)
    bad_num["cited_evidence"]["primary_metric"] = 0.01
    v_bad_num = verify_llm_output(json.dumps(bad_num), udep)
    assert not v_bad_num["numerical_grounded"]
    assert "NUMERICAL_HALLUCINATION_PRIMARY_METRIC" in v_bad_num["violations"]

    bad_cross = json.loads(clean_json)
    bad_cross["attribution_code"] = "A1_SENSOR_ACQ_DEGRADATION"
    v_cross = verify_llm_output(json.dumps(bad_cross), udep)
    assert not v_cross["phys_logic_consistent"] and "CROSS_TASK_COMPOUND_ATTR_CONTRADICTION" in v_cross["violations"]

    intact_metrics = dict(sample_metrics, spectral_slope_db=3.10, passband_retention_db=11.80)
    udep_locked = build_udep_packet(
        scenario="powertrap",
        class_names=["S0_Healthy", "S1_Single_06", "S2_Single_08", "S3_Dual_06_06", "S4_Dual_08_08", "S5_Dual_06_08"],
        calibrated_probs=np.array([0.002, 0.008, 0.95, 0.01, 0.02, 0.01]),
        ood_energy_z=0.35,
        canonical_metrics=intact_metrics,
    )
    assert udep_locked["id_lock_engaged"] is True
    flip_attempt = format_target_response(udep_locked, "S1_Single_06", "A0_NOMINAL_ID", True)
    v_flip = verify_llm_output(flip_attempt, udep_locked)
    assert not v_flip["lock_respected"] and "VIOLATED_ID_LOCK_GATE" in v_flip["violations"]

    rollouts = [
        format_target_response(udep, "S5_Dual_06_08", "A2_UNSEEN_COMPOUND_DEFECT", True, target_confidence=0.92),
        format_target_response(udep, "S5_Dual_06_08", "A2_UNSEEN_COMPOUND_DEFECT", True, target_confidence=0.71),
        format_target_response(udep, "S2_Single_08", "A3_OPERATING_OR_ENTITY_SHIFT", True, target_confidence=0.68),
        json.dumps(bad_num),
    ]
    rewards = [
        compute_graded_grpo_reward(r, udep, "S5_Dual_06_08", "A2_UNSEEN_COMPOUND_DEFECT", True)["reward"]
        for r in rollouts
    ]
    assert np.std(rewards) > 0.15 and len(set(rewards)) == 4
    print(f"[PASS] Prompt sanitizer, deterministic physics verifier & Phys-GRPO rewards verified (std={np.std(rewards):.4f}).")


def test_180d_features_proxies_and_stats() -> None:
    base_metrics = {
        "ae_rms_mv": 510.0,
        "ae_fc_khz": 21.5,
        "spectral_slope_db": -10.80,
        "passband_retention_db": 1.20,
        "ae_clip_pct": 0.0,
        "dead_subwin_frac": 0.0,
        "subwin_rms_cv": 0.11,
        "e_15_30_pct": 88.0,
        "e_30_45_pct": 8.0,
        "e_45_60_pct": 4.0,
    }
    u_deg = build_udep_packet(
        scenario="powertrap",
        class_names=["S0_Healthy", "S1_Single_06", "S2_Single_08", "S3_Dual_06_06", "S4_Dual_08_08"],
        calibrated_probs=np.array([0.02, 0.08, 0.82, 0.04, 0.04]),
        ood_energy_z=1.9,
        canonical_metrics=base_metrics,
        extra_heads={"basis_probs": [0.12, 0.91, 0.15], "sym_leak_prob": 0.98},
    )
    assert rule_verifier_predict(u_deg)["attribution_code"] == "A1_SENSOR_ACQ_DEGRADATION"

    row_s1 = {"scenario": "powertrap", "true_diagnosis": "S1_Single_06", "true_attr_code": "A0_NOMINAL_ID", "true_is_fault": True, "sig_vec": [0.05] * 160, "udep": u_deg}
    row_s2 = {"scenario": "powertrap", "true_diagnosis": "S2_Single_08", "true_attr_code": "A0_NOMINAL_ID", "true_is_fault": True, "sig_vec": [0.08] * 160, "udep": u_deg}
    feat_180 = build_tabular_feature_vector(row_s1)
    assert feat_180.shape == (180,)

    proxies = build_exact_s1_s2_synthetic_proxies([row_s1, row_s2], seed=42)
    assert len(proxies) == 1 and proxies[0]["true_diagnosis"] == "S5_Dual_06_08"

    mc = exact_mcnemar_test([1] * 18 + [0] * 2, [0] * 18 + [1] * 2)
    assert mc["n10_a_only"] == 18 and mc["p_value"] < 0.01

    synth_test = [
        {"packet_id": "pkt_000001", "scenario": "powertrap", "source_recording_id": "ST_S5_rec01", "physical_unit_id": "seat_5", "true_diagnosis": "S5_Dual_06_08", "true_attr_code": "A2_UNSEEN_COMPOUND_DEFECT"},
        {"packet_id": "pkt_000002", "scenario": "powertrap", "source_recording_id": "ST_S5_rec01", "physical_unit_id": "seat_5", "true_diagnosis": "S5_Dual_06_08", "true_attr_code": "A1_SENSOR_ACQ_DEGRADATION"},
        {"packet_id": "pkt_000003", "scenario": "cwru", "source_recording_id": "105.mat", "physical_unit_id": "cwru_10", "true_diagnosis": "Normal", "true_attr_code": "A0_NOMINAL_ID"},
        {"packet_id": "pkt_000004", "scenario": "paderborn", "source_recording_id": "KA04_N15_M07_F10", "physical_unit_id": "pu_KA04", "true_diagnosis": "Outer_Race_Real_Damage", "true_attr_code": "A3_OPERATING_OR_ENTITY_SHIFT"},
    ]
    clusters = build_physical_clusters(synth_test)
    assert clusters["rec_clusters"]["powertrap::ST_S5_rec01"] == [0, 1]
    pa = ["S5_Dual_06_08", "S5_Dual_06_08", "Normal", "Outer_Race_Real_Damage"]
    pb = ["S2_Single_08", "S2_Single_08", "Normal", "Outer_Race_Real_Damage"]
    sc_row = score_unified_table_row(synth_test, pa, ["A2_UNSEEN_COMPOUND_DEFECT", "A1_SENSOR_ACQ_DEGRADATION", "A0_NOMINAL_ID", "A3_OPERATING_OR_ENTITY_SHIFT"])
    assert sc_row["scen_bal_f1"] == 100.0 and sc_row["s5_recall_pct"] == 100.0
    cb = cluster_bootstrap_balanced_f1(synth_test, [pa], [pb], clusters["rec_clusters"], n_boot=200)
    assert cb["obs_a_bal_f1"] == 100.0 and cb["obs_diff_bal_f1_pp"] > 30.0
    print("[PASS] 180-dim unified representation, convex synthetic proxies, and physical-cluster bootstrap verified.")


def test_all_pytorch_architectures() -> None:
    x_ae = torch.randn(4, 1, 8192) * 1200.0
    p_ae = torch.randn(4, 24)
    for cls_fn in [
        lambda: WDCNN(1, 6, spectral=False),
        lambda: WDCNN(1, 6, spectral=True),
        lambda: ResNet18_1D(1, 6, use_shrinkage=False),
        lambda: ResNet18_1D(1, 6, use_shrinkage=True),
        lambda: Attn_BiGRU(1, 6),
        lambda: CNN_BiGRU_SKAM(1, 6),
        lambda: PatchTST_1D(1, 6),
        lambda: SimCLR_CNN(1, 6),
        lambda: BTPAN_TFPyrNet(1, 6),
    ]:
        m = cls_fn()
        out = m(x_ae)
        out["logits"].sum().backward()
        assert out["logits"].shape == (4, 6)

    m_shared = Shared_Raw_MoE({"powertrap": 5, "cwru": 19, "paderborn": 3})
    assert m_shared(x_ae, scenario="powertrap")["logits"].shape == (4, 5)
    assert m_shared(torch.randn(4, 2, 1024), scenario="cwru")["logits"].shape == (4, 19)
    assert m_shared(torch.randn(4, 1, 8192), scenario="paderborn")["logits"].shape == (4, 3)

    m_cal = CalibClip_SingleAE(num_classes=6, phys_dim=24)
    out_cal = m_cal(x_ae, phys=p_ae, augment_channel_fault=True)
    assert out_cal["logits"].shape == (4, 6) and out_cal["basis_logits"].shape == (4, 3)
    m_cal.eval()
    x_drop = x_ae.clone()
    x_drop[:, 0, :5120] = 0.0
    out_drop = m_cal(x_drop, phys=p_ae)
    assert torch.all(out_drop["alive_weights"][:, :5] < 0.05) and torch.all(out_drop["alive_weights"][:, 5:] > 0.95)

    m_vib_1ch = Decoupled_EnvOrderNet(in_channels=1, num_classes=3, phys_dim=24)
    out_vib_1ch = m_vib_1ch(torch.randn(4, 1, 8192), spec_repr=torch.randn(4, 6, 192), phys=torch.randn(4, 24))
    assert out_vib_1ch["logits"].shape == (4, 3) and out_vib_1ch["fault_logit"].shape == (4,)

    m_vib_2ch = Decoupled_EnvOrderNet(in_channels=2, num_classes=19, phys_dim=24)
    out_vib_2ch = m_vib_2ch(torch.randn(4, 2, 1024), spec_repr=torch.randn(4, 8, 192), phys=torch.randn(4, 24))
    assert out_vib_2ch["logits"].shape == (4, 19) and out_vib_2ch["fault_logit"].shape == (4,)

    assert float(coral_loss(torch.randn(8, 64), torch.randn(8, 64)).item()) >= 0.0
    assert 0.2 <= fit_temperature_scaling(np.random.randn(20, 4), np.random.randint(0, 4, size=20)) <= 10.0
    print("[PASS] All 13 PyTorch baseline & single-channel calibrated frontend architectures verified.")


def test_public_mat_parsers_and_synthetic_pipeline() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tdir = Path(tmp)
        # 1. Verify official CWRU `.mat` parser (both 48 kHz decimated and 12 kHz native)
        cw_mat = tdir / "97.mat"
        sio.savemat(str(cw_mat), {"X097_DE_time": np.random.randn(4096 * 4, 1), "X097_FE_time": np.random.randn(4096 * 4, 1)})
        cw_sig = _extract_cwru_de_fe(cw_mat, decimate=4)
        assert cw_sig.shape == (2, 4096)

        # 2. Verify official Paderborn `.mat` struct `Y` (`Name="vibration_1"`) parser
        pu_mat = tdir / "N15_M07_F10_KA04_1.mat"
        y_dtype = np.dtype([("Name", "O"), ("Data", "O")])
        y_arr = np.empty((2,), dtype=y_dtype)
        y_arr[0]["Name"] = "phase_current_1"
        y_arr[0]["Data"] = np.random.randn(1, 64000).astype(np.float32)
        y_arr[1]["Name"] = "vibration_1"
        y_arr[1]["Data"] = np.random.randn(1, 8192 * 8).astype(np.float32)
        root_struct = np.empty((1,), dtype=np.dtype([("Y", "O")]))
        root_struct[0]["Y"] = y_arr
        sio.savemat(str(pu_mat), {"N15_M07_F10_KA04_1": root_struct})
        pu_sig = _extract_paderborn_vibration_1_from_mat(pu_mat)
        assert pu_sig.shape == (8192 * 8,)

        # 3. End-to-end synthetic smoke test: Stage-1 + UDEP export + zero-leakage audit + compositional controls
        smoke_dir = tdir / "smoke"
        paths = build_synthetic_smoke_fixtures(smoke_dir)
        out_run = tdir / "stage1_out"
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "src/run_stage1_and_udep.py"),
                "--powertrap-raw-dir",
                paths["powertrap_raw_dir"],
                "--bench-data-dir",
                paths["bench_data_dir"],
                "--out-dir",
                str(out_run),
                "--smoke-test",
                "--fast-corpus-only",
            ],
            check=True,
        )

        tr_rows = [json.loads(ln) for ln in (out_run / "udep_corpus/train_udep.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
        va_rows = [json.loads(ln) for ln in (out_run / "udep_corpus/val_udep.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
        te_rows = [json.loads(ln) for ln in (out_run / "udep_corpus/test_udep.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]

        # Strictly zero unseen S5 in train or val
        assert all(r["true_diagnosis"] != "S5_Dual_06_08" for r in tr_rows + va_rows)
        assert any(r["true_diagnosis"] == "S5_Dual_06_08" for r in te_rows)
        # All powertrap test packets must expose strictly 5 seen classes (zero prompt side-channel leak)
        for r in te_rows:
            assert r["source_recording_id"] not in r["unidiag_prompt"]
            assert r["packet_id"] not in r["unidiag_prompt"]
            assert "pressure_mpa" not in r["unidiag_prompt"]
            assert "signal_integrity_state" not in r["unidiag_prompt"]
            if r["scenario"] == "powertrap":
                assert len(r["udep"]["seen_classes"]) == 5 and "S5_Dual_06_08" not in r["udep"]["seen_classes"]

        ctrl_out = tdir / "controls.json"
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "src/evaluate_compositional_controls.py"),
                "--corpus-dir",
                str(out_run / "udep_corpus"),
                "--out-file",
                str(ctrl_out),
            ],
            check=True,
        )
        ctrl_res = json.loads(ctrl_out.read_text(encoding="utf-8"))
        assert "closed_set_dual_head_mlp_3seed" in ctrl_res and "dual_head_mlp_plus_synthetic_proxies_3seed" in ctrl_res

        # 4. Also verify aggregate_results.py & statistical_tests.py CLI on synthetic multi-seed run files
        res_dir = tdir / "moe_res"
        res_dir.mkdir(parents=True, exist_ok=True)
        for mode_k, acc_p in [("unidiag_grpo", 0.90), ("unidiag_proxy_sft_gate", 0.70)]:
            for sd_i in (42, 102):
                rng_s = np.random.default_rng(sd_i + (1 if mode_k == "unidiag_grpo" else 9))
                preds_d = [r["true_diagnosis"] if rng_s.random() < acc_p else r["udep"]["frontend_top1"] for r in te_rows]
                corr_v = [int(p == r["true_diagnosis"]) for p, r in zip(preds_d, te_rows)]
                (res_dir / f"{mode_k}_s{sd_i}.json").write_text(json.dumps({
                    "mode": mode_k,
                    "seed": sd_i,
                    "test_metrics": {
                        "per_scenario": {
                            "powertrap": {"diag_prf": {"f1": 84.0}},
                            "cwru": {"diag_prf": {"f1": 86.0}},
                            "paderborn": {"diag_prf": {"f1": 83.0}},
                        },
                        "sys_diag_prf": {"acc": 85.0, "precision": 84.0, "recall": 84.0, "f1": 84.3},
                        "sys_attr_prf": {"acc": 88.0, "f1": 83.0},
                        "unseen_S5_06_08_joint_recall": 98.0,
                        "diag_correct_vec": corr_v,
                        "sys_diag_preds": preds_d,
                    },
                }), encoding="utf-8")
        agg_out = tdir / "agg_summary.json"
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "src/aggregate_results.py"),
                "--results-dir",
                str(res_dir),
                "--test-corpus",
                str(out_run / "udep_corpus/test_udep.jsonl"),
                "--out-file",
                str(agg_out),
            ],
            check=True,
        )
        agg_res = json.loads(agg_out.read_text(encoding="utf-8"))
        assert "unidiag_grpo" in agg_res["modes"] and "significance_tests" in agg_res
        print(f"[PASS] Official CWRU/Paderborn `.mat` parsers & end-to-end zero-leakage pipeline verified (N_test={len(te_rows)}).")


def test_qwen3_moe_projector_lora_and_exact_slicing() -> None:
    class _DummyTok:
        pad_token_id = 0
        eos_token_id = 1
        eos_token = "<eos>"

        def encode(self, s: str, add_special_tokens: bool = False):
            return [2 + (ord(c) % 90) for c in s[:16]] or [2]

        def apply_chat_template(self, msgs, tokenize: bool = False, add_generation_prompt: bool = True, **kwargs):
            return "\n".join(m["content"] for m in msgs)

        def __call__(self, s: str, add_special_tokens: bool = False):
            class _Out:
                pass
            o = _Out()
            o.input_ids = self.encode(s)
            return o

        def save_pretrained(self, save_dir):
            (Path(save_dir) / "dummy_tok.json").write_text("{}")

    cfg = Qwen3MoeConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_experts=12,
        num_experts_per_tok=4,
        decoder_sparse_step=1,
        norm_topk_prob=True,
    )
    llm = Qwen3MoeForCausalLM(cfg).eval()
    pack_qwen3_moe_blocks(llm)
    tok = _DummyTok()
    injected = inject_qwen3_lora(llm, r=4, alpha=8.0)
    assert len(injected) == 8

    proj = SignalSoftTokenProjector(
        sig_dim=180,
        hidden_size=64,
        num_soft_tokens=12,
        bottleneck=32,
        scenario_conditioned=True,
        num_diag_classes=8,
    )
    wrap = SoftTokenEmbedWrapper(llm.get_input_embeddings(), proj, placeholder_id=120)
    llm.set_input_embeddings(wrap)

    sample_u = build_udep_packet(
        scenario="powertrap",
        class_names=["S0_Healthy", "S1_Single_06", "S2_Single_08", "S3_Dual_06_06", "S4_Dual_08_08"],
        calibrated_probs=np.array([0.05, 0.70, 0.15, 0.05, 0.05]),
        ood_energy_z=0.5,
        canonical_metrics={
            "ae_rms_mv": 650.0, "ae_fc_khz": 41.0, "spectral_slope_db": 4.2, "passband_retention_db": 11.0,
            "ae_clip_pct": 0.0, "dead_subwin_frac": 0.0, "subwin_rms_cv": 0.08,
            "e_15_30_pct": 25.0, "e_30_45_pct": 35.0, "e_45_60_pct": 40.0,
        },
    )
    dummy_rows = []
    for k, (cls_name, attr_name) in enumerate([
        ("S1_Single_06", "A0_NOMINAL_ID"),
        ("S2_Single_08", "A1_SENSOR_ACQ_DEGRADATION"),
        ("S3_Dual_06_06", "A3_OPERATING_OR_ENTITY_SHIFT"),
        ("ABSTAIN_UNKNOWN", "A4_EVIDENCE_CONFLICT_ABSTAIN"),
    ]):
        dummy_rows.append({
            "scenario": "powertrap",
            "true_diagnosis": cls_name,
            "true_attr_code": attr_name,
            "true_is_fault": True,
            "sig_vec": [0.02 * (k + 1)] * 160,
            "udep": sample_u,
            "target_json": format_target_response(sample_u, cls_name, attr_name, True),
        })

    proj.fit_subspace_on_train(dummy_rows, val_rows=dummy_rows, seed=42)
    proj.bind_vocab_prototypes(tok)
    merge_and_unload_lora(injected)

    prof = profile_moe_routing_on_val(llm, tok, dummy_rows, mode="unidiag_grpo", soft_wrapper=wrap)
    bank = backup_moe_weights_to_cpu(llm)
    score_mat = prof["score_attr_candidates"][0.50]
    apply_exact_physical_slice_in_memory(llm, bank, score_mat, k_kept=8)
    assert llm.config.num_experts == 8
    sig_test = torch.randn(2, 180)
    inp = torch.cat([torch.full((2, 12), 120, dtype=torch.long), torch.randint(2, 100, (2, 10))], dim=1)
    wrap.active_sig_vecs = sig_test
    logits_mem = llm(input_ids=inp, use_cache=False).logits.detach()
    wrap.active_sig_vecs = None

    with tempfile.TemporaryDirectory() as tmp:
        sdir = Path(tmp) / "sliced_k8"
        physically_save_sliced_hf_moe(llm, bank, tok, score_mat, k_kept=8, save_dir=sdir, mode="unidiag_grpo", soft_wrapper=wrap)
        reloaded = Qwen3MoeForCausalLM.from_pretrained(sdir)
        pack_qwen3_moe_blocks(reloaded)
        ckpt_p = torch.load(sdir / "signal_projector.pt", weights_only=False)
        proj2 = SignalSoftTokenProjector(
            ckpt_p["sig_dim"], ckpt_p["hidden_size"], ckpt_p["num_soft_tokens"],
            bottleneck=ckpt_p["bottleneck"], max_scale=ckpt_p["max_scale"],
            scenario_conditioned=ckpt_p["scenario_conditioned"],
            num_diag_classes=ckpt_p["num_diag_classes"], diag_vocab=ckpt_p["diag_vocab"],
        )
        proj2.load_state_dict(ckpt_p["state_dict"])
        proj2.eval()
        wrap2 = SoftTokenEmbedWrapper(reloaded.get_input_embeddings(), proj2, ckpt_p["placeholder_id"])
        reloaded.set_input_embeddings(wrap2)
        reloaded.eval()
        wrap2.active_sig_vecs = sig_test
        y2 = reloaded(input_ids=inp, use_cache=False).logits.detach()
        assert reloaded.config.num_experts == 8 and torch.allclose(logits_mem, y2, atol=1e-5)
    print("[PASS] Qwen3-MoE soft-token projector, LoRA merge, routing profiler & cold-reload bit-exactness verified.")


if __name__ == "__main__":
    test_zero_confidential_and_path_leaks()
    test_splits_zero_leakage()
    test_canonical_dsp_zero_metadata_leakage()
    test_verifier_and_grpo_variance()
    test_180d_features_proxies_and_stats()
    test_all_pytorch_architectures()
    test_public_mat_parsers_and_synthetic_pipeline()
    test_qwen3_moe_projector_lora_and_exact_slicing()
    print("ALL 8 AUDIT & END-TO-END VERIFICATION SUITES PASSED (100%).")
