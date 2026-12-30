#!/usr/bin/env python3
"""
Observable-Only Unified Diagnostic Evidence Protocol (UDEP), Upstream Reliability Gate (ID-Lock),
Deterministic Field-Level Physics & Citation Verifier, and Phys-GRPO Graded Reward.
Aligned with single-channel 15-60 kHz piezoelectric AE monitoring of inverted-bucket steam traps.
"""

from __future__ import annotations
import json
import math
import re
from typing import Dict, Any, List, Optional
import numpy as np

ATTRIBUTION_CODES = [
    "A0_NOMINAL_ID",
    "A1_SENSOR_ACQ_DEGRADATION",
    "A2_UNSEEN_COMPOUND_DEFECT",
    "A3_OPERATING_OR_ENTITY_SHIFT",
    "A4_EVIDENCE_CONFLICT_ABSTAIN",
]

STEAM_TRAP_ORIFICE_CATALOG = {
    "S0_Healthy": "Healthy valve seat seal (no leakage orifice, low background <15 kHz, minimal 15-60 kHz ultrasonic energy)",
    "S1_Single_06": "Single 0.6mm valve-seat leakage orifice (moderate ultrasonic jet enriched in 35-60 kHz, positive spectral slope)",
    "S2_Single_08": "Single 0.8mm valve-seat leakage orifice (high broadband ultrasonic jet across 20-55 kHz, positive spectral slope)",
    "S3_Dual_06_06": "Dual 2x0.6mm valve-seat leakage orifices (elevated 35-60 kHz ultrasonic energy, spectral centroid >41 kHz)",
    "S4_Dual_08_08": "Dual 2x0.8mm valve-seat leakage orifices (extreme dual-jet ultrasonic energy, frequent ADC rail clipping >=10%)",
    "S5_Dual_06_08": "Heterogeneous 0.6mm+0.8mm dual valve-seat leakage orifices (co-active 0.6mm & 0.8mm orifice bases, intact 15-60 kHz passband retention >=7.5 dB, stationary sub-windows, moderate negative 35-60/15-30 kHz spectral slope -6.5 to -0.5 dB)",
}

MAINTENANCE_ACTIONS = {
    "A0_HEALTHY": "CONTINUE_ROUTINE_POWER_PLANT_MONITORING",
    "A0_SINGLE_SMALL_LEAK": "LOG_STEAM_TRAP_MICRO_EROSION_SCHEDULE_VALVE_TRIM_CHECK",
    "A0_LARGE_OR_DUAL_LEAK": "ISOLATE_TRAP_BRANCH_REPLACE_EROSION_VALVE_SEAT_REDUCE_HEAT_LOSS",
    "A0_BEARING_FAULT": "SCHEDULE_AUXILIARY_BEARING_LUBRICATION_AND_REPLACEMENT_OUTAGE",
    "A1_SENSOR_FAULT": "VERIFY_AE_SENSOR_COUPLANT_CABLE_AND_ADC_ATTENUATOR_KEEP_SURVIVING_ALARM",
    "A2_COMPOUND_DEFECT": "PRIORITY_BYPASS_INSPECT_HETEROGENEOUS_MULTI_ORIFICE_OR_SEVERE_SPALL",
    "A3_DOMAIN_SHIFT": "RECALIBRATE_OPERATING_PRESSURE_LOAD_POSITION_BASELINE_CONFIRM_TREND",
    "A4_ABSTAIN": "ABSTAIN_LOW_CONFIDENCE_DISPATCH_PORTABLE_ULTRASONIC_STROBE_INSPECTION",
}


def canonical_action_for(scenario: str, diagnosis: str, attr_code: str, is_fault: bool) -> str:
    if attr_code == "A4_EVIDENCE_CONFLICT_ABSTAIN" or diagnosis == "ABSTAIN_UNKNOWN":
        return MAINTENANCE_ACTIONS["A4_ABSTAIN"]
    if attr_code == "A1_SENSOR_ACQ_DEGRADATION":
        return MAINTENANCE_ACTIONS["A1_SENSOR_FAULT"]
    if attr_code == "A2_UNSEEN_COMPOUND_DEFECT":
        return MAINTENANCE_ACTIONS["A2_COMPOUND_DEFECT"]
    if attr_code == "A3_OPERATING_OR_ENTITY_SHIFT":
        return MAINTENANCE_ACTIONS["A3_DOMAIN_SHIFT"]
    if not is_fault or diagnosis in ("S0_Healthy", "Normal", "Healthy_Bearing"):
        return MAINTENANCE_ACTIONS["A0_HEALTHY"]
    if scenario == "powertrap":
        if diagnosis == "S1_Single_06":
            return MAINTENANCE_ACTIONS["A0_SINGLE_SMALL_LEAK"]
        return MAINTENANCE_ACTIONS["A0_LARGE_OR_DUAL_LEAK"]
    return MAINTENANCE_ACTIONS["A0_BEARING_FAULT"]


def infer_continuous_sensor_anomaly(scenario: str, canonical_metrics: Dict[str, Any]) -> bool:
    """Evaluates continuous single-sensor physical bounds strictly for ID-Lock unlocking (never exposed as a string label in UDEP)."""
    if scenario == "powertrap":
        rms = float(canonical_metrics.get("ae_rms_mv", 100.0))
        clip = float(canonical_metrics.get("ae_clip_pct", canonical_metrics.get("max_clip_pct", 0.0)))
        dead_frac = float(canonical_metrics.get("dead_subwin_frac", 0.0))
        cv = float(canonical_metrics.get("subwin_rms_cv", 0.08))
        slope_db = float(canonical_metrics.get("spectral_slope_db", 2.0))
        ret_db = float(canonical_metrics.get("passband_retention_db", 10.0))
        if rms < 24.0 or dead_frac >= 0.45 or cv >= 0.60 or clip >= 10.0:
            return True
        if slope_db <= -6.8 and ret_db <= 5.5:
            return True
        return False
    else:
        r0 = float(canonical_metrics.get("rms_ch0", 0.1))
        r1 = float(canonical_metrics.get("rms_ch1", r0))
        zfrac = float(canonical_metrics.get("zero_sample_frac", 0.0))
        crest = float(canonical_metrics.get("crest_factor", 4.0))
        ch_db = abs(float(canonical_metrics.get("ch_ratio_db", 0.0)))
        return bool(min(r0, r1) < 1e-4 or zfrac > 0.35 or crest > 17.0 or ch_db > 30.0)


UDEP_PROMPT_KEYS = (
    "scenario",
    "seen_classes",
    "candidate_classes",
    "frontend_top1",
    "frontend_top1_prob",
    "frontend_top2",
    "frontend_margin",
    "normalized_entropy",
    "ood_energy_z",
    "prototype_novelty_z",
    "id_lock_engaged",
    "top_candidates",
    "anchor_metrics",
    "extra_heads",
)


def udep_for_prompt(udep: Dict[str, Any]) -> Dict[str, Any]:
    """
    Returns a strictly sanitized, identifier-free UDEP dictionary for LLM prompt serialization.
    Excludes any packet/recording identifier or outer-record audit metadata so prompts contain
    solely continuous physical observables and calibrated Stage-1 posteriors.
    """
    return {k: udep[k] for k in UDEP_PROMPT_KEYS if k in udep}


def build_udep_packet(
    scenario: str,
    class_names: List[str],
    calibrated_probs: np.ndarray,
    ood_energy_z: float,
    canonical_metrics: Dict[str, Any],
    prototype_novelty_z: float = 0.0,
    extra_heads: Optional[Dict[str, Any]] = None,
    lock_margin_thresh: float = 0.42,
    ood_z_thresh: float = 1.95,
    novelty_z_thresh: float = 1.65,
) -> Dict[str, Any]:
    """
    Constructs an Observable-Only Unified Diagnostic Evidence Packet (UDEP)
    containing purely continuous physical observables and calibrated Stage-1 posteriors.
    """
    probs = np.asarray(calibrated_probs, dtype=np.float64)[: len(class_names)]
    probs = probs / (np.sum(probs) + 1e-12)
    order = np.argsort(-probs)
    top1_idx, top2_idx = int(order[0]), int(order[1]) if len(order) > 1 else int(order[0])
    p1, p2 = float(probs[top1_idx]), float(probs[top2_idx]) if len(order) > 1 else 0.0
    margin = round(p1 - p2, 4)
    ent = float(-np.sum(probs * np.log(probs + 1e-12)) / max(math.log(len(probs)), 1e-6))

    sensor_anom = infer_continuous_sensor_anomaly(scenario, canonical_metrics)
    extra = dict(extra_heads or {})

    comp_alert = False
    if scenario == "powertrap":
        bp = extra.get("basis_probs", [0.0, 0.0, 0.0])
        has_unseen_slot = len(class_names) < 6
        if has_unseen_slot and (
            (len(bp) == 3 and bp[0] >= 0.36 and bp[1] >= 0.36 and bp[2] >= 0.40)
            or (float(prototype_novelty_z) > novelty_z_thresh)
        ):
            comp_alert = True

    waviness_alert = False
    if scenario in ("paderborn", "cwru"):
        f2s = float(canonical_metrics.get("fault_to_shaft_ratio", 1.0))
        sh_snr = float(canonical_metrics.get("shaft_order_snr", 1.0))
        if top1_idx != 0 and sh_snr >= 4.0 and f2s < 0.85 and p1 < 0.86:
            waviness_alert = True

    is_locked = bool(
        (not sensor_anom)
        and (float(ood_energy_z) <= ood_z_thresh)
        and (float(prototype_novelty_z) <= novelty_z_thresh)
        and (margin >= lock_margin_thresh)
        and (ent <= 0.42)
        and (not comp_alert)
        and (not waviness_alert)
    )

    if scenario == "powertrap":
        # Purely single-channel 15-60 kHz continuous acoustic observables (zero pressure_mpa, zero discrete flags)
        anchor_metrics = {
            "primary_metric_name": "ae_rms_mv",
            "primary_metric": round(float(canonical_metrics["ae_rms_mv"]), 2),
            "secondary_metric_name": "ae_fc_khz",
            "secondary_metric": round(float(canonical_metrics["ae_fc_khz"]), 2),
            "integrity_metric_name": "spectral_slope_db",
            "integrity_metric": round(float(canonical_metrics["spectral_slope_db"]), 2),
            "passband_retention_db": round(float(canonical_metrics.get("passband_retention_db", 10.0)), 2),
            "max_clip_pct": round(float(canonical_metrics.get("ae_clip_pct", 0.0)), 2),
            "dead_subwin_frac": round(float(canonical_metrics.get("dead_subwin_frac", 0.0)), 4),
            "subwin_rms_cv": round(float(canonical_metrics.get("subwin_rms_cv", 0.0)), 4),
            "e_15_30_pct": round(float(canonical_metrics.get("e_15_30_pct", 33.3)), 2),
            "e_30_45_pct": round(float(canonical_metrics.get("e_30_45_pct", 33.3)), 2),
            "e_45_60_pct": round(float(canonical_metrics.get("e_45_60_pct", 33.3)), 2),
        }
        candidate_classes = list(STEAM_TRAP_ORIFICE_CATALOG.keys()) + ["ABSTAIN_UNKNOWN"]
    else:
        anchor_metrics = {
            "primary_metric_name": "hf_band_rms",
            "primary_metric": round(float(canonical_metrics["hf_band_rms"]), 4),
            "secondary_metric_name": "env_gini_sparsity",
            "secondary_metric": round(float(canonical_metrics["env_gini_sparsity"]), 4),
            "integrity_metric_name": "fault_to_shaft_ratio",
            "integrity_metric": round(float(canonical_metrics["fault_to_shaft_ratio"]), 3),
            "rms_ch0": round(float(canonical_metrics.get("rms_ch0", 0.0)), 4),
            "rms_ch1": round(float(canonical_metrics.get("rms_ch1", 0.0)), 4),
            "zero_sample_frac": round(float(canonical_metrics.get("zero_sample_frac", 0.0)), 4),
            "crest_factor": round(float(canonical_metrics.get("crest_factor", 3.5)), 2),
            "bpfo_comb_snr": round(float(canonical_metrics["bpfo_comb_snr"]), 3),
            "bpfi_comb_snr": round(float(canonical_metrics["bpfi_comb_snr"]), 3),
            "bsf_comb_snr": round(float(canonical_metrics["bsf_comb_snr"]), 3),
            "shaft_order_snr": round(float(canonical_metrics["shaft_order_snr"]), 3),
            "kurtosis": round(float(canonical_metrics["kurtosis"]), 2),
            "ch_ratio_db": round(float(canonical_metrics["ch_ratio_db"]), 2),
        }
        candidate_classes = list(class_names) + ["ABSTAIN_UNKNOWN"]

    top_candidates = [
        {"class": class_names[int(idx)], "prob": round(float(probs[int(idx)]), 4)}
        for idx in order[: min(3, len(order))]
    ]

    return {
        "scenario": scenario,
        "seen_classes": list(class_names),
        "candidate_classes": candidate_classes,
        "frontend_top1": class_names[top1_idx],
        "frontend_top1_prob": round(p1, 4),
        "frontend_top2": class_names[top2_idx],
        "frontend_margin": margin,
        "normalized_entropy": round(ent, 4),
        "ood_energy_z": round(float(ood_energy_z), 3),
        "prototype_novelty_z": round(float(prototype_novelty_z), 3),
        "id_lock_engaged": is_locked,
        "top_candidates": top_candidates,
        "anchor_metrics": anchor_metrics,
        "extra_heads": extra,
    }


def build_tabular_feature_vector(rec: Dict[str, Any]) -> np.ndarray:
    """Extracts the exact 180-dim numerical representation [UDEP continuous scalars (20) + sig_vec (160)] for fair MLP / HistGBDT baselines."""
    u = rec["udep"]
    am = u["anchor_metrics"]
    scen_oh = [
        1.0 if u["scenario"] == "powertrap" else 0.0,
        1.0 if u["scenario"] == "cwru" else 0.0,
        1.0 if u["scenario"] == "paderborn" else 0.0,
    ]
    bp = u.get("extra_heads", {}).get("basis_probs", [0.0, 0.0, 0.0])
    if len(bp) < 3:
        bp = [0.0, 0.0, 0.0]
    is_pt = (u["scenario"] == "powertrap")
    scalars = [
        float(u["frontend_top1_prob"]),
        float(u["frontend_margin"]),
        float(u["normalized_entropy"]),
        float(u["ood_energy_z"]) / 3.0,
        float(u.get("prototype_novelty_z", u["ood_energy_z"])) / 3.0,
        1.0 if u["id_lock_engaged"] else 0.0,
        float(len(u["seen_classes"])) / 20.0,
        float(am.get("primary_metric", 0.0)) / (1000.0 if is_pt else 1.0),
        float(am.get("secondary_metric", 0.0)) / (60.0 if is_pt else 1.0),
        float(am.get("integrity_metric", 0.0)) / 12.0,
        float(am.get("passband_retention_db", am.get("ch_ratio_db", 0.0))) / 15.0,
        float(am.get("max_clip_pct", am.get("zero_sample_frac", 0.0) * 100.0)) / 100.0,
        float(am.get("dead_subwin_frac", am.get("env_gini_sparsity", 0.0))),
        float(am.get("bpfo_comb_snr", am.get("e_15_30_pct", 0.0) / 100.0)),
        float(am.get("bpfi_comb_snr", am.get("e_45_60_pct", 0.0) / 100.0)),
        float(bp[0]),
        float(bp[1]),
        float(bp[2]),
    ]
    # 3 + 17 = 20 UDEP scalars (+ 160 sig_vec = 180 dims)
    u_vec = np.array(scen_oh + scalars[:17], dtype=np.float32)
    sv = np.array(rec.get("sig_vec", [0.0] * 160), dtype=np.float32)
    return np.concatenate([u_vec, sv], axis=0)


def synthesize_target_rationale(udep: Dict[str, Any], diagnosis: str, attr_code: str) -> str:
    scen = udep["scenario"]
    am = udep["anchor_metrics"]
    if scen == "powertrap":
        rms, fc, slp = am["primary_metric"], am["secondary_metric"], am["integrity_metric"]
        ret = am.get("passband_retention_db", 10.0)
        clip = am.get("max_clip_pct", 0.0)
        dead = am.get("dead_subwin_frac", 0.0)
        if attr_code == "A1_SENSOR_ACQ_DEGRADATION":
            if rms < 24.0 or dead >= 0.45:
                return f"Intermittent single-sensor contact dropout detected (RMS={rms} mV, dead_subwin={dead}); surviving ultrasonic bursts recover {diagnosis}."
            if clip >= 10.0:
                return f"ADC rail saturation clipping ({clip}% >= 10%) at high ultrasonic jet energy (RMS={rms} mV, fc={fc} kHz); slew-compensated passband identifies {diagnosis}."
            return f"Severe 15-60 kHz high-frequency roll-off (slope={slp} dB, passband_retention={ret} dB) indicates AE couplant attenuation rather than dual-orifice mixing; pre-emphasized passband recovers {diagnosis}."
        if attr_code == "A2_UNSEEN_COMPOUND_DEFECT":
            return f"Intact 15-60 kHz passband retention ({ret} dB) with opposing-jet central-bore spectral slope ({slp} dB, fc={fc} kHz) and co-active 0.6mm+0.8mm orifice bases composes unseen compound leak {diagnosis}."
        if attr_code == "A3_OPERATING_OR_ENTITY_SHIFT":
            return f"Intact single-sensor ultrasonic passband (retention={ret} dB, slope={slp} dB) with elevated energy z-score ({udep['ood_energy_z']}) reflects steam pressure regime shift while jet profile matches {diagnosis}."
        if attr_code == "A4_EVIDENCE_CONFLICT_ABSTAIN":
            return f"Severe broadband interference degrades posterior margin ({udep['frontend_margin']}) across valve-seat states; safe abstention triggered for field ultrasonic inspection."
        return f"Intact single-sensor 15-60 kHz ultrasonic signature (RMS={rms} mV, fc={fc} kHz, slope={slp} dB) within calibrated support confirms {diagnosis}."
    else:
        hf, gini, f2s = am["primary_metric"], am["secondary_metric"], am["integrity_metric"]
        bo, bi = am.get("bpfo_comb_snr", 0.0), am.get("bpfi_comb_snr", 0.0)
        if attr_code == "A1_SENSOR_ACQ_DEGRADATION":
            return f"Accelerometer channel dropout or signal glitch detected (ch_ratio={am.get('ch_ratio_db', 0.0)} dB, zero_frac={am.get('zero_sample_frac', 0.0)}); surviving order envelope identifies {diagnosis}."
        if attr_code == "A3_OPERATING_OR_ENTITY_SHIFT":
            return f"Operating load/entity resonance shift detected (OOD z={udep['ood_energy_z']}, novelty z={udep.get('prototype_novelty_z', udep['ood_energy_z'])}); shaft-order comb prominence (BPFO={bo}, BPFI={bi}, F2S={f2s}) resolves {diagnosis}."
        if attr_code == "A4_EVIDENCE_CONFLICT_ABSTAIN":
            return f"Low posterior margin ({udep['frontend_margin']}) and weak fault-to-shaft harmonic ratio ({f2s}) prevent reliable bearing localization; abstaining for strobe inspection."
        return f"Intact accelerometer passband (HF_RMS={hf}, Gini={gini}) with consistent kinematic order comb ratio (F2S={f2s}, BPFO={bo}, BPFI={bi}) confirms {diagnosis}."


def rule_verifier_predict(udep: Dict[str, Any]) -> Dict[str, Any]:
    """
    Deterministic Non-LLM Heuristic Control Baseline over Single-Channel Observable-Only UDEP.
    """
    scen = udep["scenario"]
    am = udep["anchor_metrics"]
    top1 = udep["frontend_top1"]
    p1 = float(udep["frontend_top1_prob"])
    margin = float(udep["frontend_margin"])
    ood_z = float(udep["ood_energy_z"])
    nov_z = float(udep.get("prototype_novelty_z", 0.0))

    if udep["id_lock_engaged"]:
        is_flt = top1 not in ("S0_Healthy", "Normal", "Healthy_Bearing")
        return {
            "diagnosis": top1,
            "is_fault": is_flt,
            "attribution_code": "A0_NOMINAL_ID",
            "cited_evidence": {
                "primary_metric": am["primary_metric"],
                "secondary_metric": am["secondary_metric"],
                "integrity_metric": am["integrity_metric"],
            },
            "confidence": round(min(max(p1, 0.55), 0.98), 3),
            "diagnostic_rationale": synthesize_target_rationale(udep, top1, "A0_NOMINAL_ID"),
            "maintenance_action": canonical_action_for(scen, top1, "A0_NOMINAL_ID", is_flt),
        }

    is_sens_heuristic = False
    if scen == "powertrap":
        rms = float(am["primary_metric"])
        slp = float(am["integrity_metric"])
        ret = float(am.get("passband_retention_db", 10.0))
        dead = float(am.get("dead_subwin_frac", 0.0))
        if rms < 24.0 or dead >= 0.45 or am.get("max_clip_pct", 0.0) >= 11.0 or (slp <= -7.0 and ret <= 5.5):
            is_sens_heuristic = True
    else:
        if am.get("zero_sample_frac", 0.0) > 0.35 or abs(am.get("ch_ratio_db", 0.0)) > 28.0:
            is_sens_heuristic = True

    if is_sens_heuristic:
        is_flt = top1 not in ("S0_Healthy", "Normal", "Healthy_Bearing")
        return {
            "diagnosis": top1,
            "is_fault": is_flt,
            "attribution_code": "A1_SENSOR_ACQ_DEGRADATION",
            "cited_evidence": {
                "primary_metric": am["primary_metric"],
                "secondary_metric": am["secondary_metric"],
                "integrity_metric": am["integrity_metric"],
            },
            "confidence": round(min(max(0.5 * p1 + 0.3, 0.35), 0.88), 3),
            "diagnostic_rationale": synthesize_target_rationale(udep, top1, "A1_SENSOR_ACQ_DEGRADATION"),
            "maintenance_action": canonical_action_for(scen, top1, "A1_SENSOR_ACQ_DEGRADATION", is_flt),
        }

    if margin < 0.16 and udep["normalized_entropy"] > 0.68:
        return {
            "diagnosis": "ABSTAIN_UNKNOWN",
            "is_fault": True,
            "attribution_code": "A4_EVIDENCE_CONFLICT_ABSTAIN",
            "cited_evidence": {
                "primary_metric": am["primary_metric"],
                "secondary_metric": am["secondary_metric"],
                "integrity_metric": am["integrity_metric"],
            },
            "confidence": round(max(0.20, p1), 3),
            "diagnostic_rationale": synthesize_target_rationale(udep, "ABSTAIN_UNKNOWN", "A4_EVIDENCE_CONFLICT_ABSTAIN"),
            "maintenance_action": MAINTENANCE_ACTIONS["A4_ABSTAIN"],
        }

    bp = udep.get("extra_heads", {}).get("basis_probs", [0.0, 0.0, 0.0])
    unseen_slots = [c for c in STEAM_TRAP_ORIFICE_CATALOG if c not in udep["seen_classes"]]
    if scen == "powertrap" and unseen_slots and len(bp) == 3 and bp[0] > 0.60 and bp[1] > 0.60 and bp[2] > 0.60:
        u_diag = unseen_slots[0]
        return {
            "diagnosis": u_diag,
            "is_fault": True,
            "attribution_code": "A2_UNSEEN_COMPOUND_DEFECT",
            "cited_evidence": {
                "primary_metric": am["primary_metric"],
                "secondary_metric": am["secondary_metric"],
                "integrity_metric": am["integrity_metric"],
            },
            "confidence": 0.78,
            "diagnostic_rationale": synthesize_target_rationale(udep, u_diag, "A2_UNSEEN_COMPOUND_DEFECT"),
            "maintenance_action": MAINTENANCE_ACTIONS["A2_COMPOUND_DEFECT"],
        }

    if ood_z > 1.95 or nov_z > 2.15:
        is_flt = top1 not in ("S0_Healthy", "Normal", "Healthy_Bearing")
        return {
            "diagnosis": top1,
            "is_fault": is_flt,
            "attribution_code": "A3_OPERATING_OR_ENTITY_SHIFT",
            "cited_evidence": {
                "primary_metric": am["primary_metric"],
                "secondary_metric": am["secondary_metric"],
                "integrity_metric": am["integrity_metric"],
            },
            "confidence": round(min(max(p1, 0.40), 0.85), 3),
            "diagnostic_rationale": synthesize_target_rationale(udep, top1, "A3_OPERATING_OR_ENTITY_SHIFT"),
            "maintenance_action": canonical_action_for(scen, top1, "A3_OPERATING_OR_ENTITY_SHIFT", is_flt),
        }

    is_flt = top1 not in ("S0_Healthy", "Normal", "Healthy_Bearing")
    return {
        "diagnosis": top1,
        "is_fault": is_flt,
        "attribution_code": "A0_NOMINAL_ID",
        "cited_evidence": {
            "primary_metric": am["primary_metric"],
            "secondary_metric": am["secondary_metric"],
            "integrity_metric": am["integrity_metric"],
        },
        "confidence": round(min(max(p1, 0.30), 0.95), 3),
        "diagnostic_rationale": synthesize_target_rationale(udep, top1, "A0_NOMINAL_ID"),
        "maintenance_action": canonical_action_for(scen, top1, "A0_NOMINAL_ID", is_flt),
    }


def parse_json_response(text: str) -> Optional[Dict[str, Any]]:
    if not isinstance(text, str) or not text.strip():
        return None
    s = text.strip()
    s = re.sub(r"<think>.*?</think>", "", s, flags=re.DOTALL).strip()
    i0 = s.find("{")
    i1 = s.rfind("}")
    if i0 == -1 or i1 == -1 or i1 <= i0:
        return None
    try:
        obj = json.loads(s[i0 : i1 + 1])
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def evaluate_physical_abductive_consistency(obj: Dict[str, Any], udep: Dict[str, Any]) -> float:
    """
    Label-Free Single-Channel 15-60 kHz Domain-Physics Consistency Score in [0.0, 1.0]:
      1. Single-sensor AE integrity vs. opposing-jet mixing law:
         - Low RMS (<32 mV) or intermittent dead sub-windows (>=0.25) or couplant HF roll-off
           (spectral_slope_db <= -6.8 & passband_retention_db <= 5.5) -> A1
         - Unseen slot in catalog + intact passband retention (>=7.5 dB) + stationary sub-windows + high novelty -> A2
      2. Bearing kinematic comb vs. shaft waviness law.
    """
    scen = udep["scenario"]
    am = udep["anchor_metrics"]
    diag = str(obj.get("diagnosis", ""))
    attr = str(obj.get("attribution_code", ""))
    rat = str(obj.get("diagnostic_rationale", "")).lower()
    score = 0.50

    if len(rat) >= 24 and any(k in rat for k in ("passband", "ultrasonic", "orifice", "couplant", "clipping", "dropout", "slope", "order", "bpfo", "bpfi", "shift", "margin")):
        score += 0.15

    if scen == "powertrap":
        rms = float(am["primary_metric"])
        slp = float(am["integrity_metric"])
        ret = float(am.get("passband_retention_db", 10.0))
        clip = float(am.get("max_clip_pct", 0.0))
        dead = float(am.get("dead_subwin_frac", 0.0))
        cv = float(am.get("subwin_rms_cv", 0.08))
        bp = udep.get("extra_heads", {}).get("basis_probs", [0.0, 0.0, 0.0])
        unseen_slots = [c for c in udep.get("candidate_classes", []) if c not in udep.get("seen_classes", []) and c != "ABSTAIN_UNKNOWN"]
        if not unseen_slots:
            unseen_slots = [c for c in STEAM_TRAP_ORIFICE_CATALOG if c not in udep.get("seen_classes", [])]

        if rms < 24.0 or dead >= 0.45 or cv >= 0.60 or (slp <= -6.8 and ret <= 5.5):
            score += 0.35 if (attr == "A1_SENSOR_ACQ_DEGRADATION" and diag not in unseen_slots) else -0.30
        elif unseen_slots and rms >= 120.0 and dead < 0.35 and ret >= 7.5 and float(udep.get("prototype_novelty_z", 0.0)) >= 2.6 and (
            (len(bp) == 3 and bp[0] >= 0.38 and bp[1] >= 0.38) or (-6.8 < slp <= -0.5)
        ):
            if (diag in unseen_slots) and attr == "A2_UNSEEN_COMPOUND_DEFECT":
                score += 0.35
            elif (diag in unseen_slots) != (attr == "A2_UNSEEN_COMPOUND_DEFECT") or diag in udep.get("seen_classes", []):
                score -= 0.25
        elif clip >= 10.0 and attr in ("A1_SENSOR_ACQ_DEGRADATION", "A2_UNSEEN_COMPOUND_DEFECT", "A3_OPERATING_OR_ENTITY_SHIFT"):
            score += 0.20 if attr == "A1_SENSOR_ACQ_DEGRADATION" else 0.10
    else:
        zfrac = float(am.get("zero_sample_frac", 0.0))
        ch_db = abs(float(am.get("ch_ratio_db", 0.0)))
        if zfrac > 0.35 or ch_db > 30.0:
            score += 0.35 if attr == "A1_SENSOR_ACQ_DEGRADATION" else -0.25
        elif float(udep["ood_energy_z"]) > 1.95:
            score += 0.25 if attr in ("A3_OPERATING_OR_ENTITY_SHIFT", "A4_EVIDENCE_CONFLICT_ABSTAIN") else -0.15

    return float(min(max(score, 0.0), 1.0))


def verify_llm_output(raw_text: str, udep: Dict[str, Any]) -> Dict[str, Any]:
    """
    Deterministic Field-Level Physics & Logic Verifier.
    """
    obj = parse_json_response(raw_text)
    if obj is None:
        return {
            "valid_schema": False,
            "numerical_grounded": False,
            "logic_consistent": False,
            "lock_respected": False,
            "phys_consistency": 0.0,
            "verifier_score": 0.0,
            "parsed": None,
            "violations": ["INVALID_JSON"],
        }

    violations: List[str] = []
    req_keys = {"diagnosis", "is_fault", "attribution_code", "cited_evidence", "confidence", "maintenance_action"}
    if not req_keys.issubset(set(obj.keys())):
        violations.append("MISSING_REQUIRED_KEYS")
        return {
            "valid_schema": False,
            "numerical_grounded": False,
            "logic_consistent": False,
            "lock_respected": False,
            "phys_consistency": 0.0,
            "verifier_score": 0.0,
            "parsed": obj,
            "violations": violations,
        }

    diag = str(obj["diagnosis"])
    is_flt = obj["is_fault"]
    attr = str(obj["attribution_code"])
    conf = obj["confidence"]
    act = str(obj["maintenance_action"])
    cited = obj["cited_evidence"]

    if not isinstance(is_flt, bool):
        violations.append("IS_FAULT_NOT_BOOLEAN")
    if not isinstance(conf, (int, float)) or isinstance(conf, bool) or not (0.01 <= float(conf) <= 0.99):
        violations.append("CONFIDENCE_OUT_OF_RANGE")
    if attr not in ATTRIBUTION_CODES:
        violations.append("INVALID_ATTRIBUTION_ENUM")
    if diag not in set(udep["candidate_classes"]):
        violations.append("INVALID_DIAGNOSIS_CLASS")
    if not isinstance(cited, dict):
        violations.append("CITED_EVIDENCE_NOT_DICT")

    am = udep["anchor_metrics"]
    num_scores: List[float] = []
    if isinstance(cited, dict):
        for k in ("primary_metric", "secondary_metric", "integrity_metric"):
            if k not in cited or not isinstance(cited[k], (int, float)) or isinstance(cited[k], bool):
                violations.append(f"MISSING_OR_NONNUMERIC_{k.upper()}")
                num_scores.append(0.0)
            else:
                v_pred = float(cited[k])
                v_true = float(am[k])
                abs_err = abs(v_pred - v_true)
                rel_err = abs_err / max(abs(v_true), 1.0)
                if abs_err <= 0.05 or rel_err <= 0.015:
                    num_scores.append(float(math.exp(-8.0 * min(rel_err, abs_err))))
                else:
                    violations.append(f"NUMERICAL_HALLUCINATION_{k.upper()}")
                    num_scores.append(0.0)
    else:
        num_scores = [0.0, 0.0, 0.0]

    numerical_grounded = (len(num_scores) == 3) and all(s > 0.5 for s in num_scores)

    healthy_names = {"S0_Healthy", "Normal", "Healthy_Bearing"}
    if isinstance(is_flt, bool):
        if diag in healthy_names and is_flt is True:
            violations.append("HEALTHY_LABEL_WITH_IS_FAULT_TRUE")
        if (diag not in healthy_names and diag != "ABSTAIN_UNKNOWN") and is_flt is False:
            violations.append("FAULT_LABEL_WITH_IS_FAULT_FALSE")

    unseen_slots_v = [c for c in udep.get("candidate_classes", []) if c not in udep.get("seen_classes", []) and c != "ABSTAIN_UNKNOWN"]
    if udep["scenario"] == "powertrap":
        rms_v = float(am["primary_metric"])
        slp_v = float(am["integrity_metric"])
        ret_v = float(am.get("passband_retention_db", 10.0))
        dead_v = float(am.get("dead_subwin_frac", 0.0))
        if (rms_v < 24.0 or dead_v >= 0.45) and (attr == "A2_UNSEEN_COMPOUND_DEFECT" or diag in unseen_slots_v):
            violations.append("SENSOR_DROPOUT_MISATTRIBUTED_AS_COMPOUND")
        if (slp_v <= -6.8 and ret_v <= 5.5) and (attr == "A2_UNSEEN_COMPOUND_DEFECT" or diag in unseen_slots_v):
            violations.append("COUPLANT_ROLLOFF_MISDIAGNOSED_AS_COMPOUND")
    if unseen_slots_v:
        if (diag in unseen_slots_v and attr != "A2_UNSEEN_COMPOUND_DEFECT") or (attr == "A2_UNSEEN_COMPOUND_DEFECT" and diag not in unseen_slots_v):
            violations.append("CROSS_TASK_COMPOUND_ATTR_CONTRADICTION")

    lock_respected = True
    if udep["id_lock_engaged"]:
        if diag != udep["frontend_top1"] or attr != "A0_NOMINAL_ID":
            lock_respected = False
            violations.append("VIOLATED_ID_LOCK_GATE")

    expected_action = canonical_action_for(udep["scenario"], diag, attr, bool(is_flt)) if (isinstance(is_flt, bool) and attr in ATTRIBUTION_CODES) else ""
    action_consistent = bool(isinstance(act, str) and len(act.strip()) >= 6 and (not expected_action or act.strip() == expected_action))
    if not isinstance(act, str) or len(act.strip()) < 6:
        violations.append("UNKNOWN_MAINTENANCE_ACTION")
    elif expected_action and act.strip() != expected_action:
        violations.append("INCONSISTENT_MAINTENANCE_ACTION")

    valid_schema = not any(v in violations for v in ("IS_FAULT_NOT_BOOLEAN", "CONFIDENCE_OUT_OF_RANGE", "INVALID_ATTRIBUTION_ENUM", "CITED_EVIDENCE_NOT_DICT"))
    logic_consistent = valid_schema and lock_respected and not any(
        v in violations
        for v in (
            "INVALID_DIAGNOSIS_CLASS",
            "HEALTHY_LABEL_WITH_IS_FAULT_TRUE",
            "FAULT_LABEL_WITH_IS_FAULT_FALSE",
            "SENSOR_DROPOUT_MISATTRIBUTED_AS_COMPOUND",
            "UNKNOWN_MAINTENANCE_ACTION",
        )
    )
    phys_logic_consistent = logic_consistent and not any(
        v in violations
        for v in (
            "COUPLANT_ROLLOFF_MISDIAGNOSED_AS_COMPOUND",
            "CROSS_TASK_COMPOUND_ATTR_CONTRADICTION",
        )
    )

    phys_cons = evaluate_physical_abductive_consistency(obj, udep) if valid_schema else 0.0
    mean_num = float(np.mean(num_scores)) if num_scores else 0.0
    v_score = (
        0.20 * float(valid_schema)
        + 0.30 * mean_num
        + 0.25 * float(logic_consistent)
        + 0.25 * phys_cons
    )
    return {
        "valid_schema": valid_schema,
        "numerical_grounded": numerical_grounded,
        "phys_logic_consistent": phys_logic_consistent,
        "action_consistent": action_consistent,
        "logic_consistent": logic_consistent,
        "lock_respected": lock_respected,
        "phys_consistency": round(phys_cons, 4),
        "verifier_score": round(v_score, 5),
        "parsed": obj,
        "violations": violations,
    }


def compute_graded_grpo_reward(
    raw_text: str,
    udep: Dict[str, Any],
    true_diagnosis: str,
    true_attr_code: str,
    true_is_fault: bool,
    use_non_regression: bool = True,
) -> Dict[str, Any]:
    """
    Non-Saturating Continuous Graded Phys-GRPO Reward in [-0.30, 1.00]:
      R_total = 0.36 * R_diag + 0.28 * R_attr + 0.22 * R_phys_ver + 0.14 * R_brier - P_viol
    """
    ver = verify_llm_output(raw_text, udep)
    obj = ver["parsed"]
    if obj is None or not ver["valid_schema"]:
        return {"reward": -0.25, "diag_correct": False, "attr_correct": False, "verifier": ver}

    pred_diag = str(obj["diagnosis"])
    pred_attr = str(obj["attribution_code"])
    pred_flt = bool(obj["is_fault"])
    conf = float(obj["confidence"])

    fe_top1 = str(udep.get("frontend_top1", ""))
    fe_was_right = (fe_top1 == true_diagnosis)
    diag_exact = (pred_diag == true_diagnosis)
    if use_non_regression:
        if diag_exact:
            r_diag = 1.15 if (not fe_was_right) else 1.00
        elif fe_was_right:
            r_diag = -0.55
        elif pred_flt == true_is_fault:
            r_diag = 0.10
        else:
            r_diag = -0.35 if (true_is_fault and not pred_flt) else -0.15
    else:
        r_diag = 1.00 if diag_exact else (0.10 if pred_flt == true_is_fault else 0.0)

    attr_exact = (pred_attr == true_attr_code)
    if attr_exact:
        r_attr = 1.0
    elif (pred_attr != "A0_NOMINAL_ID") and (true_attr_code != "A0_NOMINAL_ID"):
        r_attr = 0.20
    else:
        r_attr = 0.0

    r_ver = float(ver["verifier_score"])
    joint_ok = 1.0 if (diag_exact and attr_exact and ver["logic_consistent"] and ver["numerical_grounded"]) else 0.0
    r_brier = 1.0 - (conf - joint_ok) ** 2

    total = 0.36 * r_diag + 0.28 * r_attr + 0.22 * r_ver + 0.14 * r_brier
    if not ver["numerical_grounded"] or not ver["logic_consistent"]:
        total -= 0.28
    return {
        "reward": round(float(total), 6),
        "diag_correct": diag_exact,
        "attr_correct": attr_exact,
        "joint_verified_correct": bool(joint_ok > 0.5),
        "brier_component": round(float(r_brier), 6),
        "verifier": ver,
    }


def format_target_response(
    udep: Dict[str, Any],
    true_diagnosis: str,
    true_attr_code: str,
    true_is_fault: bool,
    target_confidence: Optional[float] = None,
) -> str:
    am = udep["anchor_metrics"]
    if target_confidence is None:
        base_p = float(udep["frontend_top1_prob"])
        if true_attr_code == "A4_EVIDENCE_CONFLICT_ABSTAIN":
            conf = round(min(max(base_p * 0.65, 0.22), 0.48), 3)
        elif true_attr_code == "A0_NOMINAL_ID":
            conf = round(min(max(base_p, 0.78), 0.96), 3)
        else:
            conf = round(min(max(0.68 + 0.24 * float(udep["frontend_margin"]), 0.72), 0.93), 3)
    else:
        conf = round(float(target_confidence), 3)

    payload = {
        "diagnosis": true_diagnosis,
        "is_fault": bool(true_is_fault),
        "attribution_code": true_attr_code,
        "cited_evidence": {
            "primary_metric": am["primary_metric"],
            "secondary_metric": am["secondary_metric"],
            "integrity_metric": am["integrity_metric"],
        },
        "confidence": conf,
        "diagnostic_rationale": synthesize_target_rationale(udep, true_diagnosis, true_attr_code),
        "maintenance_action": canonical_action_for(udep["scenario"], true_diagnosis, true_attr_code, bool(true_is_fault)),
    }
    return json.dumps(payload, ensure_ascii=False)
