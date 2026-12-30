#!/usr/bin/env python3
"""
Benchmark Preprocessing & Public Dataset Builder (src/build_benchmarks.py)
==========================================================================
Builds and verifies the standardized waveform packages and recording/entity-disjoint splits:
  1. CWRU-19 (Public): 76 official `.mat` files from the Case Western Reserve University
     Bearing Data Center (https://engineering.case.edu/bearingdatacenter/download-data-file),
     covering 19 DE+FE health states across 0-3 hp loads and @6->@3 load-zone shifts.
  2. Paderborn-17 (Public): 17 physical bearing units across 5 entity-disjoint folds and
     4 speed/torque/radial-force regimes from the Paderborn University KAt Bearing DataCenter
     (https://mb.uni-paderborn.de/en/kat/main-research/datacenter/bearing-datacenter).
  3. Steam-Trap Single-Channel AE (Strictly Confidential): Local manifest verifier for
     authorized internal users only (raw waveforms and proprietary recordings are strictly
     confidential and are never publicly distributed).
  4. Synthetic Smoke-Test Fixture (`--target synthetic-smoke`): Generates synthetic,
     non-confidential waveform fixtures so external users and CI pipelines can verify
     end-to-end execution of every script without confidential data.
"""

from __future__ import annotations
import argparse
import json
import os
import re
import shutil
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import scipy.io as sio
from scipy import signal

from canonical_dsp import extract_ae_canonical_batch, extract_vib_canonical_batch

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = Path(os.environ.get("UNIDIAG_DATA_DIR", str(REPO_ROOT / "data")))
CWRU_OFFICIAL_BASE_URL = "https://engineering.case.edu/sites/default/files"

PADERBORN_COND_RPM = {
    "N09_M07_F10": 900.0,
    "N15_M01_F10": 1500.0,
    "N15_M07_F04": 1500.0,
    "N15_M07_F10": 1500.0,
}
PADERBORN_WIN_INDICES = [2, 7, 12, 17, 22, 27]


# ---------------------------------------------------------------------------
# 1. Public CWRU-19 Official `.mat` Loader & Optional Direct Downloader
# ---------------------------------------------------------------------------

def _resolve_cwru_mat_file(cwru_raw_dir: Path, mat_id: int, rel_file: str) -> Path:
    candidates = [
        cwru_raw_dir / f"{mat_id}.mat",
        cwru_raw_dir / rel_file,
    ]
    for c in candidates:
        if c.is_file():
            return c
    matches = sorted(
        p for p in cwru_raw_dir.rglob("*.mat")
        if re.match(rf"^{mat_id}(?:[^0-9].*)?\.mat$", p.name)
    )
    if matches:
        return matches[0]
    raise FileNotFoundError(
        f"Missing official CWRU file `{mat_id}.mat` under {cwru_raw_dir}. "
        f"Download from https://engineering.case.edu/bearingdatacenter/download-data-file "
        f"or pass `--download-cwru`."
    )


def _download_official_cwru_files(cwru_raw_dir: Path, mat_ids: List[int]) -> None:
    cwru_raw_dir.mkdir(parents=True, exist_ok=True)
    for mid in sorted(set(mat_ids)):
        dest = cwru_raw_dir / f"{mid}.mat"
        if dest.is_file() and dest.stat().st_size > 1024:
            continue
        url = f"{CWRU_OFFICIAL_BASE_URL}/{mid}.mat"
        print(f"  [CWRU Download] Fetching {url} -> {dest}")
        urllib.request.urlretrieve(url, str(dest))


def _extract_cwru_de_fe(mat_path: Path, decimate: int = 1) -> np.ndarray:
    m = sio.loadmat(str(mat_path))
    de_keys = [k for k in m.keys() if k.endswith("_DE_time")]
    fe_keys = [k for k in m.keys() if k.endswith("_FE_time")]
    if not de_keys or not fe_keys:
        raise KeyError(f"Expected `*_DE_time` and `*_FE_time` channels in {mat_path.name}, found {list(m.keys())}")
    de = np.asarray(m[de_keys[0]], dtype=np.float64).ravel()
    fe = np.asarray(m[fe_keys[0]], dtype=np.float64).ravel()
    L = min(len(de), len(fe))
    de, fe = de[:L], fe[:L]
    if decimate > 1:
        # Zero-phase anti-aliasing FIR decimation (48 kHz -> 12 kHz)
        de = signal.resample_poly(de, up=1, down=decimate)
        fe = signal.resample_poly(fe, up=1, down=decimate)
    return np.stack([de, fe], axis=0).astype(np.float32)


def build_cwru19(
    data_dir: Path,
    cwru_raw_dir: Path,
    download_missing: bool = False,
) -> Dict[str, Any]:
    print("[CWRU-19] Building 76-file 19-class DE+FE benchmark (0->1,2,3 hp + @6->@3 load-zone shift)...")
    meta_path = data_dir / "cwru19_meta.json"
    meta_spec = json.loads(meta_path.read_text(encoding="utf-8"))
    file_entries = meta_spec["files"]

    if download_missing:
        _download_official_cwru_files(
            cwru_raw_dir,
            [int(f.get("mat_id") or re.search(r"(\d+)", f["file"]).group(1)) for f in file_entries],
        )

    win_len = int(meta_spec.get("win_len", 1024))
    waves_list: List[np.ndarray] = []
    labels_list: List[int] = []
    hps_list: List[int] = []
    rpms_list: List[float] = []
    splits_list: List[str] = []
    pos_shift_list: List[int] = []

    for entry in file_entries:
        hp = int(entry["hp"])
        label = int(entry["label"])
        fault = str(entry["fault"])
        rel_file = str(entry["file"])
        mat_id = int(entry.get("mat_id") or re.search(r"(\d+)", Path(rel_file).stem).group(1))
        decim = int(entry.get("decimation", 4 if mat_id in (97, 98, 99, 100) else 1))
        rpm = float(entry.get("rpm", 1797.0 - 22.0 * hp))

        mat_path = _resolve_cwru_mat_file(cwru_raw_dir, mat_id, rel_file)
        sig2 = _extract_cwru_de_fe(mat_path, decimate=decim)
        n_full = sig2.shape[1] // win_len
        n_use = min(n_full, 58)
        if n_use < 10:
            raise ValueError(f"Insufficient windows ({n_use}) in {mat_path}")
        wins = np.stack([sig2[:, w * win_len : (w + 1) * win_len] for w in range(n_use)], axis=0)
        is_pos_shift = int(entry.get("is_clock_pos_shift", 1 if ("@3" in fault and hp > 0) else 0))

        if hp == 0:
            # Strict temporal block split with 2-window guard gaps to prevent boundary leakage
            n_tr = int(round(0.60 * n_use))
            g1 = min(n_use, n_tr + 2)
            n_va_end = min(n_use, g1 + max(4, int(round(0.18 * n_use))))
            g2 = min(n_use, n_va_end + 2)
            idx_map = []
            for w in range(n_use):
                if w < n_tr:
                    idx_map.append("hp0_train")
                elif g1 <= w < n_va_end:
                    idx_map.append("hp0_val")
                elif w >= g2:
                    idx_map.append("hp0_test")
                else:
                    idx_map.append("guard_skip")
            keep = [i for i, s in enumerate(idx_map) if s != "guard_skip"]
            wins = wins[keep]
            sp_tags = [idx_map[i] for i in keep]
        else:
            sp_tags = [f"hp{hp}_test"] * n_use

        waves_list.append(wins)
        labels_list.extend([label] * len(wins))
        hps_list.extend([hp] * len(wins))
        rpms_list.extend([rpm] * len(wins))
        splits_list.extend(sp_tags)
        pos_shift_list.extend([is_pos_shift] * len(wins))

    waves_all = np.concatenate(waves_list, axis=0).astype(np.float32)
    labels_all = np.array(labels_list, dtype=np.int64)
    hps_all = np.array(hps_list, dtype=np.int64)
    rpms_all = np.array(rpms_list, dtype=np.float32)
    splits_all = np.array(splits_list)
    pos_shift_all = np.array(pos_shift_list, dtype=np.int64)

    n_chk = min(16, len(waves_all))
    spec_sample, phys_sample, _ = extract_vib_canonical_batch(
        waves_all[:n_chk], fs=12000.0, rpm=rpms_all[:n_chk], bearing_geom="CWRU_DE_6205"
    )
    assert spec_sample.shape == (n_chk, 8, 192) and phys_sample.shape == (n_chk, 24), (
        f"Unexpected CWRU DSP shapes: {spec_sample.shape}, {phys_sample.shape}"
    )

    out_npz = data_dir / "cwru19_pack.npz"
    np.savez_compressed(
        out_npz,
        waves=waves_all,
        labels=labels_all,
        hps=hps_all,
        rpms=rpms_all,
        splits=splits_all,
        is_clock_pos_shift=pos_shift_all,
    )
    split_counts = {s: int(np.sum(splits_all == s)) for s in sorted(set(splits_list))}
    print(f"  -> Saved {out_npz} ({waves_all.shape}), splits={split_counts}")
    return split_counts


# ---------------------------------------------------------------------------
# 2. Public Paderborn-17 Official `.mat` Loader
# ---------------------------------------------------------------------------

def _extract_paderborn_vibration_1_from_mat(mat_path: Path) -> np.ndarray:
    """
    Extracts the 64 kHz piezoelectric accelerometer stream (`vibration_1`) from an official
    Paderborn University KAt Bearing DataCenter `.mat` recording (`Y` channel array inside
    the top-level measurement struct).
    """
    m = sio.loadmat(str(mat_path), squeeze_me=True, struct_as_record=False)
    struct_keys = [k for k in m.keys() if not k.startswith("__")]
    if not struct_keys:
        raise KeyError(f"No MATLAB struct found in {mat_path}")
    root = m[struct_keys[0]]
    Y = getattr(root, "Y", None)
    if Y is None:
        raise KeyError(f"Missing `Y` measurement channel struct in {mat_path}")
    channels = np.atleast_1d(Y)
    for ch in channels:
        ch_name = str(getattr(ch, "Name", "")).strip()
        if ch_name == "vibration_1":
            sig = np.asarray(getattr(ch, "Data"), dtype=np.float32).ravel()
            return np.where(np.isfinite(sig), sig, 0.0)
    # Fallback: select the longest ~256k-sample 64 kHz channel if channel names were stripped
    best_sig = max((np.asarray(getattr(ch, "Data", []), dtype=np.float32).ravel() for ch in channels), key=len)
    if len(best_sig) < 8192 * 6:
        raise ValueError(f"Could not locate 64 kHz `vibration_1` stream in {mat_path}")
    return np.where(np.isfinite(best_sig), best_sig, 0.0)


def _infer_paderborn_condition(filename: str) -> Optional[str]:
    for cond in PADERBORN_COND_RPM:
        if cond in filename:
            return cond
    return None


def build_paderborn17(data_dir: Path, paderborn_raw_dir: Path) -> Dict[str, Any]:
    print("[Paderborn-17] Building 17-bearing 5-fold entity-disjoint benchmark (64 kHz `vibration_1`)...")
    folds_meta = json.loads((data_dir / "paderborn17_folds.json").read_text(encoding="utf-8"))
    all_bearings = sorted(folds_meta["per_bearing_windows"].keys())
    win_len = int(folds_meta.get("win_len", 8192))

    # Verify strict entity disjointness across all 5 folds
    tested_entities: List[str] = []
    for fd in folds_meta["folds"]:
        f_tr, f_va, f_te = set(fd["train"]), set(fd["val"]), set(fd["test"])
        assert len(f_tr & f_va) == 0 and len(f_tr & f_te) == 0 and len(f_va & f_te) == 0
        tested_entities.extend(fd["test"])
    assert sorted(tested_entities) == all_bearings, "Every bearing entity must be tested exactly once across 5 folds."

    waves_list: List[np.ndarray] = []
    labels_list: List[int] = []
    bearings_list: List[str] = []
    conds_list: List[str] = []
    rpms_list: List[float] = []

    for b_code in all_bearings:
        b_dir = paderborn_raw_dir / b_code
        if not b_dir.is_dir():
            raise FileNotFoundError(
                f"Missing bearing directory {b_dir}. Download `{b_code}.rar` from the official "
                f"Paderborn University KAt Bearing DataCenter "
                f"(https://mb.uni-paderborn.de/en/kat/main-research/datacenter/bearing-datacenter) "
                f"and extract `.mat` files into {b_dir}."
            )
        label = 0 if b_code.startswith("K0") else (1 if b_code.startswith("KA") else 2)
        mat_files = sorted(b_dir.rglob("*.mat"))
        if not mat_files:
            raise FileNotFoundError(f"No `.mat` recordings found inside {b_dir}")

        for mf in mat_files:
            cond = _infer_paderborn_condition(mf.name)
            if cond is None:
                continue
            vib_1d = _extract_paderborn_vibration_1_from_mat(mf)
            n_total_wins = len(vib_1d) // win_len
            if n_total_wins < 6:
                continue
            if n_total_wins > max(PADERBORN_WIN_INDICES):
                sel_idx = PADERBORN_WIN_INDICES
            else:
                sel_idx = np.linspace(0, n_total_wins - 1, 6, dtype=int).tolist()
            vib_wins = np.stack(
                [vib_1d[w * win_len : (w + 1) * win_len][None, :] for w in sel_idx],
                axis=0,
            ).astype(np.float16)
            waves_list.append(vib_wins)
            n_w = len(vib_wins)
            labels_list.extend([label] * n_w)
            bearings_list.extend([b_code] * n_w)
            conds_list.extend([cond] * n_w)
            rpms_list.extend([PADERBORN_COND_RPM[cond]] * n_w)

    waves_pu = np.concatenate(waves_list, axis=0)
    labels_pu = np.array(labels_list, dtype=np.int64)
    bearings_pu = np.array(bearings_list)
    conds_pu = np.array(conds_list)
    rpms_pu = np.array(rpms_list, dtype=np.float32)

    n_chk = min(16, len(waves_pu))
    spec_s, phys_s, _ = extract_vib_canonical_batch(
        waves_pu[:n_chk].astype(np.float32), fs=64000.0, rpm=rpms_pu[:n_chk], bearing_geom="PU_6203"
    )
    assert spec_s.shape == (n_chk, 6, 192) and phys_s.shape == (n_chk, 24), (
        f"Unexpected Paderborn DSP shapes: {spec_s.shape}, {phys_s.shape}"
    )

    out_npz = data_dir / "paderborn17_pack.npz"
    np.savez_compressed(
        out_npz,
        waves=waves_pu,
        labels=labels_pu,
        bearings=bearings_pu,
        conditions=conds_pu,
        rpms=rpms_pu,
    )
    sz_mb = os.path.getsize(out_npz) / 1e6
    print(f"  -> Saved {out_npz} ({waves_pu.shape}, {sz_mb:.1f} MB)")
    return {"n_windows": int(len(labels_pu)), "size_mb": round(sz_mb, 1)}


# ---------------------------------------------------------------------------
# 3. Confidential Steam-Trap Local Manifest Verifier (Authorized Internal Only)
# ---------------------------------------------------------------------------

def verify_confidential_powertrap_local(data_dir: Path, powertrap_raw_dir: Path) -> Dict[str, Any]:
    """
    Verifies an authorized local steam-trap raw directory against `data/powertrap6_splits.json`
    and generates the local (git-ignored) `powertrap6_manifest.json`.
    NOTE: The steam-trap acoustic emission dataset is strictly confidential and is NEVER
    redistributed in public repositories.
    """
    local_manifest_path = powertrap_raw_dir / "manifest.json"
    if not local_manifest_path.is_file():
        raise FileNotFoundError(
            "The proprietary steam-trap acoustic emission dataset is strictly confidential and not "
            f"publicly distributed (no local `manifest.json` found under {powertrap_raw_dir}). "
            "External users can build the public CWRU/Paderborn benchmarks (`--target cwru` / "
            "`--target paderborn`) or verify the full pipeline end-to-end on synthetic fixtures via "
            "`python3 src/build_benchmarks.py --target synthetic-smoke`."
        )

    splits = json.loads((data_dir / "powertrap6_splits.json").read_text(encoding="utf-8"))
    guard_prefix = splits["guarded_healthy_temporal_split"]["recording_prefix"]
    raw_records = json.loads(local_manifest_path.read_text(encoding="utf-8"))
    adc_step_mv = 10000.0 / 4096.0
    win_len = int(splits["win_len"])

    manifest_out: List[Dict[str, Any]] = []
    seen_uids = set()
    for rec in raw_records:
        uid = str(rec["uid"])
        cid = int(rec["class_id"])
        cinfo = splits["class_map"][str(cid)]
        basis = cinfo["basis"]
        npz_file = powertrap_raw_dir / rec["npz_path"]
        ae_i16 = np.load(npz_file)["ae"][0:1, :]
        n_win = ae_i16.shape[1] // win_len
        n_check = min(max(n_win, 1), 20)
        idx_wins = np.linspace(0, n_win - 1, n_check, dtype=int)
        w_stack = np.stack(
            [ae_i16[:, w * win_len : (w + 1) * win_len].astype(np.float32) * adc_step_mv for w in idx_wins],
            axis=0,
        )
        _, can_recs = extract_ae_canonical_batch(w_stack, fs=float(splits["fs"]))
        eff_p = 1.0 if (cid == 0 and float(rec.get("pressure_mpa", 1.0)) <= 0.0) else float(rec.get("pressure_mpa", 1.0))
        manifest_out.append({
            "uid": uid,
            "npz_path": str(rec["npz_path"]),
            "pressure_mpa": eff_p,
            "n_windows_8192": int(n_win),
            "is_clean": bool(rec.get("is_clean", not uid.startswith("ST_OOD"))),
            "class_id": cid,
            "code": cinfo["code"],
            "en_name": cinfo["en"],
            "has_06_orifice": int(basis[0]),
            "has_08_orifice": int(basis[1]),
            "is_dual_orifice": int(basis[2]),
            "canonical_ae_rms_mv": round(float(np.mean([c["ae_rms_mv"] for c in can_recs])), 2),
            "canonical_spectral_slope_db": round(float(np.mean([c["spectral_slope_db"] for c in can_recs])), 2),
        })
        seen_uids.add(uid)
        if uid == guard_prefix:
            seen_uids.add(f"{guard_prefix}_segA")
            seen_uids.add(f"{guard_prefix}_segB")

    b1 = splits["PT_B1_Closed6"]
    required_uids = set(b1["train"] + b1["val"] + b1["test"] + b1["real_ood"])
    missing = sorted(required_uids - seen_uids)
    if missing:
        raise ValueError(f"Local manifest is missing {len(missing)} anonymized split IDs (e.g. {missing[:3]})")

    out_manifest = data_dir / "powertrap6_manifest.json"
    out_manifest.write_text(json.dumps(manifest_out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"  -> Verified local confidential manifest ({len(manifest_out)} recordings) -> {out_manifest}")
    return {"n_recordings": len(manifest_out)}


# ---------------------------------------------------------------------------
# 4. Non-Confidential Synthetic Smoke-Test Fixture Generator
# ---------------------------------------------------------------------------

def build_synthetic_smoke_fixtures(smoke_dir: Path, seed: int = 42) -> Dict[str, Any]:
    """
    Creates a strictly non-confidential, synthetic waveform fixture matching the exact
    tensor shapes and split schemas of all three benchmarks so external reviewers can
    execute every pipeline script end-to-end without confidential data.
    """
    rng = np.random.default_rng(seed)
    bench_dir = smoke_dir / "bench_data"
    pt_raw_dir = smoke_dir / "synthetic_steamtrap_raw"
    bench_dir.mkdir(parents=True, exist_ok=True)
    pt_raw_dir.mkdir(parents=True, exist_ok=True)

    for fname in ("powertrap6_splits.json", "cwru19_meta.json", "paderborn17_folds.json"):
        shutil.copy2(DEFAULT_DATA_DIR / fname, bench_dir / fname)

    splits = json.loads((bench_dir / "powertrap6_splits.json").read_text(encoding="utf-8"))
    guard_prefix = splits["guarded_healthy_temporal_split"]["recording_prefix"]
    win_len = int(splits["win_len"])
    fs_ae = float(splits["fs"])
    adc_step_mv = 10000.0 / 4096.0
    t_ae = np.arange(win_len * 10, dtype=np.float64) / fs_ae

    b1 = splits["PT_B1_Closed6"]
    raw_uids = sorted({
        (guard_prefix if u.startswith(guard_prefix) else u)
        for u in (b1["train"] + b1["val"] + b1["test"] + b1["real_ood"])
    })
    interp_test = set(splits["PT_B3_CrossPressure_Interp"]["test"])
    extrap_test = set(splits["PT_B3_CrossPressure_Extrap"]["test"])

    manifest_rows = []
    for idx_u, uid in enumerate(raw_uids):
        if uid.startswith("ST_OOD"):
            cid, is_clean = (2 if idx_u % 2 == 0 else 1), False
        else:
            m = re.match(r"^ST_S(\d)_", uid)
            cid = int(m.group(1)) if m else 0
            is_clean = True
        p_mpa = 1.5 if uid in interp_test else (2.0 if uid in extrap_test else 1.0)
        cinfo = splits["class_map"][str(cid)]
        basis = cinfo["basis"]

        # Synthetic ultrasonic multi-harmonic + noise waveform (100% synthetic, zero real samples)
        amp_mv = [65.0, 420.0, 950.0, 680.0, 1450.0, 1150.0][cid]
        f1_hz = [19e3, 43e3, 36e3, 45e3, 33e3, 27e3][cid]
        f2_hz = [24e3, 51e3, 44e3, 53e3, 41e3, 47e3][cid]
        sig_mv = (
            0.65 * amp_mv * np.sin(2.0 * np.pi * f1_hz * t_ae + rng.uniform(0, 6.28))
            + 0.45 * amp_mv * np.sin(2.0 * np.pi * f2_hz * t_ae + rng.uniform(0, 6.28))
            + rng.normal(0.0, max(25.0, 0.22 * amp_mv), size=t_ae.shape)
        )
        ae_i16 = np.clip(np.round(sig_mv / adc_step_mv), -2048, 2047).astype(np.int16)[None, :]
        rel_npz = f"{uid}.npz"
        np.savez_compressed(pt_raw_dir / rel_npz, ae=ae_i16)
        manifest_rows.append({
            "uid": uid,
            "npz_path": rel_npz,
            "pressure_mpa": p_mpa,
            "n_windows_8192": 10,
            "is_clean": is_clean,
            "class_id": cid,
            "code": cinfo["code"],
            "en_name": cinfo["en"],
            "has_06_orifice": int(basis[0]),
            "has_08_orifice": int(basis[1]),
            "is_dual_orifice": int(basis[2]),
        })
    (bench_dir / "powertrap6_manifest.json").write_text(json.dumps(manifest_rows, indent=2) + "\n", encoding="utf-8")

    # Synthetic CWRU-19 pack
    cw_waves, cw_labels, cw_hps, cw_rpms, cw_splits, cw_pos = [], [], [], [], [], []
    t_cw = np.arange(1024, dtype=np.float64) / 12000.0
    for hp in (0, 1, 2, 3):
        rpm = 1797.0 - 22.0 * hp
        sp_choices = [("hp0_train", 6), ("hp0_val", 2), ("hp0_test", 2)] if hp == 0 else [(f"hp{hp}_test", 4)]
        for cls_id in range(19):
            f_mod = 80.0 + 18.0 * cls_id
            for sp_name, n_w in sp_choices:
                for _ in range(n_w):
                    carrier = np.sin(2.0 * np.pi * (1200.0 + 90.0 * (cls_id % 5)) * t_cw)
                    env = 1.0 + (0.0 if cls_id == 0 else 0.8) * np.sin(2.0 * np.pi * f_mod * t_cw + rng.uniform(0, 6.28))
                    ch0 = (0.3 + 0.05 * cls_id) * env * carrier + rng.normal(0, 0.08, size=1024)
                    ch1 = 0.75 * ch0 + rng.normal(0, 0.08, size=1024)
                    cw_waves.append(np.stack([ch0, ch1], axis=0).astype(np.float32))
                    cw_labels.append(cls_id)
                    cw_hps.append(hp)
                    cw_rpms.append(rpm)
                    cw_splits.append(sp_name)
                    cw_pos.append(1 if (hp > 0 and cls_id in (8, 9)) else 0)
    np.savez_compressed(
        bench_dir / "cwru19_pack.npz",
        waves=np.stack(cw_waves, axis=0),
        labels=np.array(cw_labels, dtype=np.int64),
        hps=np.array(cw_hps, dtype=np.int64),
        rpms=np.array(cw_rpms, dtype=np.float32),
        splits=np.array(cw_splits),
        is_clock_pos_shift=np.array(cw_pos, dtype=np.int64),
    )

    # Synthetic Paderborn-17 pack
    pu_meta = json.loads((bench_dir / "paderborn17_folds.json").read_text(encoding="utf-8"))
    pu_waves, pu_labels, pu_bearings, pu_conds, pu_rpms = [], [], [], [], []
    t_pu = np.arange(8192, dtype=np.float64) / 64000.0
    for b_code in sorted(pu_meta["per_bearing_windows"].keys()):
        lb = 0 if b_code.startswith("K0") else (1 if b_code.startswith("KA") else 2)
        for cond, rpm in PADERBORN_COND_RPM.items():
            fr = rpm / 60.0
            f_imp = fr * (1.0 if lb == 0 else (3.054 if lb == 1 else 4.9456))
            for _ in range(6):
                sig = (0.2 + 0.5 * lb) * (1.0 + 0.7 * np.sin(2.0 * np.pi * f_imp * t_pu)) * np.sin(2.0 * np.pi * 3200.0 * t_pu)
                sig = sig + rng.normal(0, 0.12, size=8192)
                pu_waves.append(sig[None, :].astype(np.float16))
                pu_labels.append(lb)
                pu_bearings.append(b_code)
                pu_conds.append(cond)
                pu_rpms.append(rpm)
    np.savez_compressed(
        bench_dir / "paderborn17_pack.npz",
        waves=np.stack(pu_waves, axis=0),
        labels=np.array(pu_labels, dtype=np.int64),
        bearings=np.array(pu_bearings),
        conditions=np.array(pu_conds),
        rpms=np.array(pu_rpms, dtype=np.float32),
    )
    print(f"[SYNTHETIC-SMOKE] Generated non-confidential smoke-test fixtures under {smoke_dir}")
    return {"bench_data_dir": str(bench_dir), "powertrap_raw_dir": str(pt_raw_dir)}


def main() -> None:
    ap = argparse.ArgumentParser(description="Build public bearing benchmarks or synthetic smoke-test fixtures.")
    ap.add_argument(
        "--target",
        type=str,
        default="public",
        choices=["public", "cwru", "paderborn", "powertrap", "all", "synthetic-smoke"],
        help="Dataset target to build (`public` builds CWRU-19 and Paderborn-17; `synthetic-smoke` generates non-confidential test fixtures).",
    )
    ap.add_argument("--data-dir", type=str, default=str(DEFAULT_DATA_DIR))
    ap.add_argument("--cwru-raw-dir", type=str, default=os.environ.get("CWRU_RAW_DIR", str(DEFAULT_DATA_DIR / "cwru_raw")))
    ap.add_argument("--paderborn-raw-dir", type=str, default=os.environ.get("PADERBORN_RAW_DIR", str(DEFAULT_DATA_DIR / "paderborn_raw")))
    ap.add_argument("--powertrap-raw-dir", type=str, default=os.environ.get("POWERTRAP_RAW_DIR", str(DEFAULT_DATA_DIR / "powertrap_raw")))
    ap.add_argument("--download-cwru", action="store_true", help="Automatically download the 76 official `.mat` files from the CWRU Bearing Data Center.")
    ap.add_argument("--smoke-dir", type=str, default=str(REPO_ROOT / "outputs" / "smoke_fixtures"))
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    if args.target == "synthetic-smoke":
        build_synthetic_smoke_fixtures(Path(args.smoke_dir))
        return

    if args.target in ("cwru", "public", "all"):
        build_cwru19(data_dir, Path(args.cwru_raw_dir), download_missing=args.download_cwru)
    if args.target in ("paderborn", "public", "all"):
        build_paderborn17(data_dir, Path(args.paderborn_raw_dir))
    if args.target in ("powertrap", "all"):
        verify_confidential_powertrap_local(data_dir, Path(args.powertrap_raw_dir))


if __name__ == "__main__":
    main()
