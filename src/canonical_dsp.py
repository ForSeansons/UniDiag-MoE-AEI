#!/usr/bin/env python3
"""
Single Canonical Signal-Processing & Physical Feature Library (canonical_dsp.py)
===============================================================================
100% Pure-NumPy vectorized implementation (ZERO scipy/sklearn runtime dependency).
Provides:
  1. extract_ae_canonical_batch  : 500 kHz Single-Channel Steam Trap AE (15-60 kHz resonant sensor)
                                   canonical 24-dim passband physics & sub-window integrity observables
  2. extract_vib_canonical_batch : Speed/Order-Aligned Multi-Band Hilbert Envelope + Revolution-Lag Autocorrelation
                                   + Canonical 24-dim Kinematic Comb Prominence & DE/FE Localization Vector
"""

from __future__ import annotations
import math
from typing import Dict, Any, Optional, Tuple, List
import numpy as np

AE_FS_DEFAULT = 500_000.0
AE_CLIP_THRESH_MV = 4997.0
AE_ALIVE_FLOOR_MV = 22.0
AE_NUM_SUBWINS = 8

BEARING_ORDERS = {
    "PU_6203": {"bpfo": 3.054, "bpfi": 4.9456, "bsf": 1.992},
    "CWRU_DE_6205": {"bpfo": 3.5848, "bpfi": 5.4152, "bsf": 2.3567},
    "CWRU_FE_6203": {"bpfo": 3.0530, "bpfi": 4.9469, "bsf": 1.9940},
}


def extract_ae_canonical_batch(
    waves: np.ndarray,
    fs: float = AE_FS_DEFAULT,
) -> Tuple[np.ndarray, list[Dict[str, Any]]]:
    """
    Extracts 24-dim pressure-blind canonical physical features and continuous observable
    metadata strictly from the single piezoelectric AE sensor channel (15-60 kHz resonant
    band, sampled at 500 kHz). Never receives or emits operating pressure or discrete
    pre-classified integrity labels.
    """
    assert waves.ndim == 3 and waves.shape[1] >= 1, f"Expected [N, 1, L], got {waves.shape}"
    N, _, L = waves.shape
    x = waves[:, 0, :].astype(np.float64)

    rms = np.sqrt(np.mean(x ** 2, axis=-1))
    clip_pct = np.mean(np.abs(x) >= AE_CLIP_THRESH_MV, axis=-1) * 100.0

    # Sub-window (8 x 1024 = 2.048 ms) survival & temporal stationarity analysis
    n_sub = AE_NUM_SUBWINS if (L % AE_NUM_SUBWINS == 0) else 1
    sub_len = L // n_sub
    x_sub = x[:, : n_sub * sub_len].reshape(N, n_sub, sub_len)
    x_sub_z = x_sub - np.mean(x_sub, axis=-1, keepdims=True)
    sub_rms = np.sqrt(np.mean(x_sub ** 2, axis=-1))  # [N, 8]
    sub_peak = np.max(np.abs(x_sub_z), axis=-1) + 1e-9
    sub_crest = sub_peak / (sub_rms + 1e-6)
    # A sub-window is intact-alive if above thermal floor and free of extreme contact-bounce spike
    alive_mask = (sub_rms >= AE_ALIVE_FLOOR_MV) & (sub_crest <= 14.5)
    dead_subwin_frac = np.mean(~alive_mask, axis=-1)
    alive_cnt = np.sum(alive_mask, axis=-1)
    surviving_rms = np.where(
        alive_cnt > 0,
        np.sum(sub_rms * alive_mask, axis=-1) / np.maximum(alive_cnt, 1),
        rms,
    )
    p90_sub_rms = np.percentile(sub_rms, 90, axis=-1)
    subwin_rms_cv = np.std(sub_rms, axis=-1) / (np.mean(sub_rms, axis=-1) + 1e-6)

    xz = x - np.mean(x, axis=-1, keepdims=True)
    std_x = np.std(xz, axis=-1) + 1e-9
    kurt = np.mean((xz / std_x[:, None]) ** 4, axis=-1)
    peak = np.max(np.abs(xz), axis=-1) + 1e-9
    crest = peak / (rms + 1e-6)
    zcr = np.mean((xz[:, :-1] < 0) != (xz[:, 1:] < 0), axis=-1)
    slew_rms = np.sqrt(np.mean((x[:, 1:] - x[:, :-1]) ** 2, axis=-1))

    # Survival-weighted sub-window Welch PSD (1024-pt FFT, df = 0.488 kHz) so intermittent
    # single-sensor dropouts/contact spikes do not corrupt passband spectral observables
    win_sub = np.hanning(sub_len)[None, None, :]
    F_sub = np.fft.rfft(x_sub_z * win_sub, axis=-1)
    P_sub = np.abs(F_sub) ** 2  # [N, 8, sub_len//2 + 1]
    w_psd = alive_mask.astype(np.float64)
    w_psd_sum = np.sum(w_psd, axis=-1, keepdims=True)
    w_psd = np.where(w_psd_sum > 0, w_psd / np.maximum(w_psd_sum, 1.0), 1.0 / n_sub)
    P_welch = np.sum(P_sub * w_psd[:, :, None], axis=1)  # [N, F_bins]
    freqs_khz = np.fft.rfftfreq(sub_len, d=1.0 / fs) / 1000.0

    # Resonant AE sensor operating passband: 15-60 kHz (plus 5-18 kHz sub-resonant reference)
    m_pass = (freqs_khz >= 15.0) & (freqs_khz <= 60.0)
    b_15_30 = (freqs_khz >= 15.0) & (freqs_khz < 30.0)
    b_30_45 = (freqs_khz >= 30.0) & (freqs_khz < 45.0)
    b_45_60 = (freqs_khz >= 45.0) & (freqs_khz <= 60.0)
    b_35_60 = (freqs_khz >= 35.0) & (freqs_khz <= 60.0)
    b_sub18 = (freqs_khz >= 5.0) & (freqs_khz < 18.0)
    b_18_60 = (freqs_khz >= 18.0) & (freqs_khz <= 60.0)

    tot_pass = np.sum(P_welch[:, m_pass], axis=-1) + 1e-12
    e_15_30 = np.sum(P_welch[:, b_15_30], axis=-1) / tot_pass * 100.0
    e_30_45 = np.sum(P_welch[:, b_30_45], axis=-1) / tot_pass * 100.0
    e_45_60 = np.sum(P_welch[:, b_45_60], axis=-1) / tot_pass * 100.0
    fc_khz = np.sum(P_welch[:, m_pass] * freqs_khz[None, m_pass], axis=-1) / tot_pass

    # Fine 6-subband energy profile across 15-60 kHz (7.5 kHz resolution)
    fine_edges = [(15.0, 22.5), (22.5, 30.0), (30.0, 37.5), (37.5, 45.0), (45.0, 52.5), (52.5, 60.1)]
    fine_fracs = []
    for f0, f1 in fine_edges:
        mf = (freqs_khz >= f0) & (freqs_khz < f1)
        fine_fracs.append(np.sum(P_welch[:, mf], axis=-1) / tot_pass)

    # Within-passband high-to-low spectral slope (35-60 kHz vs. 15-30 kHz)
    e_hi_raw = np.sum(P_welch[:, b_35_60], axis=-1) + 1e-12
    e_lo_raw = np.sum(P_welch[:, b_15_30], axis=-1) + 1e-12
    spectral_slope_db = 10.0 * np.log10(e_hi_raw / e_lo_raw)

    # Ultrasonic passband retention (18-60 kHz resonant band vs. 5-18 kHz sub-resonant pipe vibration)
    e_18_60_raw = np.sum(P_welch[:, b_18_60], axis=-1) + 1e-12
    e_sub18_raw = np.sum(P_welch[:, b_sub18], axis=-1) + 1e-12
    passband_retention_db = 10.0 * np.log10(e_18_60_raw / e_sub18_raw)

    p_norm = P_welch[:, m_pass] / tot_pass[:, None]
    nbins_log = max(math.log(int(np.sum(m_pass))), 1e-6)
    sent = -np.sum(p_norm * np.log(p_norm + 1e-15), axis=-1) / nbins_log

    # Temporal spectral self-coherence across odd vs. even sub-windows in 15-60 kHz
    if n_sub >= 2:
        p_even = np.mean(P_sub[:, 0::2, :][:, :, m_pass], axis=1)
        p_odd = np.mean(P_sub[:, 1::2, :][:, :, m_pass], axis=1)
        temp_spec_coh = np.sum(p_even * p_odd, axis=-1) / (
            np.linalg.norm(p_even, axis=-1) * np.linalg.norm(p_odd, axis=-1) + 1e-12
        )
    else:
        temp_spec_coh = np.ones(N, dtype=np.float64)

    # Exact 24-dim pressure-blind single-channel physical vector
    feat_matrix = np.stack(
        [
            np.log10(rms + 1.0),
            np.log10(surviving_rms + 1.0),
            fc_khz / 60.0,
            e_15_30 / 100.0,
            e_30_45 / 100.0,
            e_45_60 / 100.0,
            fine_fracs[0],
            fine_fracs[1],
            fine_fracs[2],
            fine_fracs[3],
            fine_fracs[4],
            fine_fracs[5],
            spectral_slope_db / 12.0,
            passband_retention_db / 15.0,
            clip_pct / 100.0,
            dead_subwin_frac,
            np.minimum(subwin_rms_cv, 3.0) / 3.0,
            sent,
            temp_spec_coh,
            np.log10(kurt + 1.0),
            np.minimum(crest, 25.0) / 10.0,
            zcr,
            np.log10(slew_rms + 1.0),
            np.log10(p90_sub_rms + 1.0),
        ],
        axis=-1,
    ).astype(np.float32)

    records: list[Dict[str, Any]] = []
    for i in range(N):
        is_alive = bool(rms[i] >= AE_ALIVE_FLOOR_MV and dead_subwin_frac[i] < 0.45)
        records.append(
            {
                "ae_rms_mv": round(float(rms[i]), 2),
                "surviving_rms_mv": round(float(surviving_rms[i]), 2),
                "ae_fc_khz": round(float(fc_khz[i]), 2),
                "spectral_slope_db": round(float(spectral_slope_db[i]), 2),
                "passband_retention_db": round(float(passband_retention_db[i]), 2),
                "ae_clip_pct": round(float(clip_pct[i]), 2),
                "dead_subwin_frac": round(float(dead_subwin_frac[i]), 4),
                "subwin_rms_cv": round(float(subwin_rms_cv[i]), 4),
                "e_15_30_pct": round(float(e_15_30[i]), 2),
                "e_30_45_pct": round(float(e_30_45[i]), 2),
                "e_45_60_pct": round(float(e_45_60[i]), 2),
                "ae_spectral_entropy": round(float(sent[i]), 4),
                "temporal_spec_coherence": round(float(temp_spec_coh[i]), 4),
                "ae_kurtosis": round(float(kurt[i]), 2),
                "ae_crest_factor": round(float(crest[i]), 2),
                "ae_zcr": round(float(zcr[i]), 4),
                "ae_alive": is_alive,
            }
        )
    return feat_matrix, records


def extract_ae_canonical_single(
    x: np.ndarray,
    fs: float = AE_FS_DEFAULT,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Single-window wrapper around `extract_ae_canonical_batch` with bit-identical output."""
    arr = np.asarray(x, dtype=np.float32)
    w = arr[None, None, :] if arr.ndim == 1 else arr[None, 0:1, :]
    feats, recs = extract_ae_canonical_batch(w, fs=fs)
    return feats[0], recs[0]


def _spectral_gini(mag: np.ndarray) -> np.ndarray:
    s = np.sort(np.maximum(mag, 0.0), axis=-1)
    B = s.shape[-1]
    idx = np.arange(1, B + 1, dtype=np.float64)[None, :]
    tot = np.sum(s, axis=-1) + 1e-12
    return (2.0 * np.sum(idx * s, axis=-1) / (B * tot)) - (B + 1.0) / B


def extract_vib_canonical_batch(
    waves: np.ndarray,
    fs: float,
    rpm: Optional[np.ndarray] = None,
    bearing_geom: str = "PU_6203",
    n_ord_bins: int = 192,
) -> Tuple[np.ndarray, np.ndarray, list[Dict[str, Any]]]:
    """
    Speed/Order-Aligned Multi-Band Hilbert Envelope + Revolution-Lag Autocorrelation DSP:
      - Bandlimits mechanical accelerometer passband (<10.2 kHz for 64 kHz Paderborn Kistler sensor to strip
        16 kHz PMSM inverter PWM switching spikes; <5.6 kHz for 12 kHz CWRU)
      - Computes gain-normalized log-frequency PSD + 3 multi-scale structural resonance Hilbert envelopes
        resampled onto exact Shaft-Order Grid
    """
    assert waves.ndim == 3, f"Expected [N, C, L], got {waves.shape}"
    N, C, L = waves.shape
    x = np.where(np.isfinite(waves.astype(np.float64)), waves.astype(np.float64), 0.0)
    xz = x - np.mean(x, axis=-1, keepdims=True)

    rpm_arr = (
        np.full(N, 1500.0, dtype=np.float64)
        if rpm is None
        else np.where(np.asarray(rpm, dtype=np.float64) > 10.0, np.asarray(rpm, dtype=np.float64), 1500.0)
    )
    fr_arr = rpm_arr / 60.0
    df = fs / L
    freqs = np.fft.rfftfreq(L, d=1.0 / fs)
    af_full = np.abs(np.fft.fftfreq(L, d=1.0 / fs))
    win = np.hanning(L)[None, :]
    hm = np.zeros(L, dtype=np.float64)
    hm[0] = 1.0
    hm[1 : L // 2] = 2.0
    if L % 2 == 0:
        hm[L // 2] = 1.0

    orders = BEARING_ORDERS.get(bearing_geom, BEARING_ORDERS["PU_6203"])
    bpfo, bpfi, bsf = orders["bpfo"], orders["bpfi"], orders["bsf"]

    is_high_fs = fs >= 30000.0
    if is_high_fs:
        mech_mask = ((af_full >= 40.0) & (af_full <= 10200.0)).astype(np.float64)
        x_mech = np.fft.ifft(np.fft.fft(xz, axis=-1) * mech_mask[None, None, :], axis=-1).real
        rms = np.sqrt(np.mean(x_mech ** 2, axis=-1)) + 1e-7
        xn = x_mech / rms[:, :, None]
        bands = [(450.0, 1800.0), (1500.0, 4200.0), (3800.0, 8800.0)]
        ord_grid = np.linspace(0.50, 28.50, n_ord_bins, dtype=np.float64)
        lag_grid = np.linspace(0.14, 1.36, n_ord_bins, dtype=np.float64)
    else:
        rms = np.sqrt(np.mean(xz ** 2, axis=-1)) + 1e-7
        xn = xz / rms[:, :, None]
        bands = [(350.0, 1600.0), (1600.0, 3600.0), (3200.0, 5600.0)]
        ord_grid = np.linspace(0.25, 16.25, n_ord_bins, dtype=np.float64)
        lag_grid = None

    kurt = np.mean(xn ** 4, axis=-1)
    crest = np.max(np.abs(xn), axis=-1)
    de_fe_ratio_db = 20.0 * np.log10((rms[:, 0] + 1e-6) / (rms[:, 1] + 1e-6)) if C > 1 else np.zeros(N, dtype=np.float64)

    out_channels: List[np.ndarray] = []
    phys_list: List[np.ndarray] = []
    env_gini_ch0 = np.zeros(N, dtype=np.float64)
    hf_rms_ch0 = np.zeros(N, dtype=np.float64)

    def _ord_at(o_val: float) -> int:
        return int(np.argmin(np.abs(ord_grid - o_val)))

    if is_high_fs:
        Fc = np.fft.fft(xn[:, 0, :], axis=-1)
        def _lag_at(r_val: float) -> int:
            return int(np.argmin(np.abs(lag_grid - r_val)))

        for b_idx, (f_lo, f_hi) in enumerate(bands):
            bm = ((af_full >= f_lo) & (af_full <= f_hi)).astype(np.float64)
            if b_idx == 2:
                bp_sig = np.fft.ifft(Fc * bm[None, :], axis=-1).real
                hf_rms_ch0 = np.sqrt(np.mean((bp_sig * rms[:, 0:1]) ** 2, axis=-1))
            env = np.abs(np.fft.ifft(Fc * (bm * hm)[None, :], axis=-1))
            ez = env - np.mean(env, axis=-1, keepdims=True)
            en = ez / (np.std(ez, axis=-1, keepdims=True) + 1e-8)

            Fe2 = np.fft.rfft(en, n=2 * L, axis=-1)
            ac = np.fft.irfft(np.abs(Fe2) ** 2, n=2 * L, axis=-1)[:, :L] / np.maximum(L - np.arange(L, dtype=np.float64), 1.0)[None, :]
            E = np.abs(np.fft.rfft(en * win, axis=-1))
            if b_idx == 1:
                env_gini_ch0 = _spectral_gini(E[:, (freqs >= 10.0) & (freqs <= 1000.0)])

            ac_r = np.zeros((N, n_ord_bins), dtype=np.float32)
            ospec = np.zeros((N, n_ord_bins), dtype=np.float32)
            rpm_round = np.round(rpm_arr, 1)
            for ru in np.unique(rpm_round):
                rm = rpm_round == ru
                tr_u = fs / (float(ru) / 60.0)
                fr_u = float(ru) / 60.0
                centers = np.round(lag_grid * tr_u).astype(int)
                tols = np.maximum(4, np.round(0.015 * centers).astype(int))
                ac_sub = ac[rm]
                cols_pk, cols_bg = [], []
                for b in range(n_ord_bins):
                    ci, tl = int(centers[b]), int(tols[b])
                    cols_pk.append(np.max(ac_sub[:, max(2, ci - tl) : min(L - 2, ci + tl + 1)], axis=-1))
                    cols_bg.append(np.median(ac_sub[:, max(2, ci - 3 * tl) : min(L - 2, ci + 3 * tl + 1)], axis=-1))
                ac_r[rm] = (np.stack(cols_pk, axis=-1) - np.stack(cols_bg, axis=-1)).astype(np.float32)

                idx_f = (ord_grid * fr_u) / df
                i0 = np.clip(np.floor(idx_f).astype(int), 1, E.shape[1] - 2)
                frac = (idx_f - i0)[None, :]
                E_sub = E[rm]
                vi = (1.0 - frac) * E_sub[:, i0] + frac * E_sub[:, i0 + 1]
                ospec[rm] = np.log1p(vi / (np.median(vi, axis=-1, keepdims=True) + 1e-8)).astype(np.float32)

            out_channels.append(ac_r)
            out_channels.append(ospec)

            po = np.mean([ac_r[:, _lag_at(k / bpfo)] for k in (1, 2, 3, 4)], axis=0)
            pi = np.mean([ac_r[:, _lag_at(k / bpfi)] for k in (1, 2, 3, 4, 5, 6)], axis=0)
            pb = np.mean([ac_r[:, _lag_at(k / bsf)] for k in (1, 2)], axis=0)
            ps = ac_r[:, _lag_at(1.000)]
            phys_list.extend([po, pi, pb, ps, po - pi, pi - po, (po + pi) - 0.3 * ps])

        bpfo_snr = np.maximum(0.0, np.max(np.stack([phys_list[0], phys_list[7], phys_list[14]], axis=-1), axis=-1)) * 20.0 + 1.0
        bpfi_snr = np.maximum(0.0, np.max(np.stack([phys_list[1], phys_list[8], phys_list[15]], axis=-1), axis=-1)) * 20.0 + 1.0
        bsf_snr = np.maximum(0.0, np.max(np.stack([phys_list[2], phys_list[9], phys_list[16]], axis=-1), axis=-1)) * 20.0 + 1.0
        shaft_snr = np.maximum(0.0, np.max(np.stack([phys_list[3], phys_list[10], phys_list[17]], axis=-1), axis=-1)) * 20.0 + 1.0
        f2s_ratio = np.maximum(bpfo_snr, bpfi_snr) / (shaft_snr + 0.5)
        phys_list.extend([env_gini_ch0, np.log1p(f2s_ratio), rpm_arr / 2000.0])

    else:
        for ch in range(C):
            Fc = np.fft.fft(xn[:, ch, :], axis=-1)
            P = np.abs(np.fft.rfft(xn[:, ch, :] * win, axis=-1)) ** 2
            lfreqs = np.exp(np.linspace(math.log(15.0), math.log(max(fs * 0.46, 100.0)), n_ord_bins))
            idx_p = lfreqs / df
            p0 = np.clip(np.floor(idx_p).astype(int), 1, P.shape[1] - 2)
            pf = (idx_p - p0)[None, :]
            lp = np.log1p((1.0 - pf) * P[:, p0] + pf * P[:, p0 + 1])
            lp = (lp - np.mean(lp, axis=-1, keepdims=True)) / (np.std(lp, axis=-1, keepdims=True) + 1e-6)
            out_channels.append(lp.astype(np.float32))

            ch_bo, ch_bi, ch_bb, ch_bs = [], [], [], []
            for b_idx, (f_lo, f_hi) in enumerate(bands):
                bm = ((af_full >= f_lo) & (af_full <= f_hi)).astype(np.float64)
                if ch == 0 and b_idx == 2:
                    bp_sig = np.fft.ifft(Fc * bm[None, :], axis=-1).real
                    hf_rms_ch0 = np.sqrt(np.mean((bp_sig * rms[:, 0:1]) ** 2, axis=-1))
                env = np.abs(np.fft.ifft(Fc * (bm * hm)[None, :], axis=-1))
                ez = env - np.mean(env, axis=-1, keepdims=True)
                E = np.abs(np.fft.rfft(ez * win, axis=-1))
                if ch == 0 and b_idx == 1:
                    env_gini_ch0 = _spectral_gini(E[:, (freqs >= 10.0) & (freqs <= 500.0)])

                ospec = np.zeros((N, n_ord_bins), dtype=np.float32)
                idx_f = (ord_grid[None, :] * fr_arr[:, None]) / df
                i0 = np.clip(np.floor(idx_f).astype(int), 1, E.shape[1] - 2)
                frac = idx_f - i0
                row_idx = np.arange(N)[:, None]
                vi = (1.0 - frac) * E[row_idx, i0] + frac * E[row_idx, i0 + 1]
                med_vi = np.median(vi, axis=-1, keepdims=True) + 1e-8
                ospec = np.log1p(np.maximum(vi / med_vi, 0.0)).astype(np.float32)
                out_channels.append(ospec)

                bo = np.mean([ospec[:, _ord_at(k * bpfo)] for k in (1, 2, 3)], axis=0)
                bi = np.mean([ospec[:, _ord_at(k * bpfi)] for k in (1, 2)], axis=0)
                bb = np.mean([ospec[:, _ord_at(k * bsf)] for k in (1, 2)], axis=0)
                bs = np.mean([ospec[:, _ord_at(k * 1.0)] for k in (1, 2)], axis=0)
                ch_bo.append(bo)
                ch_bi.append(bi)
                ch_bb.append(bb)
                ch_bs.append(bs)

            phys_list.extend([
                np.max(np.stack(ch_bo, axis=-1), axis=-1),
                np.max(np.stack(ch_bi, axis=-1), axis=-1),
                np.max(np.stack(ch_bb, axis=-1), axis=-1),
                np.max(np.stack(ch_bs, axis=-1), axis=-1),
                ch_bo[1] - ch_bi[1],
                ch_bo[2] - ch_bi[2],
                np.log10(rms[:, ch] + 1e-5),
                np.log10(np.maximum(kurt[:, ch], 1.0)),
                crest[:, ch] / 10.0,
            ])

        if C == 1:
            phys_list.extend([np.zeros(N) for _ in range(9)])
        bpfo_snr = np.exp(np.maximum(phys_list[0], phys_list[9]))
        bpfi_snr = np.exp(np.maximum(phys_list[1], phys_list[10]))
        bsf_snr = np.exp(np.maximum(phys_list[2], phys_list[11]))
        shaft_snr = np.exp(np.maximum(phys_list[3], phys_list[12]))
        f2s_ratio = np.maximum(bpfo_snr, bpfi_snr) / (shaft_snr + 0.25)
        phys_list.extend([
            de_fe_ratio_db / 20.0,
            (phys_list[0] - phys_list[9]),
            (phys_list[1] - phys_list[10]),
            env_gini_ch0,
            np.log1p(f2s_ratio),
            rpm_arr / 2000.0,
        ])

    spec_repr = np.stack(out_channels, axis=1).astype(np.float32)
    phys_vec = np.stack(phys_list[:24], axis=-1).astype(np.float32)

    z_frac = np.mean(np.abs(x[:, 0, :]) < 1e-6, axis=-1)
    records: list[Dict[str, Any]] = []
    for i in range(N):
        r0 = float(rms[i, 0])
        r1 = float(rms[i, 1]) if C > 1 else r0
        records.append(
            {
                "hf_band_rms": round(float(hf_rms_ch0[i]), 5),
                "env_gini_sparsity": round(float(env_gini_ch0[i]), 4),
                "fault_to_shaft_ratio": round(float(f2s_ratio[i]), 4),
                "bpfo_comb_snr": round(float(bpfo_snr[i]), 3),
                "bpfi_comb_snr": round(float(bpfi_snr[i]), 3),
                "bsf_comb_snr": round(float(bsf_snr[i]), 3),
                "shaft_order_snr": round(float(shaft_snr[i]), 3),
                "rms_ch0": round(r0, 5),
                "rms_ch1": round(r1, 5),
                "zero_sample_frac": round(float(z_frac[i]), 4),
                "kurtosis": round(float(kurt[i, 0]), 2),
                "crest_factor": round(float(crest[i, 0]), 2),
                "ch_ratio_db": round(float(de_fe_ratio_db[i]), 2),
                "rpm": round(float(rpm_arr[i]), 1),
            }
        )
    return spec_repr, phys_vec, records
