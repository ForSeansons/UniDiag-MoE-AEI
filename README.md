# UniDiag-MoE

Official PyTorch implementation for the *Advanced Engineering Informatics* paper:

> **Physics-Guided Multimodal Reasoning for Compositional Zero-Shot Fault Diagnosis and Anomaly Attribution in Power Equipment**

## Overview

`UniDiag-MoE` is a physics-guided multimodal reasoning framework built on a single sparse Mixture-of-Experts language model (`Qwen/Qwen3-30B-A3B`) for unified mechanical fault diagnosis, five-way operational anomaly attribution (`A0`–`A4`), and specification-guided zero-shot compound defect recognition across industrial steam traps and rotating auxiliary bearings.

The framework comprises three coupled stages:

1. **Modality-Specific Calibrated Signal Frontends**: A calibrated single-channel ultrasonic acoustic emission (AE) frontend for resonant waveguide sensing and an order-envelope demodulation frontend for variable-speed bearing vibration, sharing a deterministic pure-NumPy DSP operator (`src/canonical_dsp.py`) that extracts within-passband spectral slope ($S_{\text{HF/LF}}$), ultrasonic passband energy retention ($R_{\text{pass}}$), sub-window survival statistics, ADC rail-clipping fraction, and shaft-order envelope harmonics without leaking operating-pressure labels or pre-classified integrity flags.
2. **Structured Physical Evidence & Novelty-Modulated Continuous Signal Tokens**: Pairs observable-only Unified Diagnostic Evidence Packets (`UDEP`) and an explicit engineering defect specification catalog with `M = 12` scenario-subspace continuous signal tokens, governed upstream by a deterministic reliability gate (`ID-Lock`).
3. **Physics-Guided Group Relative Policy Optimization (`Phys-GRPO`) & Risk-Balanced Expert Slicing (`AttrRisk-Prune`)**: Resolves the optimization conflict between continuous signal embeddings and zero-shot compositional reasoning via specification-consistent compositional rollouts, deterministic numerical/physical verification, and non-regression anchoring, while physically slicing inactive experts (`K* = 96/128` at `43.49 GiB`, `-23.7%` BF16 memory; `K = 80/128` at `36.74 GiB`, `-35.5%` BF16 memory) into standalone HuggingFace checkpoints.

## Repository Structure

```text
.
├── LICENSE
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   ├── powertrap6_splits.json               # Anonymized recording-disjoint valve split & 3-fold rotational holdout manifest
│   ├── cwru19_meta.json                     # Official CWRU-19 `.mat` file list, RPMs & cross-load split metadata
│   └── paderborn17_folds.json               # Official Paderborn-17 bearing codes & 5-fold entity-disjoint splits
├── scripts/
│   └── run_experiments.sh                   # End-to-end multi-seed experiment & evaluation launcher
├── src/
│   ├── canonical_dsp.py                     # Pure-NumPy single-channel ultrasonic AE & shaft-order vibration DSP
│   ├── dl_baselines_and_frontends.py        # Calibrated AE / bearing frontends & 11 deep learning waveform baselines
│   ├── udep_and_verifier.py                 # Observable-only UDEP schema, 180-dim feature assembly, ID-Lock & verifier
│   ├── build_benchmarks.py                  # Public CWRU/Paderborn `.mat` builder & synthetic smoke-test generator
│   ├── run_stage1_and_udep.py               # 3-seed frontend training, tabular baselines & UDEP corpus export
│   ├── export_rotational_holdout_corpora.py # 3-fold rotational dual-orifice holdout corpus exporter (S3, S4, S5)
│   ├── eval_dl6_on_eattr_test.py            # 6 deep learning baselines + Shared-Raw-MoE on unified test suite
│   ├── train_unidiag_moe.py                 # Subspace signal tokens, SFT, Phys-GRPO, LLM baselines & AttrRisk-Prune
│   ├── evaluate_compositional_controls.py   # Non-LLM compositional, open-set, passband-cutoff & equal-proxy controls
│   ├── statistical_tests.py                 # Paired McNemar & 122-recording / 67-unit cluster bootstrap tests
│   ├── aggregate_results.py                 # Multi-seed Mean ± SD table & significance aggregator
│   └── metrics_np.py                        # Pure-NumPy macro classification & tie-aware ROC-AUC metrics
└── tests/
    └── test_audit_fixes.py                  # Automated leakage, split-disjointness, DSP, verifier & end-to-end tests
```

## Installation

```bash
pip install -r requirements.txt
```

## Dataset Access & Confidentiality Policy

### 1. Proprietary Steam-Trap Acoustic Emission Dataset (Strictly Confidential)

The pressurized steam-trap ultrasonic acoustic emission dataset was collected on a dedicated industrial steam test loop under strict project confidentiality agreements. **The raw waveforms, internal recording logs, and derived proprietary feature corpora are strictly confidential and cannot be publicly shared or redistributed.** Only anonymized split identifiers (`ST_S0_rec01`–`ST_S5_rec16`, `ST_OOD_rec01`–`ST_OOD_rec03` in `data/powertrap6_splits.json`) and the complete signal-processing, training, verification, and pruning source code are released so that every algorithmic mechanism and split protocol is fully auditable.

To allow external researchers and reviewers to execute and verify **100% of the pipeline scripts end-to-end without confidential data**, `src/build_benchmarks.py` includes a purely synthetic fixture generator (`--target synthetic-smoke`; see [Quick End-to-End Verification](#quick-end-to-end-verification-no-confidential-data-required) below).

### 2. Public Rolling-Bearing Benchmarks (Official Open Access)

Both rolling-bearing benchmarks are publicly available directly from their official open repositories:

1. **Case Western Reserve University (CWRU) Bearing Dataset (`CWRU-19`, 76 files)**:
   - **Official Access**: Case Western Reserve University Bearing Data Center — https://engineering.case.edu/bearingdatacenter/download-data-file
   - **Files Used**: Exact 76 official `.mat` recordings listed in `data/cwru19_meta.json` (`97.mat`–`100.mat` from 48 kHz Normal Baseline; `105.mat`–`237.mat` from 12 kHz Drive-End Fault Data; `270.mat`–`318.mat` from 12 kHz Fan-End Fault Data across `0, 1, 2, 3 hp`).
   - **Automated Download & Build**:
     ```bash
     python3 src/build_benchmarks.py \
       --target cwru \
       --cwru-raw-dir ./data/cwru_raw \
       --download-cwru \
       --data-dir ./data
     ```
     *(Alternatively, download the `.mat` files manually from the official portal above into `./data/cwru_raw/` and omit `--download-cwru`.)*

2. **Paderborn University (PU) Bearing Dataset (`Paderborn-17`, 17 real-bearing units)**:
   - **Official Access**: Paderborn University Chair of Design and Drive Technology (KAt) Bearing DataCenter — https://mb.uni-paderborn.de/en/kat/main-research/datacenter/bearing-datacenter (also archived on Zenodo at https://doi.org/10.5281/zenodo.15845309).
   - **Bearings & Operating Settings Used**: The 17 healthy and real accelerated-lifetime-damaged bearing archives defined in `data/paderborn17_folds.json` (`K001`–`K006` healthy; `KA04, KA15, KA16, KA22, KA30` outer-race fatigue/plastic-deformation damage; `KI04, KI14, KI16, KI17, KI18, KI21` inner-race fatigue pitting) across the four standard operating settings (`N15_M07_F10`, `N09_M07_F10`, `N15_M01_F10`, `N15_M07_F04`).
   - **Extraction & Build**: Extract each official bearing archive so `.mat` recordings reside under `./data/paderborn_raw/<BEARING_CODE>/*.mat` (e.g., `./data/paderborn_raw/KA04/N15_M07_F10_KA04_1.mat`), then run:
     ```bash
     python3 src/build_benchmarks.py \
       --target paderborn \
       --paderborn-raw-dir ./data/paderborn_raw \
       --data-dir ./data
     ```

## Quick End-to-End Verification (No Confidential Data Required)

External users can verify the complete unit test suite and run an end-to-end smoke test of Stage-1 frontends, UDEP export, compositional controls, and statistical cluster-bootstrap tests on non-confidential synthetic fixtures:

```bash
# 1. Run all unit, zero-leakage, DSP, verifier, and architecture tests
python3 tests/test_audit_fixes.py

# 2. Generate non-confidential synthetic waveform fixtures and execute Stage-1 + controls
python3 src/build_benchmarks.py --target synthetic-smoke --smoke-dir ./outputs/smoke_fixtures
python3 src/run_stage1_and_udep.py \
  --powertrap-raw-dir ./outputs/smoke_fixtures/synthetic_steamtrap_raw \
  --bench-data-dir ./outputs/smoke_fixtures/bench_data \
  --out-dir ./outputs/smoke_run \
  --smoke-test
python3 src/evaluate_compositional_controls.py \
  --corpus-dir ./outputs/smoke_run/udep_corpus \
  --out-file ./outputs/smoke_run/compositional_controls.json
```

## Reproducing Full Experiments

For authorized internal runs with local waveform directories mounted (and `Qwen/Qwen3-30B-A3B` on an 80 GB GPU):

```bash
# 1. Train 3-seed calibrated signal frontends, tabular baselines & export UDEP corpus
bash scripts/run_experiments.sh stage1

# 2. Train 3-seed UniDiag-MoE (SFT + Phys-GRPO), catalog permutation & AttrRisk-Prune
bash scripts/run_experiments.sh main_3seed

# 3. Run 3-seed mechanism ablations, 3-fold rotational compound holdouts & LLM baselines
bash scripts/run_experiments.sh ablations_3seed
bash scripts/run_experiments.sh rotational_3seed
bash scripts/run_experiments.sh llm_baselines_3seed

# 4. Run non-LLM compositional controls & paired physical-cluster bootstrap significance tests
bash scripts/run_experiments.sh controls_and_stats
```

## Key Benchmark Summary (`N_test = 1,171`, 3-Seed `Mean ± SD`)

| Method | Steam Trap F1 (%) | CWRU F1 (%) | Paderborn F1 (%) | Balanced F1 (%) | Unified Acc (%) | 5-Way Attr Acc / F1 (%) | Unseen $S_5$ Rec (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Best 1D CNN (`CNN-BiGRU-SKAM`) | `40.04 ± 0.65` | `64.05 ± 1.62` | `60.50 ± 3.54` | `54.86 ± 0.81` | `55.17 ± 0.60` | — | `0.00` |
| `180`-dim `Dual-Head MLP` (closed-set) | `68.25 ± 0.12` | `83.31 ± 4.26` | `84.31 ± 2.89` | `78.62 ± 0.70` | `75.35 ± 0.78` | `69.10 / 54.08` | `0.00` |
| `Multi-Label Attribute MLP` (+ catalog) | `68.02 ± 0.71` | `83.31 ± 4.26` | `84.31 ± 2.89` | `78.55 ± 0.98` | `75.44 ± 0.91` | `71.50 / 53.94` | `1.33 ± 1.44` |
| `Zero-Shot Qwen3-30B-A3B` (+ catalog) | `41.16` | `78.66` | `53.89` | `57.90` | `45.09` | `42.19 / 28.87` | `14.67` |
| `FD-LLM` / `VOC-LLM` / `MoE-LLM` (best) | `51.14 ± 0.70` | `27.86 ± 1.54` | `75.59 ± 3.02` | `51.53 ± 1.39` | `56.65 ± 1.41` | `71.11 / 54.94` | `0.00` |
| `Text-Only Evidence + Phys-GRPO` | `71.76 ± 4.37` | `78.51 ± 0.56` | `75.61 ± 1.25` | `75.29 ± 1.12` | `80.19 ± 2.80` | `88.78 / 83.90` | `51.55 ± 23.78` |
| `Signal Tokens + Observed SFT` | `70.62 ± 4.66` | `85.46 ± 0.88` | `77.53 ± 5.33` | `77.87 ± 2.31` | `77.08 ± 2.13` | `78.65 / 63.64` | `13.78 ± 17.18` |
| `Signal Tokens + Equal-Pool Proxy-SFT` | `82.03 ± 1.62` | `84.61 ± 1.53` | `80.82 ± 3.82` | `82.49 ± 2.26` | `85.31 ± 1.26` | `89.01 / 83.22` | `98.22 ± 2.51` |
| **`UniDiag-MoE (Signal Tokens + Phys-GRPO)`** | **`84.04 ± 0.39`** | **`86.87 ± 0.58`** | **`82.76 ± 1.25`** | **`84.56 ± 0.64`** | **`87.08 ± 0.40`** | **`88.59 / 83.05`** | **`98.00 ± 0.55`** |

## Citation

```bibtex
@article{ouyang2026unidiag,
  title   = {Physics-Guided Multimodal Reasoning for Compositional Zero-Shot Fault Diagnosis and Anomaly Attribution in Power Equipment},
  author  = {Ouyang, Lingfeng and He, Rui and Hou, Jianjun and Ouyang, Lingtao and Zhong, Qiangang and Li, Wei},
  journal = {Advanced Engineering Informatics},
  year    = {2026}
}
```

## License

Released under the [MIT License](LICENSE).
