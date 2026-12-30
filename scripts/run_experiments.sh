#!/usr/bin/env bash
# ==============================================================================
# UniDiag-MoE End-to-End Reproducible Experiment Suite (scripts/run_experiments.sh)
# ==============================================================================
# Usage:
#   POWERTRAP_RAW_DIR=/path/to/powertrap_raw \
#   BENCH_DATA_DIR=./data \
#   MOE_MODEL_DIR=Qwen/Qwen3-30B-A3B \
#   bash scripts/run_experiments.sh [smoke_test|stage1|main_3seed|ablations_3seed|rotational_3seed|llm_baselines_3seed|controls_and_stats]
# ==============================================================================

set -euo pipefail

ROLE="${1:-main_3seed}"
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
SRC_DIR="${ROOT_DIR}/src"
RAW_PT_DIR="${POWERTRAP_RAW_DIR:-${ROOT_DIR}/data/powertrap_raw}"
BENCH_DATA_DIR="${BENCH_DATA_DIR:-${ROOT_DIR}/data}"
MOE_MODEL_DIR="${MOE_MODEL_DIR:-Qwen/Qwen3-30B-A3B}"
OUT_DIR="${OUT_DIR:-${ROOT_DIR}/outputs}"
CORPUS_DIR="${OUT_DIR}/udep_corpus"

mkdir -p "${OUT_DIR}/logs" "${OUT_DIR}/moe_results" "${CORPUS_DIR}"

echo "=============================================================================="
echo " UniDiag-MoE Experimental Suite | ROLE=${ROLE}"
echo " Backbone: ${MOE_MODEL_DIR} | Output: ${OUT_DIR}"
echo "=============================================================================="

ensure_udep_corpus() {
  if [ ! -f "${CORPUS_DIR}/test_udep.jsonl" ]; then
    echo "[Stage-1 Fast Corpus] Exporting deterministic UDEP corpus to ${CORPUS_DIR}..."
    python3 "${SRC_DIR}/run_stage1_and_udep.py" \
      --powertrap-raw-dir "${RAW_PT_DIR}" \
      --bench-data-dir "${BENCH_DATA_DIR}" \
      --out-dir "${OUT_DIR}" \
      --epochs-pt 24 --epochs-cwru 28 --epochs-pu 22 \
      --max-wins-per-uid 80 --fast-corpus-only
  fi
}

if [ "${ROLE}" = "smoke_test" ]; then
  echo "[1/4] Running unit, zero-leakage, DSP, verifier & architecture test suite..."
  python3 "${ROOT_DIR}/tests/test_audit_fixes.py"

  echo "[2/4] Building non-confidential synthetic waveform smoke-test fixtures..."
  SMOKE_DIR="${OUT_DIR}/smoke_fixtures"
  python3 "${SRC_DIR}/build_benchmarks.py" --target synthetic-smoke --smoke-dir "${SMOKE_DIR}"

  echo "[3/4] Running Stage-1 calibrated frontends & UDEP corpus export on synthetic smoke fixtures..."
  python3 "${SRC_DIR}/run_stage1_and_udep.py" \
    --powertrap-raw-dir "${SMOKE_DIR}/synthetic_steamtrap_raw" \
    --bench-data-dir "${SMOKE_DIR}/bench_data" \
    --out-dir "${OUT_DIR}/smoke_run" \
    --smoke-test

  echo "[4/4] Running non-LLM compositional & equal-proxy controls on exported smoke corpus..."
  python3 "${SRC_DIR}/evaluate_compositional_controls.py" \
    --corpus-dir "${OUT_DIR}/smoke_run/udep_corpus" \
    --out-file "${OUT_DIR}/smoke_run/compositional_controls.json"

elif [ "${ROLE}" = "stage1" ]; then
  echo "[1/2] Training 3-seed calibrated signal frontends, tabular baselines & exporting UDEP corpus..."
  python3 "${SRC_DIR}/run_stage1_and_udep.py" \
    --powertrap-raw-dir "${RAW_PT_DIR}" \
    --bench-data-dir "${BENCH_DATA_DIR}" \
    --out-dir "${OUT_DIR}" \
    --epochs-pt 24 --epochs-cwru 28 --epochs-pu 22 \
    --max-wins-per-uid 80

  echo "[2/2] Evaluating 6 deep learning baselines + Shared-Raw-MoE on unified 1,171-packet single-channel suite..."
  python3 "${SRC_DIR}/eval_dl6_on_eattr_test.py" \
    --powertrap-raw-dir "${RAW_PT_DIR}" \
    --bench-data-dir "${BENCH_DATA_DIR}" \
    --test-corpus "${CORPUS_DIR}/test_udep.jsonl" \
    --out-file "${OUT_DIR}/dl6_eattr_3seed.json"

elif [ "${ROLE}" = "main_3seed" ]; then
  ensure_udep_corpus
  echo "[UniDiag-MoE] Running 3-seed SFT + Phys-GRPO, catalog-permutation check & physical expert slicing..."
  for SD in 42 102 202; do
    EXTRA_FLAGS="--run-prune-sweep --eval-permuted-catalog"
    if [ "${SD}" = "42" ]; then
      EXTRA_FLAGS="${EXTRA_FLAGS} --eval-bench-suites --run-cold-reload --save-pruned-dir ${OUT_DIR}/pruned_qwen3_k96_s42"
    fi
    python3 -u "${SRC_DIR}/train_unidiag_moe.py" \
      --moe-model-path "${MOE_MODEL_DIR}" \
      --corpus-dir "${CORPUS_DIR}" \
      --out-file "${OUT_DIR}/moe_results/unidiag_grpo_s${SD}.json" \
      --mode unidiag_grpo \
      --warmup-epochs 1 --sft-epochs 2 --grpo-steps 24 \
      --seed "${SD}" ${EXTRA_FLAGS}
  done

  python3 -u "${SRC_DIR}/train_unidiag_moe.py" \
    --moe-model-path "${MOE_MODEL_DIR}" \
    --corpus-dir "${CORPUS_DIR}" \
    --out-file "${OUT_DIR}/moe_results/zero_shot_qwen3_moe.json" \
    --mode zero_shot_udep \
    --warmup-epochs 0 --sft-epochs 0 --grpo-steps 0 --seed 42

elif [ "${ROLE}" = "ablations_3seed" ]; then
  ensure_udep_corpus
  echo "[Ablations] Running 3-seed representation, proxy-SFT & Phys-GRPO mechanism ablations..."
  for SD in 42 102 202; do
    python3 -u "${SRC_DIR}/train_unidiag_moe.py" \
      --moe-model-path "${MOE_MODEL_DIR}" --corpus-dir "${CORPUS_DIR}" \
      --out-file "${OUT_DIR}/moe_results/unidiag_sft_s${SD}.json" \
      --mode unidiag_sft --warmup-epochs 1 --sft-epochs 2 --grpo-steps 0 --seed "${SD}"

    python3 -u "${SRC_DIR}/train_unidiag_moe.py" \
      --moe-model-path "${MOE_MODEL_DIR}" --corpus-dir "${CORPUS_DIR}" \
      --out-file "${OUT_DIR}/moe_results/unidiag_text_only_sft_s${SD}.json" \
      --mode unidiag_text_only_sft --warmup-epochs 0 --sft-epochs 2 --grpo-steps 0 --seed "${SD}"

    python3 -u "${SRC_DIR}/train_unidiag_moe.py" \
      --moe-model-path "${MOE_MODEL_DIR}" --corpus-dir "${CORPUS_DIR}" \
      --out-file "${OUT_DIR}/moe_results/unidiag_text_only_grpo_s${SD}.json" \
      --mode unidiag_text_only_grpo --warmup-epochs 0 --sft-epochs 2 --grpo-steps 24 --seed "${SD}"

    python3 -u "${SRC_DIR}/train_unidiag_moe.py" \
      --moe-model-path "${MOE_MODEL_DIR}" --corpus-dir "${CORPUS_DIR}" \
      --out-file "${OUT_DIR}/moe_results/unidiag_proxy_sft_gate_s${SD}.json" \
      --mode unidiag_proxy_sft_gate --warmup-epochs 1 --sft-epochs 2 --grpo-steps 0 --seed "${SD}"

    python3 -u "${SRC_DIR}/train_unidiag_moe.py" \
      --moe-model-path "${MOE_MODEL_DIR}" --corpus-dir "${CORPUS_DIR}" \
      --out-file "${OUT_DIR}/moe_results/unidiag_vanilla_grpo_s${SD}.json" \
      --mode unidiag_vanilla_grpo --warmup-epochs 1 --sft-epochs 2 --grpo-steps 24 --seed "${SD}"

    python3 -u "${SRC_DIR}/train_unidiag_moe.py" \
      --moe-model-path "${MOE_MODEL_DIR}" --corpus-dir "${CORPUS_DIR}" \
      --out-file "${OUT_DIR}/moe_results/unidiag_grpo_nononreg_s${SD}.json" \
      --mode unidiag_grpo_nononreg --warmup-epochs 1 --sft-epochs 2 --grpo-steps 24 --seed "${SD}"

    python3 -u "${SRC_DIR}/train_unidiag_moe.py" \
      --moe-model-path "${MOE_MODEL_DIR}" --corpus-dir "${CORPUS_DIR}" \
      --out-file "${OUT_DIR}/moe_results/unidiag_phys_grpo_nogate_s${SD}.json" \
      --mode unidiag_phys_grpo_nogate --warmup-epochs 1 --sft-epochs 2 --grpo-steps 24 --seed "${SD}"
  done

elif [ "${ROLE}" = "rotational_3seed" ]; then
  ensure_udep_corpus
  echo "[Rotational Holdouts] Exporting S3 (2x0.6 mm) and S4 (2x0.8 mm) zero-shot single-channel corpora & running 3-seed evaluation..."
  python3 "${SRC_DIR}/export_rotational_holdout_corpora.py" \
    --powertrap-raw-dir "${RAW_PT_DIR}" \
    --bench-data-dir "${BENCH_DATA_DIR}" \
    --base-corpus-dir "${CORPUS_DIR}" \
    --out-root "${OUT_DIR}/rot_corpora"
  for SD in 42 102 202; do
    python3 -u "${SRC_DIR}/train_unidiag_moe.py" \
      --moe-model-path "${MOE_MODEL_DIR}" \
      --corpus-dir "${OUT_DIR}/rot_corpora/Holdout_S3_Dual_06_06" \
      --out-file "${OUT_DIR}/moe_results/rot_holdout_S3_s${SD}.json" \
      --mode unidiag_grpo --warmup-epochs 1 --sft-epochs 2 --grpo-steps 24 --seed "${SD}"
    python3 -u "${SRC_DIR}/train_unidiag_moe.py" \
      --moe-model-path "${MOE_MODEL_DIR}" \
      --corpus-dir "${OUT_DIR}/rot_corpora/Holdout_S4_Dual_08_08" \
      --out-file "${OUT_DIR}/moe_results/rot_holdout_S4_s${SD}.json" \
      --mode unidiag_grpo --warmup-epochs 1 --sft-epochs 2 --grpo-steps 24 --seed "${SD}"
  done

elif [ "${ROLE}" = "llm_baselines_3seed" ]; then
  ensure_udep_corpus
  echo "[LLM Baselines] Running 3-seed FD-LLM, VOC-LLM, and MoE-LLM baselines on Qwen3-30B-A3B..."
  for MODE in fd_llm voc_llm moe_llm; do
    for SD in 42 102 202; do
      python3 -u "${SRC_DIR}/train_unidiag_moe.py" \
        --moe-model-path "${MOE_MODEL_DIR}" --corpus-dir "${CORPUS_DIR}" \
        --out-file "${OUT_DIR}/moe_results/${MODE}_s${SD}.json" \
        --mode "${MODE}" --warmup-epochs 4 --sft-epochs 3 --grpo-steps 0 --seed "${SD}"
    done
  done

elif [ "${ROLE}" = "controls_and_stats" ]; then
  ensure_udep_corpus
  echo "[1/2] Evaluating compositional zero-shot & equal-supervision non-LLM controls..."
  python3 "${SRC_DIR}/evaluate_compositional_controls.py" \
    --corpus-dir "${CORPUS_DIR}" \
    --out-file "${OUT_DIR}/compositional_controls.json"

  echo "[2/2] Aggregating 3-seed MoE runs and paired physical-cluster bootstrap tests..."
  python3 "${SRC_DIR}/aggregate_results.py" \
    --results-dir "${OUT_DIR}/moe_results" \
    --test-corpus "${CORPUS_DIR}/test_udep.jsonl" \
    --out-file "${OUT_DIR}/aggregated_summary.json"

else
  echo "Unknown ROLE='${ROLE}'. Valid options: smoke_test | stage1 | main_3seed | ablations_3seed | rotational_3seed | llm_baselines_3seed | controls_and_stats"
  exit 1
fi

echo "[DONE] ROLE=${ROLE} completed successfully."
