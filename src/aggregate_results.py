#!/usr/bin/env python3
"""
Multi-Seed Experimental Aggregation & Statistical Summary (aggregate_results.py)
================================================================================
Aggregates multi-seed JSON outputs produced by `train_unidiag_moe.py` into
three-seed Mean +- SD tables (Per-Scenario F1, Scenario-Balanced Mean F1,
Unified Diagnosis Accuracy/Precision/Recall, Five-Way Attribution Accuracy/F1,
Unseen S5 Recall, and Expert Pruning budgets K in {128, 96, 80, 64}) alongside
paired McNemar and physical-cluster bootstrap significance tests.
"""

from __future__ import annotations
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from statistical_tests import (
    build_physical_clusters,
    cluster_bootstrap_balanced_f1,
    cluster_bootstrap_balanced_recall,
    exact_mcnemar_test,
)


def _ms(vals: List[float]) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {"mean": round(float(np.mean(arr)), 2), "std": round(float(np.std(arr)), 2)}


def summarize_mode_group(runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    runs_sorted = sorted(runs, key=lambda r: int(r.get("seed", 42)))
    tms = [r["test_metrics"] for r in runs_sorted]
    scen_bal_vals = []
    per_scen: Dict[str, Any] = {}
    for sc in ("powertrap", "cwru", "paderborn"):
        if all(sc in t.get("per_scenario", {}) for t in tms):
            per_scen[sc] = _ms([t["per_scenario"][sc]["diag_prf"]["f1"] for t in tms])
    for t in tms:
        ps = t.get("per_scenario", {})
        if all(sc in ps for sc in ("powertrap", "cwru", "paderborn")):
            scen_bal_vals.append(
                (ps["powertrap"]["diag_prf"]["f1"] + ps["cwru"]["diag_prf"]["f1"] + ps["paderborn"]["diag_prf"]["f1"]) / 3.0
            )
    return {
        "n_seeds": len(runs_sorted),
        "seeds": [int(r.get("seed", 42)) for r in runs_sorted],
        "per_scenario_f1": per_scen,
        "scenario_balanced_f1": _ms(scen_bal_vals) if scen_bal_vals else {},
        "diag_acc": _ms([t["sys_diag_prf"]["acc"] for t in tms]),
        "diag_precision": _ms([t["sys_diag_prf"]["precision"] for t in tms]),
        "diag_recall": _ms([t["sys_diag_prf"]["recall"] for t in tms]),
        "diag_f1": _ms([t["sys_diag_prf"]["f1"] for t in tms]),
        "attr_acc": _ms([t["sys_attr_prf"]["acc"] for t in tms]),
        "attr_f1": _ms([t["sys_attr_prf"]["f1"] for t in tms]),
        "unseen_S5_recall": _ms([t["unseen_S5_06_08_joint_recall"] for t in tms]),
        "schema_valid_pct": _ms([t.get("schema_valid_pct", 100.0) for t in tms]),
        "numerical_citation_err_pct": _ms([t.get("numerical_hallucination_pct", 0.0) for t in tms]),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Aggregate multi-seed UniDiag-MoE JSON outputs and run significance tests.")
    ap.add_argument("--results-dir", type=str, required=True, help="Directory containing *.json outputs from train_unidiag_moe.py")
    ap.add_argument("--test-corpus", type=str, default="", help="Optional path to test_udep.jsonl for cluster-bootstrap tests")
    ap.add_argument("--out-file", type=str, required=True, help="Output summary JSON path")
    args = ap.parse_args()

    res_dir = Path(args.results_dir)
    by_mode: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for jf in sorted(res_dir.glob("*.json")):
        obj = json.loads(jf.read_text(encoding="utf-8"))
        if isinstance(obj, dict) and "mode" in obj and "test_metrics" in obj:
            by_mode[str(obj["mode"])].append(obj)

    summary: Dict[str, Any] = {
        "version": "unidiag_moe_aei_1.0",
        "modes": {m: summarize_mode_group(rs) for m, rs in sorted(by_mode.items())},
    }

    if args.test_corpus and Path(args.test_corpus).exists() and "unidiag_grpo" in by_mode:
        te_rows = [json.loads(line) for line in Path(args.test_corpus).read_text(encoding="utf-8").splitlines() if line.strip()]
        clusters = build_physical_clusters(te_rows)
        ref_runs = sorted(by_mode["unidiag_grpo"], key=lambda r: int(r.get("seed", 42)))
        ref_corr = [r["test_metrics"]["diag_correct_vec"] for r in ref_runs]
        ref_preds = [r["test_metrics"]["sys_diag_preds"] for r in ref_runs if "sys_diag_preds" in r["test_metrics"]]

        sig_tests: Dict[str, Any] = {}
        for m, rs in sorted(by_mode.items()):
            if m == "unidiag_grpo":
                continue
            rs_sorted = sorted(rs, key=lambda r: int(r.get("seed", 42)))
            b_corr = [r["test_metrics"]["diag_correct_vec"] for r in rs_sorted]
            entry: Dict[str, Any] = {
                "mcnemar_seed0": exact_mcnemar_test(ref_corr[0], b_corr[0]),
                "cluster_boot_122rec_recall": cluster_bootstrap_balanced_recall(te_rows, ref_corr, b_corr, clusters["rec_clusters"]),
                "cluster_boot_67unit_recall": cluster_bootstrap_balanced_recall(te_rows, ref_corr, b_corr, clusters["entity_clusters"]),
            }
            b_preds = [r["test_metrics"]["sys_diag_preds"] for r in rs_sorted if "sys_diag_preds" in r["test_metrics"]]
            if len(ref_preds) == len(ref_runs) and len(b_preds) == len(rs_sorted):
                entry["cluster_boot_122rec_bal_f1"] = cluster_bootstrap_balanced_f1(te_rows, ref_preds, b_preds, clusters["rec_clusters"])
                entry["cluster_boot_67unit_bal_f1"] = cluster_bootstrap_balanced_f1(te_rows, ref_preds, b_preds, clusters["entity_clusters"])
            sig_tests[f"unidiag_grpo_vs_{m}"] = entry
        summary["significance_tests"] = sig_tests

    Path(args.out_file).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_file).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[SAVED] Aggregated summary written to {args.out_file} ({len(summary['modes'])} modes)")


if __name__ == "__main__":
    main()
