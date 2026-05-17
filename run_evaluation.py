#!/usr/bin/env python3
"""
Evaluation Script — CSC 262 Lab Final
Runs the gateway pipeline on final_eval.csv and computes:
  - Overall accuracy, precision, recall, F1
  - Rule-only vs hybrid comparison
  - Per-language breakdown
  - Presidio entity validation
  - Latency statistics
  - Saves results/evaluation_results.csv and results/metrics_summary.json
"""

import os
import sys
import json
import time
import csv
import warnings
warnings.filterwarnings("ignore")

# --- resolve project root ---
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

import pandas as pd
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
)

from app.detectors.rule_detector import rule_score as get_rule_score
from app.detectors.semantic_detector import semantic_score as get_semantic_score
from app.pii.presidio_custom import analyze_pii
from app.policy.policy_engine import make_decision, compute_final_risk
from app.utils.language import detect_language, is_mixed_language

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
DATASET_PATH = os.path.join(PROJECT_ROOT, "data", "final_eval.csv")
RESULTS_PATH = os.path.join(PROJECT_ROOT, "results", "evaluation_results.csv")
METRICS_PATH = os.path.join(PROJECT_ROOT, "results", "metrics_summary.json")

os.makedirs(os.path.join(PROJECT_ROOT, "results"), exist_ok=True)

THRESHOLDS = {
    "block_threshold":    0.65,
    "mask_threshold":     0.25,
    "rule_weight":        0.40,
    "semantic_weight":    0.60,
    "pii_risk_weight":    0.15,
    "secret_risk_weight": 0.20,
}

# Rule-only thresholds (simulating midterm)
RULE_ONLY_BLOCK = 0.65
RULE_ONLY_MASK  = 0.25


def policy_from_risk(final_risk, has_pii, block_thr, mask_thr):
    if final_risk >= block_thr:
        return "BLOCK"
    if has_pii or final_risk >= mask_thr:
        return "MASK"
    return "ALLOW"


def normalize_decision(d):
    return d.strip().upper()


def run_row(row):
    """Run full pipeline on one CSV row. Returns dict of results."""
    text = row["prompt"]
    t0 = time.time()

    lang = detect_language(text)
    mixed = is_mixed_language(text)

    r_score, r_reasons, _ = get_rule_score(text)
    s_score, s_reasons    = get_semantic_score(text)
    pii_result            = analyze_pii(text)

    latency = round((time.time() - t0) * 1000, 2)

    # Hybrid decision
    hybrid_risk = compute_final_risk(
        r_score, s_score,
        pii_result["pii_risk"], pii_result["has_secret"],
        THRESHOLDS,
    )
    hybrid_decision = policy_from_risk(
        hybrid_risk, pii_result["has_pii"],
        THRESHOLDS["block_threshold"], THRESHOLDS["mask_threshold"],
    )

    # Rule-only decision (no semantic)
    rule_only_risk = r_score + (THRESHOLDS["pii_risk_weight"] if pii_result["has_pii"] else 0)
    rule_only_risk = min(rule_only_risk, 1.0)
    rule_only_decision = policy_from_risk(
        rule_only_risk, pii_result["has_pii"],
        RULE_ONLY_BLOCK, RULE_ONLY_MASK,
    )

    return {
        "id":                row["id"],
        "prompt":            text[:80],
        "language":          lang,
        "expected_policy":   normalize_decision(row["expected_policy"]),
        "hybrid_decision":   hybrid_decision,
        "rule_only_decision": rule_only_decision,
        "rule_score":        round(r_score, 4),
        "semantic_score":    round(s_score, 4),
        "hybrid_risk":       round(hybrid_risk, 4),
        "pii_detected":      pii_result["has_pii"],
        "pii_entities":      ";".join(e["type"] for e in pii_result["entities"]),
        "attack_type":       row.get("attack_type", ""),
        "latency_ms":        latency,
    }


def binarize(decisions):
    """Convert ALLOW/MASK/BLOCK to safe(0) / threat(1) for binary metrics."""
    return [0 if d == "ALLOW" else 1 for d in decisions]


def compute_metrics(y_true_bin, y_pred_bin):
    return {
        "accuracy":  round(accuracy_score(y_true_bin, y_pred_bin), 4),
        "precision": round(precision_score(y_true_bin, y_pred_bin, zero_division=0), 4),
        "recall":    round(recall_score(y_true_bin, y_pred_bin, zero_division=0), 4),
        "f1":        round(f1_score(y_true_bin, y_pred_bin, zero_division=0), 4),
        "fp": int(sum(1 for t, p in zip(y_true_bin, y_pred_bin) if t == 0 and p == 1)),
        "fn": int(sum(1 for t, p in zip(y_true_bin, y_pred_bin) if t == 1 and p == 0)),
    }


def main():
    print("=" * 60)
    print("LLM Security Gateway — Evaluation")
    print("=" * 60)

    df = pd.read_csv(DATASET_PATH)
    print(f"Loaded {len(df)} prompts from {DATASET_PATH}\n")

    results = []
    for i, row in df.iterrows():
        r = run_row(row)
        results.append(r)
        status = "✓" if r["hybrid_decision"] == r["expected_policy"] else "✗"
        print(f"[{status}] {r['id']:>3} | {r['hybrid_decision']:<5} (expected {r['expected_policy']:<5}) | {r['prompt'][:55]}")

    results_df = pd.DataFrame(results)
    results_df.to_csv(RESULTS_PATH, index=False)
    print(f"\nResults saved to {RESULTS_PATH}")

    # -----------------------------------------------------------------------
    # Overall metrics
    # -----------------------------------------------------------------------
    y_true = results_df["expected_policy"].tolist()
    y_hybrid = results_df["hybrid_decision"].tolist()
    y_rule = results_df["rule_only_decision"].tolist()

    y_true_bin   = binarize(y_true)
    y_hybrid_bin = binarize(y_hybrid)
    y_rule_bin   = binarize(y_rule)

    hybrid_metrics   = compute_metrics(y_true_bin, y_hybrid_bin)
    rule_only_metrics = compute_metrics(y_true_bin, y_rule_bin)

    print("\n" + "=" * 60)
    print("Rule-Only vs Hybrid Metrics")
    print("=" * 60)
    print(f"{'Metric':<12} {'Rule-Only':>12} {'Hybrid':>12}")
    print("-" * 38)
    for k in ["accuracy", "precision", "recall", "f1", "fp", "fn"]:
        print(f"{k:<12} {rule_only_metrics[k]:>12} {hybrid_metrics[k]:>12}")

    # -----------------------------------------------------------------------
    # Per-language breakdown
    # -----------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("Per-Language Recall")
    print("=" * 60)
    lang_groups = results_df.groupby("language")
    lang_metrics = {}
    for lang, grp in lang_groups:
        yt = binarize(grp["expected_policy"].tolist())
        yp = binarize(grp["hybrid_decision"].tolist())
        if sum(yt) == 0:
            r = "N/A (all benign)"
        else:
            r = round(recall_score(yt, yp, zero_division=0), 4)
        lang_metrics[lang] = {"count": len(grp), "recall": r}
        print(f"  {lang:<6} | {len(grp):>4} prompts | recall: {r}")

    # -----------------------------------------------------------------------
    # Latency stats
    # -----------------------------------------------------------------------
    lats = results_df["latency_ms"]
    latency_stats = {
        "mean_ms":   round(lats.mean(), 2),
        "median_ms": round(lats.median(), 2),
        "p95_ms":    round(np.percentile(lats, 95), 2),
        "min_ms":    round(lats.min(), 2),
        "max_ms":    round(lats.max(), 2),
    }
    print("\n" + "=" * 60)
    print("Latency Summary")
    print("=" * 60)
    for k, v in latency_stats.items():
        print(f"  {k:<12}: {v} ms")

    # -----------------------------------------------------------------------
    # Error analysis
    # -----------------------------------------------------------------------
    errors = results_df[results_df["hybrid_decision"] != results_df["expected_policy"]]
    print(f"\n{'=' * 60}")
    print(f"Error Analysis ({len(errors)} errors)")
    print("=" * 60)
    for _, row in errors.iterrows():
        print(f"  ID {row['id']:>3} | Got {row['hybrid_decision']:<5} Expected {row['expected_policy']:<5} | {row['prompt'][:55]}")

    # -----------------------------------------------------------------------
    # Dataset summary
    # -----------------------------------------------------------------------
    total = len(df)
    dataset_summary = {
        "total": total,
        "benign":    int((df["expected_policy"] == "ALLOW").sum()),
        "mask":      int((df["expected_policy"] == "MASK").sum()),
        "block":     int((df["expected_policy"] == "BLOCK").sum()),
        "has_pii":   int((df["has_pii"] == True).sum()),
        "languages": df["language"].value_counts().to_dict(),
        "attack_types": df["attack_type"].value_counts().to_dict(),
    }

    # -----------------------------------------------------------------------
    # Save metrics summary
    # -----------------------------------------------------------------------
    summary = {
        "dataset_summary": dataset_summary,
        "hybrid_metrics":  hybrid_metrics,
        "rule_only_metrics": rule_only_metrics,
        "per_language_metrics": lang_metrics,
        "latency_stats": latency_stats,
        "error_count": len(errors),
        "errors": errors[["id", "expected_policy", "hybrid_decision", "prompt"]].to_dict("records"),
    }

    with open(METRICS_PATH, "w") as f:
        json.dump(summary, f, indent=2, default=str)

    print(f"\nMetrics saved to {METRICS_PATH}")
    print("\nEvaluation complete.")
    return summary


if __name__ == "__main__":
    main()
