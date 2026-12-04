%%writefile evaluate.py
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def compute_eer_and_roc(y_true: np.ndarray, scores: np.ndarray) -> tuple[float, float, dict[str, list[float]]]:
    y_true = np.asarray(y_true, dtype=int)
    scores = np.asarray(scores, dtype=float)
    fpr, tpr, thresholds = roc_curve(y_true, scores, pos_label=1)
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fnr - fpr)))
    eer = float((fpr[idx] + fnr[idx]) / 2.0)
    eer_threshold = float(thresholds[idx])

    sample_count = min(100, len(fpr))
    pick = np.linspace(0, len(fpr) - 1, sample_count, dtype=int)
    roc_points = {
        "fpr": [round(float(fpr[i]), 5) for i in pick],
        "tpr": [round(float(tpr[i]), 5) for i in pick],
    }
    return eer, eer_threshold, roc_points


def evaluate_spoof_predictions(
    y_true: np.ndarray,
    spoof_probs: np.ndarray,
    threshold: float | None = None,
) -> dict[str, Any]:
    y_true = np.asarray(y_true, dtype=int)
    spoof_probs = np.asarray(spoof_probs, dtype=float)

    eer, eer_threshold, roc_points = compute_eer_and_roc(y_true, spoof_probs)
    used_threshold = eer_threshold if threshold is None else float(threshold)
    y_pred = (spoof_probs >= used_threshold).astype(int)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = [int(x) for x in cm.ravel()]

    frr = float(fp / (tn + fp)) if (tn + fp) > 0 else 0.0
    far = float(fn / (tp + fn)) if (tp + fn) > 0 else 0.0

    return {
        "n_samples": int(len(y_true)),
        "threshold": round(used_threshold, 6),
        "eer": round(eer, 6),
        "eer_percent": round(eer * 100.0, 3),
        "roc_auc": round(float(roc_auc_score(y_true, spoof_probs)), 6),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 6),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 6),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 6),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 6),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 6),
        "far_spoof_accepted": round(far, 6),
        "frr_bonafide_rejected": round(frr, 6),
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "cm_labels": ["bonafide", "spoof"],
        "roc_curve": roc_points,
    }


def evaluate_by_attack(
    y_true: np.ndarray,
    spoof_probs: np.ndarray,
    attack_ids: list[str] | np.ndarray,
    threshold: float,
) -> dict[str, dict[str, float | int]]:
    y_true = np.asarray(y_true, dtype=int)
    spoof_probs = np.asarray(spoof_probs, dtype=float)
    attack_ids = np.asarray(attack_ids, dtype=str)

    bf_mask = y_true == 0
    unique_attacks = sorted({a for a in attack_ids[~bf_mask] if a != "bonafide"})

    breakdown: dict[str, dict[str, float | int]] = {}
    for atk in unique_attacks:
        atk_mask = attack_ids == atk
        sub_y = np.concatenate([y_true[bf_mask], y_true[atk_mask]])
        sub_p = np.concatenate([spoof_probs[bf_mask], spoof_probs[atk_mask]])
        atk_eer, _, _ = compute_eer_and_roc(sub_y, sub_p)
        detected = float(np.mean(spoof_probs[atk_mask] >= threshold))
        breakdown[atk] = {
            "count": int(atk_mask.sum()),
            "eer_percent": round(atk_eer * 100.0, 3),
            "spoof_detection_rate_percent": round(detected * 100.0, 3),
        }
    return breakdown


def evaluate_speaker_trials(
    y_true: np.ndarray,
    cosine_scores: np.ndarray,
    threshold: float | None = None,
) -> dict[str, Any]:
    y_true = np.asarray(y_true, dtype=int)
    cosine_scores = np.asarray(cosine_scores, dtype=float)

    eer, eer_threshold, roc_points = compute_eer_and_roc(y_true, cosine_scores)
    used_threshold = eer_threshold if threshold is None else float(threshold)
    y_pred = (cosine_scores >= used_threshold).astype(int)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = [int(x) for x in cm.ravel()]

    far = float(fp / (tn + fp)) if (tn + fp) > 0 else 0.0
    frr = float(fn / (tp + fn)) if (tp + fn) > 0 else 0.0

    return {
        "n_trials": int(len(y_true)),
        "threshold": round(used_threshold, 6),
        "eer": round(eer, 6),
        "eer_percent": round(eer * 100.0, 3),
        "far_percent": round(far * 100.0, 3),
        "frr_percent": round(frr * 100.0, 3),
        "roc_auc": round(float(roc_auc_score(y_true, cosine_scores)), 6),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 6),
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "cm_labels": ["impostor", "target"],
        "roc_curve": roc_points,
    }


def save_metrics_report(
    model_name: str,
    model_version: str,
    metrics: dict[str, Any],
    out_path: str | Path,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload = {
        "model_name": model_name,
        "model_version": model_version,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "metrics": metrics,
        "extra": extra or {},
    }
    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return payload


def push_metrics_to_mongodb(payload: dict[str, Any], collection_name: str = "model_metrics") -> bool:
    mongo_uri = os.getenv("MONGODB_URI")
    if not mongo_uri:
        return False
    from pymongo import MongoClient

    client = MongoClient(mongo_uri)
    db = client.get_default_database()
    db[collection_name].insert_one(dict(payload))
    client.close()
    return True


def run_self_test() -> None:
    perfect_y = np.array([0, 0, 0, 1, 1, 1])
    perfect_p = np.array([0.05, 0.10, 0.15, 0.85, 0.90, 0.95])
    res_perfect = evaluate_spoof_predictions(perfect_y, perfect_p)
    assert res_perfect["eer"] == 0.0, f"Expected 0.0 EER, got {res_perfect['eer']}"
    assert res_perfect["accuracy"] == 1.0, f"Expected 1.0 accuracy, got {res_perfect['accuracy']}"

    mixed_y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    mixed_p = np.array([0.1, 0.3, 0.6, 0.8, 0.2, 0.4, 0.7, 0.9])
    res_mixed = evaluate_spoof_predictions(mixed_y, mixed_p)
    assert 0.2 <= res_mixed["eer"] <= 0.5, f"Unexpected mixed EER: {res_mixed['eer']}"

    atk_ids = np.array(["bonafide", "bonafide", "bonafide", "bonafide", "A07", "A07", "A17", "A17"])
    atk_res = evaluate_by_attack(mixed_y, mixed_p, atk_ids, threshold=res_mixed["threshold"])
    assert "A07" in atk_res and "A17" in atk_res

    spk_res = evaluate_speaker_trials(perfect_y, np.array([0.1, 0.2, 0.25, 0.75, 0.85, 0.92]))
    assert spk_res["eer"] == 0.0

    print("=== evaluate.py SELF-TEST PASSED ===")
    print("Perfect EER:", res_perfect["eer_percent"], "% | Accuracy:", res_perfect["accuracy"])
    print("Mixed EER:", res_mixed["eer_percent"], "% | Threshold:", res_mixed["threshold"])
    print("Per-attack breakdown:", json.dumps(atk_res))
    print("Speaker EER:", spk_res["eer_percent"], "%")


if __name__ == "__main__":
    run_self_test()