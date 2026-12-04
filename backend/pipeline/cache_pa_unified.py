from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
import torchaudio
from sklearn.preprocessing import StandardScaler

THIS_DIR = Path(__file__).resolve().parent
for candidate in [THIS_DIR, THIS_DIR.parent / "pipeline", THIS_DIR.parent / "training"]:
    if candidate.exists() and str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from evaluate import evaluate_by_attack, evaluate_spoof_predictions, save_metrics_report
from features import AudioFeatureExtractor, N_MELS, cache_partition_logmel
from model import build_spoof_model

PROCESSED_DIR = Path(os.getenv("VOXBANK_PROCESSED_DIR", "/kaggle/working/data/processed"))
CACHE_DIR = Path(os.getenv("VOXBANK_CACHE_DIR", "/kaggle/working/artifacts/cache"))
ARTIFACTS_DIR = Path(os.getenv("VOXBANK_ARTIFACTS_DIR", "/kaggle/working/artifacts"))
RUNS_DIR = Path(os.getenv("VOXBANK_RUNS_DIR", "/kaggle/working/runs"))


def valid_cache_exists(npy_path: Path, expected_rows: int) -> bool:
    if not npy_path.exists():
        return False
    try:
        arr = np.load(npy_path, mmap_mode="r")
        return arr.shape[0] == expected_rows and arr.shape[1] == N_MELS
    except Exception:
        return False


def fit_unified_scaler(npy_paths: list[Path], device: torch.device, batch_size: int = 512) -> StandardScaler:
    scaler = StandardScaler()
    t0 = time.perf_counter()
    for npy_path in npy_paths:
        arr = np.load(npy_path, mmap_mode="r")
        total = arr.shape[0]
        for start in range(0, total, batch_size):
            end = min(start + batch_size, total)
            batch_np = np.array(arr[start:end], dtype=np.float32)
            log_mel = torch.from_numpy(batch_np).to(device)
            d1 = torchaudio.functional.compute_deltas(log_mel)
            d2 = torchaudio.functional.compute_deltas(d1)
            feat3 = torch.stack([log_mel, d1, d2], dim=1)
            sub = feat3[:, :, :, ::4].permute(0, 3, 1, 2).reshape(-1, 3 * N_MELS).cpu().numpy()
            scaler.partial_fit(sub)
        print(f"[SCALER] Fitted on {npy_path.name} ({total} clips) | elapsed={time.perf_counter() - t0:.1f}s")
    return scaler


@torch.no_grad()
def evaluate_ckpt_on_cached_npy(
    ckpt_path: Path,
    scaler_path: Path,
    npy_path: Path,
    df: pd.DataFrame,
    device: torch.device,
    batch_size: int = 256,
) -> tuple[dict[str, Any], dict[str, Any], float]:
    use_amp = device.type == "cuda"
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    arch = ckpt["config"]["arch"]
    dev_threshold = float(ckpt.get("best_threshold", 0.5))

    extractor = AudioFeatureExtractor(scaler_path=scaler_path).to(device)
    extractor.eval()

    model = build_spoof_model(arch).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    arr = np.load(npy_path, mmap_mode="r")
    total = arr.shape[0]
    probs_list = []

    for start in range(0, total, batch_size):
        end = min(start + batch_size, total)
        mel = torch.from_numpy(np.array(arr[start:end], dtype=np.float32)).to(device)
        feat = extractor.logmel_to_3ch_normalized(mel)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(feat)
            probs = torch.softmax(logits.float(), dim=-1)[:, 1]
        probs_list.append(probs.cpu().numpy())

    all_probs = np.concatenate(probs_list)
    y_true = df["label"].to_numpy(dtype=np.int64)
    attack_ids = df["attack_id"].astype(str).to_numpy()

    metrics = evaluate_spoof_predictions(y_true, all_probs, threshold=dev_threshold)
    per_attack = evaluate_by_attack(y_true, all_probs, attack_ids, threshold=dev_threshold)
    return metrics, per_attack, dev_threshold


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[STAGE 4B] Running PA caching + unified scaler + Before benchmark on: {device}")

    pa_df = pd.read_csv(PROCESSED_DIR / "pa_clean.csv")
    pa_train = pa_df[pa_df["partition"] == "train"].reset_index(drop=True)
    pa_dev = pa_df[pa_df["partition"] == "dev"].reset_index(drop=True)
    pa_eval = pa_df[pa_df["partition"] == "eval"].reset_index(drop=True)

    pa_train.to_csv(PROCESSED_DIR / "pa_train_clean.csv", index=False)
    pa_dev.to_csv(PROCESSED_DIR / "pa_dev_clean.csv", index=False)
    pa_eval.to_csv(PROCESSED_DIR / "pa_eval_clean.csv", index=False)
    print(f"[MANIFESTS] PA train={len(pa_train)} | PA dev={len(pa_dev)} | PA eval={len(pa_eval)}")

    extractor = AudioFeatureExtractor().to(device)

    pa_train_npy = CACHE_DIR / "pa_train_mel.npy"
    if valid_cache_exists(pa_train_npy, len(pa_train)):
        print(f"[CACHE] Reusing existing {pa_train_npy}")
    else:
        cache_partition_logmel(pa_train, pa_train_npy, extractor, device, fit_scaler=False, batch_size=256, num_workers=4)

    pa_dev_npy = CACHE_DIR / "pa_dev_mel.npy"
    if valid_cache_exists(pa_dev_npy, len(pa_dev)):
        print(f"[CACHE] Reusing existing {pa_dev_npy}")
    else:
        cache_partition_logmel(pa_dev, pa_dev_npy, extractor, device, fit_scaler=False, batch_size=256, num_workers=4)

    la_train_npy = CACHE_DIR / "la_train_mel.npy"
    unified_scaler = fit_unified_scaler([la_train_npy, pa_train_npy], device=device)
    unified_scaler_path = ARTIFACTS_DIR / "mel_scaler_unified.joblib"
    joblib.dump(unified_scaler, unified_scaler_path)
    print(f"[SCALER] Saved {unified_scaler_path} | frames_fitted={int(unified_scaler.n_samples_seen_):,}")

    winner_dir = RUNS_DIR / "exp4_conformer_spoof"
    before_metrics, before_per_atk, dev_thr = evaluate_ckpt_on_cached_npy(
        ckpt_path=winner_dir / "ckpt_best.pt",
        scaler_path=ARTIFACTS_DIR / "mel_scaler.joblib",
        npy_path=pa_dev_npy,
        df=pa_dev,
        device=device,
    )

    save_metrics_report(
        model_name="conformer_spoof",
        model_version="exp4_conformer_la_only_on_pa_dev_before",
        metrics=before_metrics,
        out_path=winner_dir / "pa_dev_before_metrics.json",
        extra={"dev_threshold_from_la": dev_thr, "per_attack": before_per_atk},
    )

    summary = {
        "pa_train_shape": [len(pa_train), N_MELS, 401],
        "pa_train_size_gb": round(pa_train_npy.stat().st_size / 1e9, 3),
        "pa_dev_shape": [len(pa_dev), N_MELS, 401],
        "pa_dev_size_gb": round(pa_dev_npy.stat().st_size / 1e9, 3),
        "unified_scaler_path": str(unified_scaler_path),
        "unified_scaler_frames_fitted": int(unified_scaler.n_samples_seen_),
        "before_la_only_conformer_on_pa_dev": {
            "eer_percent": before_metrics["eer_percent"],
            "roc_auc": before_metrics["roc_auc"],
            "balanced_accuracy": before_metrics["balanced_accuracy"],
            "f1_score": before_metrics["f1_score"],
            "far_percent": round(before_metrics["far_spoof_accepted"] * 100.0, 2),
            "frr_percent": round(before_metrics["frr_bonafide_rejected"] * 100.0, 2),
            "la_dev_threshold": round(dev_thr, 4),
            "confusion_matrix": before_metrics["confusion_matrix"],
        },
        "before_per_attack_eer": {k: v["eer_percent"] for k, v in sorted(before_per_atk.items())},
    }

    with open(ARTIFACTS_DIR / "pa_cache_and_before_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n=== STAGE 4B (SUB-STEP 4.6) PA CACHE & BEFORE BENCHMARK SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()