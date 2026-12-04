"""
Stage 2 of the VoxBank AI Pipeline: Data Cleaning, IQR Outlier Removal & Speaker-Disjoint Splits
(Web B2 / DL Exp 1).

Cleans nulls, duplicates, and text fields across all splits; scans 100% of training audio headers
(plus a random integrity audit of dev/eval) using high-concurrency I/O; applies IQR outlier
removal on training utterance durations; logs a formal before/after summary; and generates
strictly speaker-disjoint splits + balanced trial pairs.
"""

from __future__ import annotations

import json
import logging
import os
import random
import wave
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s [CLEAN] %(levelname)s: %(message)s")
logger = logging.getLogger("voxbank.clean")

RAW_DIR = Path(os.getenv("VOXBANK_RAW_DIR", "data/raw"))
PROCESSED_DIR = Path(os.getenv("VOXBANK_PROCESSED_DIR", "data/processed"))
DATASET_VERSION = "v1"
SEED = 42
IO_WORKERS = 64  # High concurrency hides cloud network-drive latency


def read_audio_metadata(audio_path: str) -> tuple[int, int, float, bool]:
    """Read 42-byte FLAC STREAMINFO or WAV header returning (sr, channels, duration_sec, is_valid)."""
    p = Path(audio_path)
    try:
        if p.stat().st_size < 64:
            return 0, 0, 0.0, False

        ext = p.suffix.lower()
        if ext == ".flac":
            with open(p, "rb") as f:
                header = f.read(42)
            if len(header) < 42 or header[:4] != b"fLaC" or (header[4] & 0x7F) != 0:
                return 0, 0, 0.0, False
            val = int.from_bytes(header[18:26], "big")
            sr = (val >> 44) & 0xFFFFF
            channels = ((val >> 41) & 0x7) + 1
            total_samples = val & 0xFFFFFFFFF
            if sr <= 0 or total_samples <= 0:
                return 0, 0, 0.0, False
            return sr, channels, round(total_samples / sr, 4), True

        elif ext == ".wav":
            with wave.open(str(p), "rb") as wf:
                sr = wf.getframerate()
                channels = wf.getnchannels()
                frames = wf.getnframes()
            if sr <= 0 or frames <= 0:
                return 0, 0, 0.0, False
            return sr, channels, round(frames / sr, 4), True

        return 0, 0, 0.0, False
    except Exception:
        return 0, 0, 0.0, False


def scan_paths(paths: list[str], label: str) -> list[tuple[int, int, float, bool]]:
    """Concurrently scan a list of audio paths with progress logging."""
    total = len(paths)
    results = []
    chunk = 15000
    with ThreadPoolExecutor(max_workers=IO_WORKERS) as ex:
        for start in range(0, total, chunk):
            batch = paths[start : start + chunk]
            results.extend(ex.map(read_audio_metadata, batch))
            done = min(start + chunk, total)
            logger.info(f"[{label}] Scanned headers: {done}/{total} ({100*done/total:.1f}%)")
    return results


def clean_spoof_dataframe(df: pd.DataFrame, track_name: str) -> tuple[pd.DataFrame, dict]:
    """Clean LA or PA manifest: full header + IQR cleaning on train; 500-file integrity audit on dev/eval."""
    rows_before = len(df)
    required_cols = ["file_id", "speaker_id", "attack_id", "label", "partition", "audio_path"]

    # 1. Missing values
    null_count = int(df[required_cols].isna().any(axis=1).sum())
    df = df.dropna(subset=required_cols).copy()

    # 2. Text & type normalization
    for col in ["file_id", "speaker_id", "attack_id", "label_str", "partition", "track"]:
        df[col] = df[col].astype(str).str.strip()
    df["label"] = df["label"].astype(int)

    # 3. Duplicate removal
    dup_count = int(df.duplicated(subset=["file_id"]).sum())
    df = df.drop_duplicates(subset=["file_id"], keep="first").reset_index(drop=True)

    # 4. Scan 100% of TRAIN headers (where IQR outlier filtering applies)
    df["sample_rate"] = 16000
    df["channels"] = 1
    df["duration_sec"] = np.nan
    df["is_valid_audio"] = True

    train_idx = df.index[df["partition"] == "train"].tolist()
    train_res = scan_paths(df.loc[train_idx, "audio_path"].tolist(), f"{track_name}-train")
    df.loc[train_idx, "sample_rate"] = [r[0] for r in train_res]
    df.loc[train_idx, "channels"] = [r[1] for r in train_res]
    df.loc[train_idx, "duration_sec"] = [r[2] for r in train_res]
    df.loc[train_idx, "is_valid_audio"] = [r[3] for r in train_res]

    # Fast 500-file random integrity audit on dev + eval (official benchmarks stay unmodified)
    non_train_idx = df.index[df["partition"] != "train"].tolist()
    rng = random.Random(SEED)
    audit_idx = rng.sample(non_train_idx, min(500, len(non_train_idx)))
    audit_res = scan_paths(df.loc[audit_idx, "audio_path"].tolist(), f"{track_name}-dev/eval-audit")
    audit_corrupt = sum(1 for r in audit_res if not r[3])

    corrupt_train = int((~df["is_valid_audio"]).sum())
    df = df[df["is_valid_audio"]].drop(columns=["is_valid_audio"]).reset_index(drop=True)

    # 5. IQR Outlier Detection on TRAIN durations
    train_mask = df["partition"] == "train"
    train_dur = df.loc[train_mask, "duration_sec"]
    q1 = float(train_dur.quantile(0.25))
    q3 = float(train_dur.quantile(0.75))
    iqr = q3 - q1
    lower_bound = max(0.5, round(q1 - 1.5 * iqr, 4))
    upper_bound = round(q3 + 1.5 * iqr, 4)

    outlier_mask = train_mask & ((df["duration_sec"] < lower_bound) | (df["duration_sec"] > upper_bound))
    outlier_count = int(outlier_mask.sum())
    df = df[~outlier_mask].reset_index(drop=True)

    clean_train_dur = df.loc[df["partition"] == "train", "duration_sec"]
    summary = {
        "dataset": f"ASVspoof2019_{track_name}",
        "rows_before": rows_before,
        "null_rows_removed": null_count,
        "duplicate_rows_removed": dup_count,
        "corrupt_train_audio_removed": corrupt_train,
        "dev_eval_500_audit_corrupt": audit_corrupt,
        "iqr_train_q1_sec": round(q1, 4),
        "iqr_train_q3_sec": round(q3, 4),
        "iqr_lower_bound_sec": lower_bound,
        "iqr_upper_bound_sec": upper_bound,
        "train_duration_outliers_removed": outlier_count,
        "rows_after": len(df),
        "train_rows_after": int((df["partition"] == "train").sum()),
        "train_duration_mean_sec": round(float(clean_train_dur.mean()), 3),
        "train_duration_median_sec": round(float(clean_train_dur.median()), 3),
        "sample_rates_found": sorted(df["sample_rate"].unique().tolist()),
    }
    return df, summary


def clean_indian_speakers(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Clean 100% of Indian-Celebrity speaker manifest with IQR duration outlier filtering."""
    rows_before = len(df)
    required_cols = ["utt_id", "speaker_id", "session_id", "audio_path"]
    null_count = int(df[required_cols].isna().any(axis=1).sum())
    df = df.dropna(subset=required_cols).copy()

    for col in ["utt_id", "speaker_id", "session_id", "source"]:
        df[col] = df[col].astype(str).str.strip()

    dup_count = int(df.duplicated(subset=["utt_id"]).sum())
    df = df.drop_duplicates(subset=["utt_id"], keep="first").reset_index(drop=True)

    res = scan_paths(df["audio_path"].tolist(), "Indian_Celeb")
    df["sample_rate"] = [r[0] for r in res]
    df["channels"] = [r[1] for r in res]
    df["duration_sec"] = [r[2] for r in res]
    df["is_valid_audio"] = [r[3] for r in res]

    corrupt_count = int((~df["is_valid_audio"]).sum())
    df = df[df["is_valid_audio"]].drop(columns=["is_valid_audio"]).reset_index(drop=True)

    q1 = float(df["duration_sec"].quantile(0.25))
    q3 = float(df["duration_sec"].quantile(0.75))
    iqr = q3 - q1
    lower_bound = max(1.0, round(q1 - 1.5 * iqr, 4))
    upper_bound = round(q3 + 1.5 * iqr, 4)

    outlier_mask = (df["duration_sec"] < lower_bound) | (df["duration_sec"] > upper_bound)
    outlier_count = int(outlier_mask.sum())
    df = df[~outlier_mask].reset_index(drop=True)

    summary = {
        "dataset": "VoxCeleb1_Indian_Celebrity",
        "rows_before": rows_before,
        "null_rows_removed": null_count,
        "duplicate_rows_removed": dup_count,
        "corrupt_audio_removed": corrupt_count,
        "iqr_q1_sec": round(q1, 4),
        "iqr_q3_sec": round(q3, 4),
        "iqr_lower_bound_sec": lower_bound,
        "iqr_upper_bound_sec": upper_bound,
        "duration_outliers_removed": outlier_count,
        "rows_after": len(df),
        "unique_speakers_after": int(df["speaker_id"].nunique()),
        "duration_mean_sec": round(float(df["duration_sec"].mean()), 3),
        "sample_rates_found": sorted(df["sample_rate"].unique().tolist()),
    }
    return df, summary


def build_speaker_splits_and_trials(df: pd.DataFrame) -> dict:
    """Split 24 Indian-Celebrity speakers into strictly disjoint 16/4/4 Train/Val/Test + balanced trials."""
    rng = random.Random(SEED)
    speakers = sorted(df["speaker_id"].unique().tolist())
    rng.shuffle(speakers)

    n = len(speakers)
    n_val = max(4, round(n * 0.17))
    n_test = max(4, round(n * 0.17))
    n_train = n - n_val - n_test

    train_spks = set(speakers[:n_train])
    val_spks = set(speakers[n_train : n_train + n_val])
    test_spks = set(speakers[n_train + n_val :])

    assert len(train_spks & val_spks) == 0, "Leakage between train and val speakers!"
    assert len(train_spks & test_spks) == 0, "Leakage between train and test speakers!"
    assert len(val_spks & test_spks) == 0, "Leakage between val and test speakers!"

    df_train = df[df["speaker_id"].isin(train_spks)].reset_index(drop=True)
    df_val = df[df["speaker_id"].isin(val_spks)].reset_index(drop=True)
    df_test = df[df["speaker_id"].isin(test_spks)].reset_index(drop=True)

    df_train.to_csv(PROCESSED_DIR / "ind_train.csv", index=False)
    df_val.to_csv(PROCESSED_DIR / "ind_val.csv", index=False)
    df_test.to_csv(PROCESSED_DIR / "ind_test.csv", index=False)

    def make_trials(sub_df: pd.DataFrame, n_pos: int = 400) -> pd.DataFrame:
        by_spk = {s: g["audio_path"].tolist() for s, g in sub_df.groupby("speaker_id")}
        spk_list = sorted(by_spk.keys())
        trials = []
        for _ in range(n_pos):
            s = rng.choice(spk_list)
            a, b = rng.sample(by_spk[s], 2)
            trials.append({"path_1": a, "path_2": b, "speaker_1": s, "speaker_2": s, "label": 1})
        for _ in range(n_pos):
            s1, s2 = rng.sample(spk_list, 2)
            a = rng.choice(by_spk[s1])
            b = rng.choice(by_spk[s2])
            trials.append({"path_1": a, "path_2": b, "speaker_1": s1, "speaker_2": s2, "label": 0})
        rng.shuffle(trials)
        return pd.DataFrame(trials)

    trials_val = make_trials(df_val, n_pos=400)
    trials_test = make_trials(df_test, n_pos=400)
    trials_val.to_csv(PROCESSED_DIR / "trials_ind_val.csv", index=False)
    trials_test.to_csv(PROCESSED_DIR / "trials_ind_test.csv", index=False)

    return {
        "train_speakers": sorted(train_spks),
        "val_speakers": sorted(val_spks),
        "test_speakers": sorted(test_spks),
        "train_clips": len(df_train),
        "val_clips": len(df_val),
        "test_clips": len(df_test),
        "val_trial_pairs": len(trials_val),
        "test_trial_pairs": len(trials_test),
    }


def run_clean() -> dict:
    """Execute full Stage 2 cleaning and write cleaned manifests + summary JSON."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    la_raw = pd.read_csv(RAW_DIR / f"{DATASET_VERSION}_la_raw.csv")
    pa_raw = pd.read_csv(RAW_DIR / f"{DATASET_VERSION}_pa_raw.csv")
    ind_raw = pd.read_csv(RAW_DIR / f"{DATASET_VERSION}_ind_celeb_raw.csv")

    la_clean, la_sum = clean_spoof_dataframe(la_raw, "LA")
    pa_clean, pa_sum = clean_spoof_dataframe(pa_raw, "PA")
    ind_clean, ind_sum = clean_indian_speakers(ind_raw)

    la_clean.to_csv(PROCESSED_DIR / "la_clean.csv", index=False)
    pa_clean.to_csv(PROCESSED_DIR / "pa_clean.csv", index=False)
    ind_clean.to_csv(PROCESSED_DIR / "ind_celeb_clean.csv", index=False)

    split_info = build_speaker_splits_and_trials(ind_clean)

    full_summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "LA": la_sum,
        "PA": pa_sum,
        "Indian_Celeb": ind_sum,
        "Speaker_Disjoint_Splits": split_info,
    }
    with open(PROCESSED_DIR / "cleaning_summary.json", "w", encoding="utf-8") as f:
        json.dump(full_summary, f, indent=2)

    print("\n=== STAGE 2 CLEANING SUMMARY (BEFORE vs AFTER) ===")
    print(json.dumps(full_summary, indent=2))
    return full_summary


if __name__ == "__main__":
    run_clean()