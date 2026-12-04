"""
Stage 2 of the VoxBank AI Pipeline: Data Cleaning, IQR Outlier Removal & Speaker-Disjoint Splits
(Web B2 / DL Exp 1).

Inspects audio headers (sample rate, channels, duration), drops missing/corrupt/duplicate records,
normalizes text fields, applies IQR outlier removal on training utterance durations, logs a formal
before/after cleaning summary, and creates speaker-disjoint verification splits + trial pairs.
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


# --- 1. Fast, Corrupt-Safe Audio Header Reader ---
def read_audio_metadata(audio_path: str) -> tuple[int, int, float, bool]:
    """
    Fast metadata reader returning (sample_rate, channels, duration_sec, is_valid).
    Reads the 42-byte FLAC STREAMINFO header or WAV header directly so it runs in microseconds
    and catches truncated/corrupt headers without failing on libsndfile sync quirks.
    """
    p = Path(audio_path)
    try:
        size = p.stat().st_size
        if size < 64:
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


def enrich_audio_metadata(df: pd.DataFrame, name: str, workers: int = 16) -> pd.DataFrame:
    """Attach sample_rate, channels, duration_sec, and is_valid across all rows using threads."""
    paths = df["audio_path"].tolist()
    total = len(paths)
    results = []
    chunk = 25000

    with ThreadPoolExecutor(max_workers=workers) as ex:
        for start in range(0, total, chunk):
            batch = paths[start : start + chunk]
            results.extend(ex.map(read_audio_metadata, batch))
            done = min(start + chunk, total)
            logger.info(f"[{name}] Scanned headers: {done}/{total} ({100*done/total:.1f}%)")

    df = df.copy()
    df["sample_rate"] = [r[0] for r in results]
    df["channels"] = [r[1] for r in results]
    df["duration_sec"] = [r[2] for r in results]
    df["is_valid_audio"] = [r[3] for r in results]
    return df


# --- 2. Core Cleaning Pipeline (Nulls, Duplicates, Text Norm, IQR Outliers) ---
def clean_spoof_dataframe(df: pd.DataFrame, track_name: str) -> tuple[pd.DataFrame, dict]:
    """Clean LA or PA manifest and return cleaned DataFrame + before/after summary dictionary."""
    rows_before = len(df)

    # A. Handle missing values (drop rows missing critical identifiers or paths)
    required_cols = ["file_id", "speaker_id", "attack_id", "label", "partition", "audio_path"]
    null_count = int(df[required_cols].isna().any(axis=1).sum())
    df = df.dropna(subset=required_cols).copy()

    # B. Normalize text & data types
    for col in ["file_id", "speaker_id", "attack_id", "label_str", "partition", "track"]:
        df[col] = df[col].astype(str).str.strip()
    df["label"] = df["label"].astype(int)

    # C. Remove duplicate rows by file_id
    dup_count = int(df.duplicated(subset=["file_id"]).sum())
    df = df.drop_duplicates(subset=["file_id"], keep="first").reset_index(drop=True)

    # D. Scan audio headers and remove corrupt / zero-length files
    df = enrich_audio_metadata(df, track_name)
    corrupt_count = int((~df["is_valid_audio"]).sum())
    df = df[df["is_valid_audio"]].drop(columns=["is_valid_audio"]).reset_index(drop=True)

    # E. IQR Outlier Detection on utterance duration (applied strictly to TRAIN partition)
    # Dev & Eval distributions remain untouched to preserve official ASVspoof benchmark fairness.
    train_mask = df["partition"] == "train"
    train_dur = df.loc[train_mask, "duration_sec"]
    q1 = float(train_dur.quantile(0.25))
    q3 = float(train_dur.quantile(0.75))
    iqr = q3 - q1
    lower_bound = max(0.5, round(q1 - 1.5 * iqr, 4))  # Never allow < 0.5s dead audio in train
    upper_bound = round(q3 + 1.5 * iqr, 4)

    outlier_mask = train_mask & ((df["duration_sec"] < lower_bound) | (df["duration_sec"] > upper_bound))
    outlier_count = int(outlier_mask.sum())
    df = df[~outlier_mask].reset_index(drop=True)

    summary = {
        "dataset": f"ASVspoof2019_{track_name}",
        "rows_before": rows_before,
        "null_rows_removed": null_count,
        "duplicate_rows_removed": dup_count,
        "corrupt_audio_removed": corrupt_count,
        "iqr_train_q1_sec": round(q1, 4),
        "iqr_train_q3_sec": round(q3, 4),
        "iqr_lower_bound_sec": lower_bound,
        "iqr_upper_bound_sec": upper_bound,
        "train_duration_outliers_removed": outlier_count,
        "rows_after": len(df),
        "duration_mean_sec": round(float(df["duration_sec"].mean()), 3),
        "duration_median_sec": round(float(df["duration_sec"].median()), 3),
        "sample_rates_found": sorted(df["sample_rate"].unique().tolist()),
    }
    return df, summary


def clean_indian_speakers(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Clean Indian-Celebrity speaker manifest, remove IQR outliers, and verify speaker counts."""
    rows_before = len(df)
    required_cols = ["utt_id", "speaker_id", "session_id", "audio_path"]
    null_count = int(df[required_cols].isna().any(axis=1).sum())
    df = df.dropna(subset=required_cols).copy()

    for col in ["utt_id", "speaker_id", "session_id", "source"]:
        df[col] = df[col].astype(str).str.strip()

    dup_count = int(df.duplicated(subset=["utt_id"]).sum())
    df = df.drop_duplicates(subset=["utt_id"], keep="first").reset_index(drop=True)

    df = enrich_audio_metadata(df, "Indian_Celeb", workers=8)
    corrupt_count = int((~df["is_valid_audio"]).sum())
    df = df[df["is_valid_audio"]].drop(columns=["is_valid_audio"]).reset_index(drop=True)

    # IQR outlier filter on duration
    q1 = float(df["duration_sec"].quantile(0.25))
    q3 = float(df["duration_sec"].quantile(0.75))
    iqr = q3 - q1
    lower_bound = max(1.0, round(q1 - 1.5 * iqr, 4))  # Speaker embeddings need >= 1.0s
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
        "sample_rates_found": sorted(df["sample_rate"].unique().tolist()),
    }
    return df, summary


# --- 3. Speaker-Disjoint Split & Balanced Trial Generator ---
def build_speaker_splits_and_trials(df: pd.DataFrame) -> dict:
    """Split 24 Indian-Celebrity speakers into strictly disjoint 16/4/4 Train/Val/Test + trials."""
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

    # Hard anti-leakage assertions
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
        # Positive (same speaker) pairs
        for _ in range(n_pos):
            s = rng.choice(spk_list)
            a, b = rng.sample(by_spk[s], 2)
            trials.append({"path_1": a, "path_2": b, "speaker_1": s, "speaker_2": s, "label": 1})
        # Negative (different speaker) pairs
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