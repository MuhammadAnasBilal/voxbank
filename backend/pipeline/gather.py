"""
Stage 1 of the VoxBank AI Pipeline: Data Gathering & Schema Validation (Web B1 / DL Exp 1).

Reads raw ASVspoof 2019 (LA + PA) protocol files and Indian-Celebrity VoxCeleb1 audio folders,
validates every record against strict Pydantic schemas, logs/rejects invalid or missing files,
and stores versioned raw manifests in data/raw/.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import pandas as pd
from pydantic import BaseModel, Field, ValidationError, field_validator

logging.basicConfig(level=logging.INFO, format="%(asctime)s [GATHER] %(levelname)s: %(message)s")
logger = logging.getLogger("voxbank.gather")

# Portable paths: automatically work on Kaggle, or override via env vars on Uni RTX 4060
ASV_ROOT = Path(os.getenv("VOXBANK_ASV_ROOT", "/kaggle/input/datasets/awsaf49/asvpoof-2019-dataset"))
IND_ROOT = Path(os.getenv("VOXBANK_IND_ROOT", "/kaggle/input/datasets/gaurav41/voxceleb1-audio-wav-files-for-india-celebrity"))
RAW_OUT_DIR = Path(os.getenv("VOXBANK_RAW_DIR", "data/raw"))
DATASET_VERSION = "v1"


# --- 1. Pydantic Schemas (Strictly validate every incoming record) ---
class SpoofRecord(BaseModel):
    file_id: str = Field(..., min_length=3)
    speaker_id: str = Field(..., min_length=3)
    env_id: str
    attack_id: str
    label_str: Literal["bonafide", "spoof"]
    label: Literal[0, 1]  # 0 = bona fide (real), 1 = spoof (fake)
    track: Literal["LA", "PA"]
    partition: Literal["train", "dev", "eval"]
    audio_path: str

    @field_validator("file_id", "speaker_id", "attack_id", mode="before")
    @classmethod
    def strip_text(cls, v: str) -> str:
        return str(v).strip()


class SpeakerRecord(BaseModel):
    utt_id: str = Field(..., min_length=3)
    speaker_id: str = Field(..., pattern=r"^id1\d{4}$")
    session_id: str = Field(..., min_length=1)
    source: str
    audio_path: str


# --- 2. ASVspoof 2019 LA & PA Gatherer ---
def gather_asvspoof(track: Literal["LA", "PA"]) -> tuple[pd.DataFrame, dict]:
    """Parse CM protocols for LA or PA, verify audio file existence, and validate with Pydantic."""
    track_root = ASV_ROOT / track / track
    proto_dir = track_root / f"ASVspoof2019_{track}_cm_protocols"

    partitions = {
        "train": (proto_dir / f"ASVspoof2019.{track}.cm.train.trn.txt", track_root / f"ASVspoof2019_{track}_train/flac"),
        "dev":   (proto_dir / f"ASVspoof2019.{track}.cm.dev.trl.txt",   track_root / f"ASVspoof2019_{track}_dev/flac"),
        "eval":  (proto_dir / f"ASVspoof2019.{track}.cm.eval.trl.txt",  track_root / f"ASVspoof2019_{track}_eval/flac"),
    }

    valid_rows = []
    rejected_schema = 0
    rejected_missing = 0

    for part_name, (proto_path, flac_dir) in partitions.items():
        if not proto_path.exists() or not flac_dir.exists():
            logger.error(f"Missing path for {track} {part_name}: {proto_path} or {flac_dir}")
            continue

        # Fast existence lookup: list directory once instead of 340k disk checks
        existing_files = set(os.listdir(flac_dir))
        logger.info(f"[{track}-{part_name}] Found {len(existing_files)} audio files on disk.")

        with open(proto_path, "r", encoding="utf-8") as f:
            for line_num, raw_line in enumerate(f, start=1):
                parts = raw_line.strip().split()
                if len(parts) != 5:
                    rejected_schema += 1
                    continue

                speaker_id, file_id, env_id, attack_id, label_str = parts
                fname = f"{file_id}.flac"
                if fname not in existing_files:
                    rejected_missing += 1
                    continue

                try:
                    rec = SpoofRecord(
                        file_id=file_id,
                        speaker_id=speaker_id,
                        env_id=env_id,
                        attack_id=attack_id if attack_id != "-" else "bonafide",
                        label_str=label_str,
                        label=0 if label_str == "bonafide" else 1,
                        track=track,
                        partition=part_name,
                        audio_path=str(flac_dir / fname),
                    )
                    valid_rows.append(rec.model_dump())
                except ValidationError:
                    rejected_schema += 1

    df = pd.DataFrame(valid_rows)
    stats = {
        "track": track,
        "valid_records": len(df),
        "rejected_schema": rejected_schema,
        "rejected_missing_file": rejected_missing,
        "by_partition": df.groupby(["partition", "label_str"]).size().to_dict() if not df.empty else {},
    }
    return df, stats


# --- 3. Indian-Celebrity VoxCeleb1 Gatherer ---
def gather_indian_speakers() -> tuple[pd.DataFrame, dict]:
    """Scan the Indian-Celebrity VoxCeleb1 subset and validate every clip with Pydantic."""
    spk_root = IND_ROOT / "vox1_indian/content/vox_indian"
    valid_rows = []
    rejected_schema = 0

    if not spk_root.exists():
        logger.error(f"Indian-Celebrity speaker root not found: {spk_root}")
        return pd.DataFrame(), {"valid_records": 0, "rejected_schema": 0}

    for spk_dir in sorted(spk_root.iterdir()):
        if not spk_dir.is_dir():
            continue
        speaker_id = spk_dir.name
        for sess_dir in sorted(spk_dir.iterdir()):
            if not sess_dir.is_dir():
                continue
            session_id = sess_dir.name
            for wav_name in sorted(os.listdir(sess_dir)):
                if not wav_name.lower().endswith(".wav"):
                    continue
                wav_path = sess_dir / wav_name
                utt_id = f"{speaker_id}_{session_id}_{Path(wav_name).stem}"
                try:
                    rec = SpeakerRecord(
                        utt_id=utt_id,
                        speaker_id=speaker_id,
                        session_id=session_id,
                        source="voxceleb1_indian",
                        audio_path=str(wav_path),
                    )
                    valid_rows.append(rec.model_dump())
                except ValidationError:
                    rejected_schema += 1

    df = pd.DataFrame(valid_rows)
    stats = {
        "source": "voxceleb1_indian",
        "valid_records": len(df),
        "unique_speakers": int(df["speaker_id"].nunique()) if not df.empty else 0,
        "rejected_schema": rejected_schema,
    }
    return df, stats


def run_gather() -> dict:
    """Execute full Stage 1 gathering and save versioned CSVs to data/raw/."""
    RAW_OUT_DIR.mkdir(parents=True, exist_ok=True)

    la_df, la_stats = gather_asvspoof("LA")
    pa_df, pa_stats = gather_asvspoof("PA")
    ind_df, ind_stats = gather_indian_speakers()

    la_out = RAW_OUT_DIR / f"{DATASET_VERSION}_la_raw.csv"
    pa_out = RAW_OUT_DIR / f"{DATASET_VERSION}_pa_raw.csv"
    ind_out = RAW_OUT_DIR / f"{DATASET_VERSION}_ind_celeb_raw.csv"

    la_df.to_csv(la_out, index=False)
    pa_df.to_csv(pa_out, index=False)
    ind_df.to_csv(ind_out, index=False)

    # Convert tuple keys to strings for clean JSON logging
    for s in (la_stats, pa_stats):
        s["by_partition"] = {f"{k[0]}_{k[1]}": int(v) for k, v in s["by_partition"].items()}

    summary = {
        "version": DATASET_VERSION,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "LA": la_stats,
        "PA": pa_stats,
        "Indian_Celeb": ind_stats,
    }
    summary_path = RAW_OUT_DIR / f"{DATASET_VERSION}_gather_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    logger.info(f"Saved versioned raw manifests to {RAW_OUT_DIR.resolve()}")
    print("\n=== STAGE 1 GATHER SUMMARY ===")
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    run_gather()