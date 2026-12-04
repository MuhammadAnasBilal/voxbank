"""
Stage 3 of the VoxBank AI Pipeline: Audio Feature Engineering & Train-Only Scaler Fitting
(Web B3 / DL Exp 1).

Implements four explicit audio transformations shared identically between model training and
FastAPI live inference:
  1. 16 kHz mono standardization + peak amplitude normalization
  2. Fixed 4.0-second (64,000-sample) crop or repeat-padding
  3. 80-bin Log-Mel Spectrogram + Delta and Delta-Delta dynamic channels -> (3, 80, 401)
  4. Channel-and-frequency StandardScaler fitted strictly on training data and saved via joblib

When executed as a script, pre-caches LA train and dev Log-Mel spectrograms as compact float16
memory-mapped .npy arrays (~3.1 GB total) and fits/saves artifacts/mel_scaler.joblib.
"""

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torchaudio
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

logging.basicConfig(level=logging.INFO, format="%(asctime)s [FEATURES] %(levelname)s: %(message)s")
logger = logging.getLogger("voxbank.features")

PROCESSED_DIR = Path(os.getenv("VOXBANK_PROCESSED_DIR", "data/processed"))
CACHE_DIR = Path(os.getenv("VOXBANK_CACHE_DIR", "artifacts/cache"))
ARTIFACTS_DIR = Path(os.getenv("VOXBANK_ARTIFACTS_DIR", "artifacts"))

# Locked audio & spectrogram hyperparameters (identical across Conv-BiLSTM-Attn, Conformer, FastAPI)
SAMPLE_RATE = 16000
CLIP_SECONDS = 4.0
TARGET_SAMPLES = int(SAMPLE_RATE * CLIP_SECONDS)  # 64,000 samples -> 401 Mel frames
N_FFT = 512
WIN_LENGTH = 400   # 25 ms
HOP_LENGTH = 160   # 10 ms
N_MELS = 80
N_FRAMES = (TARGET_SAMPLES // HOP_LENGTH) + 1  # 401


# --- Transform 1 & 2: Waveform Standardization + Fixed 4.0s Length ---
def load_and_standardize_waveform(audio_path: str, random_crop: bool = False) -> torch.Tensor:
    """Load audio via torchaudio, convert to 16 kHz mono, peak-normalize, and fix length to 4.0s."""
    wav, sr = torchaudio.load(audio_path)

    # Convert multi-channel to mono
    if wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)

    # Resample to 16 kHz if needed (critical for live browser microphone uploads)
    if sr != SAMPLE_RATE:
        wav = torchaudio.functional.resample(wav, orig_freq=sr, new_freq=SAMPLE_RATE)

    # Peak amplitude normalization (prevents volume differences between studio and laptop mics)
    peak = wav.abs().max()
    if peak > 1e-6:
        wav = wav / peak

    # Fixed 4.0s length: repeat-pad short clips, center-crop (or random-crop) long clips
    num_samples = wav.shape[1]
    if num_samples < TARGET_SAMPLES:
        repeats = (TARGET_SAMPLES // num_samples) + 1
        wav = wav.repeat(1, repeats)[:, :TARGET_SAMPLES]
    elif num_samples > TARGET_SAMPLES:
        if random_crop:
            start = int(torch.randint(0, num_samples - TARGET_SAMPLES + 1, (1,)).item())
        else:
            start = (num_samples - TARGET_SAMPLES) // 2
        wav = wav[:, start : start + TARGET_SAMPLES]

    return wav.squeeze(0)  # shape: (64000,)


# --- Transform 3 & 4: Log-Mel + Deltas + Joblib StandardScaler ---
class AudioFeatureExtractor(torch.nn.Module):
    """
    Reusable GPU/CPU feature module for both training and FastAPI live inference.
    Converts waveforms -> Log-Mel (80, 401) -> 3-channel [Log-Mel, Delta, Delta-Delta] (3, 80, 401)
    and applies the training-fitted joblib StandardScaler.
    """

    def __init__(self, scaler_path: str | Path | None = None):
        super().__init__()
        self.mel_spec = torchaudio.transforms.MelSpectrogram(
            sample_rate=SAMPLE_RATE,
            n_fft=N_FFT,
            win_length=WIN_LENGTH,
            hop_length=HOP_LENGTH,
            n_mels=N_MELS,
            power=2.0,
        )
        self.amp_to_db = torchaudio.transforms.AmplitudeToDB(stype="power", top_db=80.0)

        # Registered buffers automatically move to GPU when .to(device) is called
        self.register_buffer("scaler_mean", torch.zeros(1, 3, N_MELS, 1))
        self.register_buffer("scaler_scale", torch.ones(1, 3, N_MELS, 1))
        self.scaler_loaded = False

        if scaler_path is not None and Path(scaler_path).exists():
            self.load_scaler(scaler_path)

    def load_scaler(self, scaler_path: str | Path) -> None:
        """Load training-fitted sklearn StandardScaler from joblib into GPU-ready buffers."""
        scaler: StandardScaler = joblib.load(scaler_path)
        mean = torch.tensor(scaler.mean_, dtype=torch.float32).view(1, 3, N_MELS, 1)
        scale = torch.tensor(scaler.scale_, dtype=torch.float32).view(1, 3, N_MELS, 1)
        scale = torch.clamp(scale, min=1e-6)
        self.scaler_mean.copy_(mean)
        self.scaler_scale.copy_(scale)
        self.scaler_loaded = True

    def waveform_to_logmel(self, waveforms: torch.Tensor) -> torch.Tensor:
        """Transform 1-channel waveforms (B, 64000) -> Log-Mel (B, 80, 401)."""
        mel = self.mel_spec(waveforms)
        return self.amp_to_db(mel)

    def logmel_to_3ch_normalized(self, log_mel: torch.Tensor) -> torch.Tensor:
        """
        Transform cached Log-Mel (B, 80, 401) -> normalized 3-channel tensor (B, 3, 80, 401)
        containing [static Log-Mel, Delta, Delta-Delta].
        """
        delta1 = torchaudio.functional.compute_deltas(log_mel)
        delta2 = torchaudio.functional.compute_deltas(delta1)
        feat = torch.stack([log_mel, delta1, delta2], dim=1)  # (B, 3, 80, 401)
        if self.scaler_loaded:
            feat = (feat - self.scaler_mean) / self.scaler_scale
        return feat

    @torch.no_grad()
    def extract_single_file(self, audio_path: str, device: str = "cpu") -> torch.Tensor:
        """End-to-end single-file extraction used by FastAPI POST /predict -> (1, 3, 80, 401)."""
        wav = load_and_standardize_waveform(audio_path, random_crop=False).unsqueeze(0).to(device)
        log_mel = self.waveform_to_logmel(wav)
        return self.logmel_to_3ch_normalized(log_mel)


class RawAudioDataset(Dataset):
    """Parallel CPU loader used strictly during one-time feature caching."""

    def __init__(self, paths: list[str]):
        self.paths = paths

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        return load_and_standardize_waveform(self.paths[idx], random_crop=False)


def cache_partition_logmel(
    df: pd.DataFrame,
    out_npy: Path,
    extractor: AudioFeatureExtractor,
    device: torch.device,
    fit_scaler: bool = False,
    batch_size: int = 256,
    num_workers: int = 4,
) -> StandardScaler | None:
    """
    Extract 80-bin Log-Mel features in GPU batches, write them to a single contiguous float16
    .npy memmap file, and optionally fit sklearn StandardScaler strictly on training data.
    """
    n_samples = len(df)
    paths = df["audio_path"].tolist()
    loader = DataLoader(
        RawAudioDataset(paths),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    out_npy.parent.mkdir(parents=True, exist_ok=True)
    mmap = np.lib.format.open_memmap(
        str(out_npy), mode="w+", dtype=np.float16, shape=(n_samples, N_MELS, N_FRAMES)
    )

    scaler = StandardScaler() if fit_scaler else None
    offset = 0
    t0 = time.time()

    with torch.no_grad():
        for batch_idx, wavs in enumerate(loader):
            wavs = wavs.to(device, non_blocking=True)
            log_mel = extractor.waveform_to_logmel(wavs)  # (B, 80, 401)
            bsz = log_mel.shape[0]

            # Save compact float16 Log-Mel to memmap
            mmap[offset : offset + bsz] = log_mel.cpu().numpy().astype(np.float16)

            # Fit StandardScaler strictly on LA TRAIN across all 3 channels (240 dims)
            if scaler is not None:
                d1 = torchaudio.functional.compute_deltas(log_mel)
                d2 = torchaudio.functional.compute_deltas(d1)
                feat3 = torch.stack([log_mel, d1, d2], dim=1)  # (B, 3, 80, 401)
                # Subsample every 4th frame (still ~2.4M frames across train) for fast, exact stats
                sub = feat3[:, :, :, ::4].permute(0, 3, 1, 2).reshape(-1, 3 * N_MELS).cpu().numpy()
                scaler.partial_fit(sub)

            offset += bsz
            if (batch_idx + 1) % 25 == 0 or offset == n_samples:
                elapsed = time.time() - t0
                logger.info(f"[{out_npy.name}] {offset}/{n_samples} ({100*offset/n_samples:.1f}%) in {elapsed:.1f}s")

    mmap.flush()
    del mmap
    return scaler


def run_feature_pipeline() -> dict:
    """Cache LA train + dev Log-Mel tensors and fit/save mel_scaler.joblib strictly on LA train."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Running Stage 3 Feature Pipeline on device: {device}")

    la_df = pd.read_csv(PROCESSED_DIR / "la_clean.csv")
    la_train = la_df[la_df["partition"] == "train"].reset_index(drop=True)
    la_dev = la_df[la_df["partition"] == "dev"].reset_index(drop=True)

    # Save exact row-aligned indices so cached .npy rows always match labels 1-to-1
    la_train.to_csv(PROCESSED_DIR / "la_train_clean.csv", index=False)
    la_dev.to_csv(PROCESSED_DIR / "la_dev_clean.csv", index=False)
    la_df[la_df["partition"] == "eval"].reset_index(drop=True).to_csv(
        PROCESSED_DIR / "la_eval_clean.csv", index=False
    )

    extractor = AudioFeatureExtractor().to(device)

    # 1. Cache LA Train + Fit StandardScaler strictly on LA Train
    train_npy = CACHE_DIR / "la_train_mel.npy"
    scaler = cache_partition_logmel(la_train, train_npy, extractor, device, fit_scaler=True)

    scaler_path = ARTIFACTS_DIR / "mel_scaler.joblib"
    joblib.dump(scaler, scaler_path)
    logger.info(f"Saved training-fitted StandardScaler to {scaler_path}")

    # 2. Cache LA Dev (scaler is NOT refitted!)
    dev_npy = CACHE_DIR / "la_dev_mel.npy"
    cache_partition_logmel(la_dev, dev_npy, extractor, device, fit_scaler=False)

    # 3. Verify round-trip single-file inference matches FastAPI usage
    extractor.load_scaler(scaler_path)
    sample_tensor = extractor.extract_single_file(la_dev.iloc[0]["audio_path"], device=str(device))

    summary = {
        "sample_rate": SAMPLE_RATE,
        "clip_seconds": CLIP_SECONDS,
        "feature_shape_3ch": [3, N_MELS, N_FRAMES],
        "la_train_cache": str(train_npy),
        "la_train_shape": [len(la_train), N_MELS, N_FRAMES],
        "la_train_size_gb": round(train_npy.stat().st_size / 1e9, 3),
        "la_dev_cache": str(dev_npy),
        "la_dev_shape": [len(la_dev), N_MELS, N_FRAMES],
        "la_dev_size_gb": round(dev_npy.stat().st_size / 1e9, 3),
        "scaler_path": str(scaler_path),
        "scaler_feature_dims": int(scaler.mean_.shape[0]),
        "scaler_n_frames_fitted": int(scaler.n_samples_seen_),
        "verify_single_file_shape": list(sample_tensor.shape),
        "verify_single_file_mean": round(float(sample_tensor.mean().item()), 4),
        "verify_single_file_std": round(float(sample_tensor.std().item()), 4),
    }
    with open(ARTIFACTS_DIR / "features_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n=== STAGE 3 FEATURE PIPELINE SUMMARY ===")
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    run_feature_pipeline()