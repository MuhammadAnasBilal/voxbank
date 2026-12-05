from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchaudio
from torch.utils.data import DataLoader, Dataset

THIS_DIR = Path(__file__).resolve().parent
for candidate in [THIS_DIR, THIS_DIR.parent / "pipeline", THIS_DIR.parent / "training"]:
    if candidate.exists() and str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from checkpoint import save_checkpoint
from evaluate import evaluate_spoof_predictions, save_metrics_report
from features import AudioFeatureExtractor, N_MELS
from model import build_spoof_model, count_parameters


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def mel_bin_center_freqs(n_mels: int = 80, f_min: float = 0.0, f_max: float = 8000.0) -> torch.Tensor:
    mel_min = 2595.0 * np.log10(1.0 + f_min / 700.0)
    mel_max = 2595.0 * np.log10(1.0 + f_max / 700.0)
    mels = np.linspace(mel_min, mel_max, n_mels)
    freqs = 700.0 * (10.0 ** (mels / 2595.0) - 1.0)
    return torch.tensor(freqs, dtype=torch.float32)


def simulate_phone_speaker_logmel(mel_batch: torch.Tensor, freqs_hz: torch.Tensor) -> torch.Tensor:
    bsz = mel_batch.size(0)
    device = mel_batch.device
    f = freqs_hz.to(device).view(1, -1)

    fc_low = torch.empty(bsz, 1, device=device).uniform_(240.0, 480.0)
    bass_drop_db = torch.empty(bsz, 1, device=device).uniform_(14.0, 28.0)
    low_slope = torch.sigmoid((fc_low - f) / 55.0)
    curve = -bass_drop_db * low_slope

    mid_center = torch.empty(bsz, 1, device=device).uniform_(1400.0, 2600.0)
    mid_width = torch.empty(bsz, 1, device=device).uniform_(600.0, 1200.0)
    mid_boost_db = torch.empty(bsz, 1, device=device).uniform_(2.5, 7.5)
    curve = curve + mid_boost_db * torch.exp(-0.5 * ((f - mid_center) / mid_width) ** 2)

    fc_high = torch.empty(bsz, 1, device=device).uniform_(4200.0, 6200.0)
    high_drop_db = torch.empty(bsz, 1, device=device).uniform_(1.0, 5.5)
    high_slope = torch.sigmoid((f - fc_high) / 450.0)
    curve = curve - high_drop_db * high_slope

    curve = curve - curve.mean(dim=1, keepdim=True)
    return mel_batch + curve.unsqueeze(-1)


class MultiCachedMelDataset(Dataset):
    def __init__(self, sources: list[tuple[str | Path, np.ndarray]]):
        self.npy_paths = [str(p) for p, _ in sources]
        self.label_arrays = [lbl.astype(np.int64) for _, lbl in sources]
        self.lengths = [len(lbl) for lbl in self.label_arrays]
        self.cum_lengths = np.cumsum(self.lengths)
        self._mmaps: list[np.ndarray] | None = None

    def __len__(self) -> int:
        return int(self.cum_lengths[-1])

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        if self._mmaps is None:
            self._mmaps = [np.load(p, mmap_mode="r") for p in self.npy_paths]
        src_idx = int(np.searchsorted(self.cum_lengths, idx, side="right"))
        prev_total = int(self.cum_lengths[src_idx - 1]) if src_idx > 0 else 0
        local_idx = idx - prev_total
        mel = np.array(self._mmaps[src_idx][local_idx], dtype=np.float32)
        return torch.from_numpy(mel), int(self.label_arrays[src_idx][local_idx])


@torch.no_grad()
def eval_cached(
    model: nn.Module,
    extractor: AudioFeatureExtractor,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    all_y, all_p = [], []
    for mel, labels in loader:
        mel = mel.to(device, non_blocking=True)
        feat = extractor.logmel_to_3ch_normalized(mel)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(feat)
            probs = torch.softmax(logits.float(), dim=-1)[:, 1]
        all_y.append(labels.numpy())
        all_p.append(probs.cpu().numpy())
    return np.concatenate(all_y), np.concatenate(all_p)


@torch.no_grad()
def test_live_wavs(
    model: nn.Module,
    extractor: AudioFeatureExtractor,
    threshold: float,
    live_dir: Path,
    device: torch.device,
) -> None:
    if not live_dir.exists():
        print(f"[LIVE TEST] Folder not found: {live_dir}")
        return
    wavs = sorted([p for p in live_dir.rglob("*.wav") if p.is_file()])
    if not wavs:
        print(f"[LIVE TEST] No .wav files found in {live_dir}")
        return

    model.eval()
    print(f"\n=== LIVE .WAV TEST AFTER PHONE-REPLAY ADAPTATION (thr={threshold:.4f}) ===")
    for fpath in wavs:
        t0 = time.perf_counter()
        feat = extractor.extract_single_file(str(fpath), device=str(device))
        logits = model(feat)[0]
        probs = torch.softmax(logits, dim=-1)
        ms = (time.perf_counter() - t0) * 1000.0
        z_r, z_s = float(logits[0].item()), float(logits[1].item())
        p_r, p_s = float(probs[0].item()), float(probs[1].item())
        pred = "SPOOF (BLOCKED)" if p_s >= threshold else "BONA FIDE (ALLOWED)"
        print(
            f"  {fpath.name:20s} | logits=[{z_r:+.3f}, {z_s:+.3f}] "
            f"| P(real)={p_r*100:6.2f}% | P(spoof)={p_s*100:6.2f}% | {pred} | {ms:.1f} ms"
        )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--base_ckpt", type=str, default=os.getenv("VOXBANK_BASE_CKPT", "/kaggle/working/runs/exp4b_conformer_unified/ckpt_best.pt"))
    p.add_argument("--scaler_path", type=str, default=os.getenv("VOXBANK_UNIFIED_SCALER", "/kaggle/working/artifacts/mel_scaler_unified.joblib"))
    p.add_argument("--processed_dir", type=str, default=os.getenv("VOXBANK_PROCESSED_DIR", "/kaggle/working/data/processed"))
    p.add_argument("--cache_dir", type=str, default=os.getenv("VOXBANK_CACHE_DIR", "/kaggle/working/artifacts/cache"))
    p.add_argument("--live_dir", type=str, default="/kaggle/input/datasets/anasbilal64/voxbank-live-test-new")
    p.add_argument("--out_dir", type=str, default="/kaggle/working/runs/exp4c_conformer_phone_adapted")
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--phone_aug_prob", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    processed_dir = Path(args.processed_dir)
    cache_dir = Path(args.cache_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    la_train_y = pd.read_csv(processed_dir / "la_train_clean.csv")["label"].to_numpy(dtype=np.int64)
    pa_train_y = pd.read_csv(processed_dir / "pa_train_clean.csv")["label"].to_numpy(dtype=np.int64)
    la_dev_y = pd.read_csv(processed_dir / "la_dev_clean.csv")["label"].to_numpy(dtype=np.int64)
    pa_dev_y = pd.read_csv(processed_dir / "pa_dev_clean.csv")["label"].to_numpy(dtype=np.int64)

    train_ds = MultiCachedMelDataset([(cache_dir / "la_train_mel.npy", la_train_y), (cache_dir / "pa_train_mel.npy", pa_train_y)])
    la_dev_ds = MultiCachedMelDataset([(cache_dir / "la_dev_mel.npy", la_dev_y)])
    pa_dev_ds = MultiCachedMelDataset([(cache_dir / "pa_dev_mel.npy", pa_dev_y)])

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=use_amp)
    la_dev_loader = DataLoader(la_dev_ds, batch_size=256, shuffle=False, num_workers=2, pin_memory=use_amp)
    pa_dev_loader = DataLoader(pa_dev_ds, batch_size=256, shuffle=False, num_workers=2, pin_memory=use_amp)

    extractor = AudioFeatureExtractor(scaler_path=args.scaler_path).to(device)
    extractor.eval()

    base_ckpt = torch.load(args.base_ckpt, map_location=device, weights_only=False)
    arch = base_ckpt["config"]["arch"]
    model = build_spoof_model(arch).to(device)
    model.load_state_dict(base_ckpt["model_state_dict"])

    freqs_hz = mel_bin_center_freqs(N_MELS).to(device)
    freq_mask = torchaudio.transforms.FrequencyMasking(freq_mask_param=12, iid_masks=True).to(device)
    time_mask = torchaudio.transforms.TimeMasking(time_mask_param=40, iid_masks=True).to(device)

    class_weights = torch.tensor([5.5, 0.55], dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    grad_scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    config = vars(args).copy()
    config["arch"] = arch
    config.update(count_parameters(model))

    best_mean_eer = 1.0
    best_threshold = 0.5
    history: list[dict[str, Any]] = []
    global_step = 0

    print(f"[START PHONE ADAPTATION] base={args.base_ckpt} | epochs={args.epochs} | lr={args.lr} | device={device}")

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        total_loss = 0.0
        total_samples = 0

        for mel, labels in train_loader:
            mel = mel.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            with torch.no_grad():
                real_mask = labels == 0
                if real_mask.any():
                    real_mels = mel[real_mask]
                    n_aug = max(1, int(round(real_mels.size(0) * args.phone_aug_prob)))
                    perm = torch.randperm(real_mels.size(0), device=device)[:n_aug]
                    phone_spoof_mels = simulate_phone_speaker_logmel(real_mels[perm], freqs_hz)
                    phone_spoof_labels = torch.ones(n_aug, dtype=torch.long, device=device)
                    mel = torch.cat([mel, phone_spoof_mels], dim=0)
                    labels = torch.cat([labels, phone_spoof_labels], dim=0)

                feat = extractor.logmel_to_3ch_normalized(mel)
                feat = feat + torch.randn_like(feat) * 0.05
                feat = freq_mask(feat)
                feat = time_mask(feat)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(feat)
                loss = criterion(logits, labels)

            grad_scaler.scale(loss).backward()
            grad_scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            grad_scaler.step(optimizer)
            grad_scaler.update()

            bsz = labels.size(0)
            total_loss += float(loss.item()) * bsz
            total_samples += bsz
            global_step += 1

        scheduler.step()
        train_loss = total_loss / max(total_samples, 1)

        la_y, la_p = eval_cached(model, extractor, la_dev_loader, device, use_amp)
        pa_y, pa_p = eval_cached(model, extractor, pa_dev_loader, device, use_amp)
        la_m = evaluate_spoof_predictions(la_y, la_p)
        pa_m = evaluate_spoof_predictions(pa_y, pa_p)
        comb_m = evaluate_spoof_predictions(np.concatenate([la_y, pa_y]), np.concatenate([la_p, pa_p]))
        mean_eer = 0.5 * (la_m["eer"] + pa_m["eer"])
        elapsed = time.perf_counter() - t0

        row = {
            "epoch": epoch,
            "train_loss": round(train_loss, 5),
            "la_dev_eer_percent": la_m["eer_percent"],
            "pa_dev_eer_percent": pa_m["eer_percent"],
            "mean_dev_eer_percent": round(mean_eer * 100.0, 3),
            "unified_threshold": comb_m["threshold"],
            "epoch_sec": round(elapsed, 1),
        }
        history.append(row)

        is_best = mean_eer < best_mean_eer
        if is_best:
            best_mean_eer = mean_eer
            best_threshold = comb_m["threshold"]
            save_checkpoint(
                out_dir / "ckpt_best.pt", epoch, global_step, model, optimizer, scheduler, grad_scaler,
                best_mean_eer, best_threshold, history, config, "exp4c_phone_adapted_v1",
            )
            save_metrics_report(
                model_name=arch,
                model_version="exp4c_phone_adapted_v1",
                metrics=comb_m,
                out_path=out_dir / "dev_metrics_best.json",
                extra={"la_dev_eer_percent": la_m["eer_percent"], "pa_dev_eer_percent": pa_m["eer_percent"]},
            )

        with open(out_dir / "history.json", "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

        star = " *BEST*" if is_best else ""
        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} | train_loss={train_loss:.4f} "
            f"| LA_EER={la_m['eer_percent']:5.2f}% | PA_EER={pa_m['eer_percent']:5.2f}% "
            f"| Mean_EER={mean_eer*100:5.2f}% | Thr={comb_m['threshold']:.4f} | {elapsed:.1f}s{star}"
        )

    best_ckpt = torch.load(out_dir / "ckpt_best.pt", map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])
    test_live_wavs(model, extractor, float(best_ckpt["best_threshold"]), Path(args.live_dir), device)


if __name__ == "__main__":
    main()