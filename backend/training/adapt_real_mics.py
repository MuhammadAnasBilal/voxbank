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
from features import AudioFeatureExtractor, N_MELS, cache_partition_logmel, load_and_standardize_waveform
from model import build_spoof_model, count_parameters


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def valid_cache(npy_path: Path, expected_rows: int) -> bool:
    if not npy_path.exists():
        return False
    try:
        arr = np.load(npy_path, mmap_mode="r")
        return arr.shape[0] == expected_rows and arr.shape[1] == N_MELS
    except Exception:
        return False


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
def score_hybrid_clip(
    model: nn.Module,
    extractor: AudioFeatureExtractor,
    threshold: float,
    audio_path: str,
    device: torch.device,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    wav = load_and_standardize_waveform(audio_path, random_crop=False)
    spec = torch.abs(torch.fft.rfft(wav))
    freqs = torch.fft.rfftfreq(len(wav), d=1.0 / 16000.0)
    total = float(spec.sum().item()) + 1e-8

    bass_pct = float(spec[freqs < 250.0].sum().item()) / total * 100.0
    mid_pct = float(spec[(freqs >= 1000.0) & (freqs < 4000.0)].sum().item()) / total * 100.0
    l2 = (bass_pct < 6.0) and (mid_pct > 55.0)

    feat = extractor.extract_single_file(audio_path, device=str(device))
    logits = model(feat)[0]
    probs = torch.softmax(logits, dim=-1)
    p_spoof = float(probs[1].item())
    l1 = p_spoof >= threshold
    ms = (time.perf_counter() - t0) * 1000.0

    if l1 and l2:
        reason = "L1+L2"
    elif l1:
        reason = "L1_Neural"
    elif l2:
        reason = "L2_PhoneGuard"
    else:
        reason = "ALLOWED"

    return {
        "p_spoof": p_spoof,
        "bass_pct": bass_pct,
        "mid_pct": mid_pct,
        "blocked": l1 or l2,
        "reason": reason,
        "ms": ms,
    }


def run_stress_suite(
    model: nn.Module,
    extractor: AudioFeatureExtractor,
    threshold: float,
    processed_dir: Path,
    live_dir: Path,
    device: torch.device,
) -> None:
    model.eval()
    print(f"\n=== 1. LIVE .WAV TEST (thr={threshold:.4f}) ===")
    if live_dir.exists():
        for fpath in sorted([p for p in live_dir.rglob("*") if p.is_file() and p.suffix.lower() in {".wav", ".flac"}]):
            r = score_hybrid_clip(model, extractor, threshold, str(fpath), device)
            print(
                f"  {fpath.name:24s} | P(spoof)={r['p_spoof']*100:6.2f}% | <250Hz={r['bass_pct']:5.2f}% "
                f"| 1k-4kHz={r['mid_pct']:5.2f}% | {r['reason']:14s} | {r['ms']:.1f} ms"
            )

    print("\n=== 2. 300-CLIP REAL-WORLD & UNSEEN STRESS TEST ===")
    ind_test = pd.read_csv(processed_dir / "ind_test.csv")
    la_eval = pd.read_csv(processed_dir / "la_eval_clean.csv")
    pa_eval = pd.read_csv(processed_dir / "pa_eval_clean.csv")

    groups = [
        ("Unseen Real South Asian Mics", ind_test.sample(n=min(100, len(ind_test)), random_state=42)["audio_path"].tolist(), False),
        ("Unseen PA Eval REPLAY Spoofs", pa_eval[pa_eval["label"] == 1].sample(n=100, random_state=42)["audio_path"].tolist(), True),
        ("Unseen LA Eval DIGITAL Fakes", la_eval[la_eval["label"] == 1].sample(n=100, random_state=42)["audio_path"].tolist(), True),
    ]

    for gname, paths, expect_blocked in groups:
        correct = l1_c = l2_c = both_c = 0
        times = []
        for p in paths:
            r = score_hybrid_clip(model, extractor, threshold, p, device)
            times.append(r["ms"])
            if r["blocked"] == expect_blocked:
                correct += 1
            if r["reason"] == "L1_Neural":
                l1_c += 1
            elif r["reason"] == "L2_PhoneGuard":
                l2_c += 1
            elif r["reason"] == "L1+L2":
                both_c += 1
        tag = "BLOCKED" if expect_blocked else "ALLOWED"
        print(
            f"  {gname:30s} | Correct({tag})={correct:3d}/{len(paths)} ({100.0*correct/len(paths):5.1f}%) "
            f"| L1={l1_c:2d}, L2={l2_c:2d}, Both={both_c:2d} | avg={float(np.mean(times)):.1f} ms"
        )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--base_ckpt", type=str, default=os.getenv("VOXBANK_BASE_CKPT", "/kaggle/working/runs/exp4b_conformer_unified/ckpt_best.pt"))
    p.add_argument("--scaler_path", type=str, default=os.getenv("VOXBANK_UNIFIED_SCALER", "/kaggle/working/artifacts/mel_scaler_unified.joblib"))
    p.add_argument("--processed_dir", type=str, default=os.getenv("VOXBANK_PROCESSED_DIR", "/kaggle/working/data/processed"))
    p.add_argument("--cache_dir", type=str, default=os.getenv("VOXBANK_CACHE_DIR", "/kaggle/working/artifacts/cache"))
    p.add_argument("--live_dir", type=str, default="/kaggle/input/datasets/anasbilal64/voxbank-live-test-new")
    p.add_argument("--out_dir", type=str, default="/kaggle/working/runs/exp4d_conformer_realmic_adapted")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-4)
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

    ind_train_df = pd.read_csv(processed_dir / "ind_train.csv")
    ind_train_npy = cache_dir / "ind_train_mel.npy"
    extractor = AudioFeatureExtractor(scaler_path=args.scaler_path).to(device)
    extractor.eval()

    if valid_cache(ind_train_npy, len(ind_train_df)):
        print(f"[CACHE] Reusing {ind_train_npy}")
    else:
        cache_partition_logmel(ind_train_df, ind_train_npy, extractor, device, fit_scaler=False, batch_size=256, num_workers=4)

    la_train_y = pd.read_csv(processed_dir / "la_train_clean.csv")["label"].to_numpy(dtype=np.int64)
    pa_train_y = pd.read_csv(processed_dir / "pa_train_clean.csv")["label"].to_numpy(dtype=np.int64)
    ind_train_y = np.zeros(len(ind_train_df), dtype=np.int64)

    la_dev_y = pd.read_csv(processed_dir / "la_dev_clean.csv")["label"].to_numpy(dtype=np.int64)
    pa_dev_y = pd.read_csv(processed_dir / "pa_dev_clean.csv")["label"].to_numpy(dtype=np.int64)

    train_sources = [
        (cache_dir / "la_train_mel.npy", la_train_y),
        (cache_dir / "pa_train_mel.npy", pa_train_y),
        (ind_train_npy, ind_train_y),
        (ind_train_npy, ind_train_y),
        (ind_train_npy, ind_train_y),
    ]
    train_ds = MultiCachedMelDataset(train_sources)
    la_dev_ds = MultiCachedMelDataset([(cache_dir / "la_dev_mel.npy", la_dev_y)])
    pa_dev_ds = MultiCachedMelDataset([(cache_dir / "pa_dev_mel.npy", pa_dev_y)])

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=use_amp)
    la_dev_loader = DataLoader(la_dev_ds, batch_size=256, shuffle=False, num_workers=2, pin_memory=use_amp)
    pa_dev_loader = DataLoader(pa_dev_ds, batch_size=256, shuffle=False, num_workers=2, pin_memory=use_amp)

    base_ckpt = torch.load(args.base_ckpt, map_location=device, weights_only=False)
    arch = base_ckpt["config"]["arch"]
    model = build_spoof_model(arch).to(device)
    model.load_state_dict(base_ckpt["model_state_dict"])

    all_train_y = np.concatenate([y for _, y in train_sources])
    counts = np.bincount(all_train_y, minlength=2)
    w = len(all_train_y) / (2.0 * np.maximum(counts, 1))
    class_weights = torch.tensor(w, dtype=torch.float32, device=device)

    freq_mask = torchaudio.transforms.FrequencyMasking(freq_mask_param=12, iid_masks=True).to(device)
    time_mask = torchaudio.transforms.TimeMasking(time_mask_param=40, iid_masks=True).to(device)

    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    grad_scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    config = vars(args).copy()
    config["arch"] = arch
    config["class_weights"] = [round(float(x), 4) for x in class_weights.cpu().tolist()]
    config.update(count_parameters(model))

    best_mean_eer = 1.0
    best_threshold = 0.5
    history: list[dict[str, Any]] = []
    global_step = 0

    print(f"[START REAL-MIC ADAPTATION] train={len(train_ds):,} | weights={config['class_weights']} | epochs={args.epochs}")

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        total_loss = 0.0
        total_samples = 0

        for mel, labels in train_loader:
            mel = mel.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            with torch.no_grad():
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
                best_mean_eer, best_threshold, history, config, "exp4d_realmic_adapted_v1",
            )
            save_metrics_report(
                model_name=arch,
                model_version="exp4d_realmic_adapted_v1",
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
    run_stress_suite(model, extractor, float(best_ckpt["best_threshold"]), processed_dir, Path(args.live_dir), device)


if __name__ == "__main__":
    main()