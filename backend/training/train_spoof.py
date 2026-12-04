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

from checkpoint import TimeBudgetGuard, load_checkpoint, save_checkpoint
from evaluate import evaluate_spoof_predictions, save_metrics_report
from features import AudioFeatureExtractor
from model import build_spoof_model, count_parameters


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def stratified_indices(labels: np.ndarray, subset_size: int | None, seed: int) -> np.ndarray:
    n = len(labels)
    if subset_size is None or subset_size <= 0 or subset_size >= n:
        return np.arange(n, dtype=np.int64)
    rng = np.random.default_rng(seed)
    idx0 = np.where(labels == 0)[0]
    idx1 = np.where(labels == 1)[0]
    ratio0 = len(idx0) / n
    n0 = max(20, min(len(idx0), int(round(subset_size * ratio0))))
    n1 = max(20, min(len(idx1), subset_size - n0))
    pick0 = rng.choice(idx0, size=n0, replace=False)
    pick1 = rng.choice(idx1, size=n1, replace=False)
    picked = np.concatenate([pick0, pick1])
    rng.shuffle(picked)
    return picked.astype(np.int64)


class CachedMelDataset(Dataset):
    def __init__(self, npy_path: str | Path, labels: np.ndarray, indices: np.ndarray):
        self.npy_path = str(npy_path)
        self.labels = labels.astype(np.int64)
        self.indices = indices.astype(np.int64)
        self._mmap = None

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        if self._mmap is None:
            self._mmap = np.load(self.npy_path, mmap_mode="r")
        real_idx = int(self.indices[idx])
        mel = np.array(self._mmap[real_idx], dtype=np.float32)
        return torch.from_numpy(mel), int(self.labels[real_idx])


def build_optimizer(name: str, params: Any, lr: float, weight_decay: float) -> torch.optim.Optimizer:
    name = name.lower().strip()
    if name == "adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
    if name == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=0.0, weight_decay=weight_decay)
    if name == "sgd_momentum":
        return torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=weight_decay)
    raise ValueError(f"Unsupported optimizer: {name}")


def run_epoch_train(
    model: nn.Module,
    extractor: AudioFeatureExtractor,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    grad_scaler: torch.amp.GradScaler,
    device: torch.device,
    use_amp: bool,
    spec_augment: bool,
    noise_std: float,
    global_step: int,
) -> tuple[float, int]:
    model.train()
    freq_mask = torchaudio.transforms.FrequencyMasking(freq_mask_param=12).to(device) if spec_augment else None
    time_mask = torchaudio.transforms.TimeMasking(time_mask_param=40).to(device) if spec_augment else None

    total_loss = 0.0
    total_samples = 0

    for mel, labels in loader:
        mel = mel.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with torch.no_grad():
            if noise_std > 0.0:
                mel = mel + torch.randn_like(mel) * noise_std
            feat = extractor.logmel_to_3ch_normalized(mel)
            if spec_augment:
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

    return total_loss / max(total_samples, 1), global_step


@torch.no_grad()
def run_epoch_eval(
    model: nn.Module,
    extractor: AudioFeatureExtractor,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool,
) -> tuple[float, dict[str, Any]]:
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_probs = []
    all_labels = []

    for mel, labels in loader:
        mel = mel.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        feat = extractor.logmel_to_3ch_normalized(mel)

        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(feat)
            loss = criterion(logits, labels)
            probs = torch.softmax(logits.float(), dim=-1)[:, 1]

        bsz = labels.size(0)
        total_loss += float(loss.item()) * bsz
        total_samples += bsz
        all_probs.append(probs.cpu().numpy())
        all_labels.append(labels.cpu().numpy())

    y_true = np.concatenate(all_labels)
    y_probs = np.concatenate(all_probs)
    metrics = evaluate_spoof_predictions(y_true, y_probs)
    return total_loss / max(total_samples, 1), metrics


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--arch", type=str, required=True, choices=["baseline_lstm", "conv_bilstm_attn", "conformer_spoof"])
    p.add_argument("--optimizer", type=str, default="adam", choices=["adam", "sgd", "sgd_momentum"])
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--scheduler", type=str, default="cosine", choices=["cosine", "none"])
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--subset", type=int, default=0)
    p.add_argument("--spec_augment", action="store_true")
    p.add_argument("--noise_std", type=float, default=0.0)
    p.add_argument("--no_class_weight", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--max_minutes", type=float, default=0.0)
    p.add_argument("--model_version", type=str, default="la_v1")
    p.add_argument("--train_csv", type=str, default=os.getenv("VOXBANK_TRAIN_CSV", "/kaggle/working/data/processed/la_train_clean.csv"))
    p.add_argument("--dev_csv", type=str, default=os.getenv("VOXBANK_DEV_CSV", "/kaggle/working/data/processed/la_dev_clean.csv"))
    p.add_argument("--train_npy", type=str, default=os.getenv("VOXBANK_TRAIN_NPY", "/kaggle/working/artifacts/cache/la_train_mel.npy"))
    p.add_argument("--dev_npy", type=str, default=os.getenv("VOXBANK_DEV_NPY", "/kaggle/working/artifacts/cache/la_dev_mel.npy"))
    p.add_argument("--scaler_path", type=str, default=os.getenv("VOXBANK_SCALER_PATH", "/kaggle/working/artifacts/mel_scaler.joblib"))
    p.add_argument("--out_dir", type=str, required=True)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(args.train_csv)
    dev_df = pd.read_csv(args.dev_csv)
    train_labels = train_df["label"].to_numpy(dtype=np.int64)
    dev_labels = dev_df["label"].to_numpy(dtype=np.int64)

    train_idx = stratified_indices(train_labels, args.subset if args.subset > 0 else None, args.seed)
    dev_idx = stratified_indices(dev_labels, args.subset if args.subset > 0 else None, args.seed + 1)

    train_ds = CachedMelDataset(args.train_npy, train_labels, train_idx)
    dev_ds = CachedMelDataset(args.dev_npy, dev_labels, dev_idx)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=use_amp, drop_last=False
    )
    dev_loader = DataLoader(
        dev_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=use_amp
    )

    extractor = AudioFeatureExtractor(scaler_path=args.scaler_path).to(device)
    extractor.eval()

    model = build_spoof_model(args.arch).to(device)
    param_info = count_parameters(model)

    if args.no_class_weight:
        class_weights = torch.ones(2, dtype=torch.float32, device=device)
    else:
        sub_labels = train_labels[train_idx]
        counts = np.bincount(sub_labels, minlength=2)
        w = len(sub_labels) / (2.0 * np.maximum(counts, 1))
        class_weights = torch.tensor(w, dtype=torch.float32, device=device)

    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = build_optimizer(args.optimizer, model.parameters(), args.lr, args.weight_decay)
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1), eta_min=1e-6)
        if args.scheduler == "cosine"
        else None
    )
    grad_scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    config = vars(args).copy()
    config.update(param_info)
    config["class_weights"] = [round(float(x), 4) for x in class_weights.cpu().tolist()]
    config["device_name"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"

    start_epoch = 1
    global_step = 0
    best_val_eer = 1.0
    best_threshold = 0.5
    history: list[dict[str, Any]] = []

    last_ckpt = out_dir / "ckpt_last.pt"
    best_ckpt = out_dir / "ckpt_best.pt"

    if args.resume and last_ckpt.exists():
        state = load_checkpoint(last_ckpt, model, optimizer, scheduler, grad_scaler, device=device)
        start_epoch = state["start_epoch"]
        global_step = state["global_step"]
        best_val_eer = state["best_val_eer"]
        best_threshold = state["best_threshold"]
        history = state["history"]
        print(f"[RESUME] Loaded {last_ckpt} -> continuing at epoch {start_epoch}/{args.epochs} (best_val_eer={best_val_eer*100:.2f}%)")

    guard = TimeBudgetGuard(args.max_minutes if args.max_minutes > 0 else None)
    print(
        f"[START] arch={args.arch} | opt={args.optimizer} | lr={args.lr} | params={param_info['trainable_params']:,} "
        f"| train={len(train_ds)} | dev={len(dev_ds)} | weights={config['class_weights']} | device={config['device_name']}"
    )

    if start_epoch > args.epochs:
        print(f"[DONE] Already completed {args.epochs} epochs.")
        return

    current_epoch = start_epoch - 1
    try:
        for epoch in range(start_epoch, args.epochs + 1):
            current_epoch = epoch
            t0 = time.perf_counter()
            train_loss, global_step = run_epoch_train(
                model, extractor, train_loader, criterion, optimizer, grad_scaler,
                device, use_amp, args.spec_augment, args.noise_std, global_step,
            )
            val_loss, val_metrics = run_epoch_eval(model, extractor, dev_loader, criterion, device, use_amp)
            if scheduler is not None:
                scheduler.step()

            elapsed = time.perf_counter() - t0
            current_lr = optimizer.param_groups[0]["lr"]
            val_eer = val_metrics["eer"]

            row = {
                "epoch": epoch,
                "train_loss": round(train_loss, 5),
                "val_loss": round(val_loss, 5),
                "val_eer_percent": val_metrics["eer_percent"],
                "val_roc_auc": val_metrics["roc_auc"],
                "val_balanced_acc": val_metrics["balanced_accuracy"],
                "val_f1": val_metrics["f1_score"],
                "val_threshold": val_metrics["threshold"],
                "lr": round(current_lr, 7),
                "epoch_sec": round(elapsed, 2),
            }
            history.append(row)

            is_best = val_eer < best_val_eer
            if is_best:
                best_val_eer = val_eer
                best_threshold = val_metrics["threshold"]
                save_checkpoint(
                    best_ckpt, epoch, global_step, model, optimizer, scheduler, grad_scaler,
                    best_val_eer, best_threshold, history, config, args.model_version,
                )
                save_metrics_report(
                    model_name=args.arch,
                    model_version=args.model_version,
                    metrics=val_metrics,
                    out_path=out_dir / "dev_metrics_best.json",
                    extra={"config": config, "best_epoch": epoch},
                )

            save_checkpoint(
                last_ckpt, epoch, global_step, model, optimizer, scheduler, grad_scaler,
                best_val_eer, best_threshold, history, config, args.model_version,
            )
            with open(out_dir / "history.json", "w", encoding="utf-8") as f:
                json.dump(history, f, indent=2)

            peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if torch.cuda.is_available() else 0.0
            star = " *BEST*" if is_best else ""
            print(
                f"Epoch {epoch:02d}/{args.epochs:02d} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f} "
                f"| val_EER={val_metrics['eer_percent']:6.2f}% | AUC={val_metrics['roc_auc']:.4f} "
                f"| BalAcc={val_metrics['balanced_accuracy']:.4f} | {elapsed:.1f}s | VRAM={peak_mb:.0f}MB{star}"
            )

            if guard.exceeded():
                print(f"[TIME GUARD] Reached {guard.elapsed_minutes():.1f} min. Checkpoint saved cleanly at epoch {epoch}.")
                break
    except KeyboardInterrupt:
        print(f"\n[INTERRUPTED] Saving ckpt_last.pt at epoch {current_epoch} before exit...")
        save_checkpoint(
            last_ckpt, max(current_epoch, 0), global_step, model, optimizer, scheduler, grad_scaler,
            best_val_eer, best_threshold, history, config, args.model_version,
        )

    print(f"[FINISHED] Best dev EER: {best_val_eer*100:.2f}% (threshold={best_threshold:.4f}) | Saved in: {out_dir}")


if __name__ == "__main__":
    main()