from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
from evaluate import evaluate_by_attack, evaluate_spoof_predictions, save_metrics_report
from features import AudioFeatureExtractor, load_and_standardize_waveform
from model import build_spoof_model, count_parameters


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def stratified_subset_indices(labels: np.ndarray, subset_size: int, seed: int) -> np.ndarray:
    n = len(labels)
    if subset_size <= 0 or subset_size >= n:
        return np.arange(n, dtype=np.int64)
    rng = np.random.default_rng(seed)
    idx0 = np.where(labels == 0)[0]
    idx1 = np.where(labels == 1)[0]
    ratio0 = len(idx0) / n
    n0 = max(100, min(len(idx0), int(round(subset_size * ratio0))))
    n1 = max(100, min(len(idx1), subset_size - n0))
    pick0 = rng.choice(idx0, size=n0, replace=False)
    pick1 = rng.choice(idx1, size=n1, replace=False)
    picked = np.sort(np.concatenate([pick0, pick1]))
    return picked.astype(np.int64)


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


class RawEvalDataset(Dataset):
    def __init__(self, paths: list[str]):
        self.paths = paths

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        return load_and_standardize_waveform(self.paths[idx], random_crop=False)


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
    freq_mask = torchaudio.transforms.FrequencyMasking(freq_mask_param=12, iid_masks=True).to(device) if spec_augment else None
    time_mask = torchaudio.transforms.TimeMasking(time_mask_param=40, iid_masks=True).to(device) if spec_augment else None

    total_loss = 0.0
    total_samples = 0

    for mel, labels in loader:
        mel = mel.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with torch.no_grad():
            feat = extractor.logmel_to_3ch_normalized(mel)
            if noise_std > 0.0:
                feat = feat + torch.randn_like(feat) * noise_std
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
def predict_cached_loader(
    model: nn.Module,
    extractor: AudioFeatureExtractor,
    loader: DataLoader,
    criterion: nn.Module | None,
    device: torch.device,
    use_amp: bool,
) -> tuple[float, np.ndarray, np.ndarray]:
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
            if criterion is not None:
                loss = criterion(logits, labels)
                total_loss += float(loss.item()) * labels.size(0)
            probs = torch.softmax(logits.float(), dim=-1)[:, 1]

        total_samples += labels.size(0)
        all_probs.append(probs.cpu().numpy())
        all_labels.append(labels.cpu().numpy())

    avg_loss = total_loss / max(total_samples, 1) if criterion is not None else 0.0
    return avg_loss, np.concatenate(all_labels), np.concatenate(all_probs)


@torch.no_grad()
def predict_raw_eval_multi(
    model_entries: dict[str, tuple[nn.Module, AudioFeatureExtractor]],
    paths: list[str],
    device: torch.device,
    batch_size: int = 256,
    num_workers: int = 4,
    label_tag: str = "eval",
) -> dict[str, np.ndarray]:
    for model, extractor in model_entries.values():
        model.eval()
        extractor.eval()
    use_amp = device.type == "cuda"
    loader = DataLoader(
        RawEvalDataset(paths),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=use_amp,
    )
    first_extractor = next(iter(model_entries.values()))[1]
    outputs: dict[str, list[np.ndarray]] = {k: [] for k in model_entries}
    n_total = len(paths)
    seen = 0
    t0 = time.perf_counter()

    for b_idx, wavs in enumerate(loader):
        wavs = wavs.to(device, non_blocking=True)
        log_mel = first_extractor.waveform_to_logmel(wavs)
        for name, (model, extractor) in model_entries.items():
            feat = extractor.logmel_to_3ch_normalized(log_mel)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(feat)
                probs = torch.softmax(logits.float(), dim=-1)[:, 1]
            outputs[name].append(probs.cpu().numpy())
        seen += wavs.size(0)
        if (b_idx + 1) % 25 == 0 or seen == n_total:
            elapsed = time.perf_counter() - t0
            print(f"[{label_tag}] {seen:,}/{n_total:,} ({100.0 * seen / n_total:.1f}%) in {elapsed:.1f}s")

    return {k: np.concatenate(v) for k, v in outputs.items()}


def plot_before_after(
    history: list[dict[str, Any]],
    comparison: dict[str, Any],
    fig_path: Path,
) -> None:
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(19, 5.2))

    epochs = [h["epoch"] for h in history]
    ax0 = axes[0]
    ax0.plot(epochs, [h["la_dev_eer_percent"] for h in history], marker="o", linewidth=2, color="#2E86AB", label="LA Dev EER%")
    ax0.plot(epochs, [h["pa_dev_eer_percent"] for h in history], marker="s", linewidth=2, color="#F4A261", label="PA Dev EER%")
    ax0.plot(epochs, [h["mean_dev_eer_percent"] for h in history], marker="^", linewidth=2, linestyle="--", color="#1B998B", label="Mean Dev EER%")
    ax0.set_title("Unified Conformer Training Curves (LA + PA + Aug)")
    ax0.set_xlabel("Epoch")
    ax0.set_ylabel("EER (%) - Lower is Better")
    ax0.grid(True, alpha=0.3)
    ax0.legend()

    ax1 = axes[1]
    splits = ["LA Dev", "PA Dev", "LA Eval\n(Unseen)", "PA Eval\n(Unseen 10k)"]
    before_vals = [
        comparison["before"]["la_dev"]["eer_percent"],
        comparison["before"]["pa_dev"]["eer_percent"],
        comparison["before"]["la_eval"]["eer_percent"],
        comparison["before"]["pa_eval"]["eer_percent"],
    ]
    after_vals = [
        comparison["after"]["la_dev"]["eer_percent"],
        comparison["after"]["pa_dev"]["eer_percent"],
        comparison["after"]["la_eval"]["eer_percent"],
        comparison["after"]["pa_eval"]["eer_percent"],
    ]
    x = np.arange(len(splits))
    w = 0.35
    b1 = ax1.bar(x - w / 2, before_vals, width=w, color="#E94F37", label="Before (LA-Only)")
    b2 = ax1.bar(x + w / 2, after_vals, width=w, color="#1B998B", label="After (Unified LA+PA+Aug)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(splits)
    ax1.set_ylabel("EER (%) - Lower is Better")
    ax1.set_title("Before vs. After Cross-Domain EER%")
    ax1.grid(True, axis="y", alpha=0.3)
    ax1.legend()
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.5, f"{h:.2f}%", ha="center", va="bottom", fontsize=8, fontweight="bold")

    ax2 = axes[2]
    pa_before_atk = comparison["before"]["pa_eval_per_attack"]
    pa_after_atk = comparison["after"]["pa_eval_per_attack"]
    atks = sorted(set(pa_before_atk.keys()) & set(pa_after_atk.keys()))
    xa = np.arange(len(atks))
    wa = 0.38
    ax2.bar(xa - wa / 2, [pa_before_atk[a]["eer_percent"] for a in atks], width=wa, color="#E94F37", label="Before (LA-Only)")
    ax2.bar(xa + wa / 2, [pa_after_atk[a]["eer_percent"] for a in atks], width=wa, color="#1B998B", label="After (Unified)")
    ax2.set_xticks(xa)
    ax2.set_xticklabels(atks)
    ax2.set_xlabel("PA Replay Condition")
    ax2.set_ylabel("EER (%) - Lower is Better")
    ax2.set_title("Unseen PA Eval Per-Attack EER% (Before vs. After)")
    ax2.grid(True, axis="y", alpha=0.3)
    ax2.legend()

    plt.tight_layout()
    plt.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved Before vs. After figure -> {fig_path}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--arch", type=str, default="conformer_spoof", choices=["conv_bilstm_attn", "conformer_spoof"])
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--spec_augment", action="store_true")
    p.add_argument("--noise_std", type=float, default=0.05)
    p.add_argument("--pa_eval_subset", type=int, default=10000)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--max_minutes", type=float, default=0.0)
    p.add_argument("--model_version", type=str, default="exp4b_conformer_unified_v1")
    p.add_argument("--processed_dir", type=str, default=os.getenv("VOXBANK_PROCESSED_DIR", "/kaggle/working/data/processed"))
    p.add_argument("--cache_dir", type=str, default=os.getenv("VOXBANK_CACHE_DIR", "/kaggle/working/artifacts/cache"))
    p.add_argument("--artifacts_dir", type=str, default=os.getenv("VOXBANK_ARTIFACTS_DIR", "/kaggle/working/artifacts"))
    p.add_argument("--before_run_dir", type=str, default=os.getenv("VOXBANK_BEFORE_DIR", "/kaggle/working/runs/exp4_conformer_spoof"))
    p.add_argument("--out_dir", type=str, default=os.getenv("VOXBANK_UNIFIED_OUT", "/kaggle/working/runs/exp4b_conformer_unified"))
    p.add_argument("--fig_dir", type=str, default=os.getenv("VOXBANK_FIG_DIR", "/kaggle/working/reports/figures"))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    processed_dir = Path(args.processed_dir)
    cache_dir = Path(args.cache_dir)
    artifacts_dir = Path(args.artifacts_dir)
    before_dir = Path(args.before_run_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    la_train_df = pd.read_csv(processed_dir / "la_train_clean.csv")
    pa_train_df = pd.read_csv(processed_dir / "pa_train_clean.csv")
    la_dev_df = pd.read_csv(processed_dir / "la_dev_clean.csv")
    pa_dev_df = pd.read_csv(processed_dir / "pa_dev_clean.csv")
    la_eval_df = pd.read_csv(processed_dir / "la_eval_clean.csv")
    pa_eval_full_df = pd.read_csv(processed_dir / "pa_eval_clean.csv")

    pa_eval_idx = stratified_subset_indices(
        pa_eval_full_df["label"].to_numpy(dtype=np.int64), args.pa_eval_subset, args.seed
    )
    pa_eval_df = pa_eval_full_df.iloc[pa_eval_idx].reset_index(drop=True)

    la_train_labels = la_train_df["label"].to_numpy(dtype=np.int64)
    pa_train_labels = pa_train_df["label"].to_numpy(dtype=np.int64)
    la_dev_labels = la_dev_df["label"].to_numpy(dtype=np.int64)
    pa_dev_labels = pa_dev_df["label"].to_numpy(dtype=np.int64)

    train_ds = MultiCachedMelDataset(
        [
            (cache_dir / "la_train_mel.npy", la_train_labels),
            (cache_dir / "pa_train_mel.npy", pa_train_labels),
        ]
    )
    la_dev_ds = MultiCachedMelDataset([(cache_dir / "la_dev_mel.npy", la_dev_labels)])
    pa_dev_ds = MultiCachedMelDataset([(cache_dir / "pa_dev_mel.npy", pa_dev_labels)])

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=use_amp)
    la_dev_loader = DataLoader(la_dev_ds, batch_size=256, shuffle=False, num_workers=args.num_workers, pin_memory=use_amp)
    pa_dev_loader = DataLoader(pa_dev_ds, batch_size=256, shuffle=False, num_workers=args.num_workers, pin_memory=use_amp)

    unified_scaler_path = artifacts_dir / "mel_scaler_unified.joblib"
    extractor = AudioFeatureExtractor(scaler_path=unified_scaler_path).to(device)
    extractor.eval()

    model = build_spoof_model(args.arch).to(device)
    param_info = count_parameters(model)

    combined_train_labels = np.concatenate([la_train_labels, pa_train_labels])
    counts = np.bincount(combined_train_labels, minlength=2)
    w = len(combined_train_labels) / (2.0 * np.maximum(counts, 1))
    class_weights = torch.tensor(w, dtype=torch.float32, device=device)

    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1), eta_min=1e-6)
    grad_scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    config = vars(args).copy()
    config.update(param_info)
    config["scaler_path"] = str(unified_scaler_path)
    config["class_weights"] = [round(float(x), 4) for x in class_weights.cpu().tolist()]
    config["train_samples_la"] = int(len(la_train_labels))
    config["train_samples_pa"] = int(len(pa_train_labels))
    config["train_samples_total"] = int(len(combined_train_labels))
    config["device_name"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"

    start_epoch = 1
    global_step = 0
    best_mean_eer = 1.0
    best_threshold = 0.5
    history: list[dict[str, Any]] = []

    last_ckpt = out_dir / "ckpt_last.pt"
    best_ckpt = out_dir / "ckpt_best.pt"

    if args.resume and last_ckpt.exists():
        state = load_checkpoint(last_ckpt, model, optimizer, scheduler, grad_scaler, device=device)
        start_epoch = state["start_epoch"]
        global_step = state["global_step"]
        best_mean_eer = state["best_val_eer"]
        best_threshold = state["best_threshold"]
        history = state["history"]
        print(f"[RESUME] Loaded {last_ckpt} -> epoch {start_epoch}/{args.epochs} (best_mean_eer={best_mean_eer*100:.2f}%)")

    guard = TimeBudgetGuard(args.max_minutes if args.max_minutes > 0 else None)
    print(
        f"[START UNIFIED] arch={args.arch} | params={param_info['trainable_params']:,} "
        f"| train={len(train_ds):,} (LA={len(la_train_labels):,}, PA={len(pa_train_labels):,}) "
        f"| spec_augment={args.spec_augment} | noise_std={args.noise_std} "
        f"| weights={config['class_weights']} | device={config['device_name']}"
    )

    current_epoch = start_epoch - 1
    try:
        for epoch in range(start_epoch, args.epochs + 1):
            current_epoch = epoch
            t0 = time.perf_counter()

            train_loss, global_step = run_epoch_train(
                model, extractor, train_loader, criterion, optimizer, grad_scaler,
                device, use_amp, args.spec_augment, args.noise_std, global_step,
            )
            la_loss, la_y, la_p = predict_cached_loader(model, extractor, la_dev_loader, criterion, device, use_amp)
            pa_loss, pa_y, pa_p = predict_cached_loader(model, extractor, pa_dev_loader, criterion, device, use_amp)
            scheduler.step()

            la_m = evaluate_spoof_predictions(la_y, la_p)
            pa_m = evaluate_spoof_predictions(pa_y, pa_p)
            comb_m = evaluate_spoof_predictions(np.concatenate([la_y, pa_y]), np.concatenate([la_p, pa_p]))
            mean_eer = 0.5 * (la_m["eer"] + pa_m["eer"])

            elapsed = time.perf_counter() - t0
            current_lr = optimizer.param_groups[0]["lr"]

            row = {
                "epoch": epoch,
                "train_loss": round(train_loss, 5),
                "la_dev_loss": round(la_loss, 5),
                "pa_dev_loss": round(pa_loss, 5),
                "la_dev_eer_percent": la_m["eer_percent"],
                "pa_dev_eer_percent": pa_m["eer_percent"],
                "mean_dev_eer_percent": round(mean_eer * 100.0, 3),
                "combined_dev_eer_percent": comb_m["eer_percent"],
                "la_dev_auc": la_m["roc_auc"],
                "pa_dev_auc": pa_m["roc_auc"],
                "unified_threshold": comb_m["threshold"],
                "lr": round(current_lr, 7),
                "epoch_sec": round(elapsed, 2),
            }
            history.append(row)

            is_best = mean_eer < best_mean_eer
            if is_best:
                best_mean_eer = mean_eer
                best_threshold = comb_m["threshold"]
                save_checkpoint(
                    best_ckpt, epoch, global_step, model, optimizer, scheduler, grad_scaler,
                    best_mean_eer, best_threshold, history, config, args.model_version,
                )
                save_metrics_report(
                    model_name=args.arch,
                    model_version=args.model_version,
                    metrics=comb_m,
                    out_path=out_dir / "dev_metrics_best.json",
                    extra={
                        "config": config,
                        "best_epoch": epoch,
                        "mean_dev_eer_percent": round(mean_eer * 100.0, 3),
                        "la_dev_metrics": la_m,
                        "pa_dev_metrics": pa_m,
                    },
                )

            save_checkpoint(
                last_ckpt, epoch, global_step, model, optimizer, scheduler, grad_scaler,
                best_mean_eer, best_threshold, history, config, args.model_version,
            )
            with open(out_dir / "history.json", "w", encoding="utf-8") as f:
                json.dump(history, f, indent=2)

            peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if torch.cuda.is_available() else 0.0
            star = " *BEST*" if is_best else ""
            print(
                f"Epoch {epoch:02d}/{args.epochs:02d} | train_loss={train_loss:.4f} "
                f"| LA_EER={la_m['eer_percent']:6.2f}% | PA_EER={pa_m['eer_percent']:6.2f}% "
                f"| Mean_EER={mean_eer*100:6.2f}% | Thr={comb_m['threshold']:.4f} "
                f"| {elapsed:.1f}s | VRAM={peak_mb:.0f}MB{star}"
            )

            if guard.exceeded():
                print(f"[TIME GUARD] Stopped cleanly at epoch {epoch}. Resume with --resume.")
                return
    except KeyboardInterrupt:
        print(f"\n[INTERRUPTED] Saving ckpt_last.pt at epoch {current_epoch}...")
        save_checkpoint(
            last_ckpt, max(current_epoch, 0), global_step, model, optimizer, scheduler, grad_scaler,
            best_mean_eer, best_threshold, history, config, args.model_version,
        )
        return

    print("\n=== RUNNING BEFORE vs. AFTER BENCHMARK (LA DEV, PA DEV, LA EVAL, PA EVAL 10K) ===")

    best_after_ckpt = torch.load(best_ckpt, map_location=device, weights_only=False)
    after_model = build_spoof_model(args.arch).to(device)
    after_model.load_state_dict(best_after_ckpt["model_state_dict"])
    after_model.eval()
    after_thr = float(best_after_ckpt["best_threshold"])

    before_ckpt = torch.load(before_dir / "ckpt_best.pt", map_location=device, weights_only=False)
    before_model = build_spoof_model(before_ckpt["config"]["arch"]).to(device)
    before_model.load_state_dict(before_ckpt["model_state_dict"])
    before_model.eval()
    before_thr = float(before_ckpt["best_threshold"])
    before_extractor = AudioFeatureExtractor(scaler_path=artifacts_dir / "mel_scaler.joblib").to(device)
    before_extractor.eval()

    _, _, before_la_dev_p = predict_cached_loader(before_model, before_extractor, la_dev_loader, None, device, use_amp)
    _, _, before_pa_dev_p = predict_cached_loader(before_model, before_extractor, pa_dev_loader, None, device, use_amp)
    _, _, after_la_dev_p = predict_cached_loader(after_model, extractor, la_dev_loader, None, device, use_amp)
    _, _, after_pa_dev_p = predict_cached_loader(after_model, extractor, pa_dev_loader, None, device, use_amp)

    la_eval_y = la_eval_df["label"].to_numpy(dtype=np.int64)
    la_eval_atks = la_eval_df["attack_id"].astype(str).to_numpy()
    pa_eval_y = pa_eval_df["label"].to_numpy(dtype=np.int64)
    pa_eval_atks = pa_eval_df["attack_id"].astype(str).to_numpy()
    pa_dev_atks = pa_dev_df["attack_id"].astype(str).to_numpy()

    before_la_eval_probs_path = before_dir / "la_eval_probs.npy"
    if before_la_eval_probs_path.exists() and len(np.load(before_la_eval_probs_path)) == len(la_eval_y):
        before_la_eval_p = np.load(before_la_eval_probs_path)
        after_la_eval_p = predict_raw_eval_multi(
            {"after": (after_model, extractor)},
            la_eval_df["audio_path"].tolist(),
            device,
            label_tag="after_la_eval",
        )["after"]
    else:
        la_res = predict_raw_eval_multi(
            {"before": (before_model, before_extractor), "after": (after_model, extractor)},
            la_eval_df["audio_path"].tolist(),
            device,
            label_tag="la_eval",
        )
        before_la_eval_p = la_res["before"]
        after_la_eval_p = la_res["after"]

    pa_eval_res = predict_raw_eval_multi(
        {"before": (before_model, before_extractor), "after": (after_model, extractor)},
        pa_eval_df["audio_path"].tolist(),
        device,
        label_tag="pa_eval_10k",
    )
    before_pa_eval_p = pa_eval_res["before"]
    after_pa_eval_p = pa_eval_res["after"]

    np.save(out_dir / "la_dev_probs.npy", after_la_dev_p)
    np.save(out_dir / "pa_dev_probs.npy", after_pa_dev_p)
    np.save(out_dir / "la_eval_probs.npy", after_la_eval_p)
    np.save(out_dir / "pa_eval_10k_probs.npy", after_pa_eval_p)

    comparison = {
        "before_model": "exp4_conformer_spoof (LA-Only, No Aug)",
        "after_model": f"{out_dir.name} (Unified LA+PA + SpecAugment + Noise)",
        "before_threshold": round(before_thr, 4),
        "after_threshold": round(after_thr, 4),
        "after_best_epoch": int(best_after_ckpt["epoch"]),
        "pa_eval_subset_size": int(len(pa_eval_df)),
        "before": {
            "la_dev": evaluate_spoof_predictions(la_dev_labels, before_la_dev_p, threshold=before_thr),
            "pa_dev": evaluate_spoof_predictions(pa_dev_labels, before_pa_dev_p, threshold=before_thr),
            "la_eval": evaluate_spoof_predictions(la_eval_y, before_la_eval_p, threshold=before_thr),
            "pa_eval": evaluate_spoof_predictions(pa_eval_y, before_pa_eval_p, threshold=before_thr),
            "pa_dev_per_attack": evaluate_by_attack(pa_dev_labels, before_pa_dev_p, pa_dev_atks, threshold=before_thr),
            "pa_eval_per_attack": evaluate_by_attack(pa_eval_y, before_pa_eval_p, pa_eval_atks, threshold=before_thr),
            "la_eval_per_attack": evaluate_by_attack(la_eval_y, before_la_eval_p, la_eval_atks, threshold=before_thr),
        },
        "after": {
            "la_dev": evaluate_spoof_predictions(la_dev_labels, after_la_dev_p, threshold=after_thr),
            "pa_dev": evaluate_spoof_predictions(pa_dev_labels, after_pa_dev_p, threshold=after_thr),
            "la_eval": evaluate_spoof_predictions(la_eval_y, after_la_eval_p, threshold=after_thr),
            "pa_eval": evaluate_spoof_predictions(pa_eval_y, after_pa_eval_p, threshold=after_thr),
            "pa_dev_per_attack": evaluate_by_attack(pa_dev_labels, after_pa_dev_p, pa_dev_atks, threshold=after_thr),
            "pa_eval_per_attack": evaluate_by_attack(pa_eval_y, after_pa_eval_p, pa_eval_atks, threshold=after_thr),
            "la_eval_per_attack": evaluate_by_attack(la_eval_y, after_la_eval_p, la_eval_atks, threshold=after_thr),
        },
    }

    with open(artifacts_dir / "stage4b_before_after.json", "w", encoding="utf-8") as f:
        json.dump(comparison, f, indent=2)

    save_metrics_report(
        model_name=args.arch,
        model_version=f"{args.model_version}_la_eval",
        metrics=comparison["after"]["la_eval"],
        out_path=out_dir / "la_eval_metrics.json",
        extra={"per_attack": comparison["after"]["la_eval_per_attack"]},
    )
    save_metrics_report(
        model_name=args.arch,
        model_version=f"{args.model_version}_pa_eval_10k",
        metrics=comparison["after"]["pa_eval"],
        out_path=out_dir / "pa_eval_10k_metrics.json",
        extra={"per_attack": comparison["after"]["pa_eval_per_attack"]},
    )

    plot_before_after(history, comparison, Path(args.fig_dir) / "exp4b_unified_before_after.png")

    print("\n=== STAGE 4B BEFORE vs. AFTER MASTER LOGBOOK TABLE ===")
    hdr = f"{'Model / Split':38s} | {'EER%':>7s} | {'ROC-AUC':>8s} | {'BalAcc':>7s} | {'F1':>7s} | {'FAR%':>7s} | {'FRR%':>7s}"
    print(hdr)
    print("-" * len(hdr))
    for tag_key, tag_label in [("before", "Before (LA-Only)"), ("after", "After (Unified LA+PA+Aug)")]:
        for split_key, split_label in [("la_dev", "LA Dev"), ("pa_dev", "PA Dev"), ("la_eval", "LA Eval"), ("pa_eval", "PA Eval 10k")]:
            m = comparison[tag_key][split_key]
            name = f"{tag_label} - {split_label}"
            print(
                f"{name:38s} | {m['eer_percent']:7.2f} | {m['roc_auc']:8.4f} | {m['balanced_accuracy']:7.4f} "
                f"| {m['f1_score']:7.4f} | {m['far_spoof_accepted']*100:7.2f} | {m['frr_bonafide_rejected']*100:7.2f}"
            )

    print("\n=== UNSEEN PA EVAL (10K) PER-ATTACK EER% (BEFORE -> AFTER) ===")
    for atk, stats in sorted(comparison["after"]["pa_eval_per_attack"].items()):
        b_eer = comparison["before"]["pa_eval_per_attack"][atk]["eer_percent"]
        print(f"  {atk}: Before={b_eer:6.2f}% -> After={stats['eer_percent']:6.2f}% | Det@Thr={stats['spoof_detection_rate_percent']:6.2f}%")

    print("\n=== UNSEEN LA EVAL PER-ATTACK EER% (BEFORE -> AFTER) ===")
    for atk, stats in sorted(comparison["after"]["la_eval_per_attack"].items()):
        b_eer = comparison["before"]["la_eval_per_attack"][atk]["eer_percent"]
        print(f"  {atk}: Before={b_eer:6.2f}% -> After={stats['eer_percent']:6.2f}% | Det@Thr={stats['spoof_detection_rate_percent']:6.2f}%")


if __name__ == "__main__":
    main()