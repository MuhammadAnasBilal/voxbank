from __future__ import annotations

import argparse
import json
import os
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
from torch.utils.data import DataLoader, Dataset

THIS_DIR = Path(__file__).resolve().parent
for candidate in [THIS_DIR, THIS_DIR.parent / "pipeline", THIS_DIR.parent / "training"]:
    if candidate.exists() and str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from evaluate import evaluate_by_attack, evaluate_spoof_predictions, save_metrics_report
from features import AudioFeatureExtractor, load_and_standardize_waveform
from model import build_spoof_model


class EvalAudioDataset(Dataset):
    def __init__(self, paths: list[str]):
        self.paths = paths

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        return load_and_standardize_waveform(self.paths[idx], random_crop=False)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--eval_csv", type=str, required=True)
    p.add_argument("--scaler_path", type=str, default=os.getenv("VOXBANK_SCALER_PATH", "/kaggle/working/artifacts/mel_scaler.joblib"))
    p.add_argument("--run_dirs", type=str, nargs="+", required=True)
    p.add_argument("--tag", type=str, default="la_eval")
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--ensemble_pair", type=str, nargs=2, default=None)
    p.add_argument("--fig_dir", type=str, default="/kaggle/working/reports/figures")
    p.add_argument("--summary_out", type=str, default="/kaggle/working/artifacts/la_eval_leaderboard.json")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    df = pd.read_csv(args.eval_csv)
    paths = df["audio_path"].tolist()
    y_true = df["label"].to_numpy(dtype=np.int64)
    attack_ids = df["attack_id"].astype(str).to_numpy() if "attack_id" in df.columns else None

    extractor = AudioFeatureExtractor(scaler_path=args.scaler_path).to(device)
    extractor.eval()

    loaded_models: dict[str, dict[str, Any]] = {}
    for rd in args.run_dirs:
        run_path = Path(rd)
        ckpt_path = run_path / "ckpt_best.pt"
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        arch = ckpt["config"]["arch"]
        model = build_spoof_model(arch).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        loaded_models[run_path.name] = {
            "run_dir": run_path,
            "arch": arch,
            "model": model,
            "dev_threshold": float(ckpt.get("best_threshold", 0.5)),
            "dev_eer_percent": round(float(ckpt.get("best_val_eer", 1.0)) * 100.0, 3),
            "model_version": str(ckpt.get("model_version", "v1")),
            "probs": [],
        }

    loader = DataLoader(
        EvalAudioDataset(paths),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=use_amp,
    )

    n_total = len(df)
    seen = 0
    t0 = time.perf_counter()
    print(f"[EVAL START] tag={args.tag} | samples={n_total} | models={list(loaded_models.keys())} | device={device}")

    with torch.no_grad():
        for b_idx, wavs in enumerate(loader):
            wavs = wavs.to(device, non_blocking=True)
            log_mel = extractor.waveform_to_logmel(wavs)
            feat = extractor.logmel_to_3ch_normalized(log_mel)

            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                for entry in loaded_models.values():
                    logits = entry["model"](feat)
                    probs = torch.softmax(logits.float(), dim=-1)[:, 1]
                    entry["probs"].append(probs.cpu().numpy())

            seen += wavs.size(0)
            if (b_idx + 1) % 25 == 0 or seen == n_total:
                elapsed = time.perf_counter() - t0
                rate = seen / max(elapsed, 1e-6)
                eta = (n_total - seen) / max(rate, 1e-6)
                print(f"[{args.tag}] {seen}/{n_total} ({100.0*seen/n_total:.1f}%) | {elapsed:.1f}s elapsed | ETA {eta:.0f}s")

    leaderboard: dict[str, Any] = {}
    all_probs_map: dict[str, np.ndarray] = {}

    for name, entry in loaded_models.items():
        probs = np.concatenate(entry["probs"])
        all_probs_map[name] = probs
        np.save(entry["run_dir"] / f"{args.tag}_probs.npy", probs)

        metrics = evaluate_spoof_predictions(y_true, probs, threshold=entry["dev_threshold"])
        per_attack = (
            evaluate_by_attack(y_true, probs, attack_ids, threshold=entry["dev_threshold"])
            if attack_ids is not None
            else {}
        )
        save_metrics_report(
            model_name=entry["arch"],
            model_version=f"{entry['model_version']}_{args.tag}",
            metrics=metrics,
            out_path=entry["run_dir"] / f"{args.tag}_metrics.json",
            extra={"dev_eer_percent": entry["dev_eer_percent"], "per_attack": per_attack},
        )
        leaderboard[name] = {
            "arch": entry["arch"],
            "dev_eer_percent": entry["dev_eer_percent"],
            "dev_threshold": round(entry["dev_threshold"], 4),
            "metrics": metrics,
            "per_attack": per_attack,
        }

    if args.ensemble_pair is not None:
        m1, m2 = args.ensemble_pair
        if m1 in all_probs_map and m2 in all_probs_map:
            ens_probs = 0.5 * (all_probs_map[m1] + all_probs_map[m2])
            ens_thresh = 0.5 * (loaded_models[m1]["dev_threshold"] + loaded_models[m2]["dev_threshold"])
            ens_metrics = evaluate_spoof_predictions(y_true, ens_probs, threshold=ens_thresh)
            ens_per_attack = (
                evaluate_by_attack(y_true, ens_probs, attack_ids, threshold=ens_thresh)
                if attack_ids is not None
                else {}
            )
            ens_name = f"ensemble_{m1}_plus_{m2}"
            leaderboard[ens_name] = {
                "arch": "score_ensemble_2model",
                "dev_eer_percent": None,
                "dev_threshold": round(ens_thresh, 4),
                "metrics": ens_metrics,
                "per_attack": ens_per_attack,
            }

    summary_path = Path(args.summary_out)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump({"tag": args.tag, "n_samples": n_total, "results": leaderboard}, f, indent=2)

    print(f"\n=== {args.tag.upper()} UNSEEN EVALUATION LEADERBOARD (n={n_total}) ===")
    header = f"{'Run Name':32s} | {'Eval EER%':>9s} | {'ROC-AUC':>8s} | {'BalAcc':>7s} | {'F1':>7s} | {'FAR%':>7s} | {'FRR%':>7s} | {'DevThr':>7s}"
    print(header)
    print("-" * len(header))
    for name, info in leaderboard.items():
        m = info["metrics"]
        print(
            f"{name[:32]:32s} | {m['eer_percent']:9.2f} | {m['roc_auc']:8.4f} | {m['balanced_accuracy']:7.4f} "
            f"| {m['f1_score']:7.4f} | {m['far_spoof_accepted']*100:7.2f} | {m['frr_bonafide_rejected']*100:7.2f} | {info['dev_threshold']:7.4f}"
        )

    single_names = [n for n in leaderboard if not n.startswith("ensemble_")]
    best_single = min(single_names, key=lambda n: leaderboard[n]["metrics"]["eer_percent"])
    print(f"\n[BEST SINGLE MODEL ON {args.tag.upper()}]: {best_single} (EER = {leaderboard[best_single]['metrics']['eer_percent']:.2f}%)")

    best_atk = leaderboard[best_single]["per_attack"]
    if best_atk:
        print(f"\n=== PER-ATTACK EER% BREAKDOWN ({best_single}) ===")
        for atk, stats in sorted(best_atk.items()):
            print(f"  {atk}: EER={stats['eer_percent']:6.2f}% | SpoofDetected@DevThr={stats['spoof_detection_rate_percent']:6.2f}% (n={stats['count']})")

    fig_dir = Path(args.fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    has_atk = bool(best_atk)
    fig, axes = plt.subplots(1, 3 if has_atk else 2, figsize=(18 if has_atk else 12, 5))

    ax_roc = axes[0]
    for name, info in leaderboard.items():
        rc = info["metrics"]["roc_curve"]
        ax_roc.plot(rc["fpr"], rc["tpr"], linewidth=2, label=f"{name[:22]} (EER={info['metrics']['eer_percent']:.2f}%)")
    ax_roc.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax_roc.set_title(f"{args.tag.upper()} ROC Curves")
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate")
    ax_roc.grid(True, alpha=0.3)
    ax_roc.legend(fontsize=8)

    ax_cm = axes[1]
    cm = np.array(leaderboard[best_single]["metrics"]["confusion_matrix"])
    im = ax_cm.imshow(cm, cmap="Blues")
    ax_cm.set_xticks([0, 1])
    ax_cm.set_yticks([0, 1])
    ax_cm.set_xticklabels(["Pred Bona Fide", "Pred Spoof"])
    ax_cm.set_yticklabels(["True Bona Fide", "True Spoof"])
    ax_cm.set_title(f"Confusion Matrix: {best_single}\n(Dev Threshold = {leaderboard[best_single]['dev_threshold']})")
    for i in range(2):
        for j in range(2):
            ax_cm.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=11, fontweight="bold")
    fig.colorbar(im, ax=ax_cm, fraction=0.046, pad=0.04)

    if has_atk:
        ax_atk = axes[2]
        atks = sorted(best_atk.keys())
        eers = [best_atk[a]["eer_percent"] for a in atks]
        ax_atk.bar(atks, eers, color="#E94F37")
        ax_atk.set_title(f"Unseen Per-Attack EER% ({best_single})")
        ax_atk.set_xlabel("Attack ID")
        ax_atk.set_ylabel("EER (%) — Lower is Better")
        ax_atk.tick_params(axis="x", rotation=45)
        ax_atk.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    fig_path = fig_dir / f"{args.tag}_unseen_analysis.png"
    plt.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved evaluation figure to: {fig_path}")


if __name__ == "__main__":
    main()