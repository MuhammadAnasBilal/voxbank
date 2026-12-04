from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


class AttentiveStatsPooling(nn.Module):
    def __init__(self, in_dim: int, bottleneck_dim: int = 128):
        super().__init__()
        self.att = nn.Sequential(
            nn.Linear(in_dim, bottleneck_dim),
            nn.Tanh(),
            nn.Linear(bottleneck_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weights = torch.softmax(self.att(x), dim=1)
        mean = torch.sum(weights * x, dim=1)
        var = torch.sum(weights * (x - mean.unsqueeze(1)).pow(2), dim=1)
        std = torch.sqrt(var.clamp(min=1e-6))
        return torch.cat([mean, std], dim=1)


class Conv2DStem(nn.Module):
    def __init__(self, in_channels: int = 3, out_dim: int = 128, dropout: float = 0.2):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 2)),
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 2)),
            nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1)),
        )
        self.proj = nn.Sequential(
            nn.Linear(64 * 10, out_dim),
            nn.LayerNorm(out_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv(x)
        h = h.permute(0, 3, 1, 2).contiguous()
        h = h.flatten(2)
        return self.proj(h)


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1), :]


class ConformerFeedForward(nn.Module):
    def __init__(self, d_model: int, ffn_dim: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, ffn_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ConformerConvModule(nn.Module):
    def __init__(self, d_model: int, kernel_size: int = 15, dropout: float = 0.2):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.pointwise_in = nn.Conv1d(d_model, 2 * d_model, kernel_size=1)
        self.depthwise = nn.Conv1d(
            d_model,
            d_model,
            kernel_size=kernel_size,
            padding=(kernel_size - 1) // 2,
            groups=d_model,
            bias=False,
        )
        self.bn = nn.BatchNorm1d(d_model)
        self.act = nn.SiLU()
        self.pointwise_out = nn.Conv1d(d_model, d_model, kernel_size=1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x).transpose(1, 2)
        h = F.glu(self.pointwise_in(h), dim=1)
        h = self.depthwise(h)
        h = self.act(self.bn(h))
        h = self.drop(self.pointwise_out(h))
        return h.transpose(1, 2)


class ConformerBlock(nn.Module):
    def __init__(self, d_model: int = 128, num_heads: int = 4, ffn_dim: int = 256, conv_kernel: int = 15, dropout: float = 0.2):
        super().__init__()
        self.ffn1 = ConformerFeedForward(d_model, ffn_dim, dropout)
        self.attn_norm = nn.LayerNorm(d_model)
        self.mha = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.attn_drop = nn.Dropout(dropout)
        self.conv_mod = ConformerConvModule(d_model, kernel_size=conv_kernel, dropout=dropout)
        self.ffn2 = ConformerFeedForward(d_model, ffn_dim, dropout)
        self.final_norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + 0.5 * self.ffn1(x)
        norm_x = self.attn_norm(x)
        attn_out, _ = self.mha(norm_x, norm_x, norm_x, need_weights=False)
        x = x + self.attn_drop(attn_out)
        x = x + self.conv_mod(x)
        x = x + 0.5 * self.ffn2(x)
        return self.final_norm(x)


class SimpleLSTMBaseline(nn.Module):
    def __init__(self, n_mels: int = 80, hidden_size: int = 128, num_classes: int = 2):
        super().__init__()
        self.lstm = nn.LSTM(input_size=n_mels, hidden_size=hidden_size, num_layers=1, batch_first=True)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Dropout(0.2),
            nn.Linear(hidden_size, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq = x[:, 0, :, :].transpose(1, 2)
        out, _ = self.lstm(seq)
        pooled = out.mean(dim=1)
        return self.head(pooled)


class ConvBiLSTMAttn(nn.Module):
    def __init__(self, in_channels: int = 3, stem_dim: int = 128, hidden_size: int = 128, num_layers: int = 2, dropout: float = 0.2, num_classes: int = 2):
        super().__init__()
        self.stem = Conv2DStem(in_channels=in_channels, out_dim=stem_dim, dropout=dropout)
        self.bilstm = nn.LSTM(
            input_size=stem_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.pool = AttentiveStatsPooling(in_dim=hidden_size * 2, bottleneck_dim=128)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_size * 4),
            nn.Dropout(0.3),
            nn.Linear(hidden_size * 4, 128),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq = self.stem(x)
        out, _ = self.bilstm(seq)
        pooled = self.pool(out)
        return self.head(pooled)


class ConformerSpoof(nn.Module):
    def __init__(self, in_channels: int = 3, d_model: int = 128, num_layers: int = 3, num_heads: int = 4, ffn_dim: int = 256, conv_kernel: int = 15, dropout: float = 0.2, num_classes: int = 2):
        super().__init__()
        self.stem = Conv2DStem(in_channels=in_channels, out_dim=d_model, dropout=dropout)
        self.pos_enc = SinusoidalPositionalEncoding(d_model=d_model)
        self.blocks = nn.ModuleList(
            [ConformerBlock(d_model, num_heads, ffn_dim, conv_kernel, dropout) for _ in range(num_layers)]
        )
        self.pool = AttentiveStatsPooling(in_dim=d_model, bottleneck_dim=64)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model * 2),
            nn.Dropout(0.3),
            nn.Linear(d_model * 2, 128),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq = self.pos_enc(self.stem(x))
        for block in self.blocks:
            seq = block(seq)
        pooled = self.pool(seq)
        return self.head(pooled)


def build_spoof_model(arch: str) -> nn.Module:
    arch = arch.lower().strip()
    if arch == "baseline_lstm":
        return SimpleLSTMBaseline()
    if arch == "conv_bilstm_attn":
        return ConvBiLSTMAttn()
    if arch == "conformer_spoof":
        return ConformerSpoof()
    raise ValueError(f"Unknown architecture: {arch}")


def count_parameters(model: nn.Module) -> dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total_params": int(total), "trainable_params": int(trainable)}


class SpoofInferenceService:
    def __init__(self, checkpoint_path: str | Path, scaler_path: str | Path, device: str | None = None):
        from features import AudioFeatureExtractor

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        self.arch = ckpt["config"]["arch"]
        self.threshold = float(ckpt.get("best_threshold", 0.5))
        self.model_version = str(ckpt.get("model_version", "v1"))

        self.extractor = AudioFeatureExtractor(scaler_path=scaler_path).to(self.device)
        self.extractor.eval()

        self.model = build_spoof_model(self.arch).to(self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()

    @torch.no_grad()
    def predict_file(self, audio_path: str) -> dict[str, Any]:
        t0 = time.perf_counter()
        feat = self.extractor.extract_single_file(audio_path, device=str(self.device))
        logits = self.model(feat)
        probs = torch.softmax(logits, dim=-1)[0]
        spoof_prob = float(probs[1].item())
        bonafide_prob = float(probs[0].item())
        is_spoof = spoof_prob >= self.threshold
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "is_spoof": bool(is_spoof),
            "label": "spoof" if is_spoof else "bonafide",
            "spoof_score": round(spoof_prob, 6),
            "bonafide_score": round(bonafide_prob, 6),
            "threshold": round(self.threshold, 6),
            "arch": self.arch,
            "model_version": self.model_version,
            "latency_ms": round(latency_ms, 2),
        }


def run_gpu_verification() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dummy = torch.randn(4, 3, 80, 401, device=device)
    print(f"=== MODEL GPU VERIFICATION ON: {device} ===")
    for arch in ["baseline_lstm", "conv_bilstm_attn", "conformer_spoof"]:
        model = build_spoof_model(arch).to(device)
        model.eval()
        params = count_parameters(model)
        with torch.no_grad():
            with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                _ = model(dummy)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                out = model(dummy)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                ms_per_clip = ((time.perf_counter() - t0) * 1000.0) / dummy.size(0)
        assert out.shape == (4, 2), f"Bad output shape for {arch}: {out.shape}"
        assert not torch.isnan(out).any(), f"NaN detected in {arch}!"
        print(
            f"{arch:18s} | total={params['total_params']:>9,} | trainable={params['trainable_params']:>9,} "
            f"| out={list(out.shape)} | {ms_per_clip:.2f} ms/clip"
        )


if __name__ == "__main__":
    run_gpu_verification()