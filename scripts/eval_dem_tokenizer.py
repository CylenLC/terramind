#!/usr/bin/env python3
"""
评估 DEM DiVAE Tokenizer 重建质量

支持两种模式：
  1. 单模型评估（仅 IBM baseline 或仅自训练模型）
  2. 对比评估（IBM baseline vs 自训练模型，side-by-side 可视化）

评估指标：
  - PSNR（归一化空间，与训练 loss 对齐）
  - PSNR（原始高程空间，单位 meters，物理可解释）
  - MSE（归一化空间）
  - MAE（原始高程空间，单位 meters）

用法：
  # 仅评估 IBM pretrained baseline
  python scripts/eval_dem_tokenizer.py \\
      --ibm-ckpt tokenizer/TerraMind_Tokenizer_DEM.pt \\
      --data-dir data/TerraMesh --n-samples 200

  # 仅评估自训练模型
  python scripts/eval_dem_tokenizer.py \\
      --custom-ckpt output/dem_tokenizer/best_model.pt \\
      --data-dir data/TerraMesh --n-samples 200

  # 对比评估（IBM vs 自训练）
  python scripts/eval_dem_tokenizer.py \\
      --ibm-ckpt tokenizer/TerraMind_Tokenizer_DEM.pt \\
      --custom-ckpt output/dem_tokenizer/best_model.pt \\
      --data-dir data/TerraMesh --n-samples 200 \\
      --output-dir output/tokenizer_eval

依赖安装：
  uv pip install diffusers==0.30.0 einops numcodecs matplotlib tqdm
  uv pip install scikit-image  # 可选，用于 SSIM
"""

import argparse
import io
import json
import logging
import os
import sys
import tarfile
import zipfile
from pathlib import Path
from typing import Optional

import numcodecs
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")   # 无头模式，不需要显示器
import matplotlib.pyplot as plt
from tqdm import tqdm

import types

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

_TERRATORCH = ROOT / "terratorch"

_STUBS = [
    ("terratorch",                                    _TERRATORCH),
    ("terratorch.models",                             _TERRATORCH / "models"),
    ("terratorch.models.backbones",                   _TERRATORCH / "models" / "backbones"),
    ("terratorch.models.backbones.terramind",         _TERRATORCH / "models" / "backbones" / "terramind"),
    ("terratorch.registry",                           _TERRATORCH / "registry"),
]
for _pkg_name, _pkg_path in _STUBS:
    if _pkg_name not in sys.modules:
        _stub = types.ModuleType(_pkg_name)
        _stub.__path__ = [str(_pkg_path)]
        _stub.__package__ = _pkg_name
        _stub.__file__ = str(_pkg_path / "__init__.py")
        sys.modules[_pkg_name] = _stub

import terratorch.registry as _reg
if not hasattr(_reg, "TERRATORCH_FULL_MODEL_REGISTRY"):
    class _DummyRegistry:
        def register(self, fn):
            return fn
    _reg.TERRATORCH_FULL_MODEL_REGISTRY = _DummyRegistry()

from terratorch.models.backbones.terramind.tokenizer.vqvae import DiVAE

# ── 归一化统计 ────────────────────────────────────────────────────────────────
# Z-score（IBM 预训练实际使用，来自 terramind_register.py v1_pretraining_mean/std）
# 注意：TerraMesh 官方 dataset script 的统计数 (651.663/928.168) 略有不同，
# 那是用 val split 估算的；IBM 用完整 train split 算出下面这组。
DEM_MEAN  = 670.665
DEM_STD   = 951.272

# Min-max（从头训练使用，与 DDIM thresholding 兼容）
# thresholding=True 将 DDIM 每步 x_0 预测截到 [-1, 1]；
# z-score 下上限仅约 1580m，min-max 下上限为 6500m。
DEM_CLIP_MIN   = -500.0
DEM_CLIP_MAX   = 6500.0
DEM_NORM_MID   = (DEM_CLIP_MIN + DEM_CLIP_MAX) / 2    # 3000.0
DEM_NORM_SCALE = (DEM_CLIP_MAX - DEM_CLIP_MIN) / 2    # 3500.0

IMAGE_SIZE = 256


def normalize_dem(x: torch.Tensor, norm_type: str) -> torch.Tensor:
    if norm_type == "zscore":
        return (x - DEM_MEAN) / DEM_STD
    else:  # minmax
        return (x.clamp(DEM_CLIP_MIN, DEM_CLIP_MAX) - DEM_NORM_MID) / DEM_NORM_SCALE


def denormalize_dem(x_norm: torch.Tensor, norm_type: str) -> torch.Tensor:
    if norm_type == "zscore":
        return x_norm * DEM_STD + DEM_MEAN
    else:  # minmax
        return x_norm * DEM_NORM_SCALE + DEM_NORM_MID


def norm_dynamic_range(norm_type: str) -> float:
    """归一化空间的动态范围（用于计算 PSNR_norm 的 peak 值）"""
    if norm_type == "zscore":
        return 6.0   # ±3σ
    else:
        return 2.0   # [-1, 1]


def elev_dynamic_range(norm_type: str) -> float:
    """高程空间的动态范围 (meters)（用于计算 PSNR_elev 的 peak 值）"""
    if norm_type == "zscore":
        return 4000.0   # 参考范围
    else:
        return DEM_CLIP_MAX - DEM_CLIP_MIN  # 7000.0


# ── 数据解码（复用 train 脚本中的逻辑） ──────────────────────────────────────

def decode_zarr(value: bytes) -> Optional[np.ndarray]:
    try:
        with zipfile.ZipFile(io.BytesIO(value)) as zf:
            if "bands/.zarray" not in zf.namelist():
                return None
            with zf.open("bands/.zarray") as f:
                meta = json.load(f)
            chunk = next(
                (n for n in zf.namelist()
                 if n.startswith("bands/") and n not in ("bands/.zarray", "bands/.zattrs")),
                None,
            )
            if chunk is None:
                return None
            codec = numcodecs.get_codec(meta["compressor"])
            with zf.open(chunk) as f:
                arr = np.frombuffer(codec.decode(f.read()), dtype=np.dtype(meta["dtype"]))
        arr = arr.reshape(meta["shape"]).astype(np.float32)
        if arr.ndim == 4:
            arr = arr[0]
        return arr
    except Exception:
        return None


def center_crop(x: torch.Tensor, size: int) -> torch.Tensor:
    _, H, W = x.shape
    if H >= size and W >= size:
        top, left = (H - size) // 2, (W - size) // 2
        return x[:, top:top + size, left:left + size]
    return F.interpolate(
        x.unsqueeze(0), (size, size), mode="bilinear", align_corners=False
    ).squeeze(0)


def load_dem_samples(data_dir: str, split: str, n: int) -> torch.Tensor:
    """顺序读取 N 个 DEM 样本，返回原始高程值 (N, 1, 256, 256)。"""
    dem_dir = Path(data_dir) / split / "DEM"
    shards = sorted(dem_dir.glob("*.tar"))
    if not shards:
        raise FileNotFoundError(f"No shards in {dem_dir}")

    raw_samples = []
    for shard in shards:
        if len(raw_samples) >= n:
            break
        with tarfile.open(shard) as tf:
            for name in tf.getnames():
                if len(raw_samples) >= n:
                    break
                f = tf.extractfile(name)
                if f is None:
                    continue
                arr = decode_zarr(f.read())
                if arr is None:
                    continue
                x = torch.from_numpy(arr)
                x = center_crop(x, IMAGE_SIZE)
                raw_samples.append(x)

    logging.info(f"Loaded {len(raw_samples)} DEM samples from {split} split")
    return torch.stack(raw_samples)   # (N, 1, 256, 256)


# ── 模型构建与加载 ────────────────────────────────────────────────────────────

def build_dem_divae() -> DiVAE:
    return DiVAE(
        image_size=IMAGE_SIZE,
        n_channels=1,
        enc_type="vit_b_enc",
        patch_size=16,
        patch_proj=True,
        post_mlp=True,
        quant_type="fsq",
        codebook_size="8-8-8-6-5",
        latent_dim=5,
        norm_codes=True,
        sync_codebook=False,          # 推理不需要 codebook 同步
        dec_type="unet_patched",
        num_train_timesteps=1000,
        beta_schedule="linear",
        prediction_type="sample",
        clip_sample=True,
        thresholding=True,
        zero_terminal_snr=True,
        scheduler="ddim",
    )


def load_tokenizer(
    ckpt_path: str,
    device: torch.device,
    default_norm_type: str = "zscore",
) -> tuple["DiVAE", str]:
    """
    加载 tokenizer 权重。
    返回 (model, norm_type)，norm_type 从 checkpoint config 中读取，
    回退到 default_norm_type（IBM flat state_dict 默认 zscore）。
    """
    model = build_dem_divae().to(device)
    model.eval()

    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    if isinstance(raw, dict) and "model" in raw:
        state_dict = raw["model"]
        cfg = raw.get("config", {})
        norm_type = cfg.get("norm_type", default_norm_type)
        epoch_info = f" (epoch {raw.get('epoch', '?')}, norm={norm_type})"
    else:
        state_dict = raw
        norm_type = default_norm_type
        epoch_info = f" (IBM pretrained, norm={norm_type})"

    msg = model.load_state_dict(state_dict, strict=False)
    if msg.missing_keys:
        logging.warning(f"Missing keys{epoch_info}: {msg.missing_keys[:5]}…")
    if msg.unexpected_keys:
        logging.warning(f"Unexpected keys{epoch_info}: {msg.unexpected_keys[:5]}…")

    logging.info(f"Loaded tokenizer from {Path(ckpt_path).name}{epoch_info}")
    return model, norm_type


# ── 重建 ──────────────────────────────────────────────────────────────────────

@torch.no_grad()
def reconstruct_batch(
    model: "DiVAE",
    x_raw: torch.Tensor,
    device: torch.device,
    norm_type: str = "minmax",
    ddim_steps: int = 50,
    batch_size: int = 4,
) -> torch.Tensor:
    """
    输入原始高程值 (meters)，输出重建的高程值 (meters)。
    norm_type: "zscore"（IBM pretrained）或 "minmax"（从头训练，推荐）。
    """
    model.eval()
    all_recon = []

    for i in range(0, len(x_raw), batch_size):
        chunk = x_raw[i:i + batch_size].to(device)
        x_norm = normalize_dem(chunk, norm_type)

        tokens = model.tokenize(x_norm)
        x_recon_norm = model.decode_tokens(tokens, timesteps=ddim_steps, verbose=False)

        x_recon = denormalize_dem(x_recon_norm, norm_type)
        all_recon.append(x_recon.cpu())

    return torch.cat(all_recon, dim=0)


# ── 评估指标 ──────────────────────────────────────────────────────────────────

def compute_metrics(
    x_raw: torch.Tensor,
    x_recon: torch.Tensor,
    norm_type: str = "minmax",
) -> dict:
    """
    计算评估指标：
      - 归一化空间的 MSE / PSNR（与训练 loss 对齐）
      - 高程空间的 MAE / RMSE / PSNR_elev（物理可解释）
    """
    x_norm = normalize_dem(x_raw, norm_type)
    x_recon_norm = normalize_dem(x_recon, norm_type)

    mse_norm = F.mse_loss(x_recon_norm, x_norm).item()
    peak_norm = norm_dynamic_range(norm_type)
    psnr_norm = 10 * np.log10(peak_norm ** 2 / (mse_norm + 1e-10))

    err = x_recon - x_raw
    mae_elev  = err.abs().mean().item()
    rmse_elev = err.pow(2).mean().sqrt().item()
    mse_elev  = err.pow(2).mean().item()
    peak_elev = elev_dynamic_range(norm_type)
    psnr_elev = 10 * np.log10(peak_elev ** 2 / (mse_elev + 1e-10))

    # 重建上限（理论最大可重建高程）
    if norm_type == "zscore":
        recon_ceil = 1.0 * DEM_STD + DEM_MEAN   # thresholding 夹到 1 → ~1580m
    else:
        recon_ceil = DEM_CLIP_MAX                # 6500m

    return {
        "mse_norm":    mse_norm,
        "psnr_norm":   psnr_norm,
        "mae_elev_m":  mae_elev,
        "rmse_elev_m": rmse_elev,
        "psnr_elev":   psnr_elev,
        "recon_ceil_m": recon_ceil,
    }


def compute_codebook_usage(
    model: "DiVAE",
    x_raw: torch.Tensor,
    device: torch.device,
    norm_type: str = "minmax",
    batch_size: int = 8,
) -> dict:
    """统计 codebook 利用率（使用了多少个不同的 token）"""
    model.eval()
    all_tokens = []
    with torch.no_grad():
        for i in range(0, len(x_raw), batch_size):
            chunk = normalize_dem(x_raw[i:i + batch_size].to(device), norm_type)
            tokens = model.tokenize(chunk)
            all_tokens.append(tokens.cpu().view(-1))

    all_tokens = torch.cat(all_tokens)
    total_codes = 8 * 8 * 8 * 6 * 5   # = 15360
    unique_used = all_tokens.unique().numel()
    return {
        "total_codes": total_codes,
        "unique_used": unique_used,
        "utilization_pct": unique_used / total_codes * 100,
    }


# ── 可视化 ────────────────────────────────────────────────────────────────────

def visualize_reconstructions(
    x_raw: torch.Tensor,             # (N, 1, H, W)
    recons: dict[str, torch.Tensor], # {"IBM": (N,1,H,W), "Custom": (N,1,H,W)}
    metrics: dict[str, dict],        # {"IBM": {...}, "Custom": {...}}
    save_path: Path,
    n_show: int = 6,
) -> None:
    n_show = min(n_show, len(x_raw))
    model_names = list(recons.keys())
    n_rows = 1 + len(model_names)   # 原图 + 每个模型一行
    n_cols = n_show

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 3, n_rows * 3))
    if n_rows == 1:
        axes = axes[np.newaxis, :]
    if n_cols == 1:
        axes = axes[:, np.newaxis]

    # 计算全局 colormap 范围（原始数据）
    vmin = x_raw[:n_show].min().item()
    vmax = x_raw[:n_show].max().item()

    for j in range(n_show):
        # 原始图
        axes[0, j].imshow(x_raw[j, 0].numpy(), cmap="terrain", vmin=vmin, vmax=vmax)
        axes[0, j].set_title(f"Original\n(sample {j+1})", fontsize=8)
        axes[0, j].axis("off")

        # 每个模型的重建
        for i, name in enumerate(model_names):
            recon = recons[name][j, 0].numpy()
            m = metrics[name]
            axes[i + 1, j].imshow(recon, cmap="terrain", vmin=vmin, vmax=vmax)
            if j == 0:
                axes[i + 1, j].set_title(
                    f"{name}\nPSNR={m['psnr_norm']:.1f}dB\nMAE={m['mae_elev_m']:.1f}m",
                    fontsize=8,
                )
            axes[i + 1, j].axis("off")

    plt.suptitle("DEM Tokenizer Reconstruction Quality", fontsize=11, y=1.01)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logging.info(f"Saved visualization → {save_path}")


def visualize_error_maps(
    x_raw: torch.Tensor,
    recons: dict[str, torch.Tensor],
    save_path: Path,
    n_show: int = 4,
) -> None:
    """可视化绝对误差图（高程 meters）"""
    n_show = min(n_show, len(x_raw))
    model_names = list(recons.keys())
    n_rows = len(model_names)
    n_cols = n_show

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 3, n_rows * 2.5))
    if n_rows == 1:
        axes = axes[np.newaxis, :]
    if n_cols == 1:
        axes = axes[:, np.newaxis]

    for i, name in enumerate(model_names):
        err = (recons[name][:n_show] - x_raw[:n_show]).abs()    # (N, 1, H, W)
        vmax_err = err.quantile(0.95).item()
        for j in range(n_show):
            im = axes[i, j].imshow(err[j, 0].numpy(), cmap="hot_r",
                                    vmin=0, vmax=vmax_err)
            axes[i, j].axis("off")
            if j == n_cols - 1:
                plt.colorbar(im, ax=axes[i, j], label="m")
        axes[i, 0].set_ylabel(name, fontsize=9)

    plt.suptitle("Absolute Error Maps (meters)", fontsize=11)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logging.info(f"Saved error maps → {save_path}")


# ── 主函数 ────────────────────────────────────────────────────────────────────

def evaluate(args):
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )

    device = torch.device(
        f"cuda:{args.device}" if torch.cuda.is_available() else "cpu"
    )
    logging.info(f"Device: {device}")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── 加载数据 ──────────────────────────────────────────────────────────────
    logging.info(f"Loading {args.n_samples} DEM samples …")
    x_raw = load_dem_samples(args.data_dir, args.split, args.n_samples)
    logging.info(
        f"Data stats: min={x_raw.min():.1f}m, max={x_raw.max():.1f}m, "
        f"mean={x_raw.mean():.1f}m, std={x_raw.std():.1f}m"
    )

    # ── 加载模型 ──────────────────────────────────────────────────────────────
    # models_info: {name: (model, norm_type)}
    models_info: dict[str, tuple] = {}

    if args.ibm_ckpt:
        model, nt = load_tokenizer(args.ibm_ckpt, device,
                                   default_norm_type=args.ibm_norm_type)
        models_info["IBM (baseline)"] = (model, nt)

    if args.custom_ckpt:
        label = Path(args.custom_ckpt).stem
        model, nt = load_tokenizer(args.custom_ckpt, device,
                                   default_norm_type="minmax")
        models_info[f"Custom ({label})"] = (model, nt)

    if not models_info:
        raise ValueError("至少提供 --ibm-ckpt 或 --custom-ckpt 其中之一")

    # ── 重建 ──────────────────────────────────────────────────────────────────
    recons: dict[str, torch.Tensor] = {}
    for name, (model, nt) in models_info.items():
        logging.info(
            f"Reconstructing with [{name}] norm={nt}, {args.ddim_steps} DDIM steps …"
        )
        recons[name] = reconstruct_batch(
            model, x_raw, device,
            norm_type=nt,
            ddim_steps=args.ddim_steps,
            batch_size=args.eval_batch_size,
        )

    # ── 计算指标 ──────────────────────────────────────────────────────────────
    metrics: dict[str, dict] = {}
    print("\n" + "=" * 75)
    print(f"{'Model':<28} {'norm':>6} {'ceil(m)':>8} {'PSNR_n':>7} "
          f"{'PSNR_e':>7} {'MAE(m)':>8} {'RMSE(m)':>8}")
    print("-" * 75)
    for name, (model, nt) in models_info.items():
        m = compute_metrics(x_raw, recons[name], norm_type=nt)
        usage = compute_codebook_usage(model, x_raw, device, norm_type=nt)
        m.update(usage)
        metrics[name] = m
        print(
            f"{name:<28} {nt:>6} {m['recon_ceil_m']:>8.0f} "
            f"{m['psnr_norm']:>7.2f} {m['psnr_elev']:>7.2f} "
            f"{m['mae_elev_m']:>8.1f} {m['rmse_elev_m']:>8.1f}"
        )
        print(
            f"  Codebook: {usage['unique_used']}/{usage['total_codes']} "
            f"({usage['utilization_pct']:.1f}%)"
        )
    print("=" * 75 + "\n")

    # 注意：IBM (zscore) 的 ceil≈1580m 说明高海拔地区会被截断，这是已知限制。
    # 自训练模型 (minmax) 的 ceil=6500m 覆盖 TerraMesh 99.9% 样本。

    # IBM PSNR_norm 参考: 论文级别通常在 25-35 dB 左右
    # codebook 利用率: 良好训练的 tokenizer 应 >50%

    # ── 保存指标 ──────────────────────────────────────────────────────────────
    metrics_path = out_dir / "metrics.txt"
    with open(metrics_path, "w") as f:
        f.write(f"Evaluation: {args.n_samples} samples, {args.ddim_steps} DDIM steps\n\n")
        for name, (_, nt) in models_info.items():
            m = metrics[name]
            f.write(f"[{name}]  norm={nt}\n")
            for k, v in m.items():
                f.write(f"  {k}: {v:.4f}\n")
            f.write("\n")
    logging.info(f"Saved metrics → {metrics_path}")

    # ── 可视化 ────────────────────────────────────────────────────────────────
    if args.save_viz:
        visualize_reconstructions(
            x_raw, recons, metrics,
            save_path=out_dir / "reconstructions.png",
            n_show=min(6, args.n_samples),
        )
        visualize_error_maps(
            x_raw, recons,
            save_path=out_dir / "error_maps.png",
            n_show=min(4, args.n_samples),
        )

    return metrics


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Evaluate DEM DiVAE Tokenizer")
    # 模型
    p.add_argument("--ibm-ckpt", default=None,
                   help="IBM pretrained tokenizer 路径（flat state_dict）")
    p.add_argument("--ibm-norm-type", default="zscore", choices=["zscore", "minmax"],
                   help="IBM 模型使用的归一化方式（默认 zscore）\n"
                        "  zscore: 重建上限≈1580m（高海拔截断）\n"
                        "  minmax: 重建上限=6500m（需确认 IBM 训练时用的归一化）")
    p.add_argument("--custom-ckpt", default=None,
                   help="自训练 tokenizer checkpoint 路径（norm_type 从 config 自动读取）")
    # 数据
    p.add_argument("--data-dir", default="data/TerraMesh")
    p.add_argument("--split", default="val",
                   help="评估数据集分片")
    p.add_argument("--n-samples", type=int, default=200,
                   help="评估样本数量")
    # 评估参数
    p.add_argument("--ddim-steps", type=int, default=50,
                   help="DDIM 去噪步数（IBM 评估使用 50）")
    p.add_argument("--eval-batch-size", type=int, default=4,
                   help="推理 batch size（根据 GPU 显存调整）")
    # 输出
    p.add_argument("--output-dir", default="output/tokenizer_eval")
    p.add_argument("--save-viz", action="store_true", default=True,
                   help="保存重建可视化图片（默认开启）")
    p.add_argument("--no-viz", dest="save_viz", action="store_false")
    # 设备
    p.add_argument("--device", type=int, default=0,
                   help="CUDA device ID")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    evaluate(args)
