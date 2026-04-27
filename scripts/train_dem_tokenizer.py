#!/usr/bin/env python3
"""
从头训练 DEM DiVAE Tokenizer（使用 TerraMesh DEM 数据）

架构与 IBM TerraMind v1 DEM Tokenizer 完全一致：
  - Encoder:    ViT-B (patch_size=16, dim=768, 12 blocks)
  - Quantizer:  FSQ codebook "8-8-8-6-5" → 15360 codes, latent_dim=5
  - Decoder:    UNet-Patched (patch_size_dec=4)
  - Diffusion:  DDPM/DDIM, prediction_type="sample", zero_terminal_snr=True

IBM 原始训练设置（参考）：
  - 数据:   TerraMesh train split (~8M samples, 793 shards)
  - GPU:    16× A100
  - Batch:  2048 (effective), lr=1.41e-4, epochs=20
  - 优化器: AdamW, weight_decay=0.05, betas=(0.9,0.99)

本脚本设置（2× 1080Ti，使用 val split ~82K samples）：
  - Batch:  --batch-size × n_gpus × --grad-accum (effective)
  - 默认:   8 × 2 × 2 = 32 effective batch
  - lr:     5e-5 (线性缩放: 1.41e-4 × sqrt(32/2048) ≈ 5.6e-5)
  - epochs: 100

用法：
  # 单卡或自动多卡（DataParallel）
  python scripts/train_dem_tokenizer.py \\
      --data-dir data/TerraMesh \\
      --output-dir output/dem_tokenizer \\
      --epochs 100 --batch-size 8 --grad-accum 2

  # 指定设备
  python scripts/train_dem_tokenizer.py --devices 0,1 ...

依赖安装：
  uv pip install diffusers==0.30.0 einops webdataset numcodecs tqdm matplotlib
"""

import argparse
import gc
import io
import json
import logging
import math
import os
import sys
import tarfile
import time
import zipfile
from pathlib import Path

import numcodecs
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm

# 将 terratorch repo 根目录加入 path，并 stub 重量级 __init__.py
import types

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

_TERRATORCH = ROOT / "terratorch"

# Stub 中间层 __init__.py（它们有大量与 tokenizer 无关的依赖）
# Python 仍会正确定位子模块文件，只是不执行 __init__.py 的副作用代码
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

# terratorch.registry 需要提供 TERRATORCH_FULL_MODEL_REGISTRY（tokenizer_register.py 使用）
import terratorch.registry as _reg
if not hasattr(_reg, "TERRATORCH_FULL_MODEL_REGISTRY"):
    class _DummyRegistry:
        def register(self, fn):
            return fn
    _reg.TERRATORCH_FULL_MODEL_REGISTRY = _DummyRegistry()

from terratorch.models.backbones.terramind.tokenizer.vqvae import DiVAE

# ── 归一化统计 ──────────────────────────────────────────────────────────────
# z-score 参考（TerraMesh 官方），仅保留供参考
DEM_MEAN = 651.663
DEM_STD  = 928.168

# Min-max 归一化：将 DEM 值线性映射到 [-1, 1]
# DDIM thresholding=True 会把每步 x_0 预测夹到 [-1, 1]；
# 使用 z-score 时上限仅 1σ+mean≈1580m，高海拔全部被截断。
# 改用 min-max 后解码输出仍在 [-1, 1]，反归一化即可恢复全范围。
DEM_CLIP_MIN  = -500.0    # meters（覆盖低洼/海岸线）
DEM_CLIP_MAX  = 6500.0    # meters（覆盖 TerraMesh 99.9% 样本）
DEM_NORM_MID  = (DEM_CLIP_MIN + DEM_CLIP_MAX) / 2    # 3000.0
DEM_NORM_SCALE = (DEM_CLIP_MAX - DEM_CLIP_MIN) / 2   # 3500.0
NORM_TYPE = "minmax"

IMAGE_SIZE = 256  # 训练图像尺寸（原始数据 264×264，center-crop 到 256）


def normalize_dem(x: torch.Tensor) -> torch.Tensor:
    """原始高程 (meters) → [-1, 1]"""
    return (x.clamp(DEM_CLIP_MIN, DEM_CLIP_MAX) - DEM_NORM_MID) / DEM_NORM_SCALE


def denormalize_dem(x_norm: torch.Tensor) -> torch.Tensor:
    """[-1, 1] → 原始高程 (meters)"""
    return x_norm * DEM_NORM_SCALE + DEM_NORM_MID


# ── 数据解码 ──────────────────────────────────────────────────────────────────

def decode_zarr(value: bytes) -> np.ndarray | None:
    """zarr.zip bytes → float32 ndarray (1, H, W)"""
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
        if arr.ndim == 4:   # (T, C, H, W) → (C, H, W)
            arr = arr[0]
        return arr          # (1, H, W)
    except Exception:
        return None


def center_crop_or_resize(x: torch.Tensor, size: int) -> torch.Tensor:
    """(1, H, W) → (1, size, size)，优先 center-crop，必要时 resize"""
    _, H, W = x.shape
    if H >= size and W >= size:
        top = (H - size) // 2
        left = (W - size) // 2
        return x[:, top:top + size, left:left + size]
    return F.interpolate(
        x.unsqueeze(0), size=(size, size), mode="bilinear", align_corners=False
    ).squeeze(0)


# ── Dataset ───────────────────────────────────────────────────────────────────

class DEMTarDataset(torch.utils.data.Dataset):
    """
    从模态专属 tar shard 中逐样本读取 DEM 数据。

    目录结构：
        data_dir/{split}/DEM/majortom_shard_000001.tar
        data_dir/{split}/DEM/majortom_shard_000002.tar
        ...
        data_dir/{split}/DEM/ssl4eos12_shard_000009.tar
    """

    def __init__(self, data_dir: str, split: str, image_size: int = IMAGE_SIZE):
        self.image_size = image_size
        dem_dir = Path(data_dir) / split / "DEM"
        if not dem_dir.exists():
            raise FileNotFoundError(f"DEM directory not found: {dem_dir}")

        shard_paths = sorted(dem_dir.glob("*.tar"))
        if not shard_paths:
            raise FileNotFoundError(f"No .tar shards found in {dem_dir}")

        # 建立索引：(shard_path_str, member_name)
        logging.info(f"Indexing {len(shard_paths)} shards …")
        self._index: list[tuple[str, str]] = []
        for sp in shard_paths:
            with tarfile.open(sp) as tf:
                for name in tf.getnames():
                    self._index.append((str(sp), name))

        logging.info(f"[DEMTarDataset] {len(self._index)} samples from {len(shard_paths)} shards")

        # 每个 worker 进程的 tar 文件句柄缓存
        self._handles: dict[tuple[int, str], tarfile.TarFile] = {}

    def __len__(self) -> int:
        return len(self._index)

    def _open(self, path: str) -> tarfile.TarFile:
        key = (os.getpid(), path)
        if key not in self._handles:
            self._handles[key] = tarfile.open(path)
        return self._handles[key]

    def __getitem__(self, idx: int) -> torch.Tensor | None:
        shard_path, name = self._index[idx]
        try:
            tf = self._open(shard_path)
            f = tf.extractfile(name)
            if f is None:
                return None
            arr = decode_zarr(f.read())
            if arr is None:
                return None
            x = torch.from_numpy(arr)                           # (1, H, W)
            x = center_crop_or_resize(x, self.image_size)       # (1, 256, 256)
            x = normalize_dem(x)                                 # → [-1, 1]
            return x
        except Exception:
            return None


def collate_skip_none(batch):
    batch = [b for b in batch if b is not None]
    if not batch:
        return None
    return torch.stack(batch)


# ── 模型构建 ──────────────────────────────────────────────────────────────────

def build_dem_divae(sync_codebook: bool = True) -> DiVAE:
    """构建与 IBM TerraMind v1 DEM Tokenizer 完全相同的 DiVAE 架构。"""
    return DiVAE(
        # VQ (encoder + quantizer) 参数
        image_size=IMAGE_SIZE,
        n_channels=1,
        enc_type="vit_b_enc",
        patch_size=16,
        patch_proj=True,
        post_mlp=True,
        quant_type="fsq",
        codebook_size="8-8-8-6-5",   # → 8×8×8×6×5 = 15360 codes
        latent_dim=5,
        norm_codes=True,
        sync_codebook=sync_codebook,
        # DiVAE (decoder + diffusion) 参数
        dec_type="unet_patched",      # PatchedUNetCondCat, patch_size_dec=4 (hardcoded)
        num_train_timesteps=1000,
        beta_schedule="linear",
        prediction_type="sample",     # decoder 直接预测 x_0
        clip_sample=True,
        thresholding=True,
        zero_terminal_snr=True,
        scheduler="ddim",
    )


# ── DataParallel 训练包装器 ───────────────────────────────────────────────────

class DiVAETrainWrapper(nn.Module):
    """
    将 DiVAE 的训练前向过程封装为标准 forward()，
    使其可被 nn.DataParallel 正确分发到多卡。

    forward(x) 做：
      1. 采样随机 timestep
      2. 使用注册 buffer 的 alphas_cumprod 添加噪声
      3. 调用 divae.train_forward(x_clean, x_noisy, t)
      4. 返回 per-sample 重建损失（标量 codebook loss 对 FSQ 始终为 0）
    """

    def __init__(self, divae: DiVAE):
        super().__init__()
        self.divae = divae
        # 将 scheduler 的 alphas_cumprod 注册为 buffer，
        # DataParallel 会自动复制到每张卡
        self.register_buffer(
            "alphas_cumprod",
            divae.noise_scheduler.alphas_cumprod.clone().float(),
        )

    def _add_noise(
        self,
        x: torch.Tensor,
        noise: torch.Tensor,
        t: torch.LongTensor,
    ) -> torch.Tensor:
        ac = self.alphas_cumprod.to(dtype=x.dtype)
        sqrt_a = ac[t] ** 0.5
        sqrt_1a = (1.0 - ac[t]) ** 0.5
        # 广播到 (B, 1, 1, 1)
        while sqrt_a.dim() < x.dim():
            sqrt_a = sqrt_a.unsqueeze(-1)
            sqrt_1a = sqrt_1a.unsqueeze(-1)
        return sqrt_a * x + sqrt_1a * noise

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            recon_loss: per-sample MSE losses, shape (B,)
            code_loss:  per-sample codebook loss (≡ 0 for FSQ), shape (B,)
        """
        B = x.shape[0]
        t = torch.randint(0, self.divae.num_train_timesteps, (B,), device=x.device)
        noise = torch.randn_like(x)
        x_noisy = self._add_noise(x, noise, t)

        pred, code_loss = self.divae.train_forward(x, x_noisy, t)
        recon_loss = F.mse_loss(pred, x, reduction="none").mean(dim=[1, 2, 3])  # (B,)
        code_loss = code_loss.expand(B)  # scalar → (B,)
        return recon_loss, code_loss


# ── 学习率调度（cosine + warmup） ────────────────────────────────────────────

def cosine_lr_with_warmup(
    optimizer: torch.optim.Optimizer,
    step: int,
    warmup_steps: int,
    total_steps: int,
    base_lr: float,
    min_lr: float = 0.0,
) -> float:
    if step < warmup_steps:
        lr = base_lr * step / max(warmup_steps, 1)
    else:
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        lr = min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))
    for pg in optimizer.param_groups:
        pg["lr"] = lr
    return lr


# ── 训练主循环 ────────────────────────────────────────────────────────────────

def train(args):
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # 设备
    if args.devices:
        device_ids = [int(d) for d in args.devices.split(",")]
    else:
        device_ids = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []

    device = torch.device(f"cuda:{device_ids[0]}" if device_ids else "cpu")
    use_amp = device.type == "cuda"
    logging.info(f"Device: {device}, GPUs: {device_ids}, AMP: {use_amp}")

    # 输出目录
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── 数据 ─────────────────────────────────────────────────────────────────
    dataset = DEMTarDataset(args.data_dir, args.split, IMAGE_SIZE)
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=args.batch_size * max(len(device_ids), 1),
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_skip_none,
        drop_last=True,
        persistent_workers=(args.num_workers > 0),
    )
    steps_per_epoch = len(loader)
    total_steps = steps_per_epoch * args.epochs // args.grad_accum
    warmup_steps = steps_per_epoch * args.warmup_epochs // args.grad_accum

    logging.info(
        f"Dataset: {len(dataset)} samples | "
        f"steps/epoch: {steps_per_epoch} | "
        f"total optimizer steps: {total_steps}"
    )

    # ── 模型 ─────────────────────────────────────────────────────────────────
    sync_codebook = len(device_ids) > 1
    divae = build_dem_divae(sync_codebook=sync_codebook)
    wrapper = DiVAETrainWrapper(divae).to(device)

    if len(device_ids) > 1:
        logging.info(f"Using DataParallel on GPUs: {device_ids}")
        wrapper = nn.DataParallel(wrapper, device_ids=device_ids)

    # ── 优化器 ───────────────────────────────────────────────────────────────
    # IBM 设置: AdamW, lr=1.41e-4 (eff_batch=2048), weight_decay=0.05, betas=(0.9, 0.99)
    # 线性缩放到本地 effective batch
    eff_batch = args.batch_size * max(len(device_ids), 1) * args.grad_accum
    if args.lr is None:
        # 基于 IBM lr 线性缩放（sqrt rule）
        args.lr = 1.41e-4 * math.sqrt(eff_batch / 2048)
    logging.info(
        f"Effective batch: {eff_batch} | LR: {args.lr:.2e} "
        f"(IBM ref: 1.41e-4 with eff_batch=2048)"
    )

    optimizer = torch.optim.AdamW(
        wrapper.parameters(),
        lr=args.lr,
        betas=(0.9, 0.99),
        weight_decay=0.05,
        eps=1e-8,
    )
    scaler = GradScaler(enabled=use_amp)

    # ── 断点续训 ─────────────────────────────────────────────────────────────
    start_epoch = 0
    global_step = 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        # 加载模型权重（兼容 DataParallel 包装的 state_dict）
        raw_model = wrapper.module if hasattr(wrapper, "module") else wrapper
        raw_model.divae.load_state_dict(ckpt["model"], strict=False)
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        if "scaler" in ckpt:
            scaler.load_state_dict(ckpt["scaler"])
        start_epoch = ckpt.get("epoch", 0)
        global_step = ckpt.get("global_step", 0)
        logging.info(f"Resumed from {args.resume}, epoch {start_epoch}")

    # ── 训练循环 ──────────────────────────────────────────────────────────────
    best_loss = float("inf")
    for epoch in range(start_epoch, args.epochs):
        wrapper.train()
        epoch_recon = 0.0
        epoch_code = 0.0
        n_batches = 0
        t0 = time.time()

        # set_to_none=True 实际释放梯度内存，而非仅清零
        optimizer.zero_grad(set_to_none=True)
        pbar = tqdm(loader, desc=f"Epoch {epoch+1}/{args.epochs}", leave=False)

        for step_in_epoch, batch in enumerate(pbar):
            if batch is None:
                continue
            batch = batch.to(device, non_blocking=True)

            with autocast(enabled=use_amp):
                recon_loss, code_loss = wrapper(batch)
                loss = (recon_loss + code_loss).mean() / args.grad_accum

            scaler.scale(loss).backward()

            # 记录损失值（.item() 立即脱离计算图）
            recon_val = recon_loss.mean().item()
            code_val  = code_loss.mean().item()

            # 显式释放中间张量，避免持有计算图引用
            del recon_loss, code_loss, loss
            del batch

            if (step_in_epoch + 1) % args.grad_accum == 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(wrapper.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

                lr = cosine_lr_with_warmup(
                    optimizer, global_step, warmup_steps, total_steps,
                    args.lr, min_lr=0.0,
                )
                global_step += 1

            epoch_recon += recon_val
            epoch_code  += code_val
            n_batches += 1

            if n_batches % args.log_every == 0:
                pbar.set_postfix({
                    "recon": f"{epoch_recon/n_batches:.4f}",
                    "lr": f"{optimizer.param_groups[0]['lr']:.2e}",
                })

        # epoch 结束：释放 CUDA 碎片化缓存，防止长时间训练后 OOM
        pbar.close()
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        elapsed = time.time() - t0
        avg_recon = epoch_recon / max(n_batches, 1)
        avg_code  = epoch_code  / max(n_batches, 1)

        mem_info = ""
        if device.type == "cuda":
            alloc = torch.cuda.memory_allocated(device) / 1024**3
            resv  = torch.cuda.memory_reserved(device)  / 1024**3
            mem_info = f" | GPU mem alloc={alloc:.2f}GB resv={resv:.2f}GB"

        logging.info(
            f"Epoch {epoch+1}/{args.epochs} | "
            f"recon_loss={avg_recon:.4f} | "
            f"code_loss={avg_code:.4f} | "
            f"lr={optimizer.param_groups[0]['lr']:.2e} | "
            f"time={elapsed:.0f}s{mem_info}"
        )

        # ── 保存 checkpoint ────────────────────────────────────────────────
        if (epoch + 1) % args.save_every == 0 or (epoch + 1) == args.epochs:
            raw_model = wrapper.module if hasattr(wrapper, "module") else wrapper
            ckpt = {
                "model": raw_model.divae.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(),
                "epoch": epoch + 1,
                "global_step": global_step,
                "config": {
                    "image_size": IMAGE_SIZE,
                    "n_channels": 1,
                    "norm_type": NORM_TYPE,
                    "dem_clip_min": DEM_CLIP_MIN,
                    "dem_clip_max": DEM_CLIP_MAX,
                    "dem_norm_mid": DEM_NORM_MID,
                    "dem_norm_scale": DEM_NORM_SCALE,
                    "codebook_size": "8-8-8-6-5",
                    "latent_dim": 5,
                },
            }
            save_path = out_dir / f"checkpoint_epoch{epoch+1:03d}.pt"
            torch.save(ckpt, save_path)
            logging.info(f"Saved checkpoint → {save_path}")

            # 保存最优模型（只保存 model state_dict，格式与 IBM 一致）
            if avg_recon < best_loss:
                best_loss = avg_recon
                best_path = out_dir / "best_model.pt"
                torch.save(raw_model.divae.state_dict(), best_path)
                logging.info(f"  ↳ Best model updated → {best_path}")

    logging.info(f"训练完成。最佳重建损失: {best_loss:.4f}")


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Train DEM DiVAE Tokenizer from scratch")
    # 数据
    p.add_argument("--data-dir", default="data/TerraMesh",
                   help="TerraMesh 数据根目录（含 val/DEM/*.tar）")
    p.add_argument("--split", default="val",
                   help="用于训练的数据集分片（val 作为小规模训练集）")
    # 模型输出
    p.add_argument("--output-dir", default="output/dem_tokenizer")
    p.add_argument("--resume", default=None,
                   help="从 checkpoint 续训的路径")
    # 训练超参
    p.add_argument("--epochs", type=int, default=100,
                   help="训练 epoch 数 (IBM 原始: 20 epochs, ~8M 样本)")
    p.add_argument("--batch-size", type=int, default=4,
                   help="每张 GPU 的 batch size (IBM 原始: ~128/GPU；1080Ti 11GB 建议 4)")
    p.add_argument("--grad-accum", type=int, default=2,
                   help="梯度累积步数")
    p.add_argument("--lr", type=float, default=None,
                   help="学习率（默认按 IBM lr 对 effective batch 做 sqrt 缩放）")
    p.add_argument("--warmup-epochs", type=int, default=2,
                   help="LR warmup epoch 数 (IBM 原始: 1)")
    # 其他
    p.add_argument("--save-every", type=int, default=5,
                   help="每 N epoch 保存一次 checkpoint")
    p.add_argument("--log-every", type=int, default=50,
                   help="每 N batch 更新一次进度条")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--devices", default=None,
                   help="GPU device IDs，逗号分隔，如 '0,1'（默认使用所有可用 GPU）")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(args)
