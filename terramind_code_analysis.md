# TerraMind 代码结构深度分析

TerraMind 是由 IBM、ESA Φ-lab 和 FAST-EO 联合构建的**首个 any-to-any 生成式地球观测基础模型**，灵感来源于 Apple 的 [4M (Massively Multimodal Masked Modeling)](https://github.com/apple/ml-4m/) 框架。

---

## 1. 目录结构总览

```
terramind/
├── __init__.py                  # 注册 model 和 tokenizer
├── utils.py                     # 工具函数 (denormalize, hash, ntuple)
├── README.md
├── model/                       # 🧠 主模型（编码器-解码器 Transformer）
│   ├── terramind.py             # ⭐ 核心：TerraMind 编码器-解码器模型
│   ├── terramind_vit.py         # TerraMindViT：仅编码器的 ViT 变体（用于下游微调）
│   ├── terramind_tim.py         # TerraMind-in-the-Middle：链式推理
│   ├── terramind_generation.py  # TerraMindGeneration：封装生成流程
│   ├── terramind_register.py    # ⭐ 模型注册 + 预训练权重加载
│   ├── encoder_embeddings.py    # 编码器侧的模态嵌入层
│   ├── decoder_embeddings.py    # 解码器侧的模态嵌入层
│   ├── modality_info.py         # ⭐ 所有模态的元信息定义
│   ├── generate.py              # 生成采样器 (MaskGIT / ROAR / 自回归)
│   └── tm_utils.py              # Transformer Block, Attention, LayerNorm 等
│
└── tokenizer/                   # 🔢 Tokenizer（将连续数据离散化）
    ├── vqvae.py                 # ⭐ 核心：VQ / VQVAE / DiVAE 模型
    ├── vqvae_backbone.py        # Backbone 注册
    ├── tokenizer_register.py    # ⭐ Tokenizer 注册 + 预训练权重
    ├── tokenizer_backbones_register.py
    ├── models/                  # Tokenizer 的编解码器架构
    │   ├── vit_models.py        # ViT 编码器/解码器
    │   ├── mlp_models.py        # MLP 编码器/解码器
    │   ├── uvit.py              # UViT（扩散解码器）
    │   └── unet/                # UNet（扩散解码器）
    ├── quantizers/              # 量化器实现
    │   ├── quantize_lucid.py    # VectorQuantizer (EMA / cosine sim)
    │   ├── quantize_memcodes.py # Memcodes 量化器
    │   └── quantize_finite_scalar.py  # ⭐ FSQ（TerraMind v1 主要使用）
    ├── scheduling/              # 扩散调度器
    │   ├── scheduling_ddpm.py
    │   ├── scheduling_ddim.py
    │   └── diffusion_pipeline.py
    └── text/                    # 文本/坐标 Tokenizer
        └── text_tokenizer.py    # CaptionTokenizer + CoordsTokenizer
```

---

## 2. 整体训练流程（两阶段）

```mermaid
graph TD
    A["阶段 1: 训练 Tokenizer"] --> B["阶段 2: 预训练主模型"]
    
    subgraph Stage1["阶段 1：每种模态独立训练一个 Tokenizer"]
        A1["原始遥感图像<br/>S2L2A / S1GRD / DEM / ..."] --> A2["ViT-B Encoder<br/>Patch Embedding → Transformer"]
        A2 --> A3["Quant Projection<br/>Conv2d → latent_dim"]
        A3 --> A4["FSQ 量化器<br/>连续 → 离散 token"]
        A4 --> A5["UNet 扩散解码器<br/>token → 重建图像"]
        A5 --> A6["损失: MSE 重建"]
    end
    
    subgraph Stage2["阶段 2：多模态掩码建模预训练"]
        B1["多模态 token 输入<br/>随机掩码部分模态"] --> B2["Transformer Encoder<br/>12~24 层 Block"]
        B2 --> B3["Transformer Decoder<br/>12~24 层 DecoderBlock<br/>(Self-Attn + Cross-Attn)"]
        B3 --> B4["各模态 Head<br/>Logits → Token ID"]
        B4 --> B5["损失: Cross-Entropy<br/>预测被掩码的 token"]
    end
```

---

## 3. Tokenizer 详细解析

### 3.1 三层类继承

| 类 | 文件 | 用途 |
|---|---|---|
| `VQ` | [vqvae.py](file:///Users/cylenlc/terratorch/terratorch/models/backbones/terramind/tokenizer/vqvae.py#L57) | 基类：编码器 + 量化器（无解码器） |
| `VQVAE` | [vqvae.py](file:///Users/cylenlc/terratorch/terratorch/models/backbones/terramind/tokenizer/vqvae.py#L437) | 编码器 + 量化器 + **ViT 解码器**（直接重建） |
| `DiVAE` | [vqvae.py](file:///Users/cylenlc/terratorch/terratorch/models/backbones/terramind/tokenizer/vqvae.py#L545) | 编码器 + 量化器 + **扩散解码器**（v1 主力） |

### 3.2 编码流程 (`VQ.encode`)

```python
def encode(self, x):
    x = self.prepare_input(x)       # 可选：反标准化 / 语义分割嵌入
    h = self.encoder(x)             # ViT-B 编码器：(B,C,H,W) → (B,D,H/P,W/P)
    h = self.quant_proj(h)          # Conv2d 投影：D → latent_dim (=5)
    quant, code_loss, tokens = self.quantize(h)  # 量化
    return quant, code_loss, tokens
```

### 3.3 量化器：FSQ（Finite Scalar Quantizer）

TerraMind v1 使用 **FSQ** 而非传统 VQ，`codebook_size="8-8-8-6-5"` 表示 5 个维度分别量化为 8/8/8/6/5 个离散级别：

```python
# quantize_finite_scalar.py
class FiniteScalarQuantizer(nn.Module):
    def forward(self, x):
        # x: (B, latent_dim=5, H/P, W/P)
        x = rearrange(x, 'b c h w -> b (h w) c')
        # Sigmoid → 映射到 [0, levels-1] → round (STE)
        number = round_ste(sigmoid(x) * (levels - 1))
        code = number / (levels - 1)          # 归一化 code
        indice = (number * basis).sum(dim=-1)  # 混合进制编码 → 单一整数 token
        # 总 codebook_size = 8*8*8*6*5 = 15360
        return quantize, loss=0, embed_ind
```

> [!IMPORTANT]
> FSQ **没有辅助损失**（commitment loss = 0），也不需要 EMA 更新 codebook，训练更稳定。

### 3.4 解码流程（DiVAE 扩散解码器）

DiVAE 的解码使用**条件扩散模型**：

```
训练时 (train_forward):
1. 编码器提取 quant 作为条件
2. 对真实图像加噪 → input_noised
3. UNet 解码器预测去噪结果: decoder(input_noised, timestep, quant)
4. MSE Loss (prediction_type="sample")

推理时 (decode_quant):
1. 从纯噪声开始
2. 用 DDIM/DDPM 调度器迭代去噪 (默认 50 步)
3. quant 作为条件注入 UNet
```

### 3.5 TerraMind v1 各模态 Tokenizer 配置

| 模态 | 类型 | 通道数 | 量化方式 | Codebook Size | 解码器 |
|---|---|---|---|---|---|
| S2L2A | DiVAE | 12 | FSQ `8-8-8-6-5` | 15,360 | UNet |
| S1RTC | DiVAE | 2 | FSQ `8-8-8-6-5` | 15,360 | UNet |
| S1GRD | DiVAE | 2 | FSQ `8-8-8-6-5` | 15,360 | UNet |
| DEM | DiVAE | 1 | FSQ `8-8-8-6-5` | 15,360 | UNet |
| NDVI | DiVAE | 1 | FSQ `8-8-8-6-5` | 15,360 | UNet |
| LULC | **VQVAE** | 9/10 | FSQ `7-5-5-5-5` | 4,375 | **ViT** |
| Caption | WordPiece | - | - | 30,000 | - |
| Coords | WordPiece | - | - | 30,000 | - |

> [!NOTE]
> LULC 使用 VQVAE（直接 ViT 重建），因为语义分割是离散标签，不需要扩散过程。
> 文本和坐标使用 WordPiece tokenizer，不是神经网络。

---

## 4. 主模型架构

### 4.1 TerraMind (编码器-解码器) 

核心类：[TerraMind](file:///Users/cylenlc/terratorch/terratorch/models/backbones/terramind/model/terramind.py#L34)

```
┌────────────────────────────────────────────┐
│           多模态输入 (已 tokenized)          │
│  tok_s2l2a  tok_s1grd  tok_dem  caption ...│
└──────────────────┬─────────────────────────┘
                   ▼
┌──────────────────────────────────────────────┐
│         Encoder Embeddings (per modality)     │
│  token_emb + pos_emb(2D sincos) + mod_emb    │
└──────────────────┬───────────────────────────┘
                   ▼
┌──────────────────────────────────────────────┐
│          随机掩码 + Token 选择               │
│  forward_mask_encoder: 保留 num_encoder_tokens│
└──────────────────┬───────────────────────────┘
                   ▼
┌──────────────────────────────────────────────┐
│        Transformer Encoder (12-24 Block)     │
│     Self-Attention (SDPA) + SwiGLU MLP       │
│     + DropPath + LayerNorm (无 bias)          │
└──────────────────┬───────────────────────────┘
                   ▼
          encoder_norm(x)
                   │
     ┌─────────────┤
     ▼             ▼
decoder_proj    encoder_emb
  (Linear)         │
     │             │
     └──── + ──────┘ = context
                   ▼
┌──────────────────────────────────────────────┐
│        Transformer Decoder (12-24 Block)     │
│  Self-Attn + Cross-Attn(context) + SwiGLU    │
│  decoder_sep_mask: 模态间不互相 attend        │
└──────────────────┬───────────────────────────┘
                   ▼
          decoder_norm(y)
                   ▼
┌──────────────────────────────────────────────┐
│       Per-Modality Logits Head               │
│  to_logits: Linear(dim → vocab_size)          │
│  (与 token_emb 共享权重)                      │
└──────────────────┬───────────────────────────┘
                   ▼
         Cross-Entropy Loss
```

### 4.2 模态嵌入系统

三种编码器嵌入类型：

| 类 | 用途 | 输入 | 嵌入方式 |
|---|---|---|---|
| `ImageEncoderEmbedding` | 原始图像 | (B,C,H,W) | Linear(patch_flatten → dim) + 2D sincos pos_emb + mod_emb |
| `ImageTokenEncoderEmbedding` | 已 tokenize 的图像 | (B,H,W) int | nn.Embedding(vocab→dim) + 2D sincos pos_emb + mod_emb |
| `SequenceEncoderEmbedding` | 文本/坐标序列 | (B,L) int | nn.Embedding(vocab→dim) + 1D sincos pos_emb + mod_emb |

> [!TIP]
> `mod_emb` 是一个 **可学习的模态标识嵌入**，每种模态一个，让模型区分不同模态的 token。编码器和解码器之间**共享** `mod_emb` 参数。

解码器嵌入额外包含：
- `to_logits`: Linear(dim → vocab_size)，与 `token_emb` 共享权重
- 图像模态解码时，输入 token 被替换为 `mask_token`（类似 BERT/MAE）

### 4.3 模型规模

| 变体 | dim | heads | encoder_depth | decoder_depth |
|---|---|---|---|---|
| tiny | 192 | 3 | 12 | 12 |
| small | 384 | 6 | 12 | 12 |
| **base** | **768** | **12** | **12** | **12** |
| large | 1024 | 16 | 24 | 24 |

所有变体共同特点：`SiLU + GatedMLP (SwiGLU)`、`无 bias LayerNorm`、`无 qkv_bias`。

---

## 5. 预训练流程详解

### 5.1 阶段一：Tokenizer 预训练

**目标**：为每种模态训练一个独立的 tokenizer，将连续数据映射为离散 token。

```
训练配置（以 S2L2A 为例）:
- 数据：MajorTOM-Core + SSL4EO-S12
- 输入：224~256 随机裁剪
- 架构：ViT-B Encoder + UNet Decoder (patch_size_dec=4)
- 量化：FSQ "8-8-8-6-5" (latent_dim=5)
- 扩散：1000 timesteps, linear β schedule, sample prediction
- 优化：AdamW, lr=1.4e-4, weight_decay=0.05, grad_clip=1.0
- 混精：FP16, EMA decay=0.9999
- 规模：batch_size=2048 (32 GPU × 64), ~100 epochs
```

DiVAE 训练的 `train_forward`：
```python
def train_forward(self, input_clean, input_noised, timesteps, ...):
    # 1. 编码+量化（可冻结编码器）
    quant, code_loss, _ = self.encode(input_clean)
    
    # 2. 可选：Classifier-Free Guidance dropout
    #    随机将部分条件 mask 掉
    if self.cfg_dist and self.training:
        cond_mask = bernoulli_sample(...)
    
    # 3. 扩散解码器前向
    dec = self.decoder(input_noised, timesteps, quant, cond_mask=cond_mask)
    return dec, code_loss
```

### 5.2 阶段二：主模型预训练

**目标**：训练多模态 Transformer，学习所有模态之间的跨模态关系。

数据预处理（**离线 tokenization**）：
```
原始数据 → Tokenizer encode → 离散 token → 存储为 _tokens 文件
```

`TerraMind.forward()` 核心流程：
```python
def forward(self, mod_dict, num_encoder_tokens, num_decoder_tokens, loss_type="mod"):
    # 1. 编码器嵌入：每种模态独立 embedding
    encoder_mod_dict = {mod: self.encoder_embeddings[mod](d) for mod, d in mod_dict.items()}
    
    # 2. 掩码选择：随机选 num_encoder_tokens 个未被 mask 的 token
    encoder_tokens, encoder_emb, encoder_mask, _ = self.forward_mask_encoder(...)
    
    # 3. 解码器嵌入 + 掩码选择
    decoder_mod_dict = {mod: self.decoder_embeddings[mod].forward_embed(d) for ...}
    decoder_tokens, decoder_emb, ..., target_ids, decoder_attention_mask, _ = self.forward_mask_decoder(...)
    
    # 4. Encoder forward
    x = encoder_tokens + encoder_emb
    x = self.forward_encoder(x, encoder_mask)
    
    # 5. Decoder forward (Cross-Attention to encoder output)
    context = self.decoder_proj_context(x) + encoder_emb
    y = decoder_tokens + decoder_emb
    y = self.forward_decoder(y, context, encoder_mask, decoder_attention_mask)
    
    # 6. 计算 loss: per-modality cross-entropy → 取均值
    loss, mod_loss = self.forward_mod_loss(y, target_ids, ...)
    return loss, mod_loss
```

> [!IMPORTANT]
> **掩码策略**：
> - 图像模态：decoder 输入被替换为 `mask_token`（全量预测）
> - 序列模态：使用 shift-left 因果掩码（自回归预测）
> - `decoder_sep_mask=True`：不同模态的 decoder token **互不 attend**
> - 解码器中模态顺序**随机打乱**

### 5.3 损失函数

两种模式（通过 `loss_type` 参数控制）：

| 模式 | 计算方式 | 效果 |
|---|---|---|
| `"mod"` (默认) | 每个模态独立算 CE mean，再对模态取均值 | 平等对待每种模态 |
| `"token"` | 所有模态的 token loss 按数量加权平均 | token 多的模态权重大 |

---

## 6. 推理/生成流程

### 6.1 模型变体

| 变体 | 类 | 用途 |
|---|---|---|
| `terramind_v1_base` | `TerraMindViT` | **仅编码器**，用于下游任务微调 |
| `terramind_v1_base_encdec` | `TerraMind` | 完整编解码器 |
| `terramind_v1_base_tim` | `TerraMindTiM` | 链式推理 (Think-in-the-Middle) |
| `terramind_v1_base_generate` | `TerraMindGeneration` | 封装生成采样 |

### 6.2 生成采样器 (`GenerationSampler`)

支持三种方案：

**MaskGIT**（图像模态）：
```
1. 所有 target token 初始化为 mask_token
2. 多步迭代（cosine/linear schedule 控制每步解码数量）：
   a. 模型预测所有 mask 位置的 logits
   b. 采样 token，按置信度选择 top-K 个
   c. 将选中的 token 填入，其余保持 mask
3. 重复直到所有 token 被填充
```

**ROAR**（随机顺序自回归，图像模态）：类似 MaskGIT 但随机选择位置顺序。

**Autoregressive**（序列模态如 caption、coords）：标准自回归逐 token 生成。

### 6.3 从 token 还原为图像

```python
# 生成得到离散 token → 查 FSQ codebook → 量化向量 → DiVAE 解码器(扩散去噪) → 图像
tokens = model.generate(...)                  # (B, H/P, W/P) int
quant = tokenizer.tokens_to_embedding(tokens) # FSQ lookup → (B, latent_dim, H/P, W/P)
image = tokenizer.decode_quant(quant, timesteps=50)  # DDIM 50步去噪 → (B, C, H, W)
```

---

## 7. 关键设计总结

| 设计决策 | 选择 | 原因 |
|---|---|---|
| 量化方式 | FSQ | 无 commitment loss，训练稳定，不需要 EMA |
| Tokenizer 解码器 | DiVAE (扩散) | 重建质量优于普通 VQVAE |
| 模态间 decoder attention | 分离 (`sep_mask`) | 避免不同模态在解码时互相干扰 |
| MLP 类型 | SwiGLU (GatedMLP) | 性能优于标准 MLP |
| 位置编码 | 固定 sincos | 支持不同分辨率的位置编码插值 |
| 嵌入共享 | encoder/decoder mod_emb 共享 | 减少参数 |
| 输出投影 | to_logits 与 token_emb 共享权重 | 类似 GPT 的 weight tying |
