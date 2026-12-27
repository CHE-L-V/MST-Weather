[English](README.md) | [中文](README_CN.md)

# MST-Weather

基于 **Dual U-Net + Swin Transformer Mixture-of-Experts (MoE)** 架构的中国区域短期气象预测模型（可训练参数量 **`19,275,165`**，约 19.28M）。

MST-Weather 输入连续两个 6 小时间隔的再分析场（`t-6h`、`t`），覆盖中国区域 **3°N–54°N, 72°E–136°E**（`0.25°` ERA5 网格 `205 × 257`，模型内部填充/裁剪为 `208 × 256`），支持递归滚动预测最多 **7 步（42 小时）**。其中 **UVB 辐射（`uvb`）不作为模型输入**，完全由其余 5 个地面气象要素推断得到。

---

## 模型架构

| 模块 | 配置 |
|---|---|
| 空间范围 | 中国区域，`3°N–54°N, 72°E–136°E`，`0.25°`（`205 × 257` → `208 × 256`） |
| 时间分辨率 | `6h` 步长，递归滚动预测最多 `7` 步（`6h–42h`） |
| Dual U-Net 编码器 | 为 `t-6h` 与 `t` 分别构建独立编码器，`base_channels=32`，`bilinear=false` → 每支路 `144` 通道 → 拼接为 **`288` 融合通道**（`52 × 64`） |
| Swin MoE 主干 | `24` 个 Block，`8` 头注意力，窗口大小 `4`，`mlp_ratio=0.8`（隐藏维度 **`230`**），`drop_path_rate=0.1` |
| MoE 层配置 | 共 `10` 个 MoE Block，索引为 **`[3, 5, 7, 11, 13, 15, 17, 19, 21, 23]`**，`4` 个本地专家，**Top-1 Cosine Router**，`normalize_gate=true`，`use_bpr=true`，`capacity_factor=1.25`，`aux_loss_weight=0.08` |
| 解码与残差 | 两级 `ConvTranspose2d` 上采样 + `final_conv` + 来自 `x_t` 的 `1×1` 残差映射（辅助 U-Net 解码器仅用于训练阶段重建损失，`reconstruction_loss_weight=0.1`） |
| 可训练参数量 | **`19,275,165`**（约 19.28M） |

---

## 输入与输出变量

输入为 **2 个时刻 × 5 个变量 = 10 通道**（`t-6h`、`t`）；输出为 **1 个时刻 × 6 个变量 = 6 通道**（`t+6h`）。递归预测时丢弃输出中的 `uvb`（索引 `4`），仅将 `[u10, v10, t2m, msl, tp]`（索引 `[0, 1, 2, 3, 5]`）反馈为下一时刻输入。

| 输出索引 | 变量 | 含义 | 单位 | 是否输入 | 均值 (`stats/dataset_stats.json`) | 标准差 (`stats/dataset_stats.json`) |
|---:|---|---|---|---:|---:|---:|
| 0 | `u10` | 10 米纬向风 | m/s | 是 | `0.0631` | `3.4284` |
| 1 | `v10` | 10 米经向风 | m/s | 是 | `-0.1153` | `3.1935` |
| 2 | `t2m` | 2 米气温 | K | 是 | `288.4200` | `15.1319` |
| 3 | `msl` | 海平面气压 | Pa | 是 | `101357.18` | `862.53` |
| 4 | `uvb` | 向下紫外 B 辐射（累计） | J/m² | **否** | `80958.42` | `121160.51` |
| 5 | `tp` | 总降水量（累计） | m | 是 | `0.000153` | `0.000549` |

`stats/dataset_stats.json` 中的归一化统计量基于 `45,292` 个训练时间步（`2,386,209,020` 个像元）计算。

---

## 评估结果（Epoch 14 对比持续性基线 Persistence）

在 `1,456` 组递归 7 步测试样本（`6h–42h`）上评估。评估日志包含全部 7 个预报时效，下表列出代表性时效（`6h`、`12h`、`24h`、`36h`、`42h`）的 **RMSE / ACC**（RMSE 越低、ACC 越高越好）。

| 时效 | 模型 | `u10` (m/s) | `v10` (m/s) | `t2m` (K) | `msl` (Pa) | `uvb` (J/m²) | `tp` (m) |
|---|---|---:|---:|---:|---:|---:|---:|
| **6h** | **MST-Weather (ep 14)** | **0.982** / **0.952** | **0.998** / **0.940** | **2.496** / **0.983** | **122.29** / **0.983** | **77,546** / **0.544** | **0.000426** / **0.643** |
| 6h | Persistence | 1.716 / 0.857 | 1.751 / 0.820 | 3.938 / 0.961 | 240.07 / 0.928 | 150,531 / 0.069 | 0.000618 / 0.376 |
| **12h** | **MST-Weather (ep 14)** | **1.258** / **0.918** | **1.279** / **0.901** | **3.200** / **0.974** | **179.61** / **0.963** | **78,970** / **0.509** | **0.000464** / **0.551** |
| 12h | Persistence | 2.242 / 0.756 | 2.337 / 0.679 | 5.625 / 0.932 | 322.29 / 0.877 | 175,589 / -0.212 | 0.000680 / 0.248 |
| **24h** | **MST-Weather (ep 14)** | **1.694** / **0.849** | **1.704** / **0.819** | 3.478 / 0.968 | **275.75** / **0.903** | 85,470 / 0.446 | **0.000503** / **0.423** |
| 24h | Persistence | 2.414 / 0.713 | 2.678 / 0.583 | **2.509** / **0.973** | 393.00 / 0.797 | **25,179** / **0.639** | 0.000701 / 0.202 |
| **36h** | **MST-Weather (ep 14)** | **2.068** / **0.773** | **2.093** / **0.717** | **4.880** / **0.945** | **389.00** / **0.806** | **85,763** / **0.415** | **0.000529** / **0.330** |
| 36h | Persistence | 2.954 / 0.582 | 3.201 / 0.415 | 5.997 / 0.917 | 524.59 / 0.670 | 175,595 / -0.213 | 0.000741 / 0.123 |
| **42h** | **MST-Weather (ep 14)** | **2.231** / **0.734** | **2.268** / **0.663** | 5.132 / **0.937** | **435.04** / **0.755** | **87,095** / **0.403** | **0.000540** / **0.292** |
| 42h | Persistence | 2.966 / 0.580 | 3.235 / 0.408 | **4.883** / 0.934 | 547.31 / 0.636 | 151,028 / 0.043 | 0.000743 / 0.118 |

> **说明：** 在 **24h** 时效，持续性基线对比的是同一地方太阳时，因此在昼夜循环显著的变量（`t2m`、`uvb`）上天然误差较低。MST-Weather 在任何预测步均不将 `uvb` 作为输入。

---

## 安装环境

```bash
git clone https://github.com/CHE-L-V/MST-Weather.git
cd MST-Weather
pip install -r requirements.txt
```

- **开箱即用（跨平台）：** `models/swin_moe_core.py` 内置纯 PyTorch、兼容 Tutel 权重布局的 MoE 回退实现，在 **CPU、Windows 和 Linux** 上无需安装 `tutel` 或 `timm` 即可运行推理。
- **可选 GPU 加速（Linux + CUDA）：** 如需原生融合 MoE 算子加速，可额外安装 Microsoft [Tutel](https://github.com/microsoft/tutel)，代码会在检测到 `tutel` 时自动启用。

---

## 预训练权重下载

去除优化器状态后的纯推理 FP32 权重（`epoch 14`，`global_step 633,976`，`val_loss 0.469437`）发布在 GitHub Releases（`v1.0.0`）：

- **发布页：** <https://github.com/CHE-L-V/MST-Weather/releases/tag/v1.0.0>
- **附件：**
  - `mst_weather_final_epoch14.pth`（`76.24 MiB` / `79.94 MB`，纯推理 FP32 权重，内嵌 `model_config` 与 `data_config`）
  - `mst_weather_final.json`（配套模型与数据配置）
  - `SHA256SUMS.txt`（完整性校验文件）

下载至 `checkpoints/` 目录后校验：

```bash
mkdir -p checkpoints
# 从 Release 页面下载 mst_weather_final_epoch14.pth、mst_weather_final.json 与 SHA256SUMS.txt 到 checkpoints/

# Linux / macOS
(cd checkpoints && sha256sum -c SHA256SUMS.txt)

# Windows PowerShell
Get-FileHash checkpoints\mst_weather_final_epoch14.pth -Algorithm SHA256
```

---

## 快速开始与推理 CLI

### 1. 冒烟测试（合成输入）

```bash
python inference.py --demo --checkpoint checkpoints/mst_weather_final_epoch14.pth
```

运行 2 步合成递归推理，输出当前 MoE 后端（`tutel` 或 `pytorch_fallback`）、输入输出张量形状及耗时。

### 2. 单组预报（`.npy` 输入）

支持形状为 `(C, 205, 257)` 的 **5 通道**（`[u10, v10, t2m, msl, tp]`）或 **6 通道**（`[u10, v10, t2m, msl, uvb, tp]`）输入；若为 6 通道，脚本会自动剔除 `uvb`（索引 `4`）。

```bash
python inference.py \
  --checkpoint checkpoints/mst_weather_final_epoch14.pth \
  --input-prev era5_20240101_000000.npy \
  --input-curr era5_20240101_060000.npy \
  --output-dir outputs/demo \
  --num-steps 7
```

### 3. 批量目录模式

按文件名序列 `era5_YYYYMMDD_HHMMSS.npy` 批量滚动预报，并输出 `forecast_<YYYYMMDD_HHMMSS>/era5_*.npy` 与 `prediction_log.json`。

```bash
python inference.py \
  --checkpoint checkpoints/mst_weather_final_epoch14.pth \
  --input-dir data/test_numpy \
  --output-dir outputs/batch \
  --start-file era5_20240101_000000.npy \
  --end-file era5_20240102_000000.npy \
  --num-steps 7
```

常用可选参数：`--config configs/mst_weather_final.json`、`--stats stats/dataset_stats.json`、`--device {auto,cuda,cpu}`、`--output-dtype {float32,float64}`。

---

## 目录结构

```text
MST-Weather/
├── configs/
│   └── mst_weather_final.json   # 模型与数据配置
├── models/
│   ├── __init__.py
│   ├── dual_unet.py             # Dual U-Net 编码器与辅助解码器
│   ├── swin_moe_core.py         # Swin Transformer MoE 核心（含纯 PyTorch 回退）
│   └── weather_model.py         # WeatherPredictionModel 完整封装
├── stats/
│   └── dataset_stats.json       # 训练集 6 变量归一化统计量
├── inference.py                 # 独立递归推理 CLI
├── requirements.txt             # 核心 Python 依赖
├── README.md                    # 英文说明文档
├── README_CN.md                 # 中文说明文档
├── LICENSE                      # MIT 许可证
├── NOTICE                       # 第三方开源与数据致谢
└── .gitignore
```

---

## 许可证与致谢

- 本项目采用 **MIT 许可证**，详见 [LICENSE](LICENSE)。
- 本项目的架构与部分实现借鉴或适配自 **Microsoft Swin Transformer MoE**、**Microsoft Tutel**、**PyTorch U-Net**，训练与评估数据使用 Copernicus Climate Change Service (C3S / ECMWF) 的 **ERA5** 再分析数据集。完整归属与数据许可说明见 [NOTICE](NOTICE)。
