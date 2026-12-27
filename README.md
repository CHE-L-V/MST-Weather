[English](README.md) | [中文](README_CN.md)

# MST-Weather

Regional short-range weather forecasting over China using a **Dual U-Net + Swin Transformer Mixture-of-Experts (MoE)** architecture (`19,275,165` trainable parameters, ~19.28M).

MST-Weather takes two consecutive 6-hourly reanalysis snapshots (`t-6h`, `t`) covering **3°N–54°N, 72°E–136°E** at **0.25°** ERA5 resolution (`205 × 257`, padded/cropped internally to `208 × 256`) and predicts `t+6h` recursively up to **7 steps (42 hours)**. Notably, **UVB radiation (`uvb`) is excluded from the model input** and inferred purely from the 5 dynamical/thermodynamic surface variables.

---

## Architecture

| Component | Configuration |
|---|---|
| Spatial Domain | China region, `3°N–54°N, 72°E–136°E`, `0.25°` (`205 × 257` → `208 × 256`) |
| Temporal Resolution | `6h` step, recursive rollout up to `7` steps (`6h–42h`) |
| Dual U-Net Encoders | Two separate encoders for `t-6h` and `t`, `base_channels=32`, bilinear=`false` → `144` ch/branch → **`288` fused channels** at `52 × 64` |
| Swin MoE Core | `24` blocks, `8` attention heads, window size `4`, `mlp_ratio=0.8` (hidden dim **`230`**), `drop_path_rate=0.1` |
| MoE Layers | `10` MoE blocks at indices **`[3, 5, 7, 11, 13, 15, 17, 19, 21, 23]`**, `4` local experts, **Top-1 Cosine Router**, `normalize_gate=true`, `use_bpr=true`, `capacity_factor=1.25`, `aux_loss_weight=0.08` |
| Decoder & Residual | Two `ConvTranspose2d` upsampling stages + `final_conv` + 1×1 residual projection from `x_t` (auxiliary U-Net decoder used only during training with `reconstruction_loss_weight=0.1`) |
| Trainable Parameters | **`19,275,165`** (~19.28M) |

---

## Input & Output Variables

Input uses **2 time steps × 5 variables = 10 channels** (`t-6h`, `t`). Output predicts **1 time step × 6 variables = 6 channels** (`t+6h`). During recursive rollout, output channel `uvb` (index `4`) is **dropped**, and `[u10, v10, t2m, msl, tp]` (indices `[0, 1, 2, 3, 5]`) are fed back as the next input state.

| Index (in output) | Variable | Description | Unit | In Input? | Mean (`stats/dataset_stats.json`) | Std (`stats/dataset_stats.json`) |
|---:|---|---|---|---:|---:|---:|
| 0 | `u10` | 10 m U-component of wind | m/s | Yes | `0.0631` | `3.4284` |
| 1 | `v10` | 10 m V-component of wind | m/s | Yes | `-0.1153` | `3.1935` |
| 2 | `t2m` | 2 m air temperature | K | Yes | `288.4200` | `15.1319` |
| 3 | `msl` | Mean sea level pressure | Pa | Yes | `101357.18` | `862.53` |
| 4 | `uvb` | Downward UV-B radiation (accumulated) | J/m² | **No** | `80958.42` | `121160.51` |
| 5 | `tp` | Total precipitation (accumulated) | m | Yes | `0.000153` | `0.000549` |

Normalization statistics in `stats/dataset_stats.json` were computed over `45,292` training frames (`2,386,209,020` pixels).

---

## Evaluation Results (Epoch 14 vs. Persistence Baseline)

Evaluated on `1,456` recursive 7-step test forecasts (`6h–42h`). All 7 lead times are available in the evaluation logs; representative lead times (`6h`, `12h`, `24h`, `36h`, `42h`) are shown below as **RMSE / ACC** (lower RMSE and higher ACC are better).

| Lead Time | Model | `u10` (m/s) | `v10` (m/s) | `t2m` (K) | `msl` (Pa) | `uvb` (J/m²) | `tp` (m) |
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

> **Note:** At **24h**, persistence compares identical local solar hours, which naturally gives lower error for strongly diurnal variables (`t2m` and `uvb`). MST-Weather predicts `uvb` without taking `uvb` as an input at any step.

---

## Installation

```bash
git clone https://github.com/CHE-L-V/MST-Weather.git
cd MST-Weather
pip install -r requirements.txt
```

- **Cross-platform default:** A pure-PyTorch Tutel-compatible MoE fallback is built into `models/swin_moe_core.py`, so inference runs out-of-the-box on **CPU, Windows, and Linux** without installing `tutel` or `timm`.
- **Optional GPU acceleration (Linux + CUDA):** You may install Microsoft [Tutel](https://github.com/microsoft/tutel) for native fused MoE kernels; `models/swin_moe_core.py` uses it automatically when available.

---

## Pretrained Weights

Inference-only stripped FP32 weights (`epoch 14`, `global_step 633,976`, `val_loss 0.469437`, optimizer state removed) are hosted on GitHub Releases (`v1.0.0`):

- **Release page:** <https://github.com/CHE-L-V/MST-Weather/releases/tag/v1.0.0>
- **Assets:**
  - `mst_weather_final_epoch14.pth` (`76.24 MiB` / `79.94 MB`, stripped FP32 inference weights with embedded `model_config` and `data_config`)
  - `mst_weather_final.json` (matching model/data configuration)
  - `SHA256SUMS.txt` (integrity checksums)

Download into `checkpoints/` and verify:

```bash
mkdir -p checkpoints
# Download mst_weather_final_epoch14.pth, mst_weather_final.json, and SHA256SUMS.txt from the release page into checkpoints/

# Linux / macOS
(cd checkpoints && sha256sum -c SHA256SUMS.txt)

# Windows PowerShell
Get-FileHash checkpoints\mst_weather_final_epoch14.pth -Algorithm SHA256
```

---

## Quickstart & Inference CLI

### 1. Smoke Test (Synthetic Inputs)

```bash
python inference.py --demo --checkpoint checkpoints/mst_weather_final_epoch14.pth
```

Prints the active MoE backend (`tutel` or `pytorch_fallback`), input/output shapes, and timing for a 2-step synthetic rollout.

### 2. Single Forecast Pair (`.npy`)

Accepts either **5-channel** (`[u10, v10, t2m, msl, tp]`) or **6-channel** (`[u10, v10, t2m, msl, uvb, tp]`) arrays with shape `(C, 205, 257)`. When 6 channels are provided, `uvb` (index `4`) is sliced out automatically.

```bash
python inference.py \
  --checkpoint checkpoints/mst_weather_final_epoch14.pth \
  --input-prev era5_20240101_000000.npy \
  --input-curr era5_20240101_060000.npy \
  --output-dir outputs/demo \
  --num-steps 7
```

### 3. Batch Directory Mode

Processes consecutive `era5_YYYYMMDD_HHMMSS.npy` files and writes `forecast_<YYYYMMDD_HHMMSS>/era5_*.npy` plus `prediction_log.json`.

```bash
python inference.py \
  --checkpoint checkpoints/mst_weather_final_epoch14.pth \
  --input-dir data/test_numpy \
  --output-dir outputs/batch \
  --start-file era5_20240101_000000.npy \
  --end-file era5_20240102_000000.npy \
  --num-steps 7
```

Common optional flags: `--config configs/mst_weather_final.json`, `--stats stats/dataset_stats.json`, `--device {auto,cuda,cpu}`, `--output-dtype {float32,float64}`.

---

## Repository Structure

```text
MST-Weather/
├── configs/
│   └── mst_weather_final.json   # Model and data configuration
├── models/
│   ├── __init__.py
│   ├── dual_unet.py             # Dual U-Net encoders and auxiliary decoder
│   ├── swin_moe_core.py         # Swin Transformer MoE core (+ pure-PyTorch fallback)
│   └── weather_model.py         # Full WeatherPredictionModel assembly
├── stats/
│   └── dataset_stats.json       # Training channel normalization statistics (6 vars)
├── inference.py                 # Standalone recursive inference CLI
├── requirements.txt             # Core Python dependencies
├── README.md                    # English documentation
├── README_CN.md                 # Chinese documentation
├── LICENSE                      # MIT License
├── NOTICE                       # Third-party attributions
└── .gitignore
```

---

## License & Acknowledgements

- Licensed under the **MIT License** — see [LICENSE](LICENSE).
- Built with inspiration and components from **Microsoft Swin Transformer MoE**, **Microsoft Tutel**, **PyTorch U-Net**, and trained/evaluated on **ERA5 reanalysis data** from the Copernicus Climate Change Service (C3S / ECMWF). See [NOTICE](NOTICE) for full attributions and dataset terms.
