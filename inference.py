#!/usr/bin/env python3
"""
Standalone inference script for MST-Weather (Dual U-Net + Swin Transformer MoE).

Supports three modes:
  1. Single forecast pair: --input-prev ... --input-curr ... --output-dir ...
  2. Batch directory:      --input-dir ... --output-dir ... [--start-file ...] [--end-file ...]
  3. Smoke test:           --demo [--checkpoint ...]

Input arrays must be shape (5, 205, 257) [u10, v10, t2m, msl, tp] or
(6, 205, 257) [u10, v10, t2m, msl, uvb, tp] (in which case uvb is sliced out).
Outputs are saved as (6, 205, 257) float32/float64 .npy files in physical units.
"""

import argparse
import json
import os
import re
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from models.swin_moe_core import get_moe_backend
from models.weather_model import WeatherPredictionModel

DEFAULT_ALL_VARIABLES = ['u10', 'v10', 't2m', 'msl', 'uvb', 'tp']
DEFAULT_INPUT_VARIABLES = ['u10', 'v10', 't2m', 'msl', 'tp']
DEFAULT_OUTPUT_VARIABLES = ['u10', 'v10', 't2m', 'msl', 'uvb', 'tp']
DEFAULT_CONFIG_PATH = 'configs/mst_weather_final.json'
DEFAULT_STATS_PATH = 'stats/dataset_stats.json'

_FILENAME_DT_RE = re.compile(r'era5_(\d{8})_(\d{6})\.npy$')


def parse_filename_to_datetime(filename: str) -> datetime:
    """Parse era5_YYYYMMDD_HHMMSS.npy into a datetime object."""
    basename = os.path.basename(filename)
    match = _FILENAME_DT_RE.search(basename)
    if not match:
        raise ValueError(
            f"Filename '{basename}' does not match expected pattern 'era5_YYYYMMDD_HHMMSS.npy'"
        )
    return datetime.strptime(f"{match.group(1)}_{match.group(2)}", '%Y%m%d_%H%M%S')


def datetime_to_filename(dt: datetime) -> str:
    """Format a datetime object as era5_YYYYMMDD_HHMMSS.npy."""
    return f"era5_{dt.strftime('%Y%m%d_%H%M%S')}.npy"


def _resolve_device(device_str: str) -> torch.device:
    if device_str == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return torch.device(device_str)


def _safe_torch_load(checkpoint_path: str, device: torch.device) -> Dict:
    """Load a checkpoint safely, falling back to weights_only=False for legacy files."""
    try:
        return torch.load(checkpoint_path, map_location=device, weights_only=True)
    except Exception:
        return torch.load(checkpoint_path, map_location=device, weights_only=False)


def _load_json(path: str) -> Dict:
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def _extract_model_config(config: Dict) -> Dict:
    raw = config['model'] if 'model' in config else config
    return {k: v for k, v in raw.items() if not k.startswith('_')}


def load_model(
    checkpoint_path: Optional[str],
    config_path: Optional[str] = None,
    device: Optional[torch.device] = None,
    config_explicit: bool = False,
) -> Tuple[WeatherPredictionModel, Dict]:
    """
    Instantiate WeatherPredictionModel and load weights with strict=True.

    If `config_path` is not explicitly provided and does not exist on disk,
    falls back to `checkpoint['model_config']` when present.
    """
    if device is None:
        device = _resolve_device('auto')

    checkpoint = None
    if checkpoint_path is not None:
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        checkpoint = _safe_torch_load(checkpoint_path, device)

    config: Optional[Dict] = None
    if config_path is not None and os.path.exists(config_path):
        config = _load_json(config_path)
    elif config_explicit and config_path is not None:
        raise FileNotFoundError(f"Config file not found: {config_path}")
    elif isinstance(checkpoint, dict) and 'model_config' in checkpoint:
        data_cfg = checkpoint.get('data_config', {})
        config = {
            'data': {
                'all_variables': data_cfg.get('all_variables', DEFAULT_ALL_VARIABLES),
                'input_variables': data_cfg.get('input_variables', DEFAULT_INPUT_VARIABLES),
                'output_variables': data_cfg.get('output_variables', DEFAULT_OUTPUT_VARIABLES),
                'region': data_cfg.get('region', {}),
            },
            'model': checkpoint['model_config'],
            'forecast': {'step_hours': 6, 'default_num_steps': 7},
        }
    else:
        raise FileNotFoundError(
            f"Config file not found: {config_path} (and checkpoint has no embedded 'model_config')"
        )

    model_kwargs = _extract_model_config(config)
    model = WeatherPredictionModel(**model_kwargs).to(device)

    if checkpoint is not None:
        state_dict = checkpoint['model_state_dict'] if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint else checkpoint
        model.load_state_dict(state_dict, strict=True)

    model.eval()
    return model, config


def _load_stats(stats_path: str) -> Tuple[np.ndarray, np.ndarray]:
    if not os.path.exists(stats_path):
        raise FileNotFoundError(f"Statistics file not found: {stats_path}")
    stats = _load_json(stats_path)
    mean = np.asarray(stats['mean'], dtype=np.float32).reshape(1, -1, 1, 1)
    std = np.asarray(stats['std'], dtype=np.float32).reshape(1, -1, 1, 1)
    return mean, std


def preprocess_input(
    data: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    input_indices: List[int],
    padded_height: int = 208,
    padded_width: int = 256,
) -> torch.Tensor:
    """
    Normalize, select input variable channels, and pad/crop to model input shape.

    Accepts:
      - (len(all_variables), H, W) e.g. (6, 205, 257) -> normalizes all channels, slices `input_indices`
      - (len(input_indices), H, W) e.g. (5, 205, 257) -> normalizes using `mean/std` at `input_indices`
    Returns:
      - Float tensor of shape (1, len(input_indices), padded_height, padded_width)
    """
    arr = np.asarray(data, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D input array (C, H, W), got shape {arr.shape}")

    c_in, h, w = arr.shape
    num_all = mean.shape[1]
    num_selected = len(input_indices)

    if c_in == num_all:
        norm = (arr[np.newaxis, ...] - mean) / std
        norm = norm[:, input_indices, :, :]
    elif c_in == num_selected:
        mean_in = mean[:, input_indices, :, :]
        std_in = std[:, input_indices, :, :]
        norm = (arr[np.newaxis, ...] - mean_in) / std_in
    else:
        raise ValueError(
            f"Expected {num_selected} or {num_all} input channels, got {c_in}"
        )

    tensor = torch.from_numpy(norm).float()

    # Match training geometry: (205, 257) -> crop width to 256, replicate-pad height +3 rows to 208
    if tensor.shape[3] >= padded_width:
        tensor = tensor[:, :, :, :padded_width]
    else:
        tensor = F.pad(tensor, (0, padded_width - tensor.shape[3], 0, 0), mode='replicate')

    if tensor.shape[2] < padded_height:
        tensor = F.pad(tensor, (0, 0, 0, padded_height - tensor.shape[2]), mode='replicate')
    elif tensor.shape[2] > padded_height:
        tensor = tensor[:, :, :padded_height, :]

    return tensor


def postprocess_output(
    pred_norm: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    output_indices: List[int],
    raw_height: int = 205,
    raw_width: int = 257,
    output_dtype: str = 'float32',
) -> np.ndarray:
    """
    Denormalize model prediction and restore raw spatial grid (208, 256) -> (205, 257).
    """
    mean_out = mean[:, output_indices, :, :]
    std_out = std[:, output_indices, :, :]

    pred = np.asarray(pred_norm, dtype=np.float64 if output_dtype == 'float64' else np.float32)
    pred = pred * std_out.astype(pred.dtype) + mean_out.astype(pred.dtype)
    if pred.ndim == 4:
        pred = pred.squeeze(0)

    # Restore height: 208 -> 205 (drop bottom replicate pad)
    pred = pred[:, :raw_height, :]

    # Restore width: 256 -> 257 (replicate last column)
    if pred.shape[2] < raw_width:
        pad_cols = raw_width - pred.shape[2]
        last_col = np.repeat(pred[:, :, -1:], pad_cols, axis=2)
        pred = np.concatenate([pred, last_col], axis=2)
    elif pred.shape[2] > raw_width:
        pred = pred[:, :, :raw_width]

    return pred.astype(np.float64 if output_dtype == 'float64' else np.float32, copy=False)


def recursive_predict(
    model: WeatherPredictionModel,
    input_t_minus_1: torch.Tensor,
    input_t: torch.Tensor,
    num_steps: int,
    device: torch.device,
    feedback_indices: List[int],
) -> List[np.ndarray]:
    """
    Autoregressively roll the 1-step (6h) model forward for `num_steps` steps.

    For MST-Weather final (5 inputs -> 6 outputs), `feedback_indices` is [0, 1, 2, 3, 5]
    so `uvb` (index 4) is predicted at every step but excluded from the next step's input.
    """
    predictions: List[np.ndarray] = []
    current_prev = input_t_minus_1.to(device)
    current_curr = input_t.to(device)

    model.eval()
    with torch.no_grad():
        for _ in range(num_steps):
            output = model(current_prev, current_curr)
            pred = output['prediction']
            predictions.append(pred.detach().cpu().numpy())

            current_prev = current_curr
            current_curr = pred[:, feedback_indices, :, :]

    return predictions


def _get_var_specs(config: Dict) -> Tuple[List[str], List[str], List[str], List[int], List[int], List[int]]:
    data_cfg = config.get('data', {})
    all_vars = data_cfg.get('all_variables', DEFAULT_ALL_VARIABLES)
    input_vars = data_cfg.get('input_variables', DEFAULT_INPUT_VARIABLES)
    output_vars = data_cfg.get('output_variables', DEFAULT_OUTPUT_VARIABLES)

    input_data_indices = [all_vars.index(v) for v in input_vars]
    output_data_indices = [all_vars.index(v) for v in output_vars]
    feedback_indices = [output_vars.index(v) for v in input_vars]
    return all_vars, input_vars, output_vars, input_data_indices, output_data_indices, feedback_indices


def _get_grid_shapes(config: Dict) -> Tuple[int, int, int, int]:
    model_cfg = config.get('model', {})
    region_cfg = config.get('data', {}).get('region', {})
    raw_h, raw_w = region_cfg.get('raw_shape', [205, 257])
    pad_h = int(model_cfg.get('input_height', 208))
    pad_w = int(model_cfg.get('input_width', 256))
    return int(raw_h), int(raw_w), pad_h, pad_w


def _predict_pair_and_save(
    model: WeatherPredictionModel,
    prev_path: str,
    curr_path: str,
    output_subdir: str,
    num_steps: int,
    device: torch.device,
    mean: np.ndarray,
    std: np.ndarray,
    input_data_indices: List[int],
    output_data_indices: List[int],
    feedback_indices: List[int],
    raw_h: int,
    raw_w: int,
    pad_h: int,
    pad_w: int,
    step_hours: int,
    output_dtype: str,
) -> Dict:
    data_prev = np.load(prev_path)
    data_curr = np.load(curr_path)

    x_prev = preprocess_input(data_prev, mean, std, input_data_indices, pad_h, pad_w)
    x_curr = preprocess_input(data_curr, mean, std, input_data_indices, pad_h, pad_w)

    preds_norm = recursive_predict(model, x_prev, x_curr, num_steps, device, feedback_indices)

    os.makedirs(output_subdir, exist_ok=True)
    saved_files: List[str] = []

    try:
        dt_curr = parse_filename_to_datetime(curr_path)
    except ValueError:
        dt_curr = None

    for step_idx, pred_norm in enumerate(preds_norm):
        pred_phys = postprocess_output(
            pred_norm, mean, std, output_data_indices, raw_h, raw_w, output_dtype
        )
        if dt_curr is not None:
            dt_pred = dt_curr + timedelta(hours=step_hours * (step_idx + 1))
            out_name = datetime_to_filename(dt_pred)
        else:
            lead_h = step_hours * (step_idx + 1)
            out_name = f"forecast_step_{step_idx + 1:02d}_{lead_h:02d}h.npy"

        out_path = os.path.join(output_subdir, out_name)
        np.save(out_path, pred_phys)
        saved_files.append(out_name)

    return {
        'forecast_start_time': dt_curr.strftime('%Y-%m-%d %H:%M:%S') if dt_curr else None,
        'input_t_minus_1': os.path.basename(prev_path),
        'input_t': os.path.basename(curr_path),
        'output_directory': os.path.basename(output_subdir),
        'prediction_steps': num_steps,
        'forecast_hours': [step_hours * s for s in range(1, num_steps + 1)],
        'output_files': saved_files,
    }


def _run_demo(args: argparse.Namespace, device: torch.device, config_explicit: bool) -> None:
    model, config = load_model(
        checkpoint_path=args.checkpoint,
        config_path=args.config,
        device=device,
        config_explicit=config_explicit,
    )
    _, input_vars, output_vars, _, _, feedback_indices = _get_var_specs(config)
    _, _, pad_h, pad_w = _get_grid_shapes(config)
    demo_steps = 2

    torch.manual_seed(0)
    x_prev = torch.randn(1, len(input_vars), pad_h, pad_w)
    x_curr = torch.randn(1, len(input_vars), pad_h, pad_w)

    t0 = time.perf_counter()
    preds = recursive_predict(model, x_prev, x_curr, demo_steps, device, feedback_indices)
    elapsed = time.perf_counter() - t0

    params = model.get_num_parameters()
    print("=== MST-Weather Demo Smoke Test ===")
    print(f"Device:       {device}")
    print(f"MoE backend:  {get_moe_backend()}")
    print(f"Checkpoint:   {args.checkpoint if args.checkpoint else '(random init - none provided)'}")
    print(f"Parameters:   {params['total']:,} total / {params['trainable']:,} trainable")
    print(f"Input shape:  {tuple(x_prev.shape)} x2 ({', '.join(input_vars)})")
    print(f"Output shape: {preds[0].shape} x{demo_steps} steps ({', '.join(output_vars)})")
    print(f"Elapsed:      {elapsed:.3f}s")
    for idx, pred in enumerate(preds, start=1):
        print(f"  Step {idx} ({idx * 6}h): min={pred.min():.4f}, max={pred.max():.4f}, finite={np.isfinite(pred).all()}")


def _run_single(args: argparse.Namespace, device: torch.device, config_explicit: bool) -> None:
    model, config = load_model(
        checkpoint_path=args.checkpoint,
        config_path=args.config,
        device=device,
        config_explicit=config_explicit,
    )
    mean, std = _load_stats(args.stats)
    _, input_vars, output_vars, in_idx, out_idx, fb_idx = _get_var_specs(config)
    raw_h, raw_w, pad_h, pad_w = _get_grid_shapes(config)
    step_hours = int(config.get('forecast', {}).get('step_hours', 6))

    print(f"Device: {device} | MoE backend: {get_moe_backend()}")
    print(f"Input vars ({len(input_vars)}): {input_vars} -> Output vars ({len(output_vars)}): {output_vars}")

    t0 = time.perf_counter()
    info = _predict_pair_and_save(
        model=model,
        prev_path=args.input_prev,
        curr_path=args.input_curr,
        output_subdir=args.output_dir,
        num_steps=args.num_steps,
        device=device,
        mean=mean,
        std=std,
        input_data_indices=in_idx,
        output_data_indices=out_idx,
        feedback_indices=fb_idx,
        raw_h=raw_h,
        raw_w=raw_w,
        pad_h=pad_h,
        pad_w=pad_w,
        step_hours=step_hours,
        output_dtype=args.output_dtype,
    )
    elapsed = time.perf_counter() - t0
    print(f"Saved {len(info['output_files'])} forecast files to {args.output_dir} in {elapsed:.2f}s")
    for name in info['output_files']:
        print(f"  - {name}")


def _run_batch(args: argparse.Namespace, device: torch.device, config_explicit: bool) -> None:
    model, config = load_model(
        checkpoint_path=args.checkpoint,
        config_path=args.config,
        device=device,
        config_explicit=config_explicit,
    )
    mean, std = _load_stats(args.stats)
    _, input_vars, output_vars, in_idx, out_idx, fb_idx = _get_var_specs(config)
    raw_h, raw_w, pad_h, pad_w = _get_grid_shapes(config)
    step_hours = int(config.get('forecast', {}).get('step_hours', 6))

    all_files = sorted(str(p) for p in Path(args.input_dir).glob('era5_*.npy'))
    if not all_files:
        raise FileNotFoundError(f"No era5_*.npy files found in {args.input_dir}")

    start_dt = parse_filename_to_datetime(args.start_file) if args.start_file else None
    end_dt = parse_filename_to_datetime(args.end_file) if args.end_file else None

    valid_files: List[str] = []
    for path in all_files:
        file_dt = parse_filename_to_datetime(path)
        if start_dt is not None and file_dt < start_dt:
            continue
        if end_dt is not None and file_dt > end_dt:
            continue
        valid_files.append(path)

    if len(valid_files) < 2:
        raise ValueError(f"Need at least 2 input files in range, found {len(valid_files)}")

    os.makedirs(args.output_dir, exist_ok=True)
    print(f"Device: {device} | MoE backend: {get_moe_backend()}")
    print(f"Found {len(valid_files)} valid files ({len(valid_files) - 1} forecast initializations)")

    forecast_logs: List[Dict] = []
    for i in tqdm(range(len(valid_files) - 1), desc='Forecasting'):
        prev_path = valid_files[i]
        curr_path = valid_files[i + 1]
        dt_first_pred = parse_filename_to_datetime(curr_path) + timedelta(hours=step_hours)
        subdir = os.path.join(args.output_dir, f"forecast_{dt_first_pred.strftime('%Y%m%d_%H%M%S')}")
        info = _predict_pair_and_save(
            model=model,
            prev_path=prev_path,
            curr_path=curr_path,
            output_subdir=subdir,
            num_steps=args.num_steps,
            device=device,
            mean=mean,
            std=std,
            input_data_indices=in_idx,
            output_data_indices=out_idx,
            feedback_indices=fb_idx,
            raw_h=raw_h,
            raw_w=raw_w,
            pad_h=pad_h,
            pad_w=pad_w,
            step_hours=step_hours,
            output_dtype=args.output_dtype,
        )
        forecast_logs.append(info)

    log_path = os.path.join(args.output_dir, 'prediction_log.json')
    with open(log_path, 'w', encoding='utf-8') as f:
        json.dump(
            {
                'metadata': {
                    'model': 'MST-Weather',
                    'moe_backend': get_moe_backend(),
                    'checkpoint': args.checkpoint,
                    'config': args.config,
                    'stats': args.stats,
                    'input_variables': input_vars,
                    'output_variables': output_vars,
                    'prediction_steps': args.num_steps,
                    'forecast_horizon_hours': args.num_steps * step_hours,
                    'output_dtype': args.output_dtype,
                    'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                },
                'forecasts': {
                    'total_forecasts': len(forecast_logs),
                    'forecast_list': forecast_logs,
                },
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    print(f"Completed {len(forecast_logs)} forecasts. Log saved to {log_path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description='MST-Weather standalone inference (Dual U-Net + Swin Transformer MoE)'
    )
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='Path to model checkpoint (.pth). Optional only with --demo.')
    parser.add_argument('--config', type=str, default=None,
                        help=f'Path to model config JSON (default: {DEFAULT_CONFIG_PATH}, or embedded model_config).')
    parser.add_argument('--stats', type=str, default=DEFAULT_STATS_PATH,
                        help=f'Path to normalization stats JSON (default: {DEFAULT_STATS_PATH}).')
    parser.add_argument('--num-steps', type=int, default=7,
                        help='Number of recursive 6-hour forecast steps (default: 7 = 42h).')
    parser.add_argument('--device', type=str, default='auto', choices=['auto', 'cuda', 'cpu'],
                        help='Device to run inference on (default: auto).')
    parser.add_argument('--output-dtype', type=str, default='float32', choices=['float32', 'float64'],
                        help='Output NumPy array dtype (default: float32).')

    # Mode 1: single forecast pair
    parser.add_argument('--input-prev', type=str, default=None,
                        help='Path to t-6h input .npy file (5 or 6 channels, 205x257).')
    parser.add_argument('--input-curr', type=str, default=None,
                        help='Path to t input .npy file (5 or 6 channels, 205x257).')

    # Mode 2: batch directory
    parser.add_argument('--input-dir', type=str, default=None,
                        help='Directory of era5_YYYYMMDD_HHMMSS.npy files for batch inference.')
    parser.add_argument('--start-file', type=str, default=None,
                        help='Optional start filename filter for batch mode.')
    parser.add_argument('--end-file', type=str, default=None,
                        help='Optional end filename filter for batch mode.')

    # Shared output directory for modes 1 & 2
    parser.add_argument('--output-dir', type=str, default=None,
                        help='Output directory for forecast .npy files.')

    # Mode 3: smoke test
    parser.add_argument('--demo', action='store_true',
                        help='Run a 2-step synthetic smoke test.')
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    config_explicit = args.config is not None
    if args.config is None:
        args.config = DEFAULT_CONFIG_PATH

    if args.num_steps < 1:
        parser.error('--num-steps must be >= 1')

    device = _resolve_device(args.device)

    if args.demo:
        _run_demo(args, device, config_explicit)
        return

    if not args.checkpoint:
        parser.error('--checkpoint is required unless --demo is specified')

    single_mode = args.input_prev is not None or args.input_curr is not None
    batch_mode = args.input_dir is not None

    if single_mode and batch_mode:
        parser.error('Use either --input-prev/--input-curr or --input-dir, not both')

    if single_mode:
        if not (args.input_prev and args.input_curr and args.output_dir):
            parser.error('--input-prev, --input-curr, and --output-dir are all required in single-pair mode')
        _run_single(args, device, config_explicit)
    elif batch_mode:
        if not args.output_dir:
            parser.error('--output-dir is required in batch mode')
        _run_batch(args, device, config_explicit)
    else:
        parser.error('Specify --demo, --input-prev/--input-curr/--output-dir, or --input-dir/--output-dir')


if __name__ == '__main__':
    main()
