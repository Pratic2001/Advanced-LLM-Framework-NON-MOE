#!/usr/bin/env python3
"""
utils/gpu_utils.py

Centralized GPU hardware information and utilities shared across all training
scripts. This module provides a single source of truth for GPU peak TFLOPS
(used in MFU estimation) and helper functions.

Usage:
    from utils.gpu_utils import get_gpu_peak_tflops, estimate_mfu

    peak_tflops = get_gpu_peak_tflops(device=torch.device("cuda:0"))
    mfu = estimate_mfu(model, tokens_per_sec, peak_tflops)
"""

from __future__ import annotations

from typing import Dict

import torch


# ---------------------------------------------------------------------------
# GPU TFLOPS Lookup Table (BF16 Tensor Core performance)
# ---------------------------------------------------------------------------
# Used for MFU (Model FLOP Utilization) estimation across all training scripts.
# Curated from vendor datasheets and community benchmarks.

GPU_PEAK_TFLOPS_BF16: Dict[str, float] = {
    # ── NVIDIA Consumer (RTX) ──────────────────────────────────────────
    "NVIDIA GeForce RTX 4090":    165.2,
    "NVIDIA GeForce RTX 4080":    97.5,
    "NVIDIA GeForce RTX 4080 Super": 122.0,
    "NVIDIA GeForce RTX 4070 Ti": 80.8,
    "NVIDIA GeForce RTX 4070":    59.8,
    "NVIDIA GeForce RTX 3090":    71.0,
    "NVIDIA GeForce RTX 3080":    59.4,
    "NVIDIA RTX 5090":            260.0,
    "NVIDIA RTX 5090D":           260.0,
    
    # ── NVIDIA Data Center (A-series) ──────────────────────────────────
    "NVIDIA A100-SXM4-80GB":      312.0,
    "NVIDIA A100-SXM4-40GB":      312.0,
    "NVIDIA A100-PCIE-40GB":      312.0,
    "NVIDIA A100-PCIE-80GB":      312.0,
    
    # ── NVIDIA Data Center (H-series, L-series) ──────────────────────
    "NVIDIA H100 SXM5":           989.5,
    "NVIDIA H100 PCIe":           756.0,
    "NVIDIA H200 SXM5":           989.5,
    "NVIDIA L40S":                362.1,
    "NVIDIA L4":                  121.0,
    "NVIDIA A10G":                125.0,
    "NVIDIA V100-SXM2-16GB":      28.0,
    
    # ── AMD Instinct (MI-series) ───────────────────────────────────
    "AMD Instinct MI300X":        1307.4,
    "AMD Instinct MI250X":        383.0,
    "AMD Instinct MI210":         91.5,
}

# Fallback TFLOPS if GPU is not recognized
_FALLBACK_TFLOPS = 100.0


def get_gpu_peak_tflops(device: torch.device) -> float:
    """
    Look up peak BF16 TFLOPS for the given device.

    Args:
        device: torch.device (e.g., torch.device("cuda:0")).
                Fallback to 100 TFLOP/s if device type is not CUDA.

    Returns:
        Peak BF16 TFLOPS as a float. If the GPU model is not in the lookup
        table, returns _FALLBACK_TFLOPS (100.0) and prints a warning.
    """
    if device.type != "cuda":
        return _FALLBACK_TFLOPS
    
    gpu_name = torch.cuda.get_device_name(device)
    
    # Exact match first
    if gpu_name in GPU_PEAK_TFLOPS_BF16:
        return GPU_PEAK_TFLOPS_BF16[gpu_name]
    
    # Substring match (case-insensitive)
    gpu_name_lower = gpu_name.lower()
    for key, tflops in GPU_PEAK_TFLOPS_BF16.items():
        if key.lower() in gpu_name_lower or gpu_name_lower in key.lower():
            return tflops
    
    # Not found — print warning and use fallback
    print(
        f"[gpu_utils] GPU '{gpu_name}' not found in peak TFLOPS table. "
        f"Using fallback {_FALLBACK_TFLOPS} TFLOP/s. "
        f"Add it to gpu_utils.GPU_PEAK_TFLOPS_BF16 for accurate MFU estimation."
    )
    return _FALLBACK_TFLOPS


def estimate_mfu(model: torch.nn.Module, tokens_per_sec: float, gpu_peak_tflops: float) -> float:
    """
    Estimate Model FLOP Utilization (MFU) from throughput.

    MFU is the ratio of measured model TFLOPS to GPU peak TFLOPS. A higher
    MFU indicates more efficient hardware utilization.

    The FLOPs per token is approximated as 6 * N params (3 for forward,
    3 for backward under gradient checkpointing assumptions).

    Args:
        model: The transformer model.
        tokens_per_sec: Observed training throughput in tokens/sec.
        gpu_peak_tflops: GPU peak TFLOPS (e.g., from get_gpu_peak_tflops).

    Returns:
        MFU as a float in [0, 1]. Values > 1 indicate the model is running
        faster than theoretical peak (unlikely; suggests measurement error).
    """
    n_params = sum(p.numel() for p in model.parameters())
    # Approx: 6 * N params forward + backward per token
    model_tflops = 6.0 * n_params * tokens_per_sec / 1e12
    return model_tflops / max(gpu_peak_tflops, 1.0)
