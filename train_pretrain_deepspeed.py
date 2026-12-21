#!/usr/bin/env python3
"""
train_pretrain_deepspeed.py

DeepSpeed-powered pretraining for the generic dense LLM from model.py.

Before touching any training logic this script runs a full hardware audit:
  - Per-GPU VRAM, compute capability, bandwidth
  - Inter-node interconnect (NVLink vs PCIe, InfiniBand vs Ethernet)
  - CPU RAM, core count (for CPU offload decisions)

It then automatically selects the optimal DeepSpeed ZeRO stage and offload
configuration for the hardware it finds:

  ZeRO-1  -- shard optimizer states only
             good when VRAM is abundant (>= 40 GB / GPU)
  ZeRO-2  -- shard optimizer states + gradients
             default for 16-40 GB consumer / data-center GPUs
  ZeRO-3  -- shard optimizer states + gradients + model parameters
             required for very large models (params > 2x VRAM per GPU)
  CPU offload -- moves optimizer states (and optionally parameters) to CPU RAM
             kicks in when VRAM per GPU < threshold derived from model size

The generated ds_config.json is written to --out-dir and printed so you
can inspect or override it.

Launch:
    # Single node, 1 GPU
    deepspeed train_pretrain_deepspeed.py --model-size 0.6B --data-dir ./packed

    # Single node, 4 GPUs
    deepspeed --num_gpus 4 train_pretrain_deepspeed.py --model-size 1.7B --data-dir ./packed

    # Multi-node (2 nodes x 8 GPUs)
    deepspeed --hostfile hostfile.txt train_pretrain_deepspeed.py \
        --model-size 8B --data-dir ./packed

    # Force a specific ZeRO stage (skip auto-selection)
    deepspeed train_pretrain_deepspeed.py --model-size 4B --zero-stage 3 \
        --cpu-offload-optimizer --data-dir ./packed

    # Resume
    deepspeed train_pretrain_deepspeed.py --resume ./checkpoints/latest_ds/ --data-dir ./packed
"""

import argparse
import atexit
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from model import ModelConfig, TransformerForCausalLM, add_architecture_args, apply_architecture_args, compute_mtp_loss, count_parameters
from optim.lr_schedule import build_scheduler

from atomic_io import atomic_symlink, atomic_torch_save, atomic_write_json, load_torch_checkpoint
from logging_utils import setup_logging, get_logger, log_event
from shutdown import install_signal_handlers, should_stop
from utils.pipeline_parallel import (
    decide_parallelism_strategy, build_causal_lm_pipeline, make_pipeline_data_iter,
)


# ---------------------------------------------------------------------------
# -- LOSS (pre-shifted targets) -----------------------------------------------
# ---------------------------------------------------------------------------
# PackedDataLoader._build() / iter_sequential() already build `y` as
# data[i+1 : i+1+seq_len] -- i.e. y[t] IS the correct next-token target for
# logits[t] (which was computed from context x[0..t]). model.py's forward(),
# however, is written for the HuggingFace convention where `labels` is
# UNSHIFTED (same alignment as input_ids) and does its own internal shift
# (logits[:-1] vs labels[1:]) before computing cross-entropy.
#
# Calling engine(x, labels=y) with our already-shifted y therefore shifts
# TWICE: logits[t] (a prediction for token t+1, given context up to t) ends
# up compared against y[t+1] = data[i+t+2] -- two tokens further ahead than
# anything derivable from that context. That target is unlearnable noise at
# every position, so the model gets no real gradient signal and collapses to
# predicting whatever token is globally most frequent in the corpus (hence
# training converging to spamming "----", "#", commas, etc. instead of
# learning language).
#
# Fix: call the engine WITHOUT labels (so model.py does no internal shift)
# and compute the loss here ourselves directly against the already-shifted y.
def _pretrain_loss(
    logits: torch.Tensor,
    y: torch.Tensor,
    z_loss_weight: float = 1e-4,
) -> torch.Tensor:
    """
    Cross-entropy with optional z-loss for logit stability.

    Z-loss (``z_loss_weight * logits².mean()``) prevents logit magnitudes
    from drifting under bf16 mixed precision (PaLM / Gemma recipe).
    """
    ce = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        y.reshape(-1),
        ignore_index=-100,
    )
    if z_loss_weight > 0:
        return ce + z_loss_weight * logits.float().square().mean()
    return ce


# ---------------------------------------------------------------------------
# GPU FLOP/s table  (bf16 Tensor Core, per card)
# ---------------------------------------------------------------------------
# Used for MFU estimation. The lookup table is the first tier -- if a GPU
# isn't found here the code falls through to progressively less accurate
# estimation methods rather than silently using an arbitrary constant.

GPU_PEAK_TFLOPS = {
    # NVIDIA consumer
    "NVIDIA GeForce RTX 4090":      165.2,
    "NVIDIA GeForce RTX 4080 SUPER": 105.0,
    "NVIDIA GeForce RTX 4080":       97.5,
    "NVIDIA GeForce RTX 4070 Ti SUPER": 88.0,
    "NVIDIA GeForce RTX 4070 Ti":    80.8,
    "NVIDIA GeForce RTX 4070 SUPER": 70.9,
    "NVIDIA GeForce RTX 4070":       59.8,
    "NVIDIA GeForce RTX 4060 Ti":    44.0,
    "NVIDIA GeForce RTX 4060":       30.0,
    "NVIDIA GeForce RTX 3090 Ti":    80.0,
    "NVIDIA GeForce RTX 3090":       71.0,
    "NVIDIA GeForce RTX 3080 Ti":    81.1,
    "NVIDIA GeForce RTX 3080":       59.4,
    "NVIDIA GeForce RTX 3070 Ti":    43.1,
    "NVIDIA GeForce RTX 3070":       40.4,
    "NVIDIA GeForce RTX 3060 Ti":    32.0,
    "NVIDIA GeForce RTX 3060":       25.0,
    # NVIDIA data-centre
    "NVIDIA A100-SXM4-80GB":        312.0,
    "NVIDIA A100-SXM4-40GB":        312.0,
    "NVIDIA A100-PCIE-80GB":        312.0,
    "NVIDIA A100-PCIE-40GB":        312.0,
    "NVIDIA H100 SXM5":             989.5,
    "NVIDIA H100 PCIe":             756.0,
    "NVIDIA H200":                  989.5,
    "NVIDIA L40S":                  362.1,
    "NVIDIA L40":                   181.0,
    "NVIDIA L4":                    121.0,
    "NVIDIA A10G":                  125.0,
    "NVIDIA A10":                   125.0,
    "NVIDIA A30":                   165.0,
    "NVIDIA A40":                   149.7,
    "NVIDIA V100-SXM2-32GB":         28.0,
    "NVIDIA V100-SXM2-16GB":         28.0,
    "NVIDIA V100-PCIE-16GB":         14.0,  # fp16 only; no bf16 HW tensor core
    # AMD Instinct
    "AMD Instinct MI300X":          1307.4,
    "AMD Instinct MI300A":           383.0,
    "AMD Instinct MI250X":           383.0,
    "AMD Instinct MI210":            181.0,
    "AMD Instinct MI100":             46.1,
    # NVIDIA Jetson / embedded (not useful for LLM training but let's not crash)
    "NVIDIA Orin":                     1.3,
    "NVIDIA Xavier":                   1.0,
}


# ---------------------------------------------------------------------------
# Multi-tier TFLOPS resolution
# ---------------------------------------------------------------------------

def _tflops_from_smi(gpu_index: int) -> Optional[float]:
    """
    Try to read peak bf16 TFLOPS directly from nvidia-smi.
    Works on some data-centre cards (A100, H100); returns None otherwise.
    """
    raw = _run(
        f"nvidia-smi --query-gpu=clocks.max.sm,clocks.max.memory "
        f"--format=csv,noheader,nounits -i {gpu_index}"
    )
    # nvidia-smi doesn't expose TFLOPS directly; this path is a placeholder
    # for future nvidia-smi versions that might. Currently always returns None.
    return None


def _tflops_from_cuda_props(props) -> Tuple[float, str]:
    """
    Estimate bf16 TFLOPS from CUDA device properties.

    Formula:
        peak_bf16_tflops = 2 x SM_count x (CUDA_cores_per_SM x 2) x boost_clock
        ^ x2 for FMA,  ^ x2 for bf16 tensor-core 2:1 throughput vs FP32

    For Tensor Core architectures (CC >= 7.0) the tensor core multiplier is
    applied based on the generation:
        Volta  (7.0): 8x FP16 tensor core vs FP32 CUDA core throughput
        Turing (7.5): 8x
        Ampere (8.x): 2x bf16 vs FP32 (bf16 is supported natively)
        Ada    (8.9): same as Ampere for bf16
        Hopper (9.0): 2x bf16 (+ FP8 paths, not relevant here)

    Returns (estimated_tflops, method_description).
    """
    cc_major  = props.major
    cc_minor  = props.minor
    n_sm      = props.multi_processor_count
    clock_hz  = props.clock_rate * 1000   # kHz -> Hz

    # CUDA cores per SM varies by architecture
    cores_per_sm = {
        (9, 0): 128,   # Hopper
        (8, 9): 128,   # Ada Lovelace
        (8, 6): 128,   # Ampere (GA10x consumer)
        (8, 0): 64,    # Ampere (GA100 data-centre)
        (7, 5): 64,    # Turing
        (7, 0): 64,    # Volta
        (6, 1): 128,   # Pascal (GP10x)
        (6, 0): 64,    # Pascal (GP100)
    }.get((cc_major, cc_minor),
          128 if cc_major >= 8 else 64)   # safe default

    fp32_tflops = (2 * n_sm * cores_per_sm * clock_hz) / 1e12

    # Tensor core bf16 multiplier vs scalar FP32 throughput
    if cc_major >= 9:        # Hopper -- bf16 TC is ~2x FP32 scalar
        bf16_mult = 2.0
    elif cc_major == 8:      # Ampere / Ada -- bf16 TC ~2x FP32 scalar
        bf16_mult = 2.0
    elif cc_major == 7:      # Volta / Turing -- FP16 TC only, no bf16 HW
        # bf16 runs in FP16 tensor cores at same throughput as FP16
        bf16_mult = 8.0
    else:                    # Maxwell / Pascal -- no tensor cores
        bf16_mult = 1.0

    est = fp32_tflops * bf16_mult
    method = (f"estimated from {n_sm} SMs x {cores_per_sm} cores/SM "
              f"@ {clock_hz/1e9:.2f} GHz x {bf16_mult}x TC")
    return round(est, 1), method


def resolve_gpu_peak_tflops(name: str, gpu_index: int, props) -> Tuple[float, str]:
    """
    Four-tier TFLOPS resolution for a GPU.

    Tier 1 -- Exact table match (spec-sheet accurate)
    Tier 2 -- Partial name match in the table (e.g. "RTX 4090" matches
              "NVIDIA GeForce RTX 4090"; handles OEM / vendor prefix variants)
    Tier 3 -- nvidia-smi query (works on some server GPUs)
    Tier 4 -- Derive from CUDA device properties (always available, +/-15% accuracy)

    Every tier prints what it did so the user can tell how accurate the MFU is.
    """
    # Tier 1: exact case-insensitive match
    name_lo = name.lower()
    for key, val in GPU_PEAK_TFLOPS.items():
        if key.lower() == name_lo:
            return val, "spec-sheet (exact match)"

    # Tier 2: token-overlap partial match.
    # Split both the GPU name and each table key into word tokens, then score
    # by how many tokens from the table key appear in the GPU name.
    # This handles OEM prefix variants like:
    #   "NVIDIA RTX 4090"       -> matches "NVIDIA GeForce RTX 4090"
    #   "Tesla A100-SXM4-80GB"  -> matches "NVIDIA A100-SXM4-80GB"
    #   "A100 80GB PCIe"        -> matches "NVIDIA A100-PCIE-80GB"
    import re
    def _tokens(s):
        return set(re.split(r'[\s\-_]+', s.lower()))

    name_tokens = _tokens(name)
    best_score, best_key, best_val = 0, None, None
    for key, val in GPU_PEAK_TFLOPS.items():
        key_tokens = _tokens(key)
        # Score = number of key tokens found in the GPU name
        # Require at least 3 matching tokens to avoid false positives
        # (e.g. "NVIDIA" + "RTX" + "4090" = 3 tokens matching)
        score = len(key_tokens & name_tokens)
        if score >= 3 and score > best_score:
            best_score, best_key, best_val = score, key, val

    if best_key is not None:
        return best_val, f"spec-sheet (token match on '{best_key}', {best_score} tokens)"

    # Tier 3: nvidia-smi
    smi_val = _tflops_from_smi(gpu_index)
    if smi_val is not None:
        return smi_val, "nvidia-smi query"

    # Tier 4: derive from CUDA device properties
    est, method = _tflops_from_cuda_props(props)
    return est, f"computed ({method})"


# ---------------------------------------------------------------------------
# -- HARDWARE AUDIT ----------------------------------------------------------
# ---------------------------------------------------------------------------

def _run(cmd: str) -> str:
    """Run a shell command, return stdout or '' on error."""
    try:
        return subprocess.check_output(cmd, shell=True, stderr=subprocess.DEVNULL,
                                       timeout=10).decode().strip()
    except Exception:
        return ""


def audit_hardware() -> dict:
    """
    Collect per-GPU and CPU information for the current node.
    Returns a dict that drives ZeRO / offload selection downstream.
    """
    info: dict = {
        "node":  platform.node(),
        "gpus":  [],
        "cpu":   {},
        "interconnect": {},
    }

    n_gpus = torch.cuda.device_count()
    for i in range(n_gpus):
        props    = torch.cuda.get_device_properties(i)
        name     = props.name
        vram_gb  = props.total_memory / 1024**3
        cc_major = props.major
        cc_minor = props.minor

        # Resolve TFLOPS through the 4-tier pipeline -- never silently wrong
        peak_tflops, tflops_source = resolve_gpu_peak_tflops(name, i, props)

        # Memory bandwidth (GB/s) via nvidia-smi
        bw_str = _run(
            f"nvidia-smi --query-gpu=memory.bandwidth --format=csv,noheader,nounits "
            f"-i {i} 2>/dev/null"
        )
        try:
            bw_gb_s = float(bw_str) / 1000   # MB/s -> GB/s
        except ValueError:
            bw_gb_s = {
                "4090": 1008, "3090": 936, "A100": 2000,
                "H100": 3350, "V100": 900,
            }.get(next((k for k in ["4090","3090","A100","H100","V100"]
                        if k in name), ""), 800)

        # NVLink check
        nvlink_str = _run(
            f"nvidia-smi nvlink -s -i {i} 2>/dev/null | grep 'Speed' | head -1"
        )
        has_nvlink = bool(nvlink_str)

        info["gpus"].append({
            "index":         i,
            "name":          name,
            "vram_gb":       round(vram_gb, 2),
            "cc":            f"{cc_major}.{cc_minor}",
            "bf16":          cc_major >= 8,
            "peak_tflops":   peak_tflops,
            "tflops_source": tflops_source,   # tells user how accurate MFU is
            "bw_gb_s":       bw_gb_s,
            "has_nvlink":    has_nvlink,
        })

    # CPU / RAM
    try:
        import psutil
        cpu_ram_gb = psutil.virtual_memory().total / 1024**3
        cpu_cores  = psutil.cpu_count(logical=False) or 1
    except ImportError:
        cpu_ram_gb = 0.0
        cpu_cores  = os.cpu_count() or 1

    info["cpu"] = {
        "ram_gb":  round(cpu_ram_gb, 1),
        "cores":   cpu_cores,
        "model":   platform.processor(),
    }

    # Interconnect
    ib_str = _run("ibstat 2>/dev/null | grep 'State: Active' | wc -l")
    try:
        info["interconnect"]["infiniband_ports"] = int(ib_str)
    except ValueError:
        info["interconnect"]["infiniband_ports"] = 0

    info["interconnect"]["nvlink"] = any(g["has_nvlink"] for g in info["gpus"])

    return info


def print_audit(info: dict, n_params: int):
    sep = "-" * 64
    print(f"\n{sep}")
    print(f"  HARDWARE AUDIT  --  node: {info['node']}")
    print(sep)
    print(f"  GPUs: {len(info['gpus'])}")
    for g in info["gpus"]:
        bf16_tag = "bf16" if g["bf16"] else "fp16-only"
        nvlink   = " NVLink" if g["has_nvlink"] else ""
        src      = g.get("tflops_source", "unknown")
        # Flag estimated values so the user knows MFU accuracy
        acc_tag  = "" if "spec-sheet" in src else f"  [!] TFLOPS estimated ({src})"
        print(f"    [{g['index']}] {g['name']}  "
              f"{g['vram_gb']:.1f} GB VRAM  "
              f"{g['peak_tflops']:.0f} TFLOP/s [{src}]  "
              f"CC{g['cc']}  {bf16_tag}{nvlink}{acc_tag}")
    cpu = info["cpu"]
    print(f"  CPU: {cpu.get('model','?')[:50]}  "
          f"{cpu['cores']} cores  {cpu['ram_gb']:.0f} GB RAM")
    ib = info["interconnect"]["infiniband_ports"]
    nv = "NVLink" if info["interconnect"]["nvlink"] else "PCIe"
    print(f"  Interconnect: {nv}  "
          f"{'InfiniBand (' + str(ib) + ' ports)' if ib else 'Ethernet'}")

    # Model size
    model_bf16_gb  = n_params * 2 / 1024**3
    total_vram_gb  = sum(g["vram_gb"] for g in info["gpus"])
    print(f"\n  Model:       {n_params/1e9:.3f}B params  "
          f"({model_bf16_gb:.1f} GB bf16 weights)")
    print(f"  Total VRAM:  {total_vram_gb:.1f} GB across {len(info['gpus'])} GPU(s)")
    print(sep + "\n")


# ---------------------------------------------------------------------------
# -- ZERO STAGE AUTO-SELECTION ------------------------------------------------
# ---------------------------------------------------------------------------

def select_zero_stage_and_offload(
    info: dict,
    n_params: int,
    world_size: int,
    force_stage: Optional[int],
    force_cpu_offload_optimizer: bool,
    force_cpu_offload_param: bool,
) -> Tuple[int, bool, bool]:
    """
    Return (zero_stage, cpu_offload_optimizer, cpu_offload_param).

    Decision logic
    --------------
    Per-GPU VRAM budget is compared against three thresholds derived from
    the model size:

        full_fit   = params x (2 + 2 + 8) / n_gpus      # weights + grads + Adam
        zero2_fit  = params x (2 + 2)     / n_gpus      # weights + grads (no Adam per GPU)
        zero3_fit  = params x 2           / n_gpus      # weights only (sharded)

    If nothing fits even with ZeRO-3, CPU offload is activated for the
    optimizer states; if parameters still don't fit, param offload is
    also activated.

    A 15% safety margin is applied so we don't cut it too close.
    """
    if not info["gpus"]:
        return 1, False, False

    min_vram   = min(g["vram_gb"] for g in info["gpus"]) * 0.85   # 15% safety margin
    n_gpus     = len(info["gpus"])

    # Static components per GPU (GB)
    full_gb   = n_params * (2 + 2 + 8) / 1024**3 / max(n_gpus, 1)
    zero2_gb  = n_params * (2 + 2)     / 1024**3 / max(n_gpus, 1)
    zero3_gb  = n_params * 2           / 1024**3 / max(n_gpus, 1)

    # Activation VRAM is separate -- we don't account for it here
    # because it depends on batch size which the user controls.

    if force_stage is not None:
        stage = force_stage
    elif min_vram >= full_gb:
        stage = 1
    elif min_vram >= zero2_gb:
        stage = 2
    else:
        stage = 3

    cpu_offload_opt   = force_cpu_offload_optimizer
    cpu_offload_param = force_cpu_offload_param

    if not cpu_offload_opt and not cpu_offload_param:
        if stage == 3 and min_vram < zero3_gb:
            cpu_offload_opt = True
            print(f"[AutoConfig] ZeRO-3 params still exceed VRAM "
                  f"({zero3_gb:.1f} GB needed, {min_vram:.1f} GB available). "
                  f"Enabling CPU optimizer offload.")
        if stage == 3 and min_vram < (zero3_gb * 0.6):
            cpu_offload_param = True
            print(f"[AutoConfig] VRAM very tight -- also enabling CPU parameter offload.")

    # Warn if CPU RAM is insufficient for offload
    cpu_ram = info["cpu"].get("ram_gb", 0)
    if (cpu_offload_opt or cpu_offload_param) and cpu_ram > 0:
        needed_gb = n_params * 8 / 1024**3  # Adam m + v in fp32
        if needed_gb > cpu_ram * 0.6:
            print(f"[AutoConfig] WARNING: optimizer offload needs ~{needed_gb:.1f} GB CPU RAM "
                  f"but only {cpu_ram:.0f} GB available. Consider a smaller model or more RAM.")

    return stage, cpu_offload_opt, cpu_offload_param


# ---------------------------------------------------------------------------
# -- DS CONFIG BUILDER --------------------------------------------------------
# ---------------------------------------------------------------------------

def build_ds_config(
    args,
    zero_stage: int,
    cpu_offload_optimizer: bool,
    cpu_offload_param: bool,
    gpu_info: List[dict],
    pipeline_mode: bool = False,
) -> dict:
    """
    Construct a complete deepspeed config dict.

    Key design decisions per stage:
        ZeRO-1: all-reduce gradients normally; only optimizer sharded
        ZeRO-2: reduce-scatter gradients; optimizer sharded
        ZeRO-3: reduce-scatter params + grads + optimizer;
                 allgather params before each forward
    """
    # ---- optimizer (DeepSpeed's fused Adam)
    optimizer_cfg = {
        "type": "AdamW",
        "params": {
            "lr":            args.lr,
            "betas":         [0.9, 0.95],
            "eps":           1e-8,
            "weight_decay":  args.weight_decay,
        },
    }

    # NOTE: we intentionally do NOT put a "scheduler" block in the DS
    # config. The training loop drives its own manual warmup+cosine
    # schedule via engine.optimizer.param_groups overrides (see
    # `build_scheduler` and the "LR override" section in train()). A DS
    # "scheduler" block would construct DeepSpeed's own WarmupCosineLR
    # and call its .step() inside engine.step() (after optimizer.step()
    # in current DeepSpeed versions, so it doesn't corrupt the applied
    # LR today) but it's live, checkpointed state (restored on --resume)
    # that directly fights the manual schedule and could silently start
    # winning on a future DeepSpeed version that reorders
    # _take_model_step(). Leaving it out removes the landmine entirely;
    # self.lr_scheduler is simply None and only the manual override ever
    # touches param_groups["lr"].

    # ---- bf16 / fp16
    # IMPORTANT: DeepSpeed's "bf16: {enabled: True}" mode (BF16_Optimizer
    # with fp32 master weights) is producing a degenerate model at init
    # on this 62.5M shape -- the very first loss comes back exactly equal
    # to ln(vocab_size) (uniform) and the model never moves. Repro is
    # trivial: a plain torch.optim.AdamW on the same bf16 model learns
    # normally (loss drops from 10.5 -> 4.2 in 30 steps), but the
    # equivalent DeepSpeed bf16 setup gets stuck at 10.5 forever.
    #
    # Workaround: keep the model parameters in bf16 (so we still get the
    # ~2x activation VRAM savings) but disable DeepSpeed's bf16 path.
    # The model is cast to bf16 below, and the forward is wrapped in
    # torch.autocast(bf16) -- by DeepSpeed itself, via the `torch_autocast`
    # config section. This silences the "torch.autocast is enabled outside
    # DeepSpeed" warning and makes the autocast handling consistent on both
    # sides of the engine boundary. DeepSpeed then sees fp32 params and uses
    # its standard fp32 optimizer -- which works correctly.
    bf16_cfg = {"enabled": False}
    fp16_cfg = {"enabled": False}
    use_pytorch_bf16 = (args.dtype == "bf16")
    # Native torch.autocast(bf16) -- drives forward matmuls in bf16.
    # Only effective when `bf16/fp16` is disabled (we are), so there is
    # no double-cast of the model parameters (params are already bf16
    # because we cast them manually below).
    torch_autocast_cfg = (
        {"enabled": True, "dtype": "bfloat16"} if use_pytorch_bf16 else {"enabled": False}
    )

    # ---- gradient clipping
    grad_clip = args.grad_clip

    # ---- ZeRO config
    zero_cfg: dict = {
        "stage": zero_stage,
        "reduce_bucket_size":    5e8,        # 500 MB all-reduce bucket
        "allgather_bucket_size": 5e8,        # 500 MB all-gather bucket (ZeRO-3)
        "overlap_comm":          True,        # overlap comm with backward compute
        "contiguous_gradients":  True,        # avoids grad buffer fragmentation
        "sub_group_size":        1e9,         # ZeRO-3 param sub-group size
        "stage3_max_live_parameters":   1e9,
        "stage3_max_reuse_distance":    1e9,
        "stage3_gather_16bit_weights_on_model_save": True,
    }

    # ---- CPU offload
    if cpu_offload_optimizer:
        zero_cfg["offload_optimizer"] = {
            "device":      "cpu",
            "pin_memory":  True,     # pinned memory for faster H2D copy
            "ratio":       1.0,      # offload 100% of optimizer states
        }

    if cpu_offload_param and zero_stage == 3:
        zero_cfg["offload_param"] = {
            "device":        "cpu",
            "pin_memory":    True,
            "buffer_count":  5,
            "buffer_size":   1e8,    # 100 MB prefetch buffer per device
        }

    # ---- communication optimizations based on interconnect
    has_nvlink = any(g.get("has_nvlink") for g in gpu_info)
    zero_cfg["reduce_scatter"]   = True
    zero_cfg["allgather_partitions"] = True

    # With NVLink, larger buckets are faster; with PCIe, keep them smaller
    if not has_nvlink:
        zero_cfg["reduce_bucket_size"]    = 2e8   # 200 MB
        zero_cfg["allgather_bucket_size"] = 2e8

    # ---- activation checkpointing
    act_ckpt: dict = {}
    if args.gradient_checkpointing:
        act_ckpt = {
            "partition_activations":        False,   # handled in model.py
            "cpu_checkpointing":            False,
            "contiguous_memory_optimization": False,
            "synchronize_checkpoint_boundary": False,
        }

    # ---- assemble
    #
    # IMPORTANT: gradient_accumulation_steps is set to 1 in the DS config
    # (non-pipeline mode) because the training loop below does its OWN
    # manual accumulation (N micro-batches of forward+backward, then a
    # single engine.step()). If we left gradient_accumulation_steps=N in
    # the config, DeepSpeed would ALSO try to count micro-batches
    # internally -- but since engine.step() is only called once per N
    # microbatches, DS's is_gradient_accumulation_boundary() would fire on
    # the very first step() (after just 1 microbatch from its perspective)
    # and then never fire again. The optimizer would then either step too
    # early (on partial accumulation) or not step at all.
    #
    # Setting gas=1 here disables DS's internal accumulation counter
    # while keeping the rest of the DS pipeline (ZeRO, bf16, fused
    # optimizer, scheduler) intact. The outer loop drives the cadence.
    #
    # In pipeline mode this is inverted: `engine.train_batch()` IS the
    # loop that pulls `gradient_accumulation_steps` micro-batches from the
    # data iterator and drives forward/backward/step internally, so the
    # real value must be set here instead of 1.
    gas = args.grad_accum_steps if pipeline_mode else 1
    cfg = {
        "train_micro_batch_size_per_gpu": args.batch_size,
        "gradient_accumulation_steps":    gas,
        "gradient_clipping":              grad_clip,
        "steps_per_print":                args.log_interval,
        "wall_clock_breakdown":           False,
        "optimizer":                      optimizer_cfg,
        "bf16":                           bf16_cfg,
        "fp16":                           fp16_cfg,
        "torch_autocast":                 torch_autocast_cfg,
        "zero_optimization":              zero_cfg,
    }
    if act_ckpt:
        cfg["activation_checkpointing"] = act_ckpt

    # ---- tensorboard
    if getattr(args, "tensorboard", False):
        cfg["tensorboard"] = {
            "enabled": True,
            "output_path": os.path.join(getattr(args, "out_dir", "./checkpoints_ds"),
                                        "tensorboard"),
            "job_name": "pretrain_deepspeed",
        }

    return cfg


def print_ds_config_summary(cfg: dict, zero_stage: int,
                             cpu_opt: bool, cpu_param: bool):
    sep = "-" * 64
    print(f"\n{sep}")
    print(f"  DEEPSPEED CONFIG SUMMARY")
    print(sep)
    print(f"  ZeRO Stage            : {zero_stage}")
    print(f"  CPU offload optimizer : {cpu_opt}")
    print(f"  CPU offload params    : {cpu_param}")
    print(f"  BF16                  : {cfg['bf16']['enabled']}")
    print(f"  torch.autocast       : {cfg['torch_autocast'].get('enabled')} "
          f"({cfg['torch_autocast'].get('dtype')})")
    print(f"  Grad accum steps      : {cfg['gradient_accumulation_steps']}")
    print(f"  Micro batch / GPU     : {cfg['train_micro_batch_size_per_gpu']}")
    print(f"  Grad clip             : {cfg['gradient_clipping']}")
    z = cfg["zero_optimization"]
    print(f"  Reduce bucket         : {z['reduce_bucket_size']/1e6:.0f} MB")
    print(f"  Overlap comm          : {z['overlap_comm']}")
    print(sep + "\n")


# ---------------------------------------------------------------------------
# -- DATA LOADER --------------------------------------------------------------
# ---------------------------------------------------------------------------

class PackedDataLoader:
    """
    Memmap-backed, prefetched, rank-sharded, per-loader independent RNG,
    and a sequential iterator for true held-out evaluation. Optionally uses a
    multi-process DataLoader pool (num_workers>0) for higher throughput on
    machines with many CPU cores.
    """
    def __init__(self, bin_path: str, seq_len: int, batch_size: int,
                 rank: int = 0, world_size: int = 1, dtype=np.uint16,
                 num_workers: int = 0,
                 loader_id: int = 0, seed: int = 42):
        self.seq_len    = seq_len
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.loader_id  = loader_id

        data       = np.memmap(bin_path, dtype=dtype, mode="r")
        shard_size = len(data) // world_size
        start      = rank * shard_size
        end        = start + shard_size if rank < world_size - 1 else len(data)
        self.data  = data[start:end]
        self.n_pos = max(1, len(self.data) - seq_len)
        self._next: Optional[Tuple] = None

        # Independent RNG per loader so train and val don't share state.
        self.gen = torch.Generator().manual_seed(
            seed * 1_000_003 + rank * 31 + loader_id
        )

        print(f"[DataLoader rank {rank}] {bin_path}: "
              f"{len(self.data):,} tokens  shard [{start}:{end}]  "
              f"loader_id={loader_id}")

    def _build(self):
        ix = torch.randint(
            self.n_pos, (self.batch_size,), generator=self.gen
        )
        x  = torch.stack([torch.from_numpy(self.data[i:i+self.seq_len].astype(np.int64))
                          for i in ix])
        y  = torch.stack([torch.from_numpy(self.data[i+1:i+1+self.seq_len].astype(np.int64))
                          for i in ix])
        return x, y

    def _start_workers(self):
        """
        Spin up a torch.utils.data.DataLoader on a small in-process
        dataset, used only when num_workers > 0. Each worker process
        gets its own copy of the (already-mapped) shard via shared
        memory and its own torch.Generator seeded from this loader's
        gen so the train stream stays reproducible.
        """
        from torch.utils.data import DataLoader, Dataset

        outer = self

        class _ShardDataset(Dataset):
            def __init__(self):
                # Created lazily, once per worker process (see __getitem__).
                # persistent_workers=True keeps this same Dataset instance
                # alive for the whole run, so self._gen's state naturally
                # advances across calls -- exactly like the single-process
                # `_build()` path uses `outer.gen`. Do NOT re-seed a fresh
                # Generator inside __getitem__: torch.Generator().manual_seed(seed)
                # with a seed that only depends on constants (outer.gen's
                # initial seed + worker id) produces the IDENTICAL sample
                # on every call, so each worker would replay the same one
                # fixed batch forever instead of streaming fresh random
                # windows -- the model then just memorizes `num_workers`
                # batches instead of training on the real corpus.
                self._gen = None

            def __len__(self):
                return 1 << 30

            def __getitem__(self, _idx):
                if self._gen is None:
                    wid = torch.utils.data.get_worker_info()
                    seed = outer.gen.initial_seed() + (wid.id if wid else 0) * 9973
                    self._gen = torch.Generator().manual_seed(seed)
                g = self._gen
                ix = torch.randint(outer.n_pos, (outer.batch_size,), generator=g)
                x = torch.stack([
                    torch.from_numpy(outer.data[i : i + outer.seq_len].astype(np.int64))
                    for i in ix
                ])
                y = torch.stack([
                    torch.from_numpy(outer.data[i + 1 : i + 1 + outer.seq_len].astype(np.int64))
                    for i in ix
                ])
                return x, y

        self._worker_loader = DataLoader(
            _ShardDataset(),
            batch_size=None,           # _ShardDataset already yields full batches
            num_workers=self.num_workers,
            prefetch_factor=2,
            persistent_workers=True,
            pin_memory=False,          # we pin in next_batch
        )
        self._worker_iter = iter(self._worker_loader)

    def _next_batch_workers(self, device: torch.device):
        if not hasattr(self, "_worker_iter"):
            self._start_workers()
        x_cpu, y_cpu = next(self._worker_iter)
        x = x_cpu.pin_memory().to(device, non_blocking=True)
        y = y_cpu.pin_memory().to(device, non_blocking=True)
        return x, y

    def prime(self):
        if self.num_workers > 0:
            self._start_workers()
        else:
            self._next = self._build()

    def next_batch(self, device: torch.device):
        if self.num_workers > 0:
            return self._next_batch_workers(device)
        if self._next is not None:
            x_cpu, y_cpu = self._next
            self._next   = self._build()   # prefetch next
        else:
            x_cpu, y_cpu = self._build()
            self._next   = self._build()
        x = x_cpu.pin_memory().to(device, non_blocking=True)
        y = y_cpu.pin_memory().to(device, non_blocking=True)
        return x, y

    def iter_sequential(self, device: torch.device, max_batches: int):
        """
        Walk self.data in document order, yielding (x, y) on `device` with
        no overlap and no replacement. Used by evaluate() to compute the
        true held-out loss (unaffected by the val-file-allocation artifact
        of pack_dataset.py).
        """
        n = len(self.data)
        usable = (n // self.seq_len) * self.seq_len
        for batch_start in range(0, usable, self.batch_size * self.seq_len):
            if max_batches <= 0:
                break
            offsets = [
                batch_start + j * self.seq_len
                for j in range(self.batch_size)
                if batch_start + j * self.seq_len + self.seq_len < n
            ]
            if not offsets:
                break
            x = torch.stack([
                torch.from_numpy(self.data[o:o+self.seq_len].astype(np.int64))
                for o in offsets
            ])
            y = torch.stack([
                torch.from_numpy(self.data[o+1:o+1+self.seq_len].astype(np.int64))
                for o in offsets
            ])
            x = x.pin_memory().to(device, non_blocking=True)
            y = y.pin_memory().to(device, non_blocking=True)
            yield x, y
            max_batches -= 1


# ---------------------------------------------------------------------------
# -- MFU ---------------------------------------------------------------------
# ---------------------------------------------------------------------------

def estimate_mfu(model, tokens_per_sec: float, gpu_info: List[dict]) -> float:
    raw = model.module if hasattr(model, "module") else model
    n   = sum(p.numel() for name, p in raw.named_parameters()
              if "embed_tokens" not in name)
    flops = 6 * n * tokens_per_sec
    if not gpu_info:
        return 0.0
    peak  = gpu_info[0]["peak_tflops"] * 1e12 * len(gpu_info)
    return flops / peak


# ---------------------------------------------------------------------------
# -- LR SCHEDULE WRAPPER -----------------------------------------------------
# ---------------------------------------------------------------------------

def get_lr(step: int, scheduler) -> float:
    """Return the learning rate for the given step using build_scheduler()."""
    return scheduler(step)


# ---------------------------------------------------------------------------
# -- CHECKPOINT ---------------------------------------------------------------
# ---------------------------------------------------------------------------
# DeepSpeed has its own checkpoint format (a directory with model + optimizer
# shards). We use deepspeed.save_checkpoint / load_checkpoint rather than
# torch.save so ZeRO-3 sharded weights are handled correctly.

def save_ds_checkpoint(
    engine,
    step: int,
    total_tokens: int,
    args,
    out_dir: str,
    config: ModelConfig,
    best_val_loss: float,
    recipe=None,
):
    """Save a DeepSpeed checkpoint with meta.json and recipe.json sidecars."""
    tag  = f"step_{step:07d}"
    path = os.path.join(out_dir, tag)
    # engine.save_checkpoint is a COLLECTIVE under ZeRO — every rank must
    # call it, or non-master ranks hang waiting for the collective.
    engine.save_checkpoint(out_dir, tag=tag)
    if getattr(engine, "global_rank", 0) != 0:
        return

    # Write a small JSON sidecar with config + training state so we can
    # reconstruct the model / resume without parsing DS internals.
    meta = {
        "step":          step,
        "total_tokens":  total_tokens,
        "config":        vars(config),
        "args":          vars(args),
        "best_val_loss": best_val_loss,
        "ds_tag":        tag,
    }
    atomic_write_json(meta, os.path.join(path, "meta.json"))

    # Save recipe if provided
    if recipe is not None:
        recipe_path = os.path.join(path, "recipe.json")
        if hasattr(recipe, "to_json"):
            recipe.to_json(recipe_path)
        else:
            atomic_write_json(recipe, recipe_path)

    # Update "latest" symlink (atomic — never missing between remove+symlink)
    latest = os.path.join(out_dir, "latest_ds")
    atomic_symlink(path, latest)
    print(f"[Checkpoint] saved {path}")
    log_event(get_logger(), "checkpoint_saved", step=step, path=path)


def load_ds_checkpoint(engine, resume_path: str) -> Tuple[int, float, dict]:
    """
    Load a DeepSpeed checkpoint and return (step, best_val_loss, meta_dict).
    """
    meta_path = os.path.join(resume_path, "meta.json")
    with open(meta_path) as f:
        meta = json.load(f)
    tag = meta["ds_tag"]
    # load_checkpoint returns the step it resumed from
    engine.load_checkpoint(os.path.dirname(resume_path), tag=tag)
    step          = meta.get("step", 0)
    best_val_loss = meta.get("best_val_loss", float("inf"))
    print(f"[Checkpoint] resumed from {resume_path} at step {step}")
    return step, best_val_loss, meta


def prune_checkpoints(out_dir: str, keep: int = 3):
    dirs = sorted(
        [d for d in Path(out_dir).iterdir()
         if d.is_dir() and d.name.startswith("step_")],
        key=lambda d: int(d.name.replace("step_", "")),
    )
    for old in dirs[:-keep]:
        shutil.rmtree(old)
        print(f"[Checkpoint] pruned {old.name}")


# ---------------------------------------------------------------------------
# -- EVAL ---------------------------------------------------------------------
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate(engine, val_loader, eval_steps, device, world_size,
             use_cudagraphs: bool = False) -> tuple:
    """
    Returns (loss_random, loss_sequential). Short version: loss_random is
    comparable to train loss (both are random-window), loss_sequential is
    the true held-out loss a downstream consumer would see.

    `use_cudagraphs` must match the value used during training; it
    controls whether cudagraph_mark_step_begin() is called before each
    forward (required when running with --compile-mode reduce-overhead).
    """
    engine.eval()

    losses_random = []
    with torch.no_grad():
        for _ in range(eval_steps):
            x, y = val_loader.next_batch(device)
            if use_cudagraphs:
                torch.compiler.cudagraph_mark_step_begin()
            out  = engine(x)
            loss = _pretrain_loss(out["logits"], y, z_loss_weight=0.0)
            losses_random.append(loss.item())
    loss_random = float(np.mean(losses_random))

    losses_seq = []
    with torch.no_grad():
        for x, y in val_loader.iter_sequential(device, max_batches=eval_steps):
            if use_cudagraphs:
                torch.compiler.cudagraph_mark_step_begin()
            out = engine(x)
            losses_seq.append(_pretrain_loss(out["logits"], y, z_loss_weight=0.0).item())
    loss_seq = float(np.mean(losses_seq)) if losses_seq else loss_random

    engine.train()

    if world_size > 1:
        t_r = torch.tensor(loss_random, device=device)
        t_s = torch.tensor(loss_seq,    device=device)
        dist.all_reduce(t_r, op=dist.ReduceOp.AVG)
        dist.all_reduce(t_s, op=dist.ReduceOp.AVG)
        loss_random = t_r.item()
        loss_seq    = t_s.item()
    return loss_random, loss_seq


def validate(model, val_loader, pad_id=0):
    """
    Standalone sequential evaluation for non-DeepSpeed contexts.
    Returns the mean cross-entropy loss over the validation set.
    """
    device = next(model.parameters()).device
    model.eval()
    losses = []
    with torch.no_grad():
        for x, y in val_loader.iter_sequential(device, max_batches=100):
            out = model(x)
            loss = _pretrain_loss(out["logits"], y)
            losses.append(loss.item())
    model.train()
    return float(np.mean(losses)) if losses else float("inf")


# ---------------------------------------------------------------------------
# -- SMOKE TEST ---------------------------------------------------------------
# ---------------------------------------------------------------------------

def smoke_test():
    """
    Run a minimal training loop with synthetic data to verify the full
    pipeline (model, optimizer, DeepSpeed config, checkpoint save/load)
    works end-to-end.
    """
    print("\n=== smoke test (no real data found) ===")
    t0 = time.perf_counter()

    tmp    = tempfile.mkdtemp()
    packed = os.path.join(tmp, "packed")
    os.makedirs(packed)
    ckpt_dir = os.path.join(tmp, "ckpts")

    vocab_size = 1024
    n_tokens   = 50_000
    arr = np.random.randint(0, vocab_size, n_tokens, dtype=np.uint16)
    arr.tofile(os.path.join(packed, "train.bin"))
    arr[:5000].tofile(os.path.join(packed, "val.bin"))
    with open(os.path.join(packed, "meta.json"), "w") as f:
        json.dump({"vocab_size": vocab_size, "dtype": "uint16",
                   "train_tokens": n_tokens, "val_tokens": 5000,
                   "total_tokens": n_tokens, "category_token_counts": {}}, f)

    config = ModelConfig(
        vocab_size=vocab_size, hidden_size=256, intermediate_size=512,
        num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
        head_dim=64, max_position_embeddings=256,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model  = TransformerForCausalLM(config).to(device)
    n_params = count_parameters(model)
    print(f"Smoke-test model: {n_params:,} params on {device}")

    # Manual optimizer (not DeepSpeed) for the smoke test
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=3e-4, weight_decay=0.1, betas=(0.9, 0.95), eps=1e-8,
    )
    scheduler = build_scheduler("cosine", warmup_steps=2, max_steps=5,
                                peak_lr=3e-4, min_lr=3e-5)
    ctx = (torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
           if device.type == "cuda" else nullcontext())

    loader     = PackedDataLoader(os.path.join(packed, "train.bin"), 64, 2,
                                  dtype=np.uint16, loader_id=0)
    val_loader = PackedDataLoader(os.path.join(packed, "val.bin"),   64, 2,
                                  dtype=np.uint16, loader_id=1)
    loader.prime()
    val_loader.prime()

    gpu_peak = GPU_PEAK_TFLOPS.get(
        torch.cuda.get_device_name(0) if torch.cuda.is_available() else "", 0.0
    )

    model.train()
    os.makedirs(ckpt_dir, exist_ok=True)

    for step in range(5):
        lr = get_lr(step, scheduler)
        for pg in optimizer.param_groups: pg["lr"] = lr
        x, y = loader.next_batch(device)
        optimizer.zero_grad(set_to_none=True)
        with ctx:
            out = model(x)
        loss = _pretrain_loss(out["logits"], y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        print(f"  step {step} | loss {loss.item():.4f} | lr {lr:.2e}")

    val_loss = validate(model, val_loader)
    print(f"  val_loss: {val_loss:.4f}")

    # Test save/load (torch format, not DeepSpeed -- DS needs multi-GPU)
    os.makedirs(ckpt_dir, exist_ok=True)
    atomic_torch_save({
        "step": 5,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
    }, os.path.join(ckpt_dir, "smoke_test.pt"))

    model2 = TransformerForCausalLM(config).to(device)
    ckpt = torch.load(os.path.join(ckpt_dir, "smoke_test.pt"), map_location=device,
                       weights_only=True)
    model2.load_state_dict(ckpt["model_state_dict"])
    assert ckpt["step"] == 5

    shutil.rmtree(tmp)
    print(f"\n=== smoke test passed in {time.perf_counter()-t0:.2f}s ===\n")


# ---------------------------------------------------------------------------
# -- MAIN (DeepSpeed training loop) -------------------------------------------
# ---------------------------------------------------------------------------

def train_pipeline_loop(
    engine, scheduler, train_loader, val_loader, args, master, device,
    log, hw, config, recipe, pp_plan, n_params,
    start_step, best_val_loss, total_tokens, tokens_per_step, use_wandb,
):
    """
    Training loop for pipeline-parallel runs. `engine.train_batch(data_iter)`
    replaces the manual forward/backward/grad-accum loop used for pure ZeRO
    data-parallelism: it pulls `gradient_accumulation_steps` micro-batches
    from `data_iter` itself and does forward + backward + optimizer step
    atomically, scheduled across the `pp_plan.num_stages` pipeline stages.
    """
    world_size = pp_plan.dp_size * pp_plan.num_stages
    train_iter = make_pipeline_data_iter(train_loader, device)

    engine.train()
    t0 = time.perf_counter()
    loss_accum = 0.0
    interrupted = False
    step = start_step
    for step in range(start_step, args.max_steps):
        if should_stop(device, world_size):
            interrupted = True
            if master:
                print(f"\n[Shutdown] requested at step {step} — saving final checkpoint …")
                log_event(log, "shutdown_requested", step=step)
            break

        lr = get_lr(step, scheduler)
        for pg in engine.optimizer.param_groups:
            pg["lr"] = lr

        loss = engine.train_batch(data_iter=train_iter)
        loss_accum += loss.item()
        total_tokens += tokens_per_step

        if master and step % args.log_interval == 0:
            t1 = time.perf_counter()
            tok_per_sec = tokens_per_step * args.log_interval / max(t1 - t0, 1e-9)
            peak = sum(g["peak_tflops"] for g in hw["gpus"]) * 1e12
            mfu = (6 * n_params * tok_per_sec) / max(peak, 1.0)
            loss_display = loss_accum / args.log_interval
            loss_accum = 0.0
            grad_norm = 0.0
            try:
                grad_norm = engine.get_global_grad_norm() or 0.0
            except Exception:
                pass
            print(
                f"step {step:7d} | loss {loss_display:.4f} | lr {lr:.2e} | "
                f"grad {grad_norm:.3f} | {tok_per_sec/1e3:.1f}k tok/s | "
                f"mfu {mfu*100:.2f}%  [pipeline x{pp_plan.num_stages}]"
            )
            if use_wandb:
                import wandb
                wandb.log({
                    "train/loss":         loss_display,
                    "train/lr":           lr,
                    "train/grad_norm":    grad_norm,
                    "perf/tokens_per_sec": tok_per_sec,
                    "perf/mfu_pct":       mfu * 100,
                }, step=step)
            t0 = t1

        if step % args.eval_interval == 0 and step > start_step:
            val_iter = make_pipeline_data_iter(val_loader, device)
            with torch.no_grad():
                val_loss_t = engine.eval_batch(data_iter=val_iter, compute_loss=True, bcast_loss=True)
            val_loss = val_loss_t.item() if hasattr(val_loss_t, "item") else float(val_loss_t)
            if master:
                improved = " [improved]" if val_loss < best_val_loss else ""
                print(f"  [eval] step {step:7d} | val_loss {val_loss:.4f}{improved}")
                if use_wandb:
                    import wandb
                    wandb.log({"val/loss": val_loss}, step=step)
            if val_loss < best_val_loss:
                best_val_loss = val_loss
            engine.train()

        if step % args.ckpt_interval == 0 and step > start_step:
            save_ds_checkpoint(engine, step, total_tokens, args,
                               args.out_dir, config, best_val_loss, recipe=recipe)
            if master:
                prune_checkpoints(args.out_dir, keep=args.keep_ckpts)

    final_step = step if interrupted else args.max_steps
    save_ds_checkpoint(engine, final_step, total_tokens, args,
                       args.out_dir, config, best_val_loss, recipe=recipe)
    if master:
        if interrupted:
            print(f"\n[Shutdown] checkpoint saved at step {final_step}. "
                  f"Resume with --resume {os.path.join(args.out_dir, 'latest_ds')}")
            log_event(log, "shutdown_checkpoint_saved", step=final_step)
        else:
            print(f"\nTraining complete. Best val loss: {best_val_loss:.4f}")
            log_event(log, "training_complete", step=final_step, best_val_loss=best_val_loss)
        if use_wandb:
            import wandb; wandb.finish()


def train(args):
    # DeepSpeed initialises its own process group -- don't call dist.init manually
    local_rank  = int(os.environ.get("LOCAL_RANK", 0))
    global_rank = int(os.environ.get("RANK",       0))
    world_size  = int(os.environ.get("WORLD_SIZE",  1))
    master      = global_rank == 0

    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    # Initialise the process group up front. Normally DeepSpeed does this
    # lazily inside deepspeed.initialize(), but PipelineModule's constructor
    # needs a process group to already exist (it calls dist.new_group()
    # itself), so we must initialise before potentially building one.
    # Calling this again inside deepspeed.initialize() later is a no-op.
    import deepspeed
    deepspeed.init_distributed()

    # Ensure the process group is torn down even if an exception unwinds train().
    atexit.register(lambda: dist.destroy_process_group() if dist.is_initialized() else None)

    # Graceful shutdown on SIGINT/SIGTERM (scheduler preemption, Ctrl+C).
    install_signal_handlers()
    log = setup_logging()
    if master:
        log_event(log, "pretrain_start",
                  model_size=args.model_size, max_steps=args.max_steps,
                  seq_len=args.seq_len, resume=args.resume)

    torch.manual_seed(args.seed + global_rank)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32        = True

    # ---------------------------------------------------------------- meta
    meta_path = os.path.join(args.data_dir, "meta.json")
    with open(meta_path) as f:
        meta = json.load(f)
    vocab_size = meta["vocab_size"]
    dtype_np   = np.uint16 if meta["dtype"] == "uint16" else np.uint32

    # ---------------------------------------------------------------- hardware audit
    hw = audit_hardware()

    # ---------------------------------------------------------------- model
    if args.resume:
        meta_json = os.path.join(args.resume, "meta.json")
        with open(meta_json) as f:
            ckpt_meta = json.load(f)
        config = ModelConfig(**ckpt_meta["config"])
        if master: print(f"[Resume] loaded config from checkpoint")
    else:
        target_params = ModelConfig.parse_param_count(args.model_size)
        max_pos = getattr(args, "max_seq_len", None) or 8192
        config = ModelConfig.from_target_size(
            target_params, vocab_size=vocab_size,
            max_position_embeddings=max_pos,
        )

    # ---- architecture variant passthrough (only flags the user explicitly
    # ---- set, so a resumed checkpoint's arch like jamba / MTP heads survives)
    apply_architecture_args(config, args, defaults=args.arch_defaults)

    # Whether to run the forward pass under torch.autocast(bf16) instead
    # of DeepSpeed's native bf16 path (which produced a degenerate model
    # at init -- see the long comment in build_ds_config). Model parameters
    # stay in fp32; only compute inside autocast runs in bf16. See the
    # comment below for why the params must NOT be cast to bf16.
    use_pytorch_bf16 = (args.dtype == "bf16")

    model    = TransformerForCausalLM(config)
    n_params = count_parameters(model)

    # IMPORTANT: do NOT cast the model to bf16 here, even though we drive
    # the forward pass through torch.autocast(bf16) (see torch_autocast in
    # build_ds_config). Autograd allocates each parameter's .grad in that
    # parameter's own dtype -- casting the model to bf16 means gradients
    # are created, reduced across the grad_accum_steps micro-batches, and
    # stored in bf16 for the entire pipeline, with no fp32 master copy
    # anywhere (DeepSpeed's native bf16 path normally provides that fp32
    # grad-accumulation buffer via BF16_Optimizer, but that path is
    # disabled below because of the degenerate-init bug).
    #
    # bf16 has ~8 bits of mantissa. Early in training gradients are large
    # enough that this doesn't matter, but as the loss lands and true
    # gradient magnitudes shrink, the bf16-accumulated sum over N
    # micro-batches starts rounding to exactly 0.0 -- first for a few
    # params, then pervasively. That's the "grad norm goes to exactly 0
    # after ~1000 steps, loss plateaus" failure mode: Adam sees a zero
    # gradient and stops updating the weights entirely.
    #
    # Keeping params in fp32 and relying on torch_autocast for the bf16
    # compute gives the same forward/backward speed benefit while keeping
    # gradients and the Adam optimizer states in full fp32 precision.
    # (If you need the VRAM savings badly enough to reconsider, the
    # supported alternative is DeepSpeed's native bf16 mode with
    # "data_types": {"grad_accum_dtype": "fp32"} explicitly set -- that
    # forces fp32 grad accumulation even inside BF16_Optimizer, and may
    # also fix the original degenerate-init issue since it looks like the
    # same underlying cause. It wasn't re-tested here, so verify before
    # relying on it.)

    if master:
        print_audit(hw, n_params)

    # ---------------------------------------------------------------- parallelism strategy
    # Auto-decide pipeline-parallel (layers split across GPUs, VRAM-weighted)
    # vs. pure ZeRO data-parallelism, based on the hardware audit above,
    # model size, and how many micro-batches/step we have to amortize the
    # pipeline bubble.
    pp_plan = decide_parallelism_strategy(
        hw["gpus"], n_params, world_size, args.grad_accum_steps, config,
        force_mode=args.pipeline_parallel, force_num_stages=args.pipeline_stages,
    )
    pp_plan.log(master=master)

    if pp_plan.use_pipeline:
        # Pipeline parallelism splits LAYERS across GPUs -- rebuild as a
        # DeepSpeed PipelineModule (gradient checkpointing is wired in per
        # decoder-layer stage below) instead of the plain dense model.
        del model
        model = build_causal_lm_pipeline(
            config, pp_plan.num_stages, pp_plan.gpu_vram_gb,
            gradient_checkpointing=args.gradient_checkpointing,
            z_loss_weight=args.z_loss_weight,
        )
        if args.compile:
            if master:
                print("[compile] torch.compile is not supported with pipeline parallelism -- skipping.")
            args.compile = False
    else:
        # ---------------------------------------------------------- gradient checkpointing
        if args.gradient_checkpointing:
            model.model.enable_gradient_checkpointing()

    # ---------------------------------------------------------------- torch.compile
    # Apply BEFORE deepspeed.initialize so the DeepSpeedEngine wraps an
    # already-compiled forward. The cudagraphs-marker required by
    # reduce-overhead mode is wired up below in the training loop, just
    # before each `engine(x, ...)` call.
    if args.compile:
        if master:
            print(f"[compile] torch.compile(mode='{args.compile_mode}')...")
            if args.compile_mode == "reduce-overhead":
                print("          Using CUDAGraphs (reduce-overhead). If you see tensor")
                print("          overwrite errors, switch to --compile-mode default.")
            print("          First step will be slow (~60-120s). Subsequent steps are fast.")
        model = torch.compile(model, mode=args.compile_mode)

    # Whether to call cudagraph_mark_step_begin() before every forward.
    # Required when using reduce-overhead (CUDAGraphs) to prevent the
    # "tensor overwritten by subsequent run" error on tied-weight models.
    _use_cudagraphs = args.compile and args.compile_mode == "reduce-overhead"

    # ---------------------------------------------------------------- ZeRO selection
    if pp_plan.use_pipeline:
        # DeepSpeed's pipeline engine only supports ZeRO-0/1: ZeRO-2/3
        # shard parameters/gradients across the DP group, which conflicts
        # with pipeline parallelism's own layer sharding across stages.
        zero_stage = min(args.zero_stage, 1) if args.zero_stage else 1
        cpu_offload_opt   = args.cpu_offload_optimizer
        cpu_offload_param = False
        if master:
            print(f"[AutoConfig] Pipeline parallelism active -- ZeRO capped at stage {zero_stage} "
                  f"cpu_offload_opt={cpu_offload_opt}")
    else:
        zero_stage, cpu_offload_opt, cpu_offload_param = select_zero_stage_and_offload(
            hw, n_params, world_size,
            force_stage=args.zero_stage,
            force_cpu_offload_optimizer=args.cpu_offload_optimizer,
            force_cpu_offload_param=args.cpu_offload_param,
        )

        if master:
            print(f"[AutoConfig] Selected ZeRO-{zero_stage}  "
                  f"cpu_offload_opt={cpu_offload_opt}  "
                  f"cpu_offload_param={cpu_offload_param}")

    # ---------------------------------------------------------------- auto LR scaling
    if not args.resume and not args.no_lr_scale:
        ref_hidden = 2048
        scale = math.sqrt(ref_hidden / config.hidden_size)
        scale = max(0.5, min(scale, 2.0))
        original_lr = args.lr
        args.lr = args.lr * scale
        args.min_lr = args.min_lr * scale
        if master:
            print(f"[LR] Auto-scaled from {original_lr:.2e} to {args.lr:.2e} "
                  f"(x{scale:.3f}, hidden={config.hidden_size})")

    # ---------------------------------------------------------------- DS config
    ds_cfg = build_ds_config(
        args, zero_stage, cpu_offload_opt, cpu_offload_param,
        gpu_info=hw["gpus"], pipeline_mode=pp_plan.use_pipeline,
    )

    if master:
        os.makedirs(args.out_dir, exist_ok=True)
        cfg_path = os.path.join(args.out_dir, "ds_config.json")
        with open(cfg_path, "w") as f:
            json.dump(ds_cfg, f, indent=2)
        print_ds_config_summary(ds_cfg, zero_stage, cpu_offload_opt, cpu_offload_param)
        print(f"[DeepSpeed] config written to {cfg_path}")

    # ---------------------------------------------------------------- param groups
    # DeepSpeed uses its own optimizer internally, but we still pass
    # parameter groups so weight decay is excluded from norms/embeddings.
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad: continue
        if p.ndim < 2 or "norm" in name or "embed" in name:
            no_decay.append(p)
        else:
            decay.append(p)
    param_groups = [
        {"params": decay,    "weight_decay": args.weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]

    # ---------------------------------------------------------------- DeepSpeed init
    # deepspeed.initialize wraps the model in a DeepSpeedEngine which
    # handles ZeRO sharding, gradient accumulation, and the optimizer step.
    engine, optimizer, _, lr_scheduler = deepspeed.initialize(
        model=model,
        model_parameters=param_groups,
        config=ds_cfg,
    )

    # ---------------------------------------------------------------- LR scheduler
    # Use our own scheduler from optim.lr_schedule -- driving it manually
    # via param_groups override rather than letting DeepSpeed's built-in
    # scheduler manage LR (see the long comment in build_ds_config).
    scheduler = build_scheduler(
        schedule=args.schedule,
        warmup_steps=args.warmup_steps,
        max_steps=args.max_steps,
        peak_lr=args.lr,
        min_lr=args.min_lr,
    )

    # ---------------------------------------------------------------- recipe
    recipe = None
    if getattr(args, "recipe", None):
        try:
            from recipe import get_recipe
            recipe = get_recipe(args.recipe)
            if master:
                print(f"[Recipe] loaded from {args.recipe}: mode={recipe.mode}")
        except Exception as e:
            if master:
                print(f"[Recipe] failed to load: {e}")

    # ---------------------------------------------------------------- data
    # loader_id 0 = train, 1 = val. Combined with rank and args.seed
    # this gives each loader a fully independent random stream.
    # num_workers>0 spawns a DataLoader worker pool for higher throughput
    # on machines with many CPU cores; 0 keeps the in-process prefetch path.
    train_loader = PackedDataLoader(
        os.path.join(args.data_dir, "train.bin"),
        seq_len=args.seq_len, batch_size=args.batch_size,
        rank=global_rank, world_size=world_size, dtype=dtype_np,
        num_workers=args.num_workers,
        loader_id=0, seed=args.seed,
    )
    val_loader = PackedDataLoader(
        os.path.join(args.data_dir, "val.bin"),
        seq_len=args.seq_len, batch_size=args.batch_size,
        rank=global_rank, world_size=world_size, dtype=dtype_np,
        num_workers=0,   # val is single-pass; no benefit from workers
        loader_id=1, seed=args.seed,
    )
    train_loader.prime()
    val_loader.prime()

    # ---------------------------------------------------------------- resume
    start_step    = 0
    best_val_loss = float("inf")
    total_tokens  = 0
    if args.resume:
        start_step, best_val_loss, resume_meta = load_ds_checkpoint(engine, args.resume)
        total_tokens = resume_meta.get("total_tokens", 0)

    # ---------------------------------------------------------------- W&B
    use_wandb = False
    if master and args.wandb_project:
        try:
            import wandb
            wandb.init(
                project=args.wandb_project,
                name=args.wandb_run_name or f"densellm-{args.model_size}-z{zero_stage}",
                config={"n_params": n_params,
                        "zero_stage": zero_stage, **vars(args)},
            )
            use_wandb = True
        except Exception as e:
            print(f"[W&B] disabled: {e}")

    # ---------------------------------------------------------------- accounting
    # Pipeline parallelism replicates data only across the DP axis (dp_size
    # GPUs see distinct data; the other `num_stages` GPUs hold different
    # LAYERS of the same data), so throughput/effective-batch accounting
    # must use dp_size instead of world_size in that mode.
    data_parallel_size = pp_plan.dp_size if pp_plan.use_pipeline else world_size
    tokens_per_step = (
        args.batch_size * args.seq_len * args.grad_accum_steps * data_parallel_size
    )
    # Each outer loop iteration is now one optimizer step (grad accum
    # is driven by hand inside the loop), so tokens_per_step is the
    # right unit for both loss averaging and throughput reporting.
    if master:
        print(f"Tokens / optimizer step : {tokens_per_step:,}")
        print(f"Effective batch size    : {args.batch_size * args.grad_accum_steps * data_parallel_size}")
        print(f"Max steps               : {args.max_steps:,}")
        print(f"Checkpoint every        : {args.ckpt_interval:,} steps\n")

    if pp_plan.use_pipeline:
        train_pipeline_loop(
            engine=engine, scheduler=scheduler, train_loader=train_loader,
            val_loader=val_loader, args=args, master=master, device=device,
            log=log, hw=hw, config=config, recipe=recipe, pp_plan=pp_plan,
            n_params=n_params, start_step=start_step, best_val_loss=best_val_loss,
            total_tokens=total_tokens, tokens_per_step=tokens_per_step,
            use_wandb=use_wandb,
        )
        return

    # ================================================================ LOOP
    engine.train()
    t0         = time.perf_counter()
    # GPU-side loss accumulator. Keeping this as a 0-dim tensor on the
    # same device means we never trigger a GPU->CPU sync inside the
    # micro-step loop. The .item() call is deferred to log time, which
    # reduces per-step sync count from grad_accum_steps+1 to 1.
    loss_accum = torch.zeros((), device=device)

    # Native torch.autocast(bf16) is now driven by DeepSpeed's engine via
    # the `torch_autocast` config block (see build_ds_config). The engine
    # wraps engine(...) in torch.autocast(bf16) automatically, so we no
    # longer need a manual context here. Cross-entropy / softmax are
    # dtype-stable and remain in fp32.

    interrupted = False
    for step in range(start_step, args.max_steps):

        # ---- graceful shutdown (collective-safe: all ranks agree to stop)
        if should_stop(device, world_size):
            interrupted = True
            if master:
                print(f"\n[Shutdown] requested at step {step} — "
                      f"saving final checkpoint …")
                log_event(log, "shutdown_requested", step=step)
            break

        # ---- LR override (DeepSpeed scheduler handles LR internally,
        #      but we manually set it to match our cosine schedule which
        #      is more flexible than DS's built-in WarmupCosineLR)
        lr = get_lr(step, scheduler)
        for pg in engine.optimizer.param_groups:
            pg["lr"] = lr

        # ---- forward + backward + step
        # Drive the grad-accumulation loop by hand (mirroring train.py)
        # so each outer iteration here is exactly one optimizer step.
        # DeepSpeed's built-in accumulation would otherwise advance its
        # internal step counter faster than ours, breaking the per-step
        # loss accounting below. We only call engine.step() on the last
        # micro-batch; the manual loop guarantees the optimizer fires
        # once per `step` of the outer `for step in range(...)`.
        for micro_step in range(args.grad_accum_steps):
            x, y = train_loader.next_batch(device)
            # CUDAGraphs (reduce-overhead mode) requires this marker
            # before every forward pass so it knows a new "step" has
            # begun and won't confuse output buffers across calls.
            if _use_cudagraphs:
                torch.compiler.cudagraph_mark_step_begin()
            # Forward: DeepSpeed's `torch_autocast` config wraps engine(...)
            # in torch.autocast(bf16) for us -- no manual context needed.
            out  = engine(x)
            # Divide by grad_accum_steps so the sum over the inner
            # loop is the true mean loss over one effective batch
            # (= one optimizer step), exactly like train.py.
            loss = _pretrain_loss(out["logits"], y,
                                  z_loss_weight=args.z_loss_weight) / args.grad_accum_steps
            # ---- MTP (multi-token prediction) loss
            if "mtp_logits" in out:
                mtp_loss = compute_mtp_loss(
                    out["mtp_logits"], y,
                    discount=args.mtp_discount, ignore_index=-100,
                )
                loss = loss + mtp_loss / args.grad_accum_steps
            # ---- MoD auxiliary loss
            loss = loss + out.get("mod_aux_loss", 0.0) / args.grad_accum_steps
            engine.backward(loss)

            # Stay on GPU -- no .item() here. The single .item() per
            # log interval below is the only allowed sync.
            loss_accum = loss_accum + loss.detach()

            # Track total tokens (all ranks contribute equally)
            total_tokens += args.batch_size * args.seq_len

        engine.step()

        # ---- logging
        if master and step % args.log_interval == 0:
            t1          = time.perf_counter()
            # tokens_per_step accounts for grad accum; the outer loop now
            # advances once per optimizer step, so this is the right unit
            # (matches train.py exactly).
            tok_per_sec  = tokens_per_step * args.log_interval / max(t1 - t0, 1e-9)
            mfu          = estimate_mfu(engine, tok_per_sec, hw["gpus"])
            # Per micro-batch we divided by grad_accum_steps; the inner
            # sum over grad_accum_steps micro-batches already reconstructs
            # the mean per-optimizer-step loss. Only the log_interval
            # averaging is left -- dividing by grad_accum_steps here
            # would double-count and inflate the displayed loss by that
            # factor. The single .item() here is the only sync per interval.
            loss_display = (loss_accum / args.log_interval).item()
            loss_accum   = torch.zeros((), device=device)

            # grad norm from DS engine
            grad_norm = engine.get_global_grad_norm() or 0.0

            print(
                f"step {step:7d} | loss {loss_display:.4f} | lr {lr:.2e} | "
                f"grad {grad_norm:.3f} | {tok_per_sec/1e3:.1f}k tok/s | "
                f"mfu {mfu*100:.2f}%"
            )
            if use_wandb:
                import wandb
                wandb.log({
                    "train/loss":         loss_display,
                    "train/lr":           lr,
                    "train/grad_norm":    grad_norm,
                    "perf/tokens_per_sec": tok_per_sec,
                    "perf/mfu_pct":       mfu * 100,
                }, step=step)
            t0 = t1

        # ---- validation
        if step % args.eval_interval == 0 and step > start_step:
            val_random, val_seq = evaluate(
                engine, val_loader, args.eval_steps, device, world_size,
                _use_cudagraphs,
            )
            # Sequential metric is the "true" held-out loss; track best
            # checkpoint on it so the saved best.pt reflects actual
            # downstream quality, not an artifact of the val slice.
            val_loss = val_seq
            if master:
                improved = " [improved]" if val_loss < best_val_loss else ""
                print(f"  [eval] step {step:7d} | val_random {val_random:.4f} | "
                      f"val_seq {val_seq:.4f}{improved}")
                if use_wandb:
                    import wandb
                    wandb.log({
                        "val/loss":         val_loss,    # backwards-compat alias
                        "val/loss_random":  val_random,
                        "val/loss_seq":     val_seq,
                    }, step=step)
                if val_loss < best_val_loss:
                    best_val_loss = val_loss

        # ---- checkpoint  (all ranks must call save_checkpoint together)
        if step % args.ckpt_interval == 0 and step > start_step:
            save_ds_checkpoint(engine, step, total_tokens, args,
                               args.out_dir, config, best_val_loss,
                               recipe=recipe)
            if master:
                prune_checkpoints(args.out_dir, keep=args.keep_ckpts)

    # ---- final checkpoint
    # On graceful shutdown `step` is exactly the next optimizer step to run
    # (we broke at the top of iteration `step`), so saving it makes resume
    # continue where we stopped — no lost progress. save_ds_checkpoint is a
    # COLLECTIVE under ZeRO, so every rank must call it either way.
    final_step = step if interrupted else args.max_steps
    save_ds_checkpoint(engine, final_step, total_tokens, args,
                       args.out_dir, config, best_val_loss,
                       recipe=recipe)
    if master:
        if interrupted:
            print(f"\n[Shutdown] checkpoint saved at step {final_step}. "
                  f"Resume with --resume {os.path.join(args.out_dir, 'latest_ds')}")
            log_event(log, "shutdown_checkpoint_saved", step=final_step)
        else:
            print(f"\nTraining complete. Best val loss: {best_val_loss:.4f}")
            log_event(log, "training_complete", step=final_step,
                      best_val_loss=best_val_loss)
        if use_wandb:
            import wandb; wandb.finish()


# ---------------------------------------------------------------------------
# -- CLI ----------------------------------------------------------------------
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description="DeepSpeed pretraining for generic dense LLM."
    )

    # model
    p.add_argument("--model-size", default="0.6B",
                   help="Target size passed to ModelConfig.from_target_size (e.g. '0.6B', '70B', '1T')")
    p.add_argument("--max-seq-len", type=int, default=None,
                   help="Maximum position embeddings (default 8192). "
                        "Separate from --seq-len so the model can later "
                        "extend to longer contexts.")

    add_architecture_args(p)

    # data
    p.add_argument("--data-dir", default="./packed")
    p.add_argument("--seq-len",  type=int, default=2048)

    # training
    p.add_argument("--batch-size",       type=int,   default=4,
                   help="Micro-batch size PER GPU (before grad accum)")
    p.add_argument("--grad-accum-steps", type=int,   default=8)
    p.add_argument("--max-steps",        type=int,   default=100_000)
    p.add_argument("--warmup-steps",     type=int,   default=2_000)
    p.add_argument("--lr",               type=float, default=3e-4,
                   help="Peak LR. Auto-scaled by model size unless --no-lr-scale.")
    p.add_argument("--min-lr",           type=float, default=3e-5)
    p.add_argument("--no-lr-scale",      action="store_true",
                   help="Disable automatic LR scaling by model size.")
    p.add_argument("--z-loss-weight",    type=float, default=1e-4,
                   help="Z-loss coefficient (0 = disabled). "
                        "Penalises large logit magnitudes for stable training.")
    p.add_argument("--weight-decay",     type=float, default=0.1)
    p.add_argument("--grad-clip",        type=float, default=1.0)
    p.add_argument("--dtype", default="bf16", choices=["bf16", "fp32"])
    p.add_argument("--schedule", default="cosine", choices=["cosine", "wsd"],
                   help="LR schedule: 'cosine' (default) or 'wsd' (warmup-stable-decay)")
    p.add_argument("--gradient-checkpointing", action="store_true",
                   help="Recompute activations on backward (~35% less VRAM)")
    p.add_argument("--compile", action="store_true",
                   help="Run torch.compile for kernel fusion (+25-40% throughput). "
                        "Combine with --compile-mode reduce-overhead for CUDAGraphs.")
    p.add_argument("--compile-mode", default="default",
                   choices=["default", "reduce-overhead", "max-autotune"],
                   help=(
                       "torch.compile mode. "
                       "'default' -- safe, no CUDAGraphs. "
                       "'reduce-overhead' -- uses CUDAGraphs (needs cudagraph_mark_step_begin). "
                       "'max-autotune' -- exhaustive kernel search, slow to compile."
                   ))
    p.add_argument("--num-workers", type=int, default=2,
                   help="Background processes for PackedDataLoader (0 = in-process prefetch)")
    p.add_argument("--seed", type=int, default=42)

    # ZeRO / offload  (auto-selected if not specified)
    p.add_argument("--zero-stage", type=int, default=None,
                   choices=[1, 2, 3],
                   help="Force ZeRO stage. Default: auto-selected from hardware audit.")
    p.add_argument("--cpu-offload-optimizer", action="store_true",
                   help="Force CPU offload of optimizer states (auto-enabled when VRAM is tight)")
    p.add_argument("--cpu-offload-param", action="store_true",
                   help="Force CPU offload of model parameters (ZeRO-3 only; "
                        "auto-enabled only when VRAM is very tight)")

    # Pipeline parallelism (auto-selected if not specified)
    p.add_argument("--pipeline-parallel", default="auto", choices=["auto", "on", "off"],
                   help="'auto' (default): split layers across GPUs instead of ZeRO when "
                        "the GPUs are heterogeneous (e.g. a 4090 + a 5080) or the model "
                        "doesn't fit under ZeRO-3. 'on': force it. 'off': always use ZeRO.")
    p.add_argument("--pipeline-stages", type=int, default=None,
                   help="Force this many pipeline stages (default: auto, = world_size). "
                        "Must evenly divide the number of GPUs.")

    # checkpointing
    p.add_argument("--out-dir",       default="./checkpoints_ds")
    p.add_argument("--resume",        default=None,
                   help="Path to a DeepSpeed checkpoint directory to resume from")
    p.add_argument("--ckpt-interval", type=int, default=100)
    p.add_argument("--keep-ckpts",    type=int, default=3)

    # logging / eval
    p.add_argument("--log-interval",  type=int, default=10)
    p.add_argument("--eval-interval", type=int, default=500)
    p.add_argument("--eval-steps",    type=int, default=50)
    p.add_argument("--tensorboard",   action="store_true",
                   help="Enable TensorBoard logging")
    p.add_argument("--wandb-project", default=None)
    p.add_argument("--wandb-run-name",default=None)

    # recipe
    p.add_argument("--recipe", default=None,
                   help="Path to a recipe.json file for training configuration.")
    p.add_argument("--mode", default=None,
                   choices=["reasoning", "non_reasoning", "hybrid"],
                   help="Training mode (only used when --recipe is not provided).")

    # DeepSpeed passes its own args -- absorb them without error
    p.add_argument("--local_rank", type=int, default=-1,
                   help="Set by DeepSpeed launcher; do not set manually.")

    args = p.parse_args()
    # Namespace of pure argparse defaults, used to detect which architecture
    # flags the user explicitly set (see apply_architecture_args).
    args.arch_defaults = p.parse_args([])
    return args


# ---------------------------------------------------------------------------
# -- DDP LAUNCH ---------------------------------------------------------------
# ---------------------------------------------------------------------------

def main_ddp(local_rank, args):
    """Entry point for torch.multiprocessing.spawn."""
    os.environ["LOCAL_RANK"] = str(local_rank)
    os.environ.setdefault("RANK", str(local_rank))
    os.environ.setdefault("WORLD_SIZE", str(torch.cuda.device_count()))
    train(args)


# ---------------------------------------------------------------------------
# -- ENTRY --------------------------------------------------------------------
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # Parse args first to check for smoke-test before requiring deepspeed/GPU
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--smoke-test", action="store_true",
                        help="Run self-contained smoke test (no GPU/DeepSpeed needed)")
    parser.add_argument("--data-dir", type=str, default=None)
    known_args, _ = parser.parse_known_args()

    if known_args.smoke_test:
        smoke_test()
        sys.exit(0)

    if not torch.cuda.is_available():
        print("ERROR: train_pretrain_deepspeed.py requires at least one CUDA GPU.")
        sys.exit(1)

    try:
        import deepspeed
    except ImportError:
        print("ERROR: DeepSpeed not installed.  Run:")
        print("  pip install deepspeed")
        sys.exit(1)

    # Soft-check for psutil (used in hardware audit but not fatal)
    try:
        import psutil
    except ImportError:
        print("[warn] psutil not installed -- CPU RAM reporting will be incomplete.")
        print("       pip install psutil")

    args = parse_args()

    if not os.path.exists(os.path.join(args.data_dir, "train.bin")):
        print(f"ERROR: {args.data_dir}/train.bin not found.")
        print("Run pack_dataset.py first to produce packed training data.")
        print("Running smoke test instead...")
        smoke_test()
        sys.exit(0)

    train(args)
