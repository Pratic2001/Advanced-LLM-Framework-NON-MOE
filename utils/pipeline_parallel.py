#!/usr/bin/env python3
"""
utils/pipeline_parallel.py

Automatic pipeline-parallelism planning and model construction, shared by
all `train_*_deepspeed.py` scripts.

Why this exists
----------------
ZeRO (stage 1/2/3) is a *data-parallel* strategy: every GPU holds a shard
of the SAME set of layers, so it implicitly assumes every GPU has roughly
the same amount of usable VRAM. That assumption breaks down on a
heterogeneous box -- e.g. one RTX 4090 (24 GB) + one RTX 5080 (16 GB) --
because ZeRO sizes its shards for the *smallest* GPU, leaving the 4090's
extra 8 GB unused, or because a model that doesn't fit on the 5080 at all
can't be ZeRO-sharded onto it either.

Pipeline parallelism (DeepSpeed's `PipelineModule`) instead splits the
model's LAYERS across GPUs, so each GPU only ever materialises the
layers assigned to it. That means layer assignment can be made
proportional to each GPU's VRAM -- the 4090 gets more decoder layers
than the 5080 -- which is exactly the "auto-assign model layers without
hassle" behaviour requested for mixed-GPU boxes.

This module provides:
  - `decide_parallelism_strategy()`  -- picks data-parallel (ZeRO) vs.
     pipeline-parallel based on a hardware audit (see `utils.gpu_utils`/
     `audit_hardware()` in each script), model size, and batch/dataset
     shape, exactly like `select_zero_stage_and_offload()` already does
     for ZeRO stage selection.
  - `build_causal_lm_pipeline()`     -- converts a `model.TransformerForCausalLM`
     (dense architecture only -- see `is_pipeline_eligible`) into a
     DeepSpeed `PipelineModule` whose stage boundaries are weighted by
     each GPU's VRAM.
  - `pipeline_lm_loss` / `make_pipeline_data_iter` -- the loss function and
     micro-batch iterator adapter `PipelineModule.train_batch()` expects.

Scope / limitations
--------------------
Only the plain decoder-only transformer path is representable as a
strict `layer_1 -> layer_2 -> ... -> layer_N` pipeline without deeper
surgery:

  - `config.arch_type == "dense"`      (no Jamba/Mamba hybrid -- SSM state
                                         threading breaks the pipeline's
                                         "one tensor in, one tensor out"
                                         contract)
  - `config.mod_alpha == 0.0`          (no Mixture-of-Depth routing)
  - `config.sliding_window_size == 0`  (sliding-window layers need an
                                         explicit mask tensor threaded
                                         through every stage)
  - `config.num_mtp_heads == 0`        (extra MTP heads would need their
                                         own pipeline stage + loss wiring)

`is_pipeline_eligible()` checks these and returns a human-readable reason
when they fail, so callers can log *why* pipeline parallelism was skipped
and fall back to the existing ZeRO path.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterator, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# -- ELIGIBILITY ---------------------------------------------------------------
# ---------------------------------------------------------------------------

def is_pipeline_eligible(config) -> Tuple[bool, str]:
    """Return (eligible, reason). `reason` explains a negative result."""
    if getattr(config, "arch_type", "dense") != "dense":
        return False, f"arch_type={config.arch_type!r} (only 'dense' supports pipelining)"
    if getattr(config, "mod_alpha", 0.0) > 0.0:
        return False, "Mixture-of-Depth routing (mod_alpha > 0) isn't representable as a linear pipeline"
    if getattr(config, "sliding_window_size", 0) > 0:
        return False, "sliding-window attention needs an explicit mask threaded through every stage"
    if getattr(config, "num_mtp_heads", 0) > 0:
        return False, "multi-token-prediction heads aren't wired into the pipeline's loss stage"
    return True, ""


def is_heterogeneous_cluster(gpu_info: List[dict], tolerance: float = 0.15) -> bool:
    """
    True if the GPUs differ in VRAM by more than `tolerance` (fractional),
    or aren't all the same model name. Used to decide whether ZeRO's
    equal-shard assumption is a poor fit for this box.
    """
    if len(gpu_info) < 2:
        return False
    names = {g["name"] for g in gpu_info}
    vrams = [g["vram_gb"] for g in gpu_info]
    vram_spread = (max(vrams) - min(vrams)) / max(min(vrams), 1e-6)
    return len(names) > 1 or vram_spread > tolerance


# ---------------------------------------------------------------------------
# -- STRATEGY DECISION ---------------------------------------------------------
# ---------------------------------------------------------------------------

@dataclass
class ParallelismPlan:
    use_pipeline:  bool
    num_stages:    int               # pipeline depth (1 = pure data-parallel)
    dp_size:       int                # data-parallel replicas = world_size // num_stages
    gpu_vram_gb:   List[float] = field(default_factory=list)   # per-stage VRAM, len == num_stages
    reasons:       List[str] = field(default_factory=list)

    def log(self, master: bool = True) -> None:
        if not master:
            return
        tag = "PIPELINE+DP" if self.use_pipeline else "DATA-PARALLEL (ZeRO)"
        print(f"[AutoParallel] Strategy: {tag}  "
              f"(pipeline_stages={self.num_stages}, dp_replicas={self.dp_size})")
        for r in self.reasons:
            print(f"[AutoParallel]   - {r}")


def decide_parallelism_strategy(
    gpu_info: List[dict],
    n_params: int,
    world_size: int,
    grad_accum_steps: int,
    config,
    force_mode: str = "auto",      # "auto" | "on" | "off"
    force_num_stages: Optional[int] = None,
    vram_imbalance_tolerance: float = 0.15,
) -> ParallelismPlan:
    """
    Decide whether to run pure ZeRO data-parallelism or hybrid
    pipeline-parallel + ZeRO, and how many pipeline stages to use.

    Mirrors `select_zero_stage_and_offload()`'s style: pure hardware/model
    math, with `force_mode`/`force_num_stages` as an escape hatch.
    """
    reasons: List[str] = []

    if world_size < 2:
        return ParallelismPlan(False, 1, world_size,
                                reasons=["only 1 GPU visible -- pipeline parallelism needs >= 2"])

    eligible, why_not = is_pipeline_eligible(config)
    if force_mode == "off":
        return ParallelismPlan(False, 1, world_size,
                                reasons=["--pipeline-parallel off (forced)"])
    if not eligible:
        if force_mode == "on":
            raise ValueError(
                f"--pipeline-parallel on was forced, but this model/config isn't "
                f"pipeline-eligible: {why_not}. Use --pipeline-parallel off/auto, or "
                f"disable the conflicting architecture option."
            )
        return ParallelismPlan(False, 1, world_size,
                                reasons=[f"pipeline parallelism skipped: {why_not}"])

    heterogeneous = is_heterogeneous_cluster(gpu_info, tolerance=vram_imbalance_tolerance)

    # Does the model fit on the smallest GPU even at ZeRO-3 (params only,
    # sharded, 15% safety margin)? If not, pipelining is a necessity, not
    # just an optimization -- there is no ZeRO config that would work.
    min_vram = min(g["vram_gb"] for g in gpu_info) * 0.85
    zero3_gb = n_params * 2 / 1024 ** 3 / world_size
    must_pipeline = min_vram < zero3_gb

    if force_mode == "on":
        num_stages = force_num_stages or world_size
        reasons.append("--pipeline-parallel on (forced)")
    elif must_pipeline:
        num_stages = force_num_stages or world_size
        reasons.append(
            f"model doesn't fit even under ZeRO-3 on the smallest GPU "
            f"({zero3_gb:.1f} GB needed/GPU vs {min_vram:.1f} GB available) "
            f"-- pipelining layers across all {num_stages} GPUs instead"
        )
    elif heterogeneous:
        # Only worth the pipeline bubble if there are enough micro-batches
        # per optimizer step to keep the pipeline full (rule of thumb:
        # >= 2x stages, otherwise the ramp-up/down bubble dominates).
        candidate_stages = force_num_stages or world_size
        if grad_accum_steps >= 2 * candidate_stages:
            num_stages = candidate_stages
            vrams = [g["vram_gb"] for g in gpu_info]
            reasons.append(
                f"heterogeneous GPUs detected ({', '.join(sorted({g['name'] for g in gpu_info}))}; "
                f"VRAM {min(vrams):.0f}-{max(vrams):.0f} GB) -- ZeRO would shard equally and "
                f"waste the larger GPU's extra VRAM; pipelining lets each GPU hold a "
                f"VRAM-proportional share of layers instead"
            )
        else:
            return ParallelismPlan(False, 1, world_size, reasons=[
                f"heterogeneous GPUs detected but grad_accum_steps={grad_accum_steps} is too "
                f"small to amortize the pipeline bubble (need >= {2 * candidate_stages} for "
                f"{candidate_stages} stages) -- staying on ZeRO data-parallelism"
            ])
    else:
        return ParallelismPlan(False, 1, world_size, reasons=[
            "GPUs are homogeneous and the model fits comfortably -- ZeRO data-parallelism "
            "is simpler and has no pipeline bubble overhead"
        ])

    if world_size % num_stages != 0:
        # Fall back to the largest stage count that evenly divides world_size.
        for cand in range(min(num_stages, world_size), 0, -1):
            if world_size % cand == 0:
                num_stages = cand
                break
        reasons.append(f"adjusted to {num_stages} stages so it evenly divides world_size={world_size}")

    dp_size = world_size // num_stages
    # Use each GPU's VRAM as the per-stage budget (assumes 1 GPU/stage,
    # i.e. dp_size pipelines running side by side with identical hardware
    # layout -- true for the common "N heterogeneous GPUs, no DP" case).
    gpu_vram_gb = [g["vram_gb"] for g in gpu_info[:num_stages]]
    plan = ParallelismPlan(True, num_stages, dp_size, gpu_vram_gb, reasons)
    return plan


# ---------------------------------------------------------------------------
# -- VRAM-WEIGHTED LAYER PARTITIONING ------------------------------------------
# ---------------------------------------------------------------------------

def partition_weighted(weights: List[float], target_fractions: List[float]) -> List[int]:
    """
    Split `len(weights)` sequential items into `len(target_fractions)`
    contiguous groups whose cumulative weight tracks `target_fractions`
    as closely as possible (items can't be reordered -- pipeline stages
    must stay in forward-pass order).

    Returns partition boundaries `parts` (length len(target_fractions)+1)
    such that stage `s` owns items `weights[parts[s]:parts[s+1]]`.
    """
    n = len(weights)
    num_parts = len(target_fractions)
    total = sum(weights) or 1.0
    norm_fracs = [f / sum(target_fractions) for f in target_fractions]
    cum_targets = []
    acc = 0.0
    for f in norm_fracs:
        acc += f
        cum_targets.append(acc * total)

    parts = [0]
    cum = 0.0
    idx = 0
    for stage in range(num_parts - 1):
        boundary = cum_targets[stage]
        # Advance while adding the next item keeps us closer to the
        # target boundary than stopping now would.
        while idx < n and (cum + weights[idx]) <= boundary:
            cum += weights[idx]
            idx += 1
        # Guarantee every stage gets >= 1 layer and enough remain for
        # the rest of the stages.
        remaining_stages = num_parts - stage - 1
        if idx <= parts[-1]:
            idx = parts[-1] + 1
        if n - idx < remaining_stages:
            idx = n - remaining_stages
        parts.append(idx)
    parts.append(n)
    return parts


# ---------------------------------------------------------------------------
# -- PIPELINE MODULE CONSTRUCTION ----------------------------------------------
# ---------------------------------------------------------------------------

class _EmbedOrHeadPipe(nn.Module):
    """
    Shared embedding/LM-head module, used as a DeepSpeed `TiedLayerSpec`
    when `config.tie_word_embeddings` is True so both ends of the pipeline
    reference the same weight tensor (gradients are all-reduced between
    the two stages by DeepSpeed's tied-layer machinery).

    Dispatches on input dtype: integer token ids -> embedding lookup
    (first stage); float hidden states -> logits projection (last stage).
    This is the same trick used by Megatron-DeepSpeed's GPT pipeline
    example for tied embeddings.
    """

    def __init__(self, config):
        super().__init__()
        self.word_embeddings = nn.Embedding(config.vocab_size, config.hidden_size, padding_idx=0)
        self.embed_scale = 1.0 / math.sqrt(config.hidden_size) if config.scale_emb else 1.0

    def forward(self, x):
        if torch.is_floating_point(x):
            return F.linear(x, self.word_embeddings.weight)
        return self.word_embeddings(x) * self.embed_scale


class _EmbedPipe(nn.Module):
    """Untied embedding stage (first pipeline stage)."""

    def __init__(self, config):
        super().__init__()
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, padding_idx=0)
        self.embed_scale = 1.0 / math.sqrt(config.hidden_size) if config.scale_emb else 1.0

    def forward(self, input_ids):
        return self.embed_tokens(input_ids) * self.embed_scale


class _DecoderLayerPipe(nn.Module):
    """
    One decoder layer as a pipeline stage. Position ids and the rotary
    embedding are recomputed locally from `hidden_states.shape` (training
    only -- no KV-cache, full sequence every call) so the only activation
    threaded between stages is the hidden-state tensor itself.
    """

    def __init__(self, config, layer_index: int, gradient_checkpointing: bool = False):
        super().__init__()
        from model import DecoderLayer, ParallelDecoderLayer, RotaryEmbedding

        layer_cls = ParallelDecoderLayer if config.layer_type == "parallel" else DecoderLayer
        self.layer = layer_cls(config, sliding_window_size=0)
        self.rotary_emb = RotaryEmbedding(
            head_dim=config.head_dim, theta=config.rope_theta, rope_scaling=config.rope_scaling,
        )
        self.gradient_checkpointing = gradient_checkpointing

    def _forward_impl(self, hidden_states):
        seq_len = hidden_states.size(1)
        position_ids = torch.arange(seq_len, device=hidden_states.device).unsqueeze(0).expand(
            hidden_states.size(0), -1
        )
        out, _ = self.layer(
            hidden_states, attention_mask=None, past_key_value=None,
            use_cache=False, position_ids=position_ids, rotary_emb=self.rotary_emb,
        )
        return out

    def forward(self, hidden_states):
        if self.gradient_checkpointing and self.training:
            return torch.utils.checkpoint.checkpoint(self._forward_impl, hidden_states, use_reentrant=False)
        return self._forward_impl(hidden_states)


class _FinalNormPipe(nn.Module):
    """Final RMSNorm/LayerNorm stage, run just before the (possibly tied) LM head."""

    def __init__(self, config):
        super().__init__()
        from model import _build_norm

        self.norm = _build_norm(config.hidden_size, config.norm_type, config.rms_norm_eps)

    def forward(self, hidden_states):
        return self.norm(hidden_states)


class _LMHeadPipe(nn.Module):
    """Untied LM head stage (last pipeline stage)."""

    def __init__(self, config):
        super().__init__()
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    def forward(self, hidden_states):
        return self.lm_head(hidden_states)


def pipeline_lm_loss(logits: torch.Tensor, labels: torch.Tensor, z_loss_weight: float = 1e-4) -> torch.Tensor:
    """Loss function passed to `PipelineModule(loss_fn=...)`. Mirrors `_pretrain_loss`."""
    ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1), ignore_index=-100)
    if z_loss_weight > 0:
        return ce + z_loss_weight * logits.float().square().mean()
    return ce


def build_causal_lm_pipeline(
    config,
    num_stages: int,
    gpu_vram_gb: List[float],
    gradient_checkpointing: bool = False,
    activation_checkpoint_interval: int = 0,
    z_loss_weight: float = 1e-4,
    loss_fn=None,
):
    """
    Build a DeepSpeed `PipelineModule` for `config` (dense architecture
    only -- call `is_pipeline_eligible(config)` first), with stage
    boundaries weighted by `gpu_vram_gb` (one entry per stage) so a
    larger GPU is assigned proportionally more decoder layers.

    `loss_fn(logits, labels)` defaults to `pipeline_lm_loss` (plain
    cross-entropy + z-loss, i.e. pretraining). Pass a custom callable
    (e.g. a masked cross-entropy for SFT) to override it -- `labels` is
    whatever the data iterator's second tuple element is, so it can be a
    tuple itself (e.g. `(targets, loss_mask)`) if the custom loss needs
    more than one label tensor.
    """
    import deepspeed.runtime.pipe.module as ds_pipe_module
    from deepspeed.runtime import utils as ds_utils
    from deepspeed.runtime.pipe.module import LayerSpec, PipelineModule, TiedLayerSpec

    tie = bool(getattr(config, "tie_word_embeddings", True))

    layer_specs: List = []
    if tie:
        layer_specs.append(
            TiedLayerSpec("embed", _EmbedOrHeadPipe, config, tied_weight_attr="word_embeddings.weight")
        )
    else:
        layer_specs.append(LayerSpec(_EmbedPipe, config))

    for i in range(config.num_hidden_layers):
        layer_specs.append(LayerSpec(_DecoderLayerPipe, config, i, gradient_checkpointing))

    layer_specs.append(LayerSpec(_FinalNormPipe, config))

    if tie:
        layer_specs.append(
            TiedLayerSpec("embed", _EmbedOrHeadPipe, config, tied_weight_attr="word_embeddings.weight")
        )
    else:
        layer_specs.append(LayerSpec(_LMHeadPipe, config))

    if loss_fn is None:
        def loss_fn(logits, labels):
            return pipeline_lm_loss(logits, labels, z_loss_weight=z_loss_weight)

    if len(gpu_vram_gb) != num_stages:
        # Fall back to uniform weighting if we weren't given one VRAM
        # figure per stage (e.g. a forced stage count on a homogeneous box).
        gpu_vram_gb = [1.0] * num_stages

    class _VRAMBalancedPipelineModule(PipelineModule):
        """PipelineModule with a 'vram' partition method weighted by `gpu_vram_gb`."""

        def _partition_layers(self, method="parameters"):
            if method != "vram":
                return super()._partition_layers(method=method)
            try:
                weights = self._count_layer_params()
            except AttributeError:
                weights = [1.0] * len(self._layer_specs)
            target_fractions = [v / sum(gpu_vram_gb) for v in gpu_vram_gb]
            self.parts = partition_weighted(weights, target_fractions)
            stage_id = self._topo.get_coord(self.global_rank).pipe
            if self.global_rank == 0:
                print(f"[AutoParallel] VRAM-weighted partition across {num_stages} stage(s) "
                      f"(VRAM ratio {[round(v, 1) for v in gpu_vram_gb]}):")
                for s in range(self.num_stages):
                    print(f"    stage {s}: layers {self.parts[s]}-{self.parts[s + 1] - 1} "
                          f"({self.parts[s + 1] - self.parts[s]} layers, "
                          f"{sum(weights[self.parts[s]:self.parts[s + 1]]) / 1e6:.1f}M params)")
            self._set_bounds(start=self.parts[stage_id], stop=self.parts[stage_id + 1])

    return _VRAMBalancedPipelineModule(
        layers=layer_specs,
        num_stages=num_stages,
        loss_fn=loss_fn,
        partition_method="vram",
        activation_checkpoint_interval=0,  # handled per-layer above (gradient_checkpointing flag)
    )


def make_pipeline_data_iter(loader, device, fetch_fn=None) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
    """
    Wrap a data loader into the infinite `(inputs, labels)` iterator
    `PipelineEngine.train_batch(data_iter=...)` expects -- it pulls exactly
    `gradient_accumulation_steps` micro-batches per call.

    By default calls `loader.next_batch(device) -> (x, y)` (pretrain's
    `PackedDataLoader` contract). Pass `fetch_fn(loader, device) -> (x, labels)`
    for loaders with a different `.get_batch(...)` signature or that need
    extra label tensors (e.g. SFT's loss mask) packed into `labels`.
    """
    fetch_fn = fetch_fn or (lambda ldr, dev: ldr.next_batch(dev))
    while True:
        yield fetch_fn(loader, device)
