#!/usr/bin/env python3
"""
tests/test_end_to_end.py

End-to-end integration tests for the Advanced LLM Framework.
Tests the full training pipeline at small scale:
  1. Model creation and validation
  2. Checkpoint save/load roundtrip
  3. Inference on loaded checkpoint

Run: pytest tests/test_end_to_end.py -v
"""

import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer

from model import ModelConfig, TransformerForCausalLM, count_parameters
from atomic_io import atomic_torch_save, load_torch_checkpoint, atomic_write_json
from optim.build_optimizer import build_optimizer
from recipe import TrainingRecipe
from utils.gpu_utils import get_gpu_peak_tflops, estimate_mfu


# ============================================================================
# Fixtures
# ============================================================================


@pytest.fixture
def tiny_config():
    """Minimal model config for testing."""
    cfg = ModelConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=64,
    )
    return cfg


@pytest.fixture
def tiny_model(tiny_config):
    """Tiny model for testing."""
    torch.manual_seed(42)
    model = TransformerForCausalLM(tiny_config)
    return model


@pytest.fixture
def tmp_checkpoint_dir():
    """Temporary directory for checkpoints."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield tmpdir


# ============================================================================
# Tests: Model Configuration Validation
# ============================================================================


class TestModelConfigValidation:
    """Test ModelConfig validation logic."""

    def test_valid_config_no_error(self):
        """Valid config should initialize without error."""
        cfg = ModelConfig(
            vocab_size=1000,
            hidden_size=256,
            intermediate_size=512,
            num_hidden_layers=4,
            num_attention_heads=8,
            num_key_value_heads=2,
            head_dim=32,
        )
        assert cfg.vocab_size == 1000
        assert cfg.num_key_value_groups == 4

    def test_gqa_divisibility_constraint(self):
        """GQA requires num_attention_heads divisible by num_key_value_heads."""
        with pytest.raises(ValueError, match="divisible by"):
            ModelConfig(
                vocab_size=1000,
                hidden_size=256,
                intermediate_size=512,
                num_hidden_layers=4,
                num_attention_heads=7,  # NOT divisible by 2
                num_key_value_heads=2,
                head_dim=32,
            )

    def test_hidden_size_divisibility_constraint(self):
        """hidden_size must be divisible by num_attention_heads."""
        with pytest.raises(ValueError, match="divisible by num_attention_heads"):
            ModelConfig(
                vocab_size=1000,
                hidden_size=255,  # NOT divisible by 8
                intermediate_size=512,
                num_hidden_layers=4,
                num_attention_heads=8,
                num_key_value_heads=2,
                head_dim=32,
            )

    def test_negative_num_layers_constraint(self):
        """num_hidden_layers must be positive."""
        with pytest.raises(ValueError, match="must be > 0"):
            ModelConfig(
                vocab_size=1000,
                hidden_size=256,
                intermediate_size=512,
                num_hidden_layers=-1,  # Invalid
                num_attention_heads=8,
                num_key_value_heads=2,
                head_dim=32,
            )

    def test_invalid_norm_type(self):
        """norm_type must be valid."""
        with pytest.raises(ValueError, match="norm_type must be"):
            ModelConfig(
                vocab_size=1000,
                hidden_size=256,
                intermediate_size=512,
                num_hidden_layers=4,
                num_attention_heads=8,
                num_key_value_heads=2,
                head_dim=32,
                norm_type="invalid",  # Invalid
            )

    def test_invalid_mlp_type(self):
        """mlp_type must be valid."""
        with pytest.raises(ValueError, match="mlp_type must be"):
            ModelConfig(
                vocab_size=1000,
                hidden_size=256,
                intermediate_size=512,
                num_hidden_layers=4,
                num_attention_heads=8,
                num_key_value_heads=2,
                head_dim=32,
                mlp_type="invalid",  # Invalid
            )

    def test_invalid_attn_type(self):
        """attn_type must be valid."""
        with pytest.raises(ValueError, match="attn_type must be"):
            ModelConfig(
                vocab_size=1000,
                hidden_size=256,
                intermediate_size=512,
                num_hidden_layers=4,
                num_attention_heads=8,
                num_key_value_heads=2,
                head_dim=32,
                attn_type="invalid",  # Invalid
            )


# ============================================================================
# Tests: Model Forward Pass
# ============================================================================


class TestModelForward:
    """Test model forward pass."""

    def test_forward_logits_shape(self, tiny_model, tiny_config):
        """Forward pass should produce correct logit shape."""
        tiny_model.eval()
        with torch.no_grad():
            x = torch.randint(0, tiny_config.vocab_size, (2, 16))
            out = tiny_model(x)
        
        assert "logits" in out
        assert out["logits"].shape == (2, 16, tiny_config.vocab_size)

    def test_forward_with_labels_loss(self, tiny_model, tiny_config):
        """Forward pass with labels should produce finite loss."""
        tiny_model.train()
        x = torch.randint(0, tiny_config.vocab_size, (2, 16))
        labels = torch.randint(0, tiny_config.vocab_size, (2, 16))
        
        out = tiny_model(x, labels=labels)
        assert "loss" in out
        assert torch.isfinite(out["loss"])
        assert out["loss"].requires_grad

    def test_backward_pass(self, tiny_model, tiny_config):
        """Backward pass should update gradients."""
        tiny_model.train()
        x = torch.randint(0, tiny_config.vocab_size, (2, 16))
        labels = torch.randint(0, tiny_config.vocab_size, (2, 16))
        
        out = tiny_model(x, labels=labels)
        loss = out["loss"]
        
        # Check gradients exist before backward
        for name, param in tiny_model.named_parameters():
            if param.requires_grad:
                assert param.grad is None or param.grad.sum() == 0
        
        # Run backward
        loss.backward()
        
        # Check gradients updated
        has_grad = False
        for name, param in tiny_model.named_parameters():
            if param.requires_grad and param.grad is not None:
                if param.grad.abs().sum() > 0:
                    has_grad = True
                    break
        assert has_grad, "No gradients computed"


# ============================================================================
# Tests: Checkpoint Save/Load Roundtrip
# ============================================================================


class TestCheckpointSaveLoad:
    """Test checkpoint save and load functionality."""

    def test_save_and_load_checkpoint(self, tiny_model, tiny_config, tmp_checkpoint_dir):
        """Save and load checkpoint should preserve model state."""
        # Save checkpoint
        checkpoint = {
            "model_state": tiny_model.state_dict(),
            "config": tiny_config.__dict__,
            "step": 100,
        }
        checkpoint_path = os.path.join(tmp_checkpoint_dir, "model.pt")
        atomic_torch_save(checkpoint, checkpoint_path)
        
        # Verify file exists
        assert os.path.exists(checkpoint_path)
        assert os.path.getsize(checkpoint_path) > 0

        # Load checkpoint
        loaded_ckpt = load_torch_checkpoint(checkpoint_path)
        
        # Verify structure
        assert "model_state" in loaded_ckpt
        assert "config" in loaded_ckpt
        assert loaded_ckpt["step"] == 100

    def test_load_checkpoint_into_model(self, tiny_model, tiny_config, tmp_checkpoint_dir):
        """Load checkpoint into a fresh model should match original."""
        # Original forward pass
        tiny_model.eval()
        with torch.no_grad():
            x = torch.randint(0, tiny_config.vocab_size, (1, 8))
            orig_out = tiny_model(x)["logits"]

        # Save checkpoint
        checkpoint = {
            "model_state": tiny_model.state_dict(),
            "config": tiny_config.__dict__,
        }
        checkpoint_path = os.path.join(tmp_checkpoint_dir, "model.pt")
        atomic_torch_save(checkpoint, checkpoint_path)

        # Create fresh model and load
        fresh_model = TransformerForCausalLM(tiny_config)
        loaded_ckpt = load_torch_checkpoint(checkpoint_path)
        fresh_model.load_state_dict(loaded_ckpt["model_state"])
        fresh_model.eval()

        # Compare outputs
        with torch.no_grad():
            fresh_out = fresh_model(x)["logits"]
        
        assert torch.allclose(orig_out, fresh_out, atol=1e-5)

    def test_save_config_json(self, tiny_config, tmp_checkpoint_dir):
        """Config should save/load as JSON."""
        config_path = os.path.join(tmp_checkpoint_dir, "config.json")
        atomic_write_json(tiny_config.__dict__, config_path)
        
        # Load and verify
        with open(config_path, "r") as f:
            loaded_config = json.load(f)
        
        assert loaded_config["vocab_size"] == tiny_config.vocab_size
        assert loaded_config["hidden_size"] == tiny_config.hidden_size


# ============================================================================
# Tests: Optimizer and Gradient Flow
# ============================================================================


class TestOptimizer:
    """Test optimizer construction and gradient updates."""

    def test_adamw_optimizer_creation(self, tiny_model):
        """AdamW optimizer should be created without error."""
        optimizer = build_optimizer(tiny_model, optimizer_type="adamw", lr=5e-4)
        assert isinstance(optimizer, torch.optim.AdamW)
        
        # Check param groups
        assert len(optimizer.param_groups) >= 1
        assert "params" in optimizer.param_groups[0]
        assert len(optimizer.param_groups[0]["params"]) > 0

    def test_optimizer_step_updates_weights(self, tiny_model, tiny_config):
        """Optimizer step should update model weights."""
        tiny_model.train()
        optimizer = build_optimizer(tiny_model, optimizer_type="adamw", lr=1e-3)
        
        # Forward + backward
        x = torch.randint(0, tiny_config.vocab_size, (2, 8))
        labels = torch.randint(0, tiny_config.vocab_size, (2, 8))
        out = tiny_model(x, labels=labels)
        loss = out["loss"]
        loss.backward()
        
        # Save original weights
        orig_weights = {name: p.clone() for name, p in tiny_model.named_parameters()}
        
        # Optimizer step
        optimizer.step()
        
        # Check weights changed
        changed_count = 0
        for name, param in tiny_model.named_parameters():
            if name in orig_weights:
                if not torch.allclose(param, orig_weights[name], atol=1e-6):
                    changed_count += 1
        
        assert changed_count > 0, "No weights were updated"


# ============================================================================
# Tests: Utils (GPU TFLOPS, MFU)
# ============================================================================


class TestGPUUtils:
    """Test GPU utilities."""

    def test_get_cpu_peak_tflops(self):
        """CPU device should return fallback TFLOPS."""
        cpu_device = torch.device("cpu")
        tflops = get_gpu_peak_tflops(cpu_device)
        assert tflops > 0

    def test_estimate_mfu(self, tiny_model):
        """MFU estimation should produce reasonable values."""
        tokens_per_sec = 100.0
        gpu_peak_tflops = 165.0  # RTX 4090
        
        mfu = estimate_mfu(tiny_model, tokens_per_sec, gpu_peak_tflops)
        
        # MFU should be a reasonable float
        assert isinstance(mfu, float)
        assert 0 <= mfu <= 10  # Very loose bound


# ============================================================================
# Tests: Integration (Mini Training Loop)
# ============================================================================


class TestMiniTrainingLoop:
    """Test a minimal training loop."""

    def test_mini_training_step(self, tiny_model, tiny_config, tmp_checkpoint_dir):
        """Run a few training steps and save checkpoint."""
        tiny_model.train()
        optimizer = build_optimizer(tiny_model, optimizer_type="adamw", lr=1e-3)
        
        # Run 3 training steps
        losses = []
        for step in range(3):
            optimizer.zero_grad()
            
            x = torch.randint(0, tiny_config.vocab_size, (2, 16))
            labels = torch.randint(0, tiny_config.vocab_size, (2, 16))
            out = tiny_model(x, labels=labels)
            loss = out["loss"]
            
            loss.backward()
            optimizer.step()
            
            losses.append(loss.item())
        
        # Losses should be reasonable (not NaN/Inf)
        assert all(0 < l < 1e6 for l in losses), f"Loss exploded: {losses}"
        
        # Save checkpoint after training
        checkpoint_path = os.path.join(tmp_checkpoint_dir, "trained.pt")
        checkpoint = {
            "model_state": tiny_model.state_dict(),
            "config": tiny_config.__dict__,
            "step": 3,
            "optimizer_state": optimizer.state_dict(),
        }
        atomic_torch_save(checkpoint, checkpoint_path)
        
        assert os.path.exists(checkpoint_path)
        assert os.path.getsize(checkpoint_path) > 0


# ============================================================================
# Tests: Recipe Integration
# ============================================================================


class TestRecipeIntegration:
    """Test TrainingRecipe integration."""

    def test_recipe_creation(self):
        """RecipeCreation should work."""
        recipe = TrainingRecipe(mode="reasoning", model_name="test_model")
        
        assert recipe.mode == "reasoning"
        assert recipe.model_name == "test_model"
        assert len(recipe.special_tokens) > 0

    def test_recipe_to_dict_roundtrip(self):
        """Recipe should survive dict roundtrip."""
        recipe1 = TrainingRecipe(mode="reasoning", model_name="test")
        recipe_dict = recipe1.to_dict()
        recipe2 = TrainingRecipe.from_dict(recipe_dict)
        
        assert recipe2.mode == recipe1.mode
        assert recipe2.model_name == recipe1.model_name


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
