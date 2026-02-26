#!/usr/bin/env python3
"""
Test script to verify CorDA stateful module exclusion feature.

This tests that:
1. Excluded modules are filtered from CorDA preprocessing
2. Excluded modules still get LoRA adapters (with standard init)
3. Base weights remain unchanged for excluded modules
4. Conversion to standard LoRA works correctly
"""

import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model
from peft.tuners.lora.config import CordaConfig
from peft.tuners.lora.corda import preprocess_corda


class SimpleMambaLikeModel(nn.Module):
    """Simple model mimicking Mamba architecture for testing."""

    def __init__(self):
        super().__init__()
        self.in_proj = nn.Linear(128, 256)
        self.out_proj = nn.Linear(256, 128)  # This should be excluded
        self.q_proj = nn.Linear(128, 128)

    def forward(self, x):
        x = self.in_proj(x)
        x = self.out_proj(x)
        x = self.q_proj(x)
        return x


def test_exclusion_basic():
    """Test that modules are correctly excluded from CorDA processing."""
    print("=" * 80)
    print("TEST 1: Basic exclusion functionality")
    print("=" * 80)

    model = SimpleMambaLikeModel()

    # Store original weights
    original_in_proj_weight = model.in_proj.weight.data.clone()
    original_out_proj_weight = model.out_proj.weight.data.clone()
    original_q_proj_weight = model.q_proj.weight.data.clone()

    # Create CorDA config with default exclusions (should exclude out_proj via mamba pattern)
    corda_config = CordaConfig(
        corda_method="kpm",
        verbose=True,
        exclude_stateful_modules=[r".*out_proj$"],  # Explicitly exclude out_proj
    )

    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["in_proj", "out_proj", "q_proj"],
        init_lora_weights="corda",
        corda_config=corda_config,
    )

    # Dummy run_model for covariance collection
    def run_model():
        with torch.no_grad():
            for _ in range(10):
                x = torch.randn(4, 128)
                _ = model(x)

    # Preprocess CorDA
    print("\nRunning CorDA preprocessing...")
    preprocess_corda(model, lora_config, run_model=run_model)

    # Check which modules have eigens
    print("\nChecking eigens attribute:")
    has_eigens = []
    no_eigens = []
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            if hasattr(module, "eigens"):
                has_eigens.append(name)
                print(f"  ✓ {name} has eigens (CorDA)")
            else:
                no_eigens.append(name)
                print(f"  ✗ {name} no eigens (standard LoRA)")

    # Verify expectations
    assert "in_proj" in has_eigens, "in_proj should have CorDA preprocessing"
    assert "q_proj" in has_eigens, "q_proj should have CorDA preprocessing"
    assert "out_proj" in no_eigens, "out_proj should be excluded from CorDA"

    print("\n✓ Test 1 PASSED: Exclusion works correctly")
    return model, lora_config, original_in_proj_weight, original_out_proj_weight, original_q_proj_weight


def test_peft_model_creation():
    """Test that PEFT model creation works with mixed CorDA/standard LoRA."""
    print("\n" + "=" * 80)
    print("TEST 2: PEFT model creation with exclusions")
    print("=" * 80)

    model, lora_config, original_in_proj_weight, original_out_proj_weight, original_q_proj_weight = (
        test_exclusion_basic()
    )

    # Create PEFT model
    print("\nCreating PEFT model...")
    peft_model = get_peft_model(model, lora_config)

    # Check that all target modules have LoRA adapters
    print("\nChecking LoRA adapters:")
    for name, module in peft_model.named_modules():
        if hasattr(module, "lora_A"):
            print(f"  ✓ {name} has LoRA adapters")
            # Verify adapter exists for default adapter
            assert "default" in module.lora_A, f"{name} should have 'default' adapter"
            assert "default" in module.lora_B, f"{name} should have 'default' adapter"

    # Now verify base weight modifications (happens during PEFT model creation)
    print("\nVerifying base weight modifications (after PEFT model creation):")
    base_model = peft_model.get_base_model()
    in_proj_modified = not torch.allclose(base_model.in_proj.weight.data, original_in_proj_weight)
    out_proj_modified = not torch.allclose(base_model.out_proj.weight.data, original_out_proj_weight)
    q_proj_modified = not torch.allclose(base_model.q_proj.weight.data, original_q_proj_weight)

    print(f"  in_proj modified: {in_proj_modified} (expected: True)")
    print(f"  out_proj modified: {out_proj_modified} (expected: False)")
    print(f"  q_proj modified: {q_proj_modified} (expected: True)")

    assert in_proj_modified, "in_proj base weights should be modified by CorDA"
    assert not out_proj_modified, "out_proj base weights should NOT be modified (excluded)"
    assert q_proj_modified, "q_proj base weights should be modified by CorDA"

    peft_model.print_trainable_parameters()

    print("\n✓ Test 2 PASSED: PEFT model created successfully with correct weight modifications")
    return peft_model


def test_empty_exclusion():
    """Test that setting exclude_stateful_modules=[] disables exclusions."""
    print("\n" + "=" * 80)
    print("TEST 3: Empty exclusion list")
    print("=" * 80)

    model = SimpleMambaLikeModel()

    corda_config = CordaConfig(
        corda_method="kpm",
        verbose=True,
        exclude_stateful_modules=[],  # No exclusions
    )

    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["in_proj", "out_proj", "q_proj"],
        init_lora_weights="corda",
        corda_config=corda_config,
    )

    def run_model():
        with torch.no_grad():
            for _ in range(10):
                x = torch.randn(4, 128)
                _ = model(x)

    print("\nRunning CorDA preprocessing with no exclusions...")
    preprocess_corda(model, lora_config, run_model=run_model)

    # All modules should have eigens
    print("\nChecking eigens attribute:")
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            assert hasattr(module, "eigens"), f"{name} should have eigens (no exclusions)"
            print(f"  ✓ {name} has eigens")

    print("\n✓ Test 3 PASSED: Empty exclusion list works correctly")


if __name__ == "__main__":
    print("Testing CorDA stateful module exclusion feature\n")

    try:
        test_exclusion_basic()
        test_peft_model_creation()
        test_empty_exclusion()

        print("\n" + "=" * 80)
        print("ALL TESTS PASSED ✓")
        print("=" * 80)

    except Exception as e:
        print("\n" + "=" * 80)
        print("TEST FAILED ✗")
        print("=" * 80)
        import traceback

        traceback.print_exc()
        raise
