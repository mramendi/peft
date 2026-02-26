# CorDA Stateful Module Exclusion Feature

## Summary

This feature adds automatic exclusion of stateful/recurrent layers from CorDA preprocessing while still applying standard LoRA to them. This solves the fundamental mathematical incompatibility between CorDA and layers whose inputs depend on sequence history.

## Problem Statement

CorDA's mathematical foundation assumes **deterministic input→output mappings**: given the same input X, a layer should always produce the same output Y. This assumption is violated by stateful/recurrent layers:

### Compatible Layers ✅
- **Linear projections**: `y = Wx + b` (deterministic)
- **Attention mechanisms**: Given fixed Q, K, V → deterministic output
- **MLPs with non-linearities**: `y = f(Wx)` where f is any activation (still deterministic)
- **SSM input projections**: `mamba.in_proj` takes input from token embeddings (deterministic)

### Incompatible Layers ❌
- **SSM output projections**: `mamba.out_proj` takes input from hidden state that depends on entire sequence history
- **RNN/LSTM output projections**: Any layer processing recurrent hidden states
- **Other stateful layers**: Layers whose outputs depend on previously processed tokens

### Why This Matters

When collecting covariance matrices, CorDA runs forward passes on calibration samples. For stateful layers:
- The same token at the same position produces **different activations** in different sequences
- The covariance matrix averages activations from **incomparable states**
- The resulting SVD decomposition is **mathematically meaningless**

## Solution

The feature provides:

1. **Automatic exclusion of common stateful patterns** via `exclude_stateful_modules` in `CordaConfig`
2. **Graceful fallback to standard LoRA** for excluded layers
3. **No base weight modification** for excluded layers
4. **Proper handling in CorDA→LoRA conversion**

## Usage

### Default Behavior (Recommended)

```python
from peft import LoraConfig, get_peft_model
from peft.tuners.lora.config import CordaConfig
from peft.tuners.lora.corda import preprocess_corda

# Default exclusions are applied automatically
corda_config = CordaConfig(
    corda_method="kpm",
    # exclude_stateful_modules defaults to:
    # [
    #     r".*mamba\.out_proj$",      # Mamba SSM output
    #     r".*ssm\.out_proj$",         # Generic SSM output
    #     r".*rnn.*\.out_proj$",       # RNN outputs
    #     r".*lstm.*\.out_proj$",      # LSTM outputs
    # ]
)

lora_config = LoraConfig(
    r=128,
    lora_alpha=256,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "mamba.in_proj", "mamba.out_proj"],
    init_lora_weights="corda",
    corda_config=corda_config,
)

# Preprocessing will:
# - Apply CorDA to: q_proj, k_proj, v_proj, o_proj, mamba.in_proj
# - Exclude from CorDA: mamba.out_proj (but still included in target_modules!)
preprocess_corda(model, lora_config, run_model=run_model_callback)

# PEFT model creation will:
# - Initialize CorDA-processed layers with decomposed weights
# - Initialize excluded layers with standard LoRA (kaiming_uniform)
peft_model = get_peft_model(model, lora_config)
```

### Custom Exclusions

```python
# Add custom patterns
corda_config = CordaConfig(
    corda_method="kpm",
    exclude_stateful_modules=[
        r".*mamba\.out_proj$",
        r".*custom_stateful_layer$",  # Add your patterns
    ],
)

# Disable exclusions entirely (not recommended for stateful models!)
corda_config = CordaConfig(
    corda_method="kpm",
    exclude_stateful_modules=[],  # Empty list = no exclusions
)
```

### Verbose Mode

```python
corda_config = CordaConfig(
    corda_method="kpm",
    verbose=True,  # Shows which modules are excluded
)

# Output:
# CorDA: Excluding stateful modules matching patterns: ['.*mamba\.out_proj$', ...]
#   Excluded 36 modules (will use standard LoRA):
#     ✗ model.layers.0.mamba.out_proj
#     ✗ model.layers.1.mamba.out_proj
#     ...
```

## Implementation Details

### 1. Config Changes (`config.py`)

Added `exclude_stateful_modules` field to `CordaConfig`:
- Type: `Optional[Union[list[str], str]]`
- Default: Common SSM/RNN output projection patterns
- Supports regex matching

### 2. Preprocessing Changes (`corda.py`)

Modified `target_modules()` iterator to filter out excluded layers:
- Excluded layers don't get eigens computed
- Excluded layers don't get base weights modified
- Excluded layers don't have covariance collected

### 3. Initialization Changes (`layer.py`)

Modified LoRA layer initialization to fallback gracefully:
```python
if init_lora_weights == "corda":
    if hasattr(base_layer, "eigens"):
        self.corda_init(adapter_name, init_lora_weights)  # CorDA path
    else:
        self.reset_lora_parameters(adapter_name, init_lora_weights=True)  # Standard LoRA
```

### 4. Conversion Changes (`model.py`)

Modified `subtract_mutated_init()` to handle mixed adapters:
```python
if initial_key in mutated_init_state_dict:
    # CorDA layer - perform conversion: ΔW = [A | A₀] × [B | -B₀]ᵀ
    tensors_lora[name] = torch.cat([output, initial], dim)
else:
    # Standard LoRA layer - pass through unchanged
    tensors_lora[name] = output_state_dict[name]
```

## Testing

Run the test suite:
```bash
cd /path/to/peft
python test_corda_exclusion.py
```

Tests verify:
1. ✓ Excluded modules don't get eigens
2. ✓ Excluded modules still get LoRA adapters
3. ✓ Base weights unchanged for excluded modules
4. ✓ Base weights modified for CorDA modules
5. ✓ Empty exclusion list works correctly

## Migration Guide

### For Existing CorDA Users

If you're already using CorDA with Mamba models:

**Before (broken - silently):**
```python
lora_config = LoraConfig(
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "mamba.in_proj", "mamba.out_proj"],
    init_lora_weights="corda",
    corda_config=corda_config,
)
# mamba.out_proj got meaningless CorDA initialization (covariance from incomparable states)
```

**After (fixed - automatic):**
```python
lora_config = LoraConfig(
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "mamba.in_proj", "mamba.out_proj"],
    init_lora_weights="corda",
    corda_config=corda_config,
)
# mamba.out_proj automatically excluded, gets standard LoRA init
# No code changes needed - works automatically!
```

**Opt-out (if you really want the old broken behavior):**
```python
corda_config = CordaConfig(
    corda_method="kpm",
    exclude_stateful_modules=[],  # Disable exclusions
)
```

### For New CorDA Users

Just follow the examples in the documentation - exclusions work automatically!

## Performance Impact

- **Preprocessing**: Slightly faster (fewer eigens to compute)
- **Memory**: Slightly lower (fewer covariance matrices)
- **Training**: No difference (same number of trainable parameters)
- **Inference**: No difference

## References

- Original CorDA paper: https://huggingface.co/papers/2406.05223
- PEFT CorDA documentation: `/examples/corda_finetuning/README.md`
- Developer guide: `/docs/source/developer_guides/lora.md`
