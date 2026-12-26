# GRIM configuration reference

The GRIM configuration system defines three ownership layers.

1. **Compile-time constants and typed runtime handoff** - `HyperParameters_GPU.hpp`
2. **Runtime configuration** - `ai_config.json`
3. **Raw configuration loader** - `ai_config_paths.hpp`

## Configuration files

### 1. HyperParameters_GPU.hpp
**Location:** `resources/models/GRIM-text/Shared/HyperParameters/`

**Purpose:** Single source of truth for compile-time constants, typed runtime config, validation, and derivation

**Contains:**
- CUDA kernel configuration (block sizes, warp size, grid limits)
- Numerical stability constants (epsilons, clamp values)
- Model architecture defaults (d_model, num_layers, num_heads, etc.)
- Optimizer defaults (AdamW beta values, weight decay)
- Tokenizer constants (byte/atom token ranges)
- Flash Attention configuration
- Loss function defaults
- Derived constants (explicitly show relationships)

**Rule:** ALL compile-time constants must be defined here. Other files include this header and use its constants.

### 2. ai_config.json
**Location:** `ai_config.json` in the repository root

**Purpose:** Runtime configuration that can be changed without recompilation

**Structure:**
```json
{
  "api_keys": {...},              // External service keys
  "backend": "grim_native",       // Which AI backend to use
  "paths": {                      // Broader GRIM runtime paths
    "grim_text": {...}            // Transitional duplicate; GRIM-text startup reads training.config
  },
  "data_collection": {...},       // GRIM process config, not GRIM-text startup
  "training": {                   // Training hyperparameters
    "config": {
      "grim_text_vocab": "resources/models/GRIM-text/training/data/vocab.bin",
      "grim_text_training_data": "resources/models/GRIM-text/training/data/training_data.grmt",
      "batch_size": 4,
      "learning_rate": 0.0001,
      "tokenizer_curriculum": "Pre-Trainingv1",
      "tokenizer_output_grmt": "resources/models/GRIM-text/training/data/pretraining_v1.grmt",
      "training_curriculum": "Pre-Trainingv1",
      "training_stage": "pt",
      "current_model_training": "",
      "clear_merged_cache_on_merge": false,
      "loss_label_smoothing_enabled": true,
      "subprocess_tokenizer_only_mode": false,
      // ... etc
    }
  },
  "voice": {...},                 // Voice I/O config
  "whisper": {...}                // STT config
}
```

**JSON → C++ Owner Mapping:**
- `ai_config.json` → `AiConfigSnapshot::document`
- `training.config.grim_text_*` → `StartupConfig::paths` via `HyperParameters_GPU.hpp`
- `training.config` model/training/tokenizer/subprocess leaves → `TrainingHyperparameters`
- `training.config.generation_*` leaves → `GenerationConfig` through `loadGenerationConfig()`
- `training.config.clear_merged_cache_on_merge` → `TrainingHyperparameters::clear_merged_cache_on_merge`
- `data_collection` → GRIM process consumers; do not add typed GRIM-text snapshot leaves for these fields

### Multi-GRMT tokenizer and training targets

Tokenizer output and trainer input are intentionally independent:

- `tokenizer_output_grmt` is the GRMT created by the tokenizer subprocess.
- `tokenizer_curriculum` selects the curriculum encoded into that output.
- `grim_text_training_data` is the GRMT consumed by model training.
- `training_curriculum` names the curriculum represented by that input.
- `training_stage` is a typed lifecycle stage: `pt`, `sft`, `dpo`, or `rlhf`.
- `grim_text_vocab` is shared by every compatible GRMT. With
  `force_rebuild_vocab=false`, a missing or incompatible tokenizer output is
  rebuilt using that vocabulary without rewriting it.

This permits PT, execution-control, SFT, validation, and test GRMTs to coexist
without changing the checkpoint's token-ID mapping.

Checkpoint startup uses `training_stage` separately from the curriculum name.
PT may initialize fresh when `grim_text_checkpoint_select` is absent/default or
when `latest` finds no checkpoint. SFT, DPO, and RLHF require a usable checkpoint.
An explicitly named missing checkpoint always fails, including during PT.

### 3. ai_config_paths.hpp
**Location:** `control/ai_config_paths.hpp`

**Purpose:** Raw C++ snapshot loader for `ai_config.json`

**Contains:**
- Struct definition (`AiConfigSnapshot`) with only `config_path` and `document`
- One raw loader (`loadAiConfigSnapshot`)
- No typed leaf mirrors, schema tables, or config subsection accessors

**Access rule:** Consumers should load **one** `AiConfigSnapshot`; GRIM-text typed reads happen in `HyperParameters_GPU.hpp`, and immutable objective-specific views are produced by `HyperparameterGroupings.hpp`.

**Rule:** `ai_config_paths.hpp` is the raw authored-config layer only. It must not own runtime policy defaults or formula-derived values.

## Configuration flow

```
Compile Time:
  HyperParameters_GPU.hpp
    ↓ (defines compile-time constants)
  Training code includes header
    ↓ (uses constants directly)
  Compiled binary

Runtime:
  ai_config.json
    ↓ (parsed by)
  ai_config_paths.hpp
    ↓ (loads raw AiConfigSnapshot document)
  HyperParameters_GPU.hpp
    ↓ (reads authored leaves, validates, derives formulas)
  TrainingHyperparameters
    ↓ (overrides compile-time defaults)
  Training execution
```

## Value Priority (highest to lowest)

1. **Runtime JSON override** - Values in `ai_config.json` take precedence
2. **HyperParameters derivation** - Pure formulas computed from authored values after parsing
3. **Compile-time constant** - Only for static math/kernel capabilities, never runtime policy fallback

## Example: Learning Rate Configuration

```cpp
// 1. Compile-time default (HyperParameters_GPU.hpp)
// Not defined here - learning rate is runtime-only

// 2. Runtime authored value (ai_config.json)
{
  "training": {
    "config": {
      "learning_rate": 0.0001  // ACTIVE VALUE
    }
  }
}
```

## Example: Epsilon Configuration

```cpp
// 1. Compile-time constant (HyperParameters_GPU.hpp)
constexpr float EPSILON_RMSNORM = 1e-5f;

// 2. Training code uses constant directly
float rms = std::sqrt(variance + EPSILON_RMSNORM);

// No runtime override - epsilon is compile-time only for performance
```

## Adding New Configuration Values

See [Adding New Configuration Values](../../how-to/configuration/add-configuration-values.md#adding-new-configuration-values).

## Recent Changes (Dec 2024)

See [Recent Changes (Dec 2024)](../../development/history/model/configuration-consolidation.md#recent-changes-dec-2024).

## Related Documentation

- [GRIM-text architecture](../../explanation/model/architecture.md) — model integration
- [README.md](../../../README.md) - Quick start and dependencies
- [copilot-instructions.md](../../../.github/copilot-instructions.md) - Development conventions

## Maintenance Rules

### Rule 20: No File Owns Hyperparameters
Every configuration value must have ONE authoritative source:
- Compile-time → `HyperParameters_GPU.hpp`
- Runtime → `ai_config.json` + `HyperParameters_GPU.hpp` typed load from the raw `AiConfigSnapshot` document
- Never hardcode values in .cu/.cpp files

### Legacy Shims: Removed
When removing configuration options, DELETE all compatibility shims, fallbacks, and old code paths. Let it fail loud to expose misconnects. See copilot-instructions.md pitfall #20.

### Derived Constants: Explicit
When one constant depends on another, make the relationship explicit:
```cpp
constexpr int DERIVED = BASE_CONSTANT * 4;  // GOOD: Shows relationship
constexpr int DERIVED = 1024;               // BAD: Hides dependency on BASE=256
```
