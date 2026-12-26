# Configuration consolidation history

This record preserves the configuration consolidation notes attributed to December 2024. See the [current configuration reference](../../../reference/configuration/config-system.md) for supported behavior.

## Recent Changes (Dec 2024)

### Consolidation Updates
- **Removed duplicates:** `prediction_comparison`, `attention_diagnostics` now only in `training.config`
- **Removed defaults:** Authored runtime fields must be present in `ai_config.json`; pure formulas are derived in `HyperParameters_GPU.hpp`
- **Collapsed raw config:** `ai_config_paths.hpp` now returns only `AiConfigSnapshot::{config_path, document}`; typed parsing moved to `HyperParameters_GPU.hpp`
- **Organized constants:** All hyperparameters now follow Rule 20 (single source of truth)

### Derived Constants
Made 13 constants explicitly derived from base values in `HyperParameters_GPU.hpp`:
- Block sizes: `CUDA_QUANTIZATION_THREADS`, `CUDA_REDUCTION_MAX_BLOCKS` from `CUDA_BLOCK_SIZE_STANDARD`
- Tile dimensions: `CUDA_TILE_DIM_TRANSPOSE` from `CUDA_WARP_SIZE`
- Static tokenizer workspace: `UNIGRAM_MAX_SEQUENCE_LENGTH` documents implementation capacity, not model sequence policy
- Model arch: runtime `d_ff` is derived from authored `d_model * D_FF_MULTIPLIER` in `HyperParameters_GPU.hpp`
- Flash Attention: Block sizes from `CUDA_WARP_SIZE` and `CUDA_BLOCK_SIZE_STANDARD`
- Tokenizer: `ATOM_TOKEN_START`, `ATOM_TOKEN_END` from `BYTE_TOKEN_END` and derived formulas
