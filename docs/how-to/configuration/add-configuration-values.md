# Add or diagnose configuration values

Use this guide when adding a GRIM-text configuration field or investigating a configuration load. The [configuration reference](../../reference/configuration/config-system.md) defines the ownership and precedence rules.

## Adding New Configuration Values

### For Compile-Time Constants (CUDA, Math, etc.):

1. Add to `HyperParameters_GPU.hpp`:
   ```cpp
   namespace GRIM::HyperParameters {
       constexpr float MY_NEW_CONSTANT = 0.5f;
   }
   ```

2. Use in code:
   ```cpp
   #include "HyperParameters/HyperParameters_GPU.hpp"
   float value = GRIM::HyperParameters::MY_NEW_CONSTANT;
   ```

### For Runtime Configuration:

1. Add the authored leaf to `ai_config.json` under `training.config`:
  ```json
  {
    "training": {
     "config": {
      "my_new_feature": false
     }
    }
  }
  ```

2. Add the typed owner field to `TrainingHyperparameters` in `HyperParameters_GPU.hpp`:
   ```cpp
  bool my_new_feature = false;
   ```

3. Read the authored value in `loadTrainingHyperparameters()`:
   ```cpp
  assign(params.my_new_feature, "my_new_feature");
  ```

4. Use typed config after the HyperParameters handoff:
   ```cpp
  auto snapshot = GRIM::Config::loadAiConfigSnapshot();
  TrainingHyperparameters hp;
  GRIM::HyperParameters::loadTrainingHyperparameters(snapshot, hp);
  if (hp.my_new_feature) {
     // ...
  }
   ```

## Common Pitfalls

### ❌ Wrong: Hardcoding values in training code
```cpp
const int block_size = 256;  // BAD: Should use HyperParameters
```

### ✅ Correct: Using centralized constant
```cpp
const int block_size = GRIM::HyperParameters::CUDA_BLOCK_SIZE_STANDARD;
```

### ❌ Wrong: Mismatched defaults
```cpp
// HyperParameters_GPU.hpp
constexpr float DEFAULT_LOSS_FOCAL_GAMMA = 2.0f;

// ai_config.json / HyperParameters typed load
// Missing or mismatched authored value fails loud during load/validation.
```

### ✅ Correct: Matching defaults
```cpp
// HyperParameters_GPU.hpp
constexpr float DEFAULT_LOSS_FOCAL_GAMMA = 2.0f;

// Pure formulas stay in HyperParameters; runtime policy is authored once in ai_config.json.
```

### ❌ Wrong: Duplicate configuration sections
```json
{
  "prediction_comparison": {...},  // Root level
  "training": {
    "config": {
      "prediction_comparison": {...}  // DUPLICATE!
    }
  }
}
```

### ✅ Correct: Single source per configuration
```json
{
  "training": {
    "config": {
      "prediction_comparison": {...}  // Only here
    }
  }
}
```

## Troubleshooting

### "Value not loading from JSON"
1. Check JSON syntax is valid (use JSON validator)
2. Verify key name matches exactly in the `loadTrainingHyperparameters()` assignment
3. Ensure struct field type matches JSON value type
4. Check `loadAiConfigSnapshot()` loaded the canonical document

### "Compile error: undefined constant"
1. Verify `#include "HyperParameters/HyperParameters_GPU.hpp"` present
2. Check constant is in correct namespace: `GRIM::HyperParameters::CONSTANT_NAME`
3. For CUDA files: Ensure include path configured in CMakeLists.txt

### "Training uses wrong config value"
1. Verify the authored JSON key is present and spelled correctly
2. Check `loadTrainingHyperparameters()` requires the field at the correct path
3. Look for typos in `HyperParameters_GPU.hpp` assignments or grouped view slicing
