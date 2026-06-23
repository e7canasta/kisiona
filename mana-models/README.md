# mana-models

Model registry and OpenVINO inference session.

## Public API

```rust
use mana_models::{ModelRegistry, ManaSession};
use mana_core::Device;

// Discover models
let registry = ModelRegistry::discover("models/public")?;
let entry = registry.get("yolo11s-pose@fp16").unwrap();
println!("{} → {:?}", entry.name, entry.metadata.task);

// Load and infer
let mut session = ManaSession::load(
    &entry.xml_path, &entry.bin_path,
    Device::Gpu, entry.metadata,
)?;

let tensor = session.create_input_tensor(&pixels)?;
let output = session.infer(&tensor)?;           // reuses cached InferRequest
let data = session.get_output_data_f32(&output)?;
```

## Model Registry

Auto-discovers OpenVINO IR models from a directory tree:

```
models/public/
  yolo11s-pose/
    FP16/
      yolo11s-pose.xml
      yolo11s-pose.bin
      metadata.yaml
```

Access by `name` (prefers FP16) or `name@precision`:

| Query | Result |
|-------|--------|
| `yolo11s-pose` | → FP16 entry |
| `yolo11s-pose@fp16` | → FP16 entry |
| `yolo11s-pose@fp32` | → FP32 entry |

## Session

`ManaSession` wraps an OpenVINO `Core` + `CompiledModel` + cached `InferRequest`:

- `infer(&mut self, tensor)` reuses the same request for zero-allocation video paths.
- Handles named and unnamed tensors transparently.
- FP16 input/output conversion managed internally.

## Testing

```bash
# Skip if models/ not present (graceful)
cargo test -p mana-models

# With debug output
RUST_LOG=debug cargo test -p mana-models -- --nocapture
```
