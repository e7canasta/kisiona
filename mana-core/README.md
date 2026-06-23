# mana-core

Shared types and contracts for the mana-vision workspace. Zero heavy dependencies — just Serde, ndarray, and thiserror.

## Public API

```rust
use mana_core::{Task, Device, InferenceConfig, ModelMetadata, Results};

// Task
let task: Task = "segment".parse().unwrap();
assert!(task.has_boxes());
assert!(task.has_masks());

// Config
let config = InferenceConfig::new()
    .with_confidence(0.5)
    .with_device(Device::Gpu);

// Half-precision resolution
assert!(config.resolve_half(&metadata)); // user override or model default

// Results
let results = Results::new((640, 480), "image.jpg".into(), names);
results.boxes = Some(Boxes::new(data, (640, 480)));
```

## Types

| Type | Description |
|------|-------------|
| `Task` | Detect, Segment, Pose |
| `Device` | CPU, GPU, GPU.0, NPU, HETERO:CPU,GPU, AUTO, MULTI:GPU,CPU |
| `InferenceConfig` | Confidence, IoU, max det, imgsz, half, device, save |
| `ModelMetadata` | Names, stride, kpt_shape, half, end2end |
| `Boxes` | Detection boxes: xyxy + confidence + class |
| `Keypoints` | Pose keypoints: x, y, confidence per keypoint |
| `Polygons` | Segmentation output: contour points per instance |
| `Results` | Container for inference results + speed + names |
| `AnnotationFile` | JSON-serializable output for `--save-json` |
| `ManaError` | Unified error type with `#[from]` for io::Error and image::ImageError |

## Features

- `yaml` — enables `ModelMetadata::from_yaml()` for parsing Ultralytics metadata.yaml files

## Testing

```bash
cargo test -p mana-core          # 8 unit tests, no GPU needed
cargo test -p mana-core -- --nocapture  # with output
```
