# mana-core Design

## Bounded context: Shared Kernel

`mana-core` is the **Shared Kernel** in DDD terms — types that every other crate depends on but that don't depend on heavy infrastructure.

## Contract stability

- Public structs (Results, Boxes, etc.) are **stable** — new fields are additive, never removed.
- `#[non_exhaustive]` intentionally omitted for now because these are domain value objects, not config enums. Will add if external consumers request it.
- Serde derives are part of the contract. `#[serde(rename_all = "lowercase")]` ensures JSON stability.

## Error type design

```
ManaError
├── ModelLoad(String)      // bridge from openvino errors (foreign crate)
├── Inference(String)      // bridge from openvino errors
├── Image(ImageError)      // #[from] — preserves full chain
├── Config(String)         // validation / setup errors
├── Io(io::Error)          // #[from] — preserves full chain
└── Video(String)          // future: bridge from ffmpeg
```

String variants serve as **anti-corruption layer** between error domains. Foreign error types (OpenVINO, ffmpeg) are stringified at the boundary to avoid coupling mana-core to those crates. Native Rust errors (io::Error, image::ImageError) use `#[from]` to preserve source chains.

## Device enumeration

`Device` maps the full OpenVINO device model:

| Variant | OV string | CLI |
|---------|-----------|-----|
| `Cpu` | `CPU` | `cpu` |
| `Gpu` | `GPU` | `gpu` |
| `GpuId(n)` | `GPU` | `gpu:n` |
| `Npu` | `NPU` | `npu` |
| `Hetero(s)` | `s` | `hetero:CPU,GPU` |
| `Auto` | `AUTO` | `auto` |
| `Multi(s)` | `s` | `multi:GPU,CPU` |

`to_openvino_str()` returns the simple device name for `compile_model`. `display_name()` returns the full compound string.

## Names: Vec vs HashMap

Class names use `Vec<String>` (index = class_id) instead of `HashMap<usize, String>`.

- YOLO class IDs are dense (0..N).
- `names[id]` is O(1) and branchless.
- `Arc<Vec<String>>` is cheaper to clone than `Arc<HashMap<...>>`.
- The yaml-to-vec conversion fills gaps with `"object"`.

## Half-precision resolution

Two sources of truth: `ModelMetadata.half` (how the model was exported) and `InferenceConfig.half` (user request).

`InferenceConfig::resolve_half(metadata) → bool` is the single rule:
- `config.half || metadata.half` — user overrides always, metadata is the default.

No implicit silent override. Every call site uses `resolve_half` — never read either field directly.
