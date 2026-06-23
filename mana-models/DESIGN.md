# mana-models Design

## Bounded context: Model Discovery & Execution

Two responsibilities in one crate (lean until the separation hurts):

1. **Discovery** — scan filesystem, parse metadata.yaml, build index.
2. **Execution** — load OpenVINO model, create inference requests, run inference.

They share `ModelMetadata` (from mana-core) as the boundary type.

## Registry discovery algorithm

```
discover(dir) →
  for each subdir (model variant):
    for each precision subdir:
      if xml + bin exist:
        parse metadata.yaml → ModelMetadata
        register key: "{name}@{precision}"
        if FP16: also register key: "{name}" as default
```

**Default preference: FP16.** When a user queries `yolo11s-pose` without precision, the registry returns FP16 if available. Falls back to FP32. This is deliberate: FP16 is faster on iGPU and uses less memory, which is the expected deployment scenario.

## Session lifecycle

```
load()           → Core + read_model + compile_model
infer(tensor)    → [lazy] create_infer_request → set_input → infer → get_output
  reuse request ──────────────────────────────────────────────────────────────┘
```

The `InferRequest` is cached after first use. OpenVINO supports request reuse — this is the documented fast path. A single session is single-threaded by design (OpenVINO requests are not `Sync`). Multi-stream parallelism belongs at a higher level (async pipeline with multiple sessions).

## Tensor naming fallback

Some OpenVINO IR models (especially YOLO exports) don't name their tensors. The session probes names at load time:

- `get_name()` returns `Ok(name)` → store `Some(name)`
- `get_name()` returns `Err(_)` → store `None`

At inference time, uses named API when available, falls back to index-based API (port 0).

## Error bridge pattern

OpenVINO errors are stringified at the boundary:

```rust
.map_err(|e| ManaError::ModelLoad(format!("failed to read model: {e}")))
```

This avoids coupling `mana-core` to `openvino` crate. The error context string is sufficient for debugging. The original `openvino::InferenceError` is dropped — its message includes the C error code and description already.

## Open questions

- Async inference (`infer_async` + `wait`): needed for overlapping preprocess + inference in video pipelines. The current synchronous API is fast enough for single-frame batch=1.
- Multi-GPU: `Device::GpuId(n)` supports it at the device selection level, but the session model is 1:1 with a device. Multiple sessions for multiple GPUs would be managed externally.
