# mana-bus — Protocolo y catálogo de canales

Spec de referencia para escribir publishers y subscribers nuevos sobre el bus IPC del proyecto **mana-vision**. Pareja con el código de `crates/mana-bus/`.

> **Modelo mental**: un bus pub/sub tipado por servicio (uno por kind/node), zero-copy sobre shared memory POSIX, sin daemon central. Equivalente conceptual a un "ROS local" o un bus SCADA — cada proceso es autónomo, los topics son contratos.

---

## Tabla de contenidos

1. [Identidad de un canal](#1-identidad-de-un-canal)
2. [Catálogo de canales](#2-catálogo-de-canales)
   - 2.1 [`mana/events/<node>`](#21-manaeventsnode--criticaleventmsg)
   - 2.2 [`mana/pulse/<node>`](#22-manapulsenode--pulsesnapshotmsg)
   - 2.3 [`mana/detections/<node>`](#23-manadetectionsnode--detectionmsg)
   - 2.4 [`mana/poses/<node>`](#24-manaposesnode--posemsg)
   - 2.5 [`mana/segments/<node>`](#25-manasegmentsnode--segmentmsg)
   - 2.6 [`mana/frames/<node>`](#26-manaframesnode--framemsg-feature-frames)
   - 2.7 [`mana/crops/<node>`](#27-manacropsnode--cropbatchmsg-feature-crops)
   - 2.8 [`mana/control/<node>`](#28-manacontrolnode--reservado)
3. [API común](#3-api-común-publisher--subscriber)
4. [Discovery](#4-discovery)
5. [Features](#5-features)
6. [Errores](#6-errores)
7. [Convenciones del wire format](#7-convenciones-del-wire-format)
8. [Recetas](#8-recetas-añadir-pubsubcanal)
9. [Operación](#9-operación-shm-containers-cleanup)

---

## 1. Identidad de un canal

```
mana/<kind>/<node_id>
```

Para detecciones multi-source, el producer puede añadir un segmento de source:

```
mana/detections/<node_id>/<source_id>
```

| Segmento | Valor | Quién |
|---|---|---|
| `mana` | literal | constante |
| `<kind>` | `events` \| `pulse` \| `detections` \| `poses` \| `segments` \| `frames` \| `crops` \| `control` \| `<custom>` | enum [`Kind`](src/topic.rs) |
| `<node_id>` | identificador del proceso productor | resuelto a runtime |
| `<source_id>` | identificador de cámara/source dentro del proceso | solo `detections`, opcional |

### Resolución de `node_id`

Orden de precedencia (helper [`node_id_default`](src/node.rs)):

1. Variable de entorno **`MANA_NODE_ID`** si no está vacía.
2. Argumento del CLI / API (p. ej. `--node-id cam_north` en `run_toml`).
3. Fallback `{hostname}-{pid}` (`HOSTNAME` env o `/etc/hostname`).

### Service name = identidad de servicio iceoryx2

Dos productores con el mismo `mana/<kind>/<node>` y mismo `T` se unen al mismo servicio (multi-publisher). Cambiar el shape de `T` rompe la wire-compat — iceoryx2 incluye el `TypeId` del payload en la negociación del servicio. Por eso versionamos con `schema_version` adicional: detecta divergencias entre revisiones de la misma struct binaria.

---

## 2. Catálogo de canales

Todos los payloads son **`#[repr(C)] + Copy + 'static`**, sin heap interno (constraint iceoryx2).

| Kind | Payload | Tamaño slot | Schema v | Feature gate | Cap interna |
|---|---|---:|:---:|---|---|
| `events` | `CriticalEventMsg` | ~240 B | 1 | (siempre) | source 32 B, msg 192 B |
| `pulse` | `PulseSnapshotMsg` | ~17 KB | 1 | (siempre) | 32 hist + 32 cnt + 64 ev |
| `detections` | `DetectionMsg` | ~6 KB | 1 | (siempre) | 256 detections |
| `poses` | `PoseMsg` | ~58 KB | 1 | (siempre) | 256 poses × 17 keypoints |
| `segments` | `SegmentMsg` | ~136 KB | 1 | (siempre) | 128 segments × 128 points |
| `frames` | `FrameMsg` | ~6.22 MB | 1 | `frames` | 1920 × 1080 RGB8 |
| `crops` | `CropBatchMsg` | ~4.82 MB | 1 | `crops` | 32 crops 224 × 224 RGB8 |
| `control` | (reservado) | — | — | (futuro) | — |

> Los slots se pre-alocan en SHM por iceoryx2 al crear publisher/subscriber; el tamaño total es `slot_size × buffer_depth × n_publishers` (depth por defecto ~8 slots).

---

### 2.1 `mana/events/<node>` — `CriticalEventMsg`

Eventos sueltos de criticidad: errores de stage, fallos de hardware, escalado/restart.

**Layout** (`src/payload/event.rs`):

```rust
#[repr(C)] #[derive(Debug, Clone, Copy)]
pub struct CriticalEventMsg {
    pub schema_version: u32,    // = CriticalEventMsg::SCHEMA_VERSION (1)
    pub level: u8,              // EventLevel as u8
    pub _pad: [u8; 3],
    pub timestamp_ns: u64,      // Unix ns
    pub source: [u8; 32],       // EVENT_SOURCE_LEN
    pub message: [u8; 192],     // EVENT_MSG_LEN
}

#[repr(u8)]
pub enum EventLevel { Info = 0, Warn = 1, Error = 2, Fatal = 3 }
```

**Constructores listos** (`source` y `message` se truncan en frontera UTF-8 con elipsis):

```rust
CriticalEventMsg::info ("decode",   "vaapi ready");
CriticalEventMsg::warn ("inference", "input shape mismatch, recovered");
CriticalEventMsg::error("save",     "disk full at /var/lib/mana/frames");
CriticalEventMsg::new(EventLevel::Fatal, "watchdog", "missed 3 ticks");
```

**Lectura**: `msg.source_str()`, `msg.message_str()`.

**Patrón productor** (síncrono, payload pequeño):

```rust
let node    = Node::current()?;
let topic   : Topic<CriticalEventMsg> = Topic::events("cam_north");
let pubsh   = node.publisher(&topic)?;
pubsh.send(CriticalEventMsg::error("decode", "EOF unexpected"))?;
```

**Patrón consumidor**:

```rust
let sub = node.subscriber(&topic)?;
while let Some(sample) = sub.try_receive()? {
    println!("[{}] {}: {}", sample.level, sample.source_str(), sample.message_str());
}
```

---

### 2.2 `mana/pulse/<node>` — `PulseSnapshotMsg`

Snapshot completo del observatorio embebido `mana-pulse`: histogramas con percentiles, counters con rate, ring de eventos del periodo. Publicado periódicamente (default 1 s).

**Layout** (`src/payload/pulse.rs`):

```rust
#[repr(C)] #[derive(Debug, Clone, Copy)]
pub struct PulseSnapshotMsg {
    pub schema_version: u32,                  // = 1
    pub _pad0: u32,
    pub node_id: [u8; 48],                    // METRIC_NAME_LEN
    pub captured_at_ns: u64,
    pub uptime_ms: u64,
    pub histograms_used: u32,                 // ≤ PULSE_HISTOGRAMS_CAP (32)
    pub counters_used: u32,                   // ≤ PULSE_COUNTERS_CAP   (32)
    pub events_used: u32,                     // ≤ PULSE_EVENTS_CAP     (64)
    pub _pad1: u32,
    pub histograms: [HistEntry;    32],       // PULSE_HISTOGRAMS_CAP
    pub counters:   [CounterEntry; 32],       // PULSE_COUNTERS_CAP
    pub events:     [EventEntry;   64],       // PULSE_EVENTS_CAP
}

#[repr(C)] pub struct HistEntry {
    pub name: [u8; 48],
    pub count: u64,
    pub mean: f32, pub min: f32, pub max: f32,
    pub p50: f32, pub p95: f32, pub p99: f32,
}
#[repr(C)] pub struct CounterEntry {
    pub name: [u8; 48],
    pub total: u64,
    pub rate_per_sec: f32,
    pub _pad: u32,
}
#[repr(C)] pub struct EventEntry {
    pub level: u8, pub _pad: [u8; 7],
    pub timestamp_ns: u64,
    pub source:  [u8; 48],                    // METRIC_NAME_LEN
    pub message: [u8; 128],                   // PULSE_EVENT_MSG_LEN
}
```

**Helpers**: `histograms()`, `counters()`, `events()` devuelven slices recortadas a la cuenta válida. `HistEntry::name_str()`, `CounterEntry::name_str()`, `EventEntry::source_str()` / `message_str()`.

**Truncado**:
- Si el observatorio tiene >32 histograms o >32 counters únicos, los primeros que se registraron ganan los slots; el resto se loguea como warn y no aparece.
- Si entre snapshot y snapshot se emiten >64 eventos, los más antiguos se descartan en el ring (drain semantics).

**Quien publica**: `mana-pulse::SnapshotTicker` (un thread, ver `crates/mana-pulse/src/ticker.rs`). No publiques este topic manualmente — es propiedad del observatorio.

**Quien consume**: cualquier monitor / TUI / `mana-supervisor`. Patrón estándar:

```rust
let topic: Topic<PulseSnapshotMsg> = Topic::pulse("cam_north");
let sub = node.subscriber(&topic)?;
while let Some(snap) = sub.try_receive()? {
    println!("[{}] {} histograms, {} counters, {} events",
             snap.node_id_str(), snap.histograms_used,
             snap.counters_used, snap.events_used);
    for h in snap.histograms() {
        println!("  hist {} cnt={} p50={:.1} p95={:.1}",
                 h.name_str(), h.count, h.p50, h.p95);
    }
}
```

---

### 2.3 `mana/detections/<node>` — `DetectionMsg`

En pipelines multi-source, las detecciones se publican en
`mana/detections/<node>/<source>` cuando el frame trae `source_id`. El payload
binario es el mismo `DetectionMsg`; el source se identifica por el topic.

Resultado post-NMS de un frame. Una publicación por frame procesado.

**Layout** (`src/payload/detection.rs`):

```rust
pub const MAX_DETECTIONS: usize = 256;

#[repr(C)] #[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Detection {
    pub class_id:   u16,
    pub _pad:       [u8; 2],
    pub confidence: f32,
    pub bbox:       [f32; 4],     // xyxy en coords originales del frame
}

#[repr(C)] #[derive(Debug, Clone, Copy)]
pub struct DetectionMsg {
    pub schema_version: u32,      // = 1
    pub frame_index:    u32,
    pub timestamp_ns:   u64,
    pub frame_w:        u32,
    pub frame_h:        u32,
    pub count:          u32,      // ≤ MAX_DETECTIONS
    pub dropped:        u32,      // detections lost above the cap (0 = complete)
    pub detections:     [Detection; MAX_DETECTIONS],
}
```

**Helpers**: `msg.as_slice()` devuelve `&self.detections[..self.count as usize]`.

**Coordenadas**: ya están mapeadas al frame original (no al espacio de inferencia 640×640). `frame_w`/`frame_h` describen el frame fuente.

**Truncado**: si el modelo emite >256 detections (raro post-NMS con `max_det=300`), las primeras 256 ganan. Engine ya recorta a `max_det` antes de llegar aquí.

**Productor canónico**: el engine, vía
[`crate::bus_bridge::results_to_detection_msg`](../mana-engine/src/bus_bridge.rs)
+ [`DetectionPublisher`](../mana-engine/src/bus_publisher.rs). Activado por feature
`bus-detections` y por `Pipeline::enable_bus_detections(node_id)`.

**Consumidor**:

```rust
let topic: Topic<DetectionMsg> = Topic::detections("cam_north");
let sub = node.subscriber(&topic)?;
while let Some(msg) = sub.try_receive()? {
    for det in msg.as_slice() {
        println!("frame={} cls={} conf={:.2} bbox={:?}",
                 msg.frame_index, det.class_id, det.confidence, det.bbox);
    }
}
```

Para una cámara dentro de un proceso multi-source:

```rust
let topic: Topic<DetectionMsg> =
    Topic::detections_for_source("edge_node_01", "cam_north");
```

---

### 2.4 `mana/poses/<node>` — `PoseMsg`

Resultado de pose COCO de un frame. Se publica un mensaje por frame procesado,
incluido `count = 0`, y no necesita correlacionarse con `DetectionMsg`.

**Layout** (`src/payload/pose.rs`):

```rust
pub const COCO_KEYPOINTS: usize = 17;
pub const MAX_POSES: usize = 256;

#[repr(C)] #[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct PoseKeypoint {
    pub x: f32,
    pub y: f32,
    pub confidence: f32,
}

#[repr(C)] #[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct PoseDetection {
    pub class_id: u16,
    pub _pad: [u8; 2],
    pub confidence: f32,
    pub bbox: [f32; 4],
    pub keypoints: [PoseKeypoint; 17],
}

#[repr(C)] #[derive(Debug, Clone, Copy)]
pub struct PoseMsg {
    pub schema_version: u32,
    pub frame_index: u32,
    pub timestamp_ns: u64,
    pub frame_w: u32,
    pub frame_h: u32,
    pub count: u32,
    pub dropped: u32,      // poses lost above MAX_POSES (0 = complete)
    pub poses: [PoseDetection; MAX_POSES],
}
```

**Coordenadas**: bbox y keypoints están en el frame original. Los keypoints
mantienen el orden COCO canónico y conservan su confianza aunque sea menor al
umbral usado por el visualizador.

**Productor canónico**: `Pipeline::enable_bus_poses(node_id)`, feature
`bus-poses`, flag `run_toml --bus-poses`. El publisher usa una cola acotada y
descarta mensajes si está llena para no bloquear inferencia.

**Consumidor**:

```rust
let topic: Topic<PoseMsg> = Topic::poses("cam_north");
let sub = node.subscriber(&topic)?;
while let Some(msg) = sub.try_receive()? {
    for pose in msg.as_slice() {
        println!("frame={} conf={:.2} nose={:?}",
                 msg.frame_index, pose.confidence, pose.keypoints[0]);
    }
}
```

---

### 2.5 `mana/segments/<node>` — `SegmentMsg`

Polígonos de segmentación de un frame. Se publica un mensaje por frame
procesado, incluido `count = 0`, igual que `PoseMsg`.

**Layout** (`src/payload/segment.rs`):

```rust
pub const MAX_SEGMENTS: usize = 128;
pub const MAX_SEGMENT_POINTS: usize = 128;
pub const SEGMENT_CLASS_NAME_LEN: usize = 32;

#[repr(C)] #[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SegmentPoint {
    pub x: f32,
    pub y: f32,
}

#[repr(C)] #[derive(Debug, Clone, Copy, PartialEq)]
pub struct Segment {
    pub class_id: u16,
    pub _pad0: [u8; 2],
    pub class_name: [u8; 32],
    pub confidence: f32,
    pub bbox: [f32; 4],
    pub point_count: u32,
    pub points: [SegmentPoint; 128],
}

#[repr(C)] #[derive(Debug, Clone, Copy)]
pub struct SegmentMsg {
    pub schema_version: u32,
    pub frame_index: u32,
    pub timestamp_ns: u64,
    pub frame_w: u32,
    pub frame_h: u32,
    pub count: u32,
    pub dropped: u32,      // whole segments lost above MAX_SEGMENTS (0 = complete)
    pub segments: [Segment; MAX_SEGMENTS],
}
```

**Coordenadas**: bbox y puntos están en píxeles del frame original. Los
consumidores que dibujan en canvas normalizado dividen por `frame_w` /
`frame_h`.

**Helpers**: `msg.as_slice()`, `segment.points()`,
`segment.class_name_str()`.

**Truncado**: si hay >128 segmentos o >128 puntos por segmento, el productor
conserva los primeros slots válidos y publica un mensaje completo.

**Productor canónico**: `Pipeline::enable_bus_segments(node_id)`, feature
`bus-segments`, flag `run_toml --bus-segments`. Si el resultado principal no
contiene polígonos, el engine usa el primer branch `Task::Segment`.

**Consumidor**:

```rust
let topic: Topic<SegmentMsg> = Topic::segments("cam_north");
let sub = node.subscriber(&topic)?;
while let Some(msg) = sub.try_receive()? {
    for segment in msg.as_slice() {
        println!("frame={} class={} points={}",
                 msg.frame_index, segment.class_name_str(), segment.points().len());
    }
}
```

---

### 2.6 `mana/frames/<node>` — `FrameMsg` (feature `frames`)

Frame decodificado RGB8 crudo, una publicación cada N frames (throttle configurable). **HEAVY**: ~6.22 MB por slot.

**Layout** (`src/payload/frame.rs`, gated `#[cfg(feature = "frames")]`):

```rust
pub const FRAME_MAX_W:     u32   = 1920;
pub const FRAME_MAX_H:     u32   = 1080;
pub const FRAME_MAX_BYTES: usize = 1920 * 1080 * 3;   // 6_220_800

#[repr(u8)] pub enum PixelFormat { Rgb8 = 0, Bgr8 = 1, Gray8 = 2 }

#[repr(C)] #[derive(Clone, Copy)]
pub struct FrameMsg {
    pub schema_version: u32,            // = 1
    pub frame_index:    u32,
    pub timestamp_ns:   u64,
    pub w: u32, pub h: u32,             // ≤ FRAME_MAX_W × FRAME_MAX_H
    pub stride:      u32,               // w * channels
    pub bytes_used:  u32,               // stride * h
    pub pixel_format: u8,               // PixelFormat as u8
    pub _pad: [u8; 7],
    pub buf: [u8; FRAME_MAX_BYTES],
}
```

**Solo `buf[..bytes_used]` es válido**. Resoluciones inferiores al máximo no rellenan el resto; los productores deben zero-fill el tail si el determinismo importa. Helper: `msg.as_bytes() -> &[u8]`.

**Stride**: para RGB8 siempre `w * 3`. Si en el futuro se publica desde un buffer no contiguo (poco probable), revisar el cálculo.

**Truncado**: si `w * h * 3 > FRAME_MAX_BYTES`, el productor del engine warn-loguea y recorta. Si una cámara excede 1920×1080, conviene downscale antes de publicar o bumpear las constantes y la schema_version.

**⚠ Producir requiere `loan_uninit`** — `T::default()` para FrameMsg revienta el stack (6 MB sobre un stack típico de 2 MB).

**Patrón productor** (mirado en [`mana-engine::bus_publisher::publish_frame_job`](../mana-engine/src/bus_publisher.rs)):

```rust
let mut loan = publisher.loan_uninit()?;
unsafe {
    let slot = loan.payload_mut().as_mut_ptr();
    use std::ptr::addr_of_mut;
    addr_of_mut!((*slot).schema_version).write(FrameMsg::SCHEMA_VERSION);
    addr_of_mut!((*slot).frame_index).write(idx);
    addr_of_mut!((*slot).timestamp_ns).write(now_ns());
    addr_of_mut!((*slot).w).write(w);
    addr_of_mut!((*slot).h).write(h);
    addr_of_mut!((*slot).stride).write(w * 3);
    addr_of_mut!((*slot).bytes_used).write(n as u32);
    addr_of_mut!((*slot).pixel_format).write(PixelFormat::Rgb8 as u8);
    addr_of_mut!((*slot)._pad).write([0; 7]);
    let buf = addr_of_mut!((*slot).buf) as *mut u8;
    std::ptr::copy_nonoverlapping(src_bytes.as_ptr(), buf, n);
    if n < FRAME_MAX_BYTES {
        std::ptr::write_bytes(buf.add(n), 0, FRAME_MAX_BYTES - n);
    }
    loan.assume_init()
}
.send()?;
```

**Throttling**: producir 30 fps × 6 MB = 180 MB/s por cámara. Engine expone `--bus-frames-every-n N` para publicar uno de cada N (default 5 → 6 fps efectivos).

**Consumidor** (`Sample` deref a `FrameMsg`):

```rust
let topic: Topic<FrameMsg> = Topic::frames("cam_north");
let sub = node.subscriber(&topic)?;
while let Some(s) = sub.try_receive()? {
    eprintln!("idx={} {}×{} stride={} bytes={}",
              s.frame_index, s.w, s.h, s.stride, s.bytes_used);
    let pixels: &[u8] = s.as_bytes();
    // copiar/decodificar/inspeccionar pixels…
}
```

---

### 2.7 `mana/crops/<node>` — `CropBatchMsg` (feature `crops`)

Crops 224×224 RGB8 por detección, agrupados por frame. Una publicación por frame con detecciones (>0). Tamaño canónico para alimentar clasificadores secundarios.

**Layout** (`src/payload/crop.rs`, gated `#[cfg(feature = "crops")]`):

```rust
pub const CROP_W:     u32   = 224;
pub const CROP_H:     u32   = 224;
pub const CROP_BYTES: usize = 224 * 224 * 3;   // 150_528
pub const MAX_CROPS:  usize = 32;

#[repr(C)] #[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct CropMeta {
    pub det_index:  u16,                 // índice dentro del DetectionMsg del frame
    pub class_id:   u16,
    pub confidence: f32,
    pub src_bbox:   [f32; 4],            // xyxy en coords del frame original
}

#[repr(C)] #[derive(Clone, Copy)]
pub struct CropBatchMsg {
    pub schema_version: u32,             // = 1
    pub frame_index:    u32,
    pub timestamp_ns:   u64,
    pub frame_w:        u32,
    pub frame_h:        u32,
    pub count:          u32,             // ≤ MAX_CROPS
    pub crop_w:         u32,             // = CROP_W (futuro: variable)
    pub crop_h:         u32,             // = CROP_H
    pub pixel_format:   u8,              // 0 = RGB8
    pub _pad:           [u8; 7],
    pub metas:          [CropMeta; 32],
    pub data:           [u8; 32 * 150_528], // 4.82 MB
}
```

**Helpers**:

| Llamada | Qué devuelve |
|---|---|
| `msg.metas()` | `&[CropMeta]` recortado a `count` |
| `msg.crop_bytes(i)` | `&[u8; CROP_BYTES]` del crop `i` (productor: `crop_bytes_mut(i)`) |

**Resize**: el productor del engine usa
`image::imageops::FilterType::Triangle` (~3× más rápido que Lanczos3, suficiente
para clasificación). Cambiarlo en `bus_bridge::results_to_crop_batch_job` si
hace falta más calidad.

**Truncado**: si un frame trae >32 detecciones, las primeras 32 ganan y se
emite warning en logs. Si una bbox queda fuera del frame, se clampa a bounds.

**⚠ Producir requiere `loan_uninit`** — `CropBatchMsg` ocupa 4.82 MB.

**Consumidor**:

```rust
let topic: Topic<CropBatchMsg> = Topic::crops("cam_north");
let sub = node.subscriber(&topic)?;
while let Some(m) = sub.try_receive()? {
    for (i, meta) in m.metas().iter().enumerate() {
        let pixels: &[u8] = m.crop_bytes(i);  // 224 * 224 * 3
        // alimentar clasificador, guardar, mostrar…
    }
}
```

---

### 2.8 `mana/control/<node>` — reservado

`Kind::Control` está reservado en el enum (ver [`src/topic.rs`](src/topic.rs)) y
[`Topic::control(node_id)`](src/topic.rs) existe, pero **no hay payload
definido aún**. El primer uso (probablemente `mana-supervisor` enviando
`{reload, pause, restart, shutdown}` a un nodo) define la struct, le pone
`schema_version`, y la añade a `payload/mod.rs`.

Convención sugerida cuando llegue el momento: `ControlMsg { schema_version:
u32, kind: u8 (Reload|Pause|Resume|Restart|Shutdown), _pad: [u8;3],
issued_at_ns: u64, parameter: [u8; 192] }`. Bajo feature `control`.

---

## 3. API común — publisher / subscriber

Todas las llamadas pasan por **un único `Node` por proceso** (singleton
`OnceLock`). No crees nodos extra.

```rust
use mana_bus::{Node, Topic};

let node = Node::current()?;                                   // singleton
```

### 3.1 Construcción de topics

Constructores específicos:

```rust
Topic::<CriticalEventMsg>::events     ("cam_north")     // mana/events/cam_north
Topic::<PulseSnapshotMsg>::pulse      ("cam_north")     // mana/pulse/cam_north
Topic::<DetectionMsg>::detections     ("cam_north")     // mana/detections/cam_north
Topic::<DetectionMsg>::detections_for_source("edge", "cam_north")
                                                           // mana/detections/edge/cam_north
Topic::<PoseMsg>::poses               ("cam_north")     // mana/poses/cam_north
Topic::<SegmentMsg>::segments         ("cam_north")     // mana/segments/cam_north
Topic::<FrameMsg>::frames             ("cam_north")     // mana/frames/cam_north     [feature]
Topic::<CropBatchMsg>::crops          ("cam_north")     // mana/crops/cam_north      [feature]
Topic::<ControlMsg>::control          ("cam_north")     // mana/control/cam_north    [futuro]
```

Genérico:

```rust
Topic::<T>::new(Kind::Custom("rois"), "cam_north")      // mana/rois/cam_north
Topic::<T>::from_name("mana/custom/whatever")           // construcción libre
```

`Topic<T>` es un handle barato (un `String` + `PhantomData<T>`). Clonable, sin
alocación adicional al usarlo.

### 3.2 Publisher

```rust
let pubsh: Publisher<CriticalEventMsg> = node.publisher(&topic)?;
```

Tres caminos para emitir:

**(a) Shortcut por valor — solo para payloads pequeños** (≤ algunos KB):

```rust
pubsh.send(CriticalEventMsg::error("decode", "EOF"))?;   // copia T al slot
```

**(b) `loan` + `write` + `send`** — útil cuando quieres construir el slot fuera
del thread donde lo envías:

```rust
let mut loan = pubsh.loan()?;
loan.write(my_msg);                 // *payload_mut() = my_msg
loan.send()?;
```

**(c) `loan_uninit` + escritura por puntero + `assume_init`** —
**obligatorio para payloads multi-megabyte** (`FrameMsg`, `CropBatchMsg`,
`PulseSnapshotMsg` en algunos casos). Evita materializar `T::default()` en el
stack.

```rust
let mut loan = pubsh.loan_uninit()?;
unsafe {
    let slot = loan.payload_mut().as_mut_ptr();
    // ¡cada byte debe quedar escrito antes de assume_init!
    std::ptr::addr_of_mut!((*slot).schema_version).write(T::SCHEMA_VERSION);
    // …
    loan.assume_init()
}.send()?;
```

**Safety**: el patrón `addr_of_mut!` evita formar referencias a memoria no
inicializada. Si dejas un campo sin escribir, hay UB al leerlo desde el
consumidor.

**Multi-publisher**: varios procesos pueden abrir el mismo `mana/<kind>/<node>`
si comparten el `T`. Útil para handovers de cámara. iceoryx2 lo permite por
defecto.

### 3.3 Subscriber

```rust
let sub: Subscriber<CriticalEventMsg> = node.subscriber(&topic)?;
while let Some(sample) = sub.try_receive()? {
    // sample: Sample<T> que deref-ea a &T
    println!("{}", sample.message_str());
}
```

- `try_receive()` no bloquea — devuelve `Ok(None)` si no hay sample.
- El `Sample<T>` mantiene viva la referencia al slot SHM; al droparse libera
  el chunk. **No clones el payload** dentro de un bucle apretado: lo importante
  ya está en SHM, accede por `&*sample`.
- No hay método `receive_blocking`. Si quieres esperar, haz spin + sleep o
  ate el `Sample<T>` a un waitset de iceoryx2 (no expuesto en el wrapper aún —
  añadirlo cuando aparezca el primer caso real).

### 3.4 Identidad del servicio + multiplicidad

- Un proceso puede tener **múltiples publishers/subscribers del mismo servicio**.
  Cuesta SHM extra pero no rompe nada.
- Un servicio se cierra cuando **todos** los publishers y subscribers cierran.
  Los segmentos `/dev/shm/iceoryx2_*` se limpian en ese momento.
- Si el productor crashea, iceoryx2 deja los segmentos hasta que se reinicie
  un consumidor con el mismo nombre (recovery automático).

---

## 4. Discovery

```rust
use mana_bus::discovery::{list_mana_services, ServiceInfo};

let all = list_mana_services(&[])?;                       // todo bajo mana/
let only = list_mana_services(&["pulse", "detections"])?; // whitelist por kind
for s in only {
    println!("{}  kind={}  node={}", s.name, s.kind, s.node_id);
}
```

`ServiceInfo`:

```rust
pub struct ServiceInfo {
    pub name:    String,   // mana/pulse/cam_north
    pub kind:    String,   // pulse
    pub node_id: String,   // cam_north, or edge_node/cam_north for 4-segment topics
}
```

**Patrón aggregator**: pollea cada 1–2 s, calcula deltas, mantén el set en
memoria.

Ejemplo de aggregator es [`examples/discover.rs`](examples/discover.rs).

Sin waitsets en el wrapper aún → discovery es polling. Suficiente para
entornos de cámaras donde los nodos van/vienen con cadencia de segundos.

---

## 5. Features

`mana-bus`:

| Feature | Activa |
|---|---|
| (default) | events + pulse + detections + poses + topic/discovery API |
| `frames` | tipo `FrameMsg` y constants |
| `crops` | tipo `CropBatchMsg` y constants |

Combinables. Sin feature activa todavía se puede subscribir a topics de frames/crops solo con tipo `Topic<()>` para detectar presencia, pero no decodificar el payload.

`mana-engine` (cliente principal del bus):

| Feature | Activa | Implica |
|---|---|---|
| `bus` | Acceso bruto a `mana-bus` | `dep:mana-bus` |
| `bus-detections` | `Pipeline::enable_bus_detections` + publisher | `bus` |
| `bus-poses` | `Pipeline::enable_bus_poses` + publisher | `bus` |
| `bus-frames` | `Pipeline::enable_bus_frames` + publisher | `bus` + `mana-bus/frames` |
| `bus-crops` | `Pipeline::enable_bus_crops` + publisher | `bus` + `mana-bus/crops` |
| `pulse` | Observatorio embebido | `dep:mana-pulse` |
| `pulse-bus` | Publisher de pulse | `pulse` + `mana-pulse/bus` + `dep:mana-bus` |

---

## 6. Errores

Todo retorna `Result<_, ManaBusError>` (`src/error.rs`):

| Variante | Cuándo |
|---|---|
| `InvalidServiceName(name, why)` | El service name fue rechazado por iceoryx2 (chars reservados, demasiado largo, etc.) |
| `NodeCreate(why)` | Falló crear el `Node` singleton (SHM no escribible, dir inválido, kernel limits) |
| `ServiceOpen { name, reason }` | `open_or_create` del servicio falló (tipo incompatible, lock, OOM) |
| `PublisherCreate(name, why)` / `SubscriberCreate(name, why)` | port build error |
| `Loan(why)` | `loan()`/`loan_uninit()` falló — típicamente backpressure (no hay slots libres) |
| `Send(why)` | `send()` falló — receiver gone o SHM fatal |
| `Receive(why)` | `try_receive()` falló — SHM fatal |

**Política sugerida en hot paths**: log con `tracing::warn`, drop del mensaje,
no crashees el productor. Los publishers en `mana-engine` siguen esta política
(`bus_publisher.rs`).

---

## 7. Convenciones del wire format

1. **Cada payload empieza con `schema_version: u32`** e implementa
   [`BusPayload`](src/payload/schema.rs). En el mismo host, iceoryx2 rechaza
   por `TypeId` cualquier publisher/subscriber con layout distinto (falla en
   cerrado). Para bytes que llegan de fuera (el puente Zenoh) o durante un
   upgrade con versiones mezcladas, valida **antes de reinterpretar** con
   [`check_schema`](src/payload/schema.rs), que comprueba tamaño exacto Y
   versión:

   ```rust
   use mana_bus::payload::check_schema;
   if let Err(e) = check_schema::<ExpectedMsg>(&bytes) {
       tracing::warn!(error = %e, "schema rejected — dropping");
       continue;
   }
   let msg: ExpectedMsg = bytemuck::pod_read_unaligned(&bytes);
   ```

   El ingress de `mana-bus-zenoh` ya aplica esto a cada sample cross-host.

2. **Bump `SCHEMA_VERSION` ante cualquier cambio incompatible de layout** —
   añadir/quitar un campo o redimensionar un array. Cambia el tamaño, así que
   lo detectan tanto `check_schema` como el `TypeId` de iceoryx2; el bump
   explícito ayuda a diagnosticar.

   **Excepción forward-compatible (NO bumpear):** reutilizar un campo de
   padding reservado que siempre fue cero, dándole un default compatible —
   p.ej. `_pad: u32` → `dropped: u32`, donde `0` mantiene la semántica vieja
   ("sin pérdida"). El tamaño y el `TypeId` no cambian, productores viejos y
   nuevos siguen interoperando, y bumpear ahí los desconectaría sin necesidad.

3. **Strings como `[u8; N]`** — escribir con
   [`truncate_into`](src/payload/mod.rs) (preserva frontera UTF-8, añade
   elipsis `…` si trunca). Leer con [`read_str`](src/payload/mod.rs).
   Convención de tamaños:
   - Source / metric name: 32–48 B
   - Mensaje corto: 128 B (eventos en pulse) o 192 B (eventos críticos)
   - `node_id`: 48 B

4. **Slots fixed-cap + `_used`/`count`**. Convención de campos:
   - `count` o `_used` indican cuántos slots son válidos.
   - El subscriber DEBE iterar solo `[..count]` — el resto está zero-init pero
     no es semánticamente válido.

5. **Timestamps**: `u64` con nanosegundos desde UNIX epoch. Helper recomendado:

   ```rust
   fn now_ns() -> u64 {
       use std::time::{SystemTime, UNIX_EPOCH};
       SystemTime::now()
           .duration_since(UNIX_EPOCH)
           .map(|d| d.as_nanos() as u64)
           .unwrap_or(0)
   }
   ```

6. **Padding `_pad`** explícito antes de campos `u64`/`f64` para mantener
   alineación natural en `#[repr(C)]` sin sorpresas entre arquitecturas. No
   eliminar `_pad` sin recalcular layout.

7. **Tamaños canónicos `pixel_format = 0` = RGB8**. Todos los payloads de
   imagen comparten la convención. Bgr8/Gray8 reservados.

---

## 8. Recetas — añadir pub/sub/canal

### 8.1 Subscriber nuevo a un canal existente

```rust
use mana_bus::{Node, Topic};
use mana_bus::payload::DetectionMsg;

fn main() -> anyhow::Result<()> {
    let node  = Node::current()?;
    let topic = Topic::<DetectionMsg>::detections("cam_north");
    let sub   = node.subscriber(&topic)?;

    loop {
        while let Some(m) = sub.try_receive()? {
            if m.schema_version != DetectionMsg::SCHEMA_VERSION {
                tracing::warn!(got = m.schema_version, "skip mismatched schema");
                continue;
            }
            for det in m.as_slice() {
                println!("frame={} cls={} conf={:.2}",
                         m.frame_index, det.class_id, det.confidence);
            }
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
}
```

### 8.2 Publisher síncrono nuevo (payload pequeño)

```rust
use mana_bus::{Node, Topic};
use mana_bus::payload::CriticalEventMsg;

fn raise(source: &str, msg: &str) -> anyhow::Result<()> {
    let node = Node::current()?;
    let topic = Topic::<CriticalEventMsg>::events(&mana_bus::node_id_default());
    let pubsh = node.publisher(&topic)?;
    pubsh.send(CriticalEventMsg::warn(source, msg))?;
    Ok(())
}
```

### 8.3 Publisher async/heavy (payload >1 MB)

Mira [`crates/mana-engine/src/bus_publisher.rs::FramePublisher`](../mana-engine/src/bus_publisher.rs) como template. Resumen:

1. **Thread propio** (porque `Publisher<T>` es `!Sync`).
2. **`mpsc::sync_channel(N)`** con N pequeño (2–4) para back-pressure.
3. **Item del canal = job heap** (`Vec<u8>` interno), NO el payload completo
   por valor.
4. **One-shot ready signal** (`sync_channel(1)`) entre el thread principal y
   el worker para propagar el resultado del `node.publisher(&topic)`.
5. **Dentro del worker**: `loan_uninit` → escritura por `addr_of_mut!` →
   `assume_init` → `send()`. Si falla, `tracing::warn!` y sigue.
6. **`try_send` no bloqueante** en el productor. Drop al lleno (best-effort).
7. **`Drop` impl** que cierra el canal y hace `join()`.

### 8.4 Canal nuevo con payload propio

1. **Decidir gate**: ¿siempre disponible (como events/detections) o feature
   opt-in (como frames/crops)?

2. **Crear `src/payload/<kind>.rs`** con:
   - Const `SCHEMA_VERSION: u32 = 1`.
   - `#[repr(C)] #[derive(Clone, Copy)]` + manual `Debug` si el struct es
     enorme (no derives `Debug` para arrays multi-MB — formatea con `<…>`).
   - `Default` zero-fill explícito (no `#[derive(Default)]` cuando hay arrays
     grandes; el derive llama recursivamente).
   - Helpers `as_slice`/`as_bytes`/`<field>_str` según aplique.
   - Caps explícitas (`MAX_FOO`, `FOO_BYTES`, …).

3. **Wire en `src/payload/mod.rs`**:
   ```rust
   #[cfg(feature = "<kind>")] mod <kind>;
   #[cfg(feature = "<kind>")] pub use <kind>::*;
   ```

4. **Constructor en `src/topic.rs`** si el kind es estándar:
   ```rust
   impl Kind { /* añadir variante */ }
   impl<T> Topic<T> {
       pub fn <kind>(node_id: &str) -> Self { Self::new(Kind::<Kind>, node_id) }
   }
   ```
   Si el kind es ad-hoc, usar `Topic::new(Kind::Custom("..."), node_id)` sin
   tocar el enum.

5. **Test round-trip** en `tests/<kind>_roundtrip.rs`. Plantilla: cualquiera
   de [`tests/frame_roundtrip.rs`](tests/frame_roundtrip.rs) o
   [`tests/crop_batch_roundtrip.rs`](tests/crop_batch_roundtrip.rs). Patrón:
   - `loan_uninit` si T > 1 MB, `loan` + `write` si es pequeño.
   - Patrón de bytes determinista en el productor.
   - Subscriber con timeout de 2 s para no colgar en CI sin SHM.
   - Skip-on-no-SHM en lugar de panic (env CI sin `/dev/shm`).

6. **Update este doc** con la sección 2.x del nuevo canal.

7. **Si se publica desde el engine**: añadir feature `bus-<kind>` en
   `mana-engine/Cargo.toml`, payload bridge en `bus_bridge.rs`, worker en
   `bus_publisher.rs`, método `enable_bus_<kind>` en `engine.rs`, flag en
   `run_toml.rs`. Espejo exacto del bloque de frames/crops.

---

## 9. Operación — SHM, containers, cleanup

### Linux / macOS

- iceoryx2 usa POSIX SHM. En Linux los segmentos viven en `/dev/shm/`:
  ```bash
  ls -la /dev/shm/ | grep iceoryx2
  ```
- Los segmentos se nombran `iceoryx2_<hash>_<service>` o similar. No los
  borres a mano — déjalos al ciclo de vida de iceoryx2.

### Permisos

- El proceso necesita escritura en `/dev/shm/`. En sistemas con `tmpfs`
  montado restrictivo, ajusta el `tmpfs` o usa `--ipc=host` (containers).
- `Node::current()` falla con `NodeCreate(...)` si no hay permisos. Ese error
  es accionable: revisar mountpoints + uid.

### Containers / pods

- Para que dos containers en la misma máquina compartan el bus, deben
  compartir el namespace IPC y el `/dev/shm`:
  - Docker: `--ipc=host` o `--ipc=container:<other>`.
  - Compose: `ipc: host` o `ipc: shareable`/`service:<name>`.
  - Kubernetes: `hostIPC: true` (con la salvedad de seguridad correspondiente).
- Cross-host es **explícitamente fuera de scope** para `mana-bus` mismo —
  el SHM no atraviesa hosts. Para federar entre cajas edge usar el bridge
  separado [`mana-bus-zenoh`](../mana-bus-zenoh/README.md): un proceso por
  caja que espeja `mana/<kind>/<node>` sobre Zenoh peer-to-peer.

### Windows

- iceoryx2 0.5 documenta soporte Windows experimental. **mana-vision se
  desarrolla bajo Linux**; Windows queda como best-effort.

### Cleanup tras crash

- Si un productor crashea, iceoryx2 marca el publisher como dead pero
  conserva los segmentos hasta que un consumidor "renace" el servicio o
  hasta reboot.
- Si quieres reset completo durante desarrollo:
  ```bash
  sudo rm /dev/shm/iceoryx2*    # peligroso si hay nodos vivos
  ```
- En entornos productivos, confiar en el restart automático de
  `mana-supervisor` (cuando exista) o systemd.

### Footprint

- VSZ del proceso refleja la pre-alocación de SHM (espacio virtual). RSS
  solo crece cuando se escribe en los slots.
- `ps -o rss,vsz -p <pid>` da números reales. Espera VSZ alto sin pánico.

### Budget SHM — planificación de capacidad

iceoryx2 pre-aloca **~8 slots por publisher** (default `MAX_PUBLISHERS × HISTORY_SIZE`).
El consumo total por proceso es `slot_size × 8 × n_publishers_distintos`.

| Kind | Slot | × 8 slots | Notas |
|---|---:|---:|---|
| `events` | ~240 B | ~2 KB | despreciable |
| `pulse` | ~17 KB | ~136 KB | un publisher por nodo |
| `detections` | ~6 KB | ~48 KB | uno por nodo |
| `poses` | ~58 KB | ~464 KB | uno por nodo |
| `frames` | **6.22 MB** | **49.8 MB** | HEAVY |
| `crops` | **4.82 MB** | **38.6 MB** | HEAVY |

**Total por cámara, full stack (events+pulse+detections+frames+crops)**: ~88 MB SHM.

| Cámaras | SHM total | RAM mínima recomendada |
|---:|---:|---:|
| 1 | ~88 MB | 4 GB |
| 4 | ~352 MB | 8 GB |
| 8 | ~704 MB | 16 GB |

**Reglas operativas**:

- **No activar `bus-frames` en cajas con menos de 8 GB de RAM.** Un Jetson
  Nano (4 GB) compila el engine sin la feature; un i7 Iris Xe (16 GB+) está
  cómodo con 4 cámaras. Para 8+ cámaras, ir a 32 GB.
- `bus-crops` solo es ~13% menos pesado que `bus-frames` — el corte sigue
  siendo "≥8 GB" si vas a habilitarlo.
- `bus-detections` y `pulse-bus` se pueden activar siempre: <1 MB total
  incluso con 8 cámaras.
- Si necesitas frames en una caja modesta, ya hay roadmap para
  `--bus-frames-max-side` (downscale antes de publicar) — abrir issue si
  bloquea un deployment.

---

## Anexo — referencias rápidas

| Quiero… | Mira |
|---|---|
| Definición de payloads | [`src/payload/`](src/payload/) |
| Constructores de topic | [`src/topic.rs`](src/topic.rs) |
| API publisher / loan_uninit | [`src/publisher.rs`](src/publisher.rs) |
| API subscriber | [`src/subscriber.rs`](src/subscriber.rs) |
| Discovery | [`src/discovery.rs`](src/discovery.rs) |
| Plantilla worker async pesado | [`crates/mana-engine/src/bus_publisher.rs`](../mana-engine/src/bus_publisher.rs) |
| Bridge `Results → DetectionMsg` | [`crates/mana-engine/src/bus_bridge.rs`](../mana-engine/src/bus_bridge.rs) |
| Wire-up de `enable_bus_*` en Pipeline | [`crates/mana-engine/src/engine.rs`](../mana-engine/src/engine.rs) |
| Ejemplo pub/sub end-to-end | [`examples/echo.rs`](examples/echo.rs) |
| Discovery aggregator | [`examples/discover.rs`](examples/discover.rs) |
| Test round-trip plantilla | [`tests/frame_roundtrip.rs`](tests/frame_roundtrip.rs) |
