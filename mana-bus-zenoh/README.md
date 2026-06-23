# `mana-bus-zenoh` — bridge cross-host para mana-bus

`mana-bus` federa local-mente vía iceoryx2 SHM (zero-copy, sin daemon),
pero por diseño **no atraviesa hosts** (ver
[`PROTOCOL.md`](../mana-bus/PROTOCOL.md) §9). Este crate es el escape:
un proceso `mana-bus-zenoh` por caja que conecta el SHM local a una red
[Zenoh](https://zenoh.io) peer-to-peer.

> Análogo a `ros2 bridge` / `rosbridge_server` en ROS o a un DDS gateway.

## Qué hace

```
caja A (cámara)                                  caja B (supervisor)
─────────────────────                            ──────────────────────
mana-engine                                       mana-supervisor
   │ publica en SHM                                  │ subscribe SHM
   ▼                                                 ▲
mana/events/cam_north                               mana/events/cam_north
   │                                                 │
   ▼                                                 │
mana-bus-zenoh ──── Zenoh peer (TCP) ────▶ mana-bus-zenoh
   (egress)                                        (ingress)
```

Por defecto, cada instancia hace **ambos sentidos**:

- **Egress**: descubre `mana/<kind>/<node>` locales y los re-publica sobre
  Zenoh con la misma key expression.
- **Ingress**: subscribe a `mana/<kind>/*` en Zenoh, re-publica cada
  sample en SHM local bajo el mismo topic.

El loop prevention se hace por `HashSet<(kind, node_id)>` de servicios
"ingressed": egress se salta esos para no re-publicar lo que metió él
mismo.

## Topics soportados (v1)

| Kind | Payload | Tamaño | Por qué v1 |
|---|---:|---:|---|
| `events` | `CriticalEventMsg` | 240 B | esencial, baratísimo |
| `detections` | `DetectionMsg` | ~6 KB | metadatos de inferencia |
| `poses` | `PoseMsg` | ~58 KB | OK por LAN |
| `segments` | `SegmentMsg` | ~136 KB | polígonos de segmentación |
| `pulse` | `PulseSnapshotMsg` | ~17 KB | observabilidad |

**Fuera de v1**:

| Kind | Tamaño | Por qué |
|---:|---:|---|
| `frames` | 6.22 MB/msg | 30 fps × 4 cams = 0.7 GB/s. Sin downscale, insano. |
| `crops` | 4.82 MB/msg | Misma escala. |

Hay features `frames` / `crops` que compilan los handlers pero el
roadmap los activará junto a `--bus-frames-max-side N` (downscale antes
de publicar).

## Quickstart — 2 cajas

```bash
# caja A (cámara)
cargo run -p mana-bus-zenoh --release -- \
    --listen tcp/0.0.0.0:7447 \
    --kinds events,detections,poses,segments,pulse

# caja B (supervisor)
cargo run -p mana-bus-zenoh --release -- \
    --listen tcp/0.0.0.0:7447 \
    --connect tcp/A_IP:7447 \
    --kinds events,detections,poses,segments,pulse

# desde B, el supervisor lee mana/events/cam_north y ve los topics
# como si fueran locales.
```

Si están en la misma LAN sin firewall que bloquee multicast, **se
descubren solas**: `mana-bus-zenoh --listen tcp/0.0.0.0:7447` en ambas
es suficiente.

## Quickstart — un solo host, dos procesos

Útil para smoke local sin red real:

```bash
# T1 — bridge A
MANA_NODE_ID=cam_north \
  cargo run -p mana-bus-zenoh -- \
    --listen tcp/127.0.0.1:17447 --kinds events

# T2 — bridge B
MANA_NODE_ID=supervisor \
  cargo run -p mana-bus-zenoh -- \
    --listen tcp/127.0.0.1:17448 \
    --connect tcp/127.0.0.1:17447 --kinds events

# T3 — publicar un evento local
cargo run -p mana-bus --example echo -- \
    events-pub-level error cam_north "smoke"

# T4 — consumir
cargo run -p mana-bus --example echo -- sub cam_north
# esperado: [2] cam_north error smoke
```

## Configuración TOML

```toml
egress = true
ingress = true
kinds = ["events", "detections", "poses", "segments", "pulse"]
listen = ["tcp/0.0.0.0:7447"]
connect = ["tcp/192.168.1.20:7447"]
poll_ms = 1000
```

CLI flags (`--listen`, `--connect`, `--kinds`, `--no-egress`,
`--no-ingress`) sobreescriben el TOML campo a campo.

## Wire format

El payload sobre la red es `[Header (8 B) || repr(C) bytes]`:

```
+--------+--------+--------+--------+--------+--------+--------+--------+
|  'M'   |  'B'   |  'O'   |  'X'   | kind   |       padding         |
+--------+--------+--------+--------+--------+--------+--------+--------+
```

- `kind`: `0=events`, `1=detections`, `2=poses`, `3=pulse`,
  `4=frames`, `5=crops`, `6=segments`.
- El resto del buffer es el struct `repr(C) Copy` tal cual.

**No re-serializamos a JSON** intencionalmente: los consumidores son
otras cajas mana-vision, y JSON cuesta CPU + rompe la promesa de
"un wire format único". Si en el futuro hace falta interop con
Foxglove/Grafana etc., abriremos un kind `*-json` paralelo.

## Riesgos en producción

- **No exponer el puerto Zenoh a internet.** v1 no tiene auth ni TLS.
  Usar VPN (WireGuard) o un firewall por delante.
- **Bridges en cajas con productores nativos**: el bridge crea
  publishers SHM al hacer ingress. Si en la misma caja ya hay un
  productor nativo del mismo `(kind, node_id)`, hay multi-publisher
  conflict. Mantener el bridge en cajas que SON consumidoras.
- **`node_id` debe ser único entre cajas**. Si dos cajas tienen una
  cámara llamada `cam_north`, los samples se mezclan en el topic
  `mana/events/cam_north`. Convención: `cam_north_box1`, etc.
- **Multicast bloqueado**: en redes corporativas, usar `--connect`
  unicast en lugar de discovery automática.
- **Network partition**: Zenoh reconecta automático, pero los samples
  en vuelo se pierden. Best-effort, sin retransmit. Es lo correcto
  para visión (frames viejos no sirven).

## Diferencia con `mana-bus` puro

| Aspecto | `mana-bus` | `mana-bus-zenoh` |
|---|---|---|
| Transporte | SHM POSIX local | TCP/UDP sobre LAN |
| Latencia | µs | ms |
| Daemon | ninguno | un proceso bridge por caja |
| Discovery | iceoryx2 (mismo host) | Zenoh multicast / connect explícito |
| Wire | `repr(C) Copy` zero-copy | `[Header 8 B || repr(C) bytes]` |
| Cross-host | ❌ por diseño | ✅ |
| Auth | irrelevante (SHM = mismo uid) | ❌ v1, roadmap TLS |

## Roadmap

- `--bus-frames-max-side N`: downscale antes de publicar a Zenoh.
- Kind paralelo `*-json` para interop con Foxglove/Grafana.
- Auth + TLS (Zenoh soporta ambos vía config).
- Router central (Zenoh router) para topologías large-scale donde el
  peer mesh sea caro.
- Health topic propio: `mana/events/<bridge_id>` con heartbeat +
  counters de samples forwardeados.

## Tests

```bash
cargo test -p mana-bus-zenoh
```

- Unit: encode/decode del wire format (4 tests), config TOML (3 tests).
- Integration: `tests/loopback.rs` levanta dos bridges en el mismo
  proceso (puertos `17447`/`17448`), publica en SHM, verifica que el
  sample re-emerge tras el round-trip Zenoh.
