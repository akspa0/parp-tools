# Phase 1 Data Model — Epic 323 Harvest Path Consolidation

**Date**: 2026-12-17
**Input**: [spec.md](spec.md), [research.md](research.md)

## Entities

### D316 frame (the wire format)

| Field | Type | Notes |
|---|---|---|
| magic | 4 bytes | `D316` |
| body_len | uint32 LE | the body length |
| header_len | uint32 LE | the header length |
| header | UTF-8 JSON | the frame header (33 required fields) |
| payload | raw bytes | the signal payload |
| sentinel | 4 bytes | `ENDS` |

### DonorArchiveStore (the zarr writer)

| Member | Notes |
|---|---|
| `open_revision(build_id, ...)` | open a revision |
| `write_frame(rev, frame)` | write one frame |
| `finalize(rev)` | finalize the revision |

### DonorZarrArray / PlainZarrArray (the zarr readers)

| Member | Notes |
|---|---|
| `Open(path)` | read `zarr.json` |
| `ReadPrefix(prefix)` | read a tile/chunk payload |

### DonorArchiveAddress (the address grammar)

| Field | Notes |
|---|---|
| `build_id` | the build |
| `map` | the map |
| `tile_x` / `tile_y` | the tile |
| `chunk` | the chunk (0..255) or null |
| `kind` | the signal kind |
| `cell` | the cell (0..80) or null |

### Signal kind (the contract)

| Field | Notes |
|---|---|
| `kind` | the signal name |
| `dtype` | the dtype |
| `shape` | the shape |
| `required` | the 33 required kinds |

## Relationships

```mermaid
flowchart LR
    C["Client MPQ/CASC"] --> E["C# donor-archive-export"]
    E --> F["D316 frames"]
    F --> S["Python v316_dataset.py build"]
    S --> Z["zarr archive"]
    Z --> R["C# DonorZarrArray / Python PlainZarrArray"]
    Z --> A["C# DonorArchiveAddress / Python contracts.py"]
```
