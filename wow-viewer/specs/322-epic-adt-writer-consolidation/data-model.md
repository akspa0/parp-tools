# Phase 1 Data Model — Epic 322 ADT Writer Consolidation

**Date**: 2026-12-17
**Input**: [spec.md](spec.md), [research.md](research.md)

## Entities

### LkAdtData (the typed ADT model)

| Field | Notes |
|---|---|
| `Chunks` | 256 MCNK chunks (MCVT, MCNR, MCAL, MCLY, MCCV, MH2O, MCRF, …) |
| `Textures` | MTEX texture names |
| `Placements` | MDDF / MODF |
| `Header` | the ADT header |

### LkAdtWriter (the base writer)

| Member | Notes |
|---|---|
| `Write(LkAdtData, path)` | the base write |
| `PatchMcnkHeader` | the MCNK position relocation hook |
| `WriteBytePreserving` | the byte-preserving mode |

### AdtTerrainWriter (the terrain patch writer)

| Member | Notes |
|---|---|
| `PatchTerrain(...)` | the terrain patch |

### ContiguousRegionWriter (the region writer)

| Member | Notes |
|---|---|
| `WriteTile(...)` | the region write + perimeter blend |

### Spec-specific adapter

| Member | Notes |
|---|---|
| `BuildModel(...)` | build the `LkAdtData` |
| `Write(...)` | call the base writer |

## Relationships

```mermaid
flowchart LR
    A["Spec-specific adapter"] --> M["LkAdtData model"]
    M --> B["LkAdtWriter (base)"]
    B --> O["output ADT"]
    T["AdtTerrainWriter"] --> B
    R["ContiguousRegionWriter"] --> B
    E["Era converter (reader)"] --> M
```
