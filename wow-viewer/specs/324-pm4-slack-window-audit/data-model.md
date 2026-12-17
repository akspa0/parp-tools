# Data Model — Spec 324 PM4 Slack, Window and MPRR-Z Audit

**Date**: 2026-12-17 | **Spec**: [spec.md](spec.md) | **Plan**: [plan.md](plan.md)

All entities are read-only report rows; no production model is changed.

## SlackFieldAudit

| Field | Type | Notes |
|---|---|---|
| `chunk` | string | e.g. `MSHD`, `MSLK`, `MPRL`, `MSUR`, `MPRR` |
| `field` | string | e.g. `MSHD.zero0`, `MSLK.0x02`, `MPRL.0x06`, `MSUR.0x03`, `MPRR.leaf.0x06`, `MSHD.a` |
| `offset` | int | byte offset within the record |
| `width` | int | bytes |
| `expected` | string | the constant the doc claims |
| `distinctValues` | int | observed distinct values across the corpus |
| `counts` | map<string,int> | value → count (top N + `other`) |
| `outliers` | list<{file,tile,value}> | files that differ from the majority |
| `disposition` | string | `constant` / `signal` / `insufficient-data` |
| `rival` | string? | named rival when `signal` |

## ChunkCoverageReport

| Field | Type | Notes |
|---|---|---|
| `file` | string | PM4 file name |
| `tile` | string | `x_y` |
| `fileSize` | int | bytes |
| `chunkCoveredBytes` | int | sum of chunk headers + payloads |
| `uncoveredRanges` | list<{offset,length,hex}> | any gap between chunks |
| `chunkSizeMismatches` | list<{chunk,declared,recordSum}> | chunk size vs record sum |
| `disposition` | string | `covered` / `gap` / `stub` |

## MprrZReport

| Field | Type | Notes |
|---|---|---|
| `tile` | string | `x_y` |
| `mprrLeafTypes` | map<string,int> | leaf type → count |
| `liquidHeights` | list<float> | distinct liquid heights |
| `mprlCount` | int | MPRL records |
| `mprlZResidual` | {mean,max,count} | MPRL Z − ADT terrain Z at the contact |
| `placementZResidual` | {mean,max,count} | placement Z − ADT terrain Z |
| `leafHeightSignal` | map<string,{corr,control}> | leaf type `0x19`/`0x29`/`0x20` vs terrain Z |
| `disposition` | string | `no-z` / `z-signal` / `no-companion-adt` |

## WindowLayoutReport

| Field | Type | Notes |
|---|---|---|
| `file` | string | PM4 file name |
| `tile` | string | `x_y` |
| `msurCount` | int | MSUR entries |
| `msviContiguous` | bool | windows cover MSVI back-to-back |
| `mslkContiguous` | bool | windows cover MSLK back-to-back |
| `gaps` | list<{msurIndex,kind,start,end}> | gap/overlap in MSVI or MSLK |
| `msvtFirstUseOrder` | bool | MSVT indices in first-use order |
| `disposition` | string | `contiguous` / `gap` / `no-objects` |

## MshdRectangleReport

Reuses the existing `mshd-rectangle` / `mshd-rectangle-origin` probe output: per tile group,
`a`/`b`/`c` values, fitted rectangle, residual, object-extent correlation, and whether `b` is
constant over the group.

## ClaimReconciliation

| Field | Type | Notes |
|---|---|---|
| `source` | string | `titi-what-is-left` / `titi-ruled-out` / `spec279-ledger` |
| `item` | string | the open question or ruled-out line |
| `owningSpec` | string | `279` / `306` / `324` / `none` |
| `probeId` | string? | registered probe command or `none` |
| `disposition` | string | `probe` / `already-closed` / `ruled-out` / `deferred` |

## MprrTerrainSignalReport

| Field | Type | Notes |
|---|---|---|
| `tile` | string | `x_y` |
| `mprrCellTypes` | map<string,int> | walkable/steep/covered/liquid counts |
| `mcalMclyCorr` | {corr,control} | MPRR cell mask vs MCAL/MCLY layer masks |
| `minimapCorr` | {corr,control} | vs minimap luminance/gradient |
| `mcnrCorr` | {corr,control} | vs MCNR normal Z |
| `terrainMeshCorr` | {corr,control} | vs the ADT terrain mesh |
| `steepDisagreement` | {count,mprrHigher,wdlHigher} | MPRR steep vs WDL-derived steep |
| `rival` | string | e.g. "both derive from the same ADT normals" |
| `disposition` | string | `correlated` / `not-correlated` / `no-companion-adt` |
