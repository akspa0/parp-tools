# Probe Contracts — Spec 324 PM4 Slack, Window and MPRR-Z Audit

**Date**: 2026-12-17 | **Spec**: [spec.md](../spec.md) | **Plan**: [plan.md](../plan.md)

All probes are read-only C# commands in `WowViewer.Tool.Inspect`, registered in
`specs/279-decode-pm4-format/evidence/research-manifest.json`. They write only under
`wow-viewer/output/pm4-research/` and the owning spec's `evidence/`.

## Common CLI shape

```text
wowviewer-inspect pm4 <probe> --input <pm4 file|directory> [--adt-dir <dir>] [--wdl <file>]
                       [--minimap-dir <dir>] [--output <json>] [--tiles <x_y,...>]
```

- `--input` is a directory (the 616-file corpus) or one file.
- `--output` is a JSON receipt; when omitted the summary prints to stdout.
- Exit 0 when the probe completes (even with negative findings); exit 2 on bad arguments.
- Every probe reports `files`, `tiles`, `skipped` with a named reason per skip.

## US1 — `pm4 slack-field-audit`

```text
wowviewer-inspect pm4 slack-field-audit --input <corpus dir> --output <json>
```

Output: `SlackFieldAudit[]` (see `data-model.md`). Fields: MSHD five zero `u32`s, MSLK `0x02`,
MPRL `0x02`/`0x06`, MSUR `0x03`, MPRR leaf `0x06`, MSHD `a`/`b`/`c`. Each row reports
`distinctValues`, `counts`, `outliers`, `disposition`, and a `rival` when `signal`.

## US2 — `pm4 chunk-coverage`

```text
wowviewer-inspect pm4 chunk-coverage --input <corpus dir> --output <json>
```

Output: `ChunkCoverageReport[]`. Reports `fileSize`, `chunkCoveredBytes`, `uncoveredRanges`
(offset, length, hex), and `chunkSizeMismatches` (chunk, declared, recordSum).

## US3 — `pm4 mprr-z`

```text
wowviewer-inspect pm4 mprr-z --input <corpus dir> --adt-dir <map dir> --output <json>
```

Output: `MprrZReport[]`. Tests (a) every MPRR leaf field for a terrain-Z signal beyond the liquid
height, (b) MPRL Z vs ADT terrain Z at the contact and vs placement Z (MSUR `0x1C` / MODF
`position[1]`), (c) leaf types `0x19`/`0x29`/`0x20` for a height-like signal. Tiles without a
companion ADT are reported as `no-companion-adt`.

## US4 — `pm4 msur-window`

```text
wowviewer-inspect pm4 msur-window --input <corpus dir> --output <json>
```

Output: `WindowLayoutReport[]`. For every object file: `msurCount`, `msviContiguous`,
`mslkContiguous`, `gaps` (msurIndex, kind, start, end), `msvtFirstUseOrder`.

## US5 — existing probes

```text
wowviewer-inspect pm4 mshd-rectangle --input <corpus dir> --output <json>
wowviewer-inspect pm4 mshd-rectangle-origin --input <corpus dir> --adt-dir <map dir> --output <json>
```

Reuse; do not duplicate.

## US6 — claim reconciliation

Output: `ClaimReconciliation[]` (a markdown table in `evidence/claim-reconciliation-2026-12-17.md`).
Each of Titi's 11 *What is left* items and each *Ruled out* line that touches our ledger maps to a
probe id or a named disposition.

## US7 — `pm4 mprr-terrain-signal`

```text
wowviewer-inspect pm4 mprr-terrain-signal --input <corpus dir> --adt-dir <map dir>
    --wdl <development.wdl> --minimap-dir <dir> --output <json>
```

Output: `MprrTerrainSignalReport[]`. Correlations (with shuffled and wrong-tile controls) between
the MPRR cell-type mask and MCAL/MCLY layer masks, minimap luminance/gradient, MCNR normal Z and
the ADT terrain mesh; the MPRR-vs-WDL steep disagreement (`count`, `mprrHigher`, `wdlHigher`); a
named `rival`; and a `disposition`.

## Controls

- Every positive correlation reports a shuffled control and a wrong-tile control.
- A correlation without a control is not a claim.
- Every negative is recorded in the Spec 279 `Ruled out` register.
