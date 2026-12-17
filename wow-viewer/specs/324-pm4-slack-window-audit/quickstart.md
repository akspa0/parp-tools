# Quickstart — Spec 324 PM4 Slack, Window and MPRR-Z Audit

**Date**: 2026-12-17 | **Spec**: [spec.md](spec.md) | **Plan**: [plan.md](plan.md)

## Prerequisites

- Built Debug inspect tool:
  `wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll`
- Corpus: `wow-viewer/test_data/original_development/World/Maps/development` (616 `.pm4` files,
  466 root ADTs, 333 `_tex0.adt`, 426 `_obj0.adt`)
- Companion ADTs: the same map directory (root + `_tex0` + `_obj0`); WDL: `development.wdl`;
  minimaps: `wow-viewer/test_data/original_development/World/Textures/Minimap`

## Run the probes (PowerShell 7, from the repository root)

```powershell
$inspect = 'wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll'
$corpus  = 'wow-viewer/test_data/original_development/World/Maps/development'
$out     = 'wow-viewer/output/pm4-research/spec324'
New-Item -ItemType Directory -Force -Path $out | Out-Null

# US1 — constant/reserved-field variance
dotnet $inspect pm4 slack-field-audit --input $corpus --output "$out/slack-field-audit.json"

# US2 — inter-chunk padding/gap
dotnet $inspect pm4 chunk-coverage --input $corpus --output "$out/chunk-coverage.json"

# US3 — MPRR Z + placement-Z reconstruction
dotnet $inspect pm4 mprr-z --input $corpus --adt-dir $corpus --output "$out/mprr-z.json"

# US4 — MSUR → MSVI / MSLK / MSVT window layout
dotnet $inspect pm4 msur-window --input $corpus --output "$out/msur-window.json"

# US5 — MSHD rectangle (existing probes)
dotnet $inspect pm4 mshd-rectangle --input $corpus --output "$out/mshd-rectangle.json"
dotnet $inspect pm4 mshd-rectangle-origin --input $corpus --adt-dir $corpus --output "$out/mshd-rectangle-origin.json"

# US7 — MPRR vs MCAL/MCLY, minimap, normals, terrain mesh
dotnet $inspect pm4 mprr-terrain-signal --input $corpus --adt-dir $corpus `
  --wdl "$corpus/development.wdl" --minimap-dir 'wow-viewer/test_data/minimaps/development' `
  --output "$out/mprr-terrain-signal.json"
```

## Register the probes

Add each new probe to `wow-viewer/specs/279-decode-pm4-format/evidence/research-manifest.json`
under `registeredProbes` with its `command`, `rowId`, `invocation`, `fixtures` and `description`,
then run:

```powershell
dotnet $inspect pm4 research validate --manifest wow-viewer/specs/279-decode-pm4-format/evidence/research-manifest.json
```

## Receipts

Write the receipts under `wow-viewer/specs/324-pm4-slack-window-audit/evidence/`:

- `slack-field-audit-2026-12-17.md`
- `chunk-coverage-2026-12-17.md`
- `mprr-z-2026-12-17.md`
- `msur-window-2026-12-17.md`
- `mshd-rectangle-2026-12-17.md`
- `claim-reconciliation-2026-12-17.md`
- `mprr-terrain-signal-2026-12-17.md`

Every negative goes into the Spec 279 `Ruled out` register; every positive updates the claim
ledger with a §9.2 receipt.
