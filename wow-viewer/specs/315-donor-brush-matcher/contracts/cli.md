# CLI Contracts: 315 — Donor Brush / Prefab Terrain Matcher

All commands are subcommands of the existing thin CLI
(`WowViewer.Tool.Inspect`, PowerShell 7 compatible syntax, write containment per AGENTS §5).
Exit code 0 = success; 1 = validation/gate failure; 2 = usage error.

## Output root

All generated artifacts default to the project-managed root
`wow-viewer/output/exports/donor-brush-matcher/` (write containment per AGENTS §5). `--out`
overrides must stay inside the repository or an operator-supplied project root. Receipt fragments
are written under `specs/315-donor-brush-matcher/evidence/` using the naming patterns
`p0-mirror-pair-*.md` and `p5-transfer-*.md`.

## `brush-match` (P0–P4: matching sweep)

```
inspect brush-match --inventory <donor-inventory.json>
                    --original-root <original_development-dir>
                    [--out <output/exports/donor-brush-matcher>]
                    [--sections cell|half|quarter]        # default cell
                    [--texture-weight <0..1>]             # default 0.25; 0 disables MCLY signals
                    [--from-datastore <store-path>]       # Spec 313 reader, when available
                    [--transform <name>]                  # restrict to one D4 (diagnostics)
                    [--max-candidates <n>]
```

Emits `cell-matches.json` (ledger, determinism contract per [`../data-model.md`](../data-model.md)),
`transform-histogram.json`, and console per-transform counts. Ambiguous/flat/absent cells are
counted, never transferred.

## `brush-group` (P3: brush discovery)

```
inspect brush-group --ledger <cell-matches.json> [--out <dir>] [--min-chunks 2]
```

Emits `brush-library.json` (`proposed` brushes) and updates ledger rows with `brushId`.

## `brush-apply` (P5: review-gated transfer)

```
inspect brush-apply --ledger <cell-matches.json> --base <development-adt-dir>
                    --out <output-dir> --accept <review-file.json>
                    [--z-scale]   # apply per-match zScale/zOffset during transfer
```

Only `accept`-marked rows/brushes transfer; writers are the existing review-gated paths
(`WdlCellTransfer` / `PatchTileTerrainFromHeight257`). Gates run automatically after write:
`adt validate` (100% pass required), `adt mcvt-dump` (zero inner-zero signatures, zero
non-finite), two-run SHA-256 determinism. Any gate failure exits 1 and names the file.

## `brush-fill` (P6: zarr-corpus fill-in)

```
inspect brush-fill --ledger <cell-matches.json> --base <development-adt-dir>
                   --out <output-dir> [--from-datastore <store-path>]
```

Resolves `absent` cells against the 0.5.3 zarr corpus; provenance level `corpus-fill`; same gates.

## `brush-fractal` (P7: opt-in research lane)

```
inspect brush-fractal --region <tx_ty[,tx_ty...]> --original-root <dir>
                      [--out <dir>] [--threshold-mae <yd>]
```

Produces `fractal-candidates.json` only; writes no ADT without a subsequent review-gated apply.

## Shared conventions

- `--out` paths must stay inside the repository or an operator-supplied project root.
- Every run writes a §9.2 receipt fragment (inputs, SHA-256s, counts, gate results) under
  `specs/315-donor-brush-matcher/evidence/`.
- No Python in any data path; the datastore flag is the only sanctioned storage switch.
