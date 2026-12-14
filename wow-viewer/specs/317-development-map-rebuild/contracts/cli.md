# Contract — CLI surface

**Python**: `wow-viewer/data-harvester/scripts/v317_rebuild.py` (thin argparse wrapper over
`harvester.v317`). **C#**: `inspect development-rebuild` in
`wow-viewer/tools/inspect/WowViewer.Tool.Inspect/`.

All commands are dry-run by default where a write is possible; `--apply` performs the write. All
paths are explicit arguments; no machine-local path is a default.

## 1. Python verbs

| Verb | Purpose | Required arguments | Writes |
|---|---|---|---|
| `pair` | build the pairing ledger (FR-001) | `--minimap-dir`, `--base-dir`, `--wdl`, `--out` | `pairing.parquet`, `pairing-summary.json` |
| `objects` | SAM 3.1 object masks + instances (A1) | `--minimap-dir`, `--model-root`, `--out` | `object_mask_<x>_<y>.npz`, `objects-index.parquet` |
| `estimate` | depth → 257×257 height (FR-002) | `--pairing`, `--minimap-dir`, `--model-root`, `--checkpoint`, `--out` | `height/<x>_<y>.npz`, `height-index.parquet` |
| `curate` | v50/v60 gates (FR-005) | `--pairing`, `--height-index`, `--out` | `curation.parquet` |
| `plan-regions` | contiguous ≥4×4 regions (FR-003) | `--height-index`, `--height-dir`, `--curation`, `--base-dir`, `--out` | `regions.parquet`, `region-plan.json` |
| `corpus` | paired training/eval corpus | `--pairing`, `--height-dir`, `--out` | `corpus/<x>_<y>.npz`, `corpus-manifest.parquet` |
| `evaluate` | MAE / seam / colour gates | `--manifest`, `--base-dir`, `--out` | `evaluation.json`, `evaluation.md` |

Optional arguments: `--tiles x_y,...` (bounded run), `--object-masks <dir>`, `--limit N`,
`--seed N`, `--device cpu|cuda|auto`, `--apply`.

## 2. C# verb

```text
inspect development-rebuild
  --pairing <pairing.parquet>
  --height-dir <dir>
  --regions <regions.parquet>
  --base-dir <development-adt-dir>
  --minimap-dir <dir>
  --out <output-dir>
  [--manifest <manifest.parquet>]
  [--tiles x_y,...]
  [--apply]
```

Behaviour: reads the region plan, writes whole regions through `ContiguousRegionWriter`, bakes MCCV,
preserves real tiles byte-for-byte, and writes `run.json` + `manifest.parquet`. Without `--apply` it
prints the plan and the counts only.

## 3. Exit codes (both surfaces)

| Code | Meaning |
|---|---|
| 0 | success, all gates pass |
| 1 | completed with at least one named failure (tile/region listed in the report) |
| 2 | bad arguments, unreadable input, or missing model root |
| 3 | internal error (stack trace printed) |

## 4. Determinism and dry-run rules

1. `--apply` is required for any write; the default prints the plan.
2. Every verb sorts its iteration order deterministically.
3. No verb writes outside `--out` (write containment, AGENTS §5).
4. A verb that cannot run a required gate exits `1` and names the gate; it never silently continues.
