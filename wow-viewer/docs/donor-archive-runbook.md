# Donor Archive Runbook (Spec 316)

PowerShell 7 commands for the `donor-archive-v1` pipeline. Run Python from
`wow-viewer/data-harvester` with its `uv` environment; run the C# tool from the
repository root. All generated files stay under `wow-viewer/output/` or an
operator-supplied root.

## 1. Prerequisites

```powershell
cd I:\parp\parp-tools\wow-viewer\data-harvester
uv sync
uv run python -c "import tensorstore, zarr, pyarrow; print('ok')"
```

Zarr chunks are written with **zstd level 3** by default (`codecs: [bytes, zstd]`)
as of 2026-12-13 — a fast modern codec, not gzip and not uncompressed. Pass
`--codec gzip` to `v316_dataset.py build` for the legacy level-4 form
(`codecs: [bytes, gzip]`) or `--codec none` for the uncompressed form
(`codecs: [bytes]`); both remain accepted for backward compatibility. The Python
plain-file reader uses `compression.zstd` (Python 3.14+) and the C#
`DonorZarrArray` uses `ZstdSharp.Port` 0.8.7; both read all three forms.
Digest-based dedup (`objects_skipped_unchanged`) is unchanged. Ingest was sped up
5× by batching TensorStore writes; see
[`ingest-performance-2026-12-13.md`](../specs/316-multi-era-donor-harvest/evidence/ingest-performance-2026-12-13.md).

The C# exporter is built with:

```powershell
dotnet build I:\parp\parp-tools\wow-viewer\tools\inspect\WowViewer.Tool.Inspect\WowViewer.Tool.Inspect.csproj -c Debug
```

## 2. Harvest one build (operator-owned run)

Alpha 0.5.3 stores every tile inside the WDT and keeps the maps under
`<client>\Data\World\Maps`; point `--client-root` at the `Data` directory and pass
`--source mpq`. LK/Cata clients use the client root and `--source auto` (or `mpq` when a
loose `World\Maps` shadows the archives). `--kinds all` means every supported signal;
raw custody blobs are opt-in only.

```powershell
$tool = "I:\parp\parp-tools\wow-viewer\tools\inspect\WowViewer.Tool.Inspect\bin\Debug\net10.0\WowViewer.Tool.Inspect.dll"
$archive = "I:\parp\parp-tools\wow-viewer\output\zarr\donor-archive"
$frames = "I:\parp\parp-tools\wow-viewer\output\tmp\donor316\export-3_0_1_8303.d316"

dotnet $tool donor-archive-export `
  --client-root <configured-client-root> `
  --build-id 3_0_1_8303 `
  --maps all `
  --kinds all `
  --workers 8 `
  --out-frames $frames `
  --out-summary "I:\parp\parp-tools\wow-viewer\output\tmp\donor316\export-3_0_1_8303.json"

cd I:\parp\parp-tools\wow-viewer\data-harvester
uv run python scripts/v316_dataset.py build `
  --archive $archive `
  --build-id 3_0_1_8303 `
  --frames $frames `
  --apply `
  --out-summary "I:\parp\parp-tools\wow-viewer\output\tmp\donor316\ingest-3_0_1_8303.json"
```

`build` prints the `rev_id`. Publish it:

```powershell
uv run python scripts/v316_dataset.py finalize `
  --archive $archive `
  --build-id 3_0_1_8303 `
  --rev-id <rev_id> `
  --apply
```

A killed run resumes with the same `--rev-id`; completed objects are skipped.

## 3. Verify the archive (zero source reads)

```powershell
uv run python scripts/v316_dataset.py verify `
  --archive $archive `
  --rev-id <rev_id> `
  --no-source-reads
```

`source_reads` must be `0` and `failures` empty. The verification report is at
`revisions/<rev_id>/manifest/verification-report.json`.

## 4. Direct addressing

```powershell
uv run python scripts/v316_dataset.py fetch `
  --archive $archive `
  --build-id 3_0_1_8303 `
  --map Northrend `
  --tile 12_28 `
  --chunk 3,5 `
  --kinds mcvt,mcnr `
  --out "I:\parp\parp-tools\wow-viewer\output\tmp\donor316\fetch.json"
```

## 5. Correlation

```powershell
uv run python scripts/v316_dataset.py correlate `
  --archive $archive `
  --rev-ids <rev_a>,<rev_b> `
  --maps all `
  --apply `
  --out-dir "$archive\correlations\run-1"

uv run python scripts/v316_dataset.py correlate-query `
  --archive $archive `
  --corr-run run-1 `
  --dst-map development `
  --min-coverage 0.5 `
  --provenance exact,strong `
  --out "I:\parp\parp-tools\wow-viewer\output\tmp\donor316\pastes.json"
```

## 6. Embeddings

```powershell
uv run python scripts/v316_dataset.py embed `
  --archive $archive `
  --unit cell-shape `
  --apply

uv run python scripts/v316_dataset.py query `
  --archive $archive `
  --request "I:\parp\parp-tools\wow-viewer\output\tmp\donor316\request.json" `
  --similar-to 3_0_1_8303/Northrend/12_28/53/mcvt `
  --out "I:\parp\parp-tools\wow-viewer\output\tmp\donor316\query.json"
```

The fine-tune lane is operator-owned:

```powershell
uv run python scripts/v316_finetune_embedding.py `
  --archive $archive `
  --model-key "embedding-gemma@<rev>#" `
  --unit cell-shape `
  --out-dataset "I:\parp\parp-tools\wow-viewer\output\tmp\donor316\finetune.parquet" `
  --model-path "J:\fresh\models\LLM\<model>" `
  --out-model-dir "I:\parp\parp-tools\wow-viewer\output\models\embedding-gemma-finetune-<run>" `
  --apply
```

## 7. Archive-only replay

```powershell
uv run python scripts/v316_dataset.py replay `
  --archive $archive `
  --rev-id <rev_id> `
  --map Northrend `
  --out-dir "I:\parp\parp-tools\wow-viewer\output\tmp\donor316\replay" `
  --apply
```

## 8. Coverage and completeness

```powershell
uv run python scripts/v316_dataset.py coverage `
  --archive $archive `
  --rev-id <rev_id> `
  --out "I:\parp\parp-tools\wow-viewer\output\tmp\donor316\coverage.json"

uv run python scripts/v316_dataset.py completeness `
  --archive $archive `
  --rev-id <rev_id> `
  --map Northrend `
  --out "I:\parp\parp-tools\wow-viewer\output\tmp\donor316\completeness.json"
```

## 9. DBC, textures, minimaps, control corpus

Run the artwork lanes per build after the signal harvest: `texture` writes the
content-addressed PNGs (tileset + object textures, `has_alpha` measured) and `minimap`
writes the authored/synthesized minimaps. Both are required for the downstream ML and
restoration tooling.

```powershell
uv run python scripts/v316_dataset.py dbc `
  --client-root <configured-client-root> `
  --build-id 3_0_1_8303 `
  --archive $archive

uv run python scripts/v316_dataset.py texture `
  --archive $archive `
  --build-id 3_0_1_8303 `
  --png "I:\parp\parp-tools\wow-viewer\output\tmp\donor316\tileset.png" `
  --texture-id 42 `
  --scope tileset

uv run python scripts/v316_dataset.py minimap `
  --archive $archive `
  --build-id 3_0_1_8303 `
  --map Northrend `
  --tile 12_28 `
  --height "I:\parp\parp-tools\wow-viewer\output\tmp\donor316\height_257.npy"

uv run python scripts/v316_dataset.py control `
  --out-dir "I:\parp\parp-tools\wow-viewer\output\tmp\donor316\control-corpus" `
  --count 4
```

## 10. Zero-source-read proof

`verify --no-source-reads` reports `source_reads: 0`. The Python modules never open a
client archive; the C# exporter never opens the Zarr store. The only seam is the
`donor-stream-v1` pipe.

## 11. Self-donor: loose `original_development` (A5)

The loose development corpus is a known-good reference and a data source in its own right.
Harvest it as the synthetic build `development_3_3_5` (LK decode, root + split companions):

```powershell
dotnet $tool donor-archive-export `
  --client-root <original_development-root> `
  --build-id development_3_3_5 `
  --maps all `
  --kinds all `
  --workers 8 `
  --out-frames "I:\parp\parp-tools\wow-viewer\output\tmp\donor316\export-development.d316"

cd I:\parp\parp-tools\wow-viewer\data-harvester
uv run python scripts/v316_dataset.py build `
  --archive $archive `
  --build-id development_3_3_5 `
  --frames "I:\parp\parp-tools\wow-viewer\output\tmp\donor316\export-development.d316" `
  --apply
```

## 12. Paste atlas and minimap tileset atlas (A6/A7)

```powershell
uv run python scripts/v316_dataset.py pastes `
  --archive $archive `
  --rev-id <rev_id> `
  --maps all `
  --min-block-chunks 2 `
  --apply

uv run python scripts/v316_dataset.py minimap-atlas `
  --archive $archive `
  --rev-id <rev_id> `
  --maps all `
  --apply
```

Outputs: `<archive>/pastes/patterns.parquet`, `<archive>/pastes/instances.parquet`,
`<archive>/atlas/minimap_tiles.parquet`, `<archive>/atlas/minimap_tilesets.parquet`.

## 13. Full harvest — all seven revisions (operator-owned)

Concrete roots on this machine (confirm before running; the 2.0.1 and 4.0.1 roots are
the closest available clients, not exact registry builds):

| Build id | Client root | Source mode |
|---|---|---|
| `0_5_3_3368` | `H:\CLIENTS\Vanilla\0.x\0_5_3_3368\World of Warcraft\Data` | `mpq` (loose `World\Maps` with per-map MPQs) |
| `2_0_0_5610` | `H:\CLIENTS\TBC\2.X_Pre-Release_Windows_enUS_2.0.0.5610\World of Warcraft` | `auto` |
| `3_0_1_8303` | `H:\CLIENTS\Wrath\3.X_Pre-Release_Windows_enUS_3.0.1.8303\World of Warcraft` | `auto` |
| `3_0_1_8334` | `H:\CLIENTS\Wrath\3.X_Pre-Release_Windows_enUS_3.0.1.8334\World of Warcraft` | `auto` |
| `3_0_1_8391` | `H:\CLIENTS\Wrath\3.X_Pre-Release_Windows_enUS_3.0.1.8391\World of Warcraft` | `auto` |
| `3_3_5` | `H:\CLIENTS\WoW335\3.X_Retail_Windows_enUS_3.3.5.12340\World of Warcraft` | `mpq` (loose `World\Maps` shadows the archives) |
| `4_0_1_11927` | `H:\CLIENTS\World of Warcraft Cata beta 11927` | `auto` |

```powershell
$tool = "I:\parp\parp-tools\wow-viewer\tools\inspect\WowViewer.Tool.Inspect\bin\Debug\net10.0\WowViewer.Tool.Inspect.dll"
$archive = "I:\parp\parp-tools\wow-viewer\output\zarr\donor-archive"
$tmp = "I:\parp\parp-tools\wow-viewer\output\tmp\donor316"

$builds = @(
  @{ Id = "0_5_3_3368"; Root = "H:\CLIENTS\Vanilla\0.x\0_5_3_3368\World of Warcraft\Data"; Source = "mpq" },
  @{ Id = "2_0_0_5610"; Root = "H:\CLIENTS\TBC\2.X_Pre-Release_Windows_enUS_2.0.0.5610\World of Warcraft"; Source = "auto" },
  @{ Id = "3_0_1_8303"; Root = "H:\CLIENTS\Wrath\3.X_Pre-Release_Windows_enUS_3.0.1.8303\World of Warcraft"; Source = "auto" },
  @{ Id = "3_0_1_8334"; Root = "H:\CLIENTS\Wrath\3.X_Pre-Release_Windows_enUS_3.0.1.8334\World of Warcraft"; Source = "auto" },
  @{ Id = "3_0_1_8391"; Root = "H:\CLIENTS\Wrath\3.X_Pre-Release_Windows_enUS_3.0.1.8391\World of Warcraft"; Source = "auto" },
  @{ Id = "3_3_5"; Root = "H:\CLIENTS\WoW335\3.X_Retail_Windows_enUS_3.3.5.12340\World of Warcraft"; Source = "mpq" },
  @{ Id = "4_0_1_11927"; Root = "H:\CLIENTS\World of Warcraft Cata beta 11927"; Source = "auto" }
)

foreach ($b in $builds) {
  $frames = Join-Path $tmp "export-$($b.Id).d316"
  dotnet $tool donor-archive-export `
    --client-root $b.Root --build-id $b.Id --maps all --kinds all `
    --source $b.Source --workers 8 --out-frames $frames `
    --out-summary (Join-Path $tmp "export-$($b.Id).json")
  if ($LASTEXITCODE -ne 0) { Write-Error "export failed: $($b.Id)"; continue }

  cd I:\parp\parp-tools\wow-viewer\data-harvester
  $build = uv run python scripts/v316_dataset.py build `
    --archive $archive --build-id $b.Id --frames $frames --apply | ConvertFrom-Json
  uv run python scripts/v316_dataset.py finalize `
    --archive $archive --build-id $b.Id --rev-id $build.rev_id --apply
  uv run python scripts/v316_dataset.py verify `
    --archive $archive --rev-id $build.rev_id --no-source-reads
}
```

Then run the artwork lanes per build (textures + minimaps), and the atlases:

```powershell
cd I:\parp\parp-tools\wow-viewer\data-harvester
uv run python scripts/v316_dataset.py dbc --client-root <root> --build-id <build> --archive $archive
uv run python scripts/v316_dataset.py texture --archive $archive --build-id <build> --png <tileset.png> --texture-id <id> --scope tileset
uv run python scripts/v316_dataset.py minimap --archive $archive --build-id <build> --map <map> --tile <x_y> --height <height_257.npy>
uv run python scripts/v316_dataset.py pastes --archive $archive --rev-id <rev_id> --maps all --apply
uv run python scripts/v316_dataset.py minimap-atlas --archive $archive --rev-id <rev_id> --maps all --apply
```

## 14. Operator-owned runs

- Full seven-revision harvest (T016).
- Bounded real 0.5.3 run (T015).
- GPU fine-tune (T024).
- Real-client ADT parity and Spec 315 gates (T027/T037).
- Every real-client G5 proof.
