# Quickstart: WDL-to-Heightmap Refiner

Run from `wow-viewer/data-harvester` in PowerShell 7. The verified checkout has the dependency overlay, indexed WDL and donor manifest already in `output/`.

```powershell
$env:PYTHONPATH = (Resolve-Path '../output/tmp/wdl-refiner-deps/packages').Path
$wdlPython = './.venv/Scripts/python.exe'
$wdlScript = './scripts/wdl_heightmap_refiner.py'
$wdlDb = '../output/zarr/wdl-refiner.ocdbt'

& $wdlPython -B $wdlScript refine --db $wdlDb `
    --build 3_3_5_12340 --map Northrend --x 36 --y 21 `
    --output '../output/wdl-refiner/my-replay'

& $wdlPython -B $wdlScript benchmark --db $wdlDb `
    --manifest '../output/wdl-refiner/donor-samples.json' `
    --output '../output/wdl-refiner/my-comparison'
```

The standalone tile writes a lossless float32 NPY and a 16-bit PNG with a same-stem JSON. For hand inspection open `comparison.png` from a benchmark tile folder. In the viewer terrain workbench, **Apply Heightmaps Folder...** consumes the PNG and sidecar for a loaded tile with matching coordinates. Use an operator-owned copy if applying to a map. Each preview PNG uses a per-tile range, so neighboring PNGs can quantize the same edge differently. The NPY preserves the exact shared edge.

## Register another native map

Use the viewer's `wdl-read` on an existing loose WDL or supply an already decoded MARE export. Set the build and map to the verified source identity.

```powershell
$mareExport = '../output/wdl-refiner/053-Kalidar-MARE.npz'
& $wdlPython -B $wdlScript ingest-mare --db $wdlDb `
    --npz $mareExport --build 0_5_3_3368 --map Kalidar
```

For a clean environment, use the verified CPython environment and this optional dependency setup. The receipt records the published wheel hashes used for the checked Windows build.

```powershell
$wdlDeps = New-Item -ItemType Directory -Force '../output/tmp/wdl-refiner-deps'
$wdlPackages = Join-Path $wdlDeps.FullName 'packages'
uv --cache-dir (Join-Path $wdlDeps.FullName 'uv-cache') pip install `
    --python $wdlPython --target $wdlPackages --no-deps 'tensorstore==0.1.87' 'ml_dtypes==0.7.0'
$env:PYTHONPATH = $wdlPackages
```

[CLI contract](contracts/cli.md) · [Stage 2 plan](research.md#stage-2-minimap-to-wdl) · [Execution receipt](evidence/native-wdl-donor-benchmark-2026-12-11.md)
