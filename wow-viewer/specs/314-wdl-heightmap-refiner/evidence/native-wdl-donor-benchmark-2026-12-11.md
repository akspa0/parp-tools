# Native WDL donor benchmark — 2026-12-11

**Result** · `fan-v1` is the CPU default. It expands the viewer's four-triangle WDL cells to a 257×257 height field, preserves all 545 sample values, and reproduced all 21 matching native WDL edges exactly. The holdout contains six Alpha and six Wrath tiles. The benchmark also runs original WDL and target-derived WDL on the same coordinates to measure the effect of the source lattice.

## Files changed

- Harvester [interpolation](../../../data-harvester/src/harvester/v60/wdl_refiner.py), [store](../../../data-harvester/src/harvester/v60/wdl_store.py), [benchmark and interchange](../../../data-harvester/src/harvester/v60/wdl_refiner_benchmark.py), and [CLI](../../../data-harvester/scripts/wdl_heightmap_refiner.py).
- [Kernel tests](../../../data-harvester/tests/v60/test_wdl_refiner.py) and [TensorStore tests](../../../data-harvester/tests/v60/test_wdl_refiner_store.py).
- This feature's spec, plan, research and Stage 2 plan, data model, CLI contract, quickstart, task ledger and requirements checklist. The registry and memory bank carry the implementation and proof status.

## Source admission

| Build and map | Ground truth | Independent WDL |
| --- | --- | --- |
| `0_5_3_3368/Kalidar` | v50.1 `0_5_3_3368-Kalidar.zarr`, 56 height rows. Root `build_id` supplies the exact version for the generic `alpha` index rows. Index SHA-256 `46092bfe7a7fcf2958ab3fa76dbc970183eb2c6ed3a073e7e9d54ee2f02b2bd0`. | Official local build package, one 10,034-byte `Kalidar.wdl.MPQ` in the approved client library. Package SHA-256 `7de54fc3a6bd3ec70f52c7bd0c96e11185909aef34ccd5166f3a1ead144bcefd`. Canonical viewer reader extracted 56 MARE records, 56/56 joined. NPZ SHA-256 `229900bc67bd9ac04b7c86f50aefd2bbfdc184ee847370073687f1ae46adc866`. |
| `3_3_5_12340/Northrend` | v16 `3_3_5_12340.zarr`, 5,134 rows across maps, 1,131 Northrend heights. Index SHA-256 `9ec248fae2e6579ea43f95844a11f3a1a639da8dc743e7ffdac42e06ebdb6746`. | Retained viewer-tool MARE export from Spec 311, 1,131/1,131 joined. NPZ SHA-256 `80c95371a7caa97d03f42054f92ede52885d1062fe3fcab37fd6a833b9e63b78`. [Original extraction](../../311-epic-donor-map-corpus-regeneration/evidence/donor-extraction-and-proposal-schema-2026-12-09.md) |

The [local benchmark manifest](../../../output/wdl-refiner/donor-samples.json) records the actual datastore locations and the predeclared coordinates. The Alpha store marks its overall finalization incomplete. The benchmark verified its build, index fingerprint, row alignment, height and vertex mask on each selected row. The Wrath v16 height array and normal mask are row aligned. Both stores provide 33,025 native vertices per scored tile. Dense targets include interpolated positions, so their border differences are reported separately. The [donor inventory](../../../output/tmp/handoffs/wdl-refiner-donor-inventory.md) records source alignment checks and rejected loose Alpha WDLs.

| Split | Alpha Kalidar | Wrath Northrend |
| --- | --- | --- |
| Calibration | (30,24), (30,25), (30,26), (30,27), (30,28) | (25,25), (25,26), (26,25), (26,26), (27,20), (27,21) |
| Holdout | (34,25), (34,26), (34,27), (34,28), (35,26), (35,27) | (36,21), (36,22), (37,21), (37,22), (39,24), (39,25) |
| Challenge | (30,29), (36,29), (36,30) | — |

## Commands and exit status

From `wow-viewer`, `setup-plan.ps1 -Json` and `setup-tasks.ps1 -Json` ran with `SPECIFY_FEATURE_DIRECTORY` set to the resolved feature directory. Both exited 0 and selected Spec 314 in the current 313 worktree. The project extension hooks for these operations were disabled.

The 0.5.3 source was the known file at `H:/CLIENTS/Vanilla/0.x/0_5_3_3368/World of Warcraft/Data/World/Maps/Kalidar/Kalidar.wdl.MPQ`. It was fingerprinted and copied alone into the managed reader staging directory. The isolated read exited 0 and printed `read: wrote 56 MARE tile(s)`.

```powershell
& './tools/wdl-read/WowViewer.Tool.WdlRead/bin/Release/net10.0/WowViewer.Tool.WdlRead.exe' read `
    --client-root './output/wdl-refiner/alpha-reader-input' --map Kalidar `
    --output './output/wdl-refiner/053-Kalidar-MARE.npz'
```

TensorStore `0.1.87` and `ml_dtypes 0.7.0` use CPython 3.14 Win x64 wheels in the local target directory. Published SHA-256 values matched `f38b86ee67f3fd74cef254ebcba409c31c2846059a8120988782779cc67d01ee` and `306a494aee4ec6e1fc88cd9d5ce8b84973edb0f05b884fcf3883cf3d79700ba5`. The local install and import exited 0. [TensorStore wheel](https://pypi.org/project/tensorstore/0.1.87/#files) · [ml_dtypes wheel](https://pypi.org/project/ml-dtypes/0.7.0/#files)

Run the following from `wow-viewer/data-harvester`. The registration, successful lookup, benchmark and artifact verification commands exited 0. Both replay runs registered zero new native records and left the OCDBT manifest hash identical.

```powershell
$env:PYTHONPATH = (Resolve-Path '../output/tmp/wdl-refiner-deps/packages').Path
$wdlPython = '.venv/Scripts/python.exe'
$wdlScript = 'scripts/wdl_heightmap_refiner.py'
$wdlDb = '../output/zarr/wdl-refiner.ocdbt'
& $wdlPython -B $wdlScript ingest-mare --db $wdlDb `
    --npz '../output/wdl-refiner/053-Kalidar-MARE.npz' --build 0_5_3_3368 --map Kalidar
& $wdlPython -B $wdlScript ingest-mare --db $wdlDb `
    --npz '../output/tmp/slice-a-wdl/335-Northrend.npz' --build 3_3_5_12340 --map Northrend
foreach ($run in @('run-a', 'run-b')) {
    & $wdlPython -B $wdlScript benchmark --db $wdlDb `
        --manifest '../output/wdl-refiner/donor-samples.json' --output "../output/wdl-refiner/$run"
}
foreach ($run in @('lookup-a', 'lookup-b')) {
    & $wdlPython -B $wdlScript refine --db $wdlDb `
        --build 3_3_5_12340 --map NORTHREND --x 36 --y 21 --output "../output/wdl-refiner/$run"
}
& $wdlPython -B '../output/wdl-refiner/verify_run.py'
```

- A lookup at Northrend `(63,63)` with the same `refine` command exited 1, printed the missing key and created no output directory.
- `& $wdlPython -B -m pytest -p no:cacheprovider --basetemp $wdlTests tests/v60/test_wdl_refiner.py tests/v60/test_wdl_refiner_store.py -q` with a fresh managed test directory exited 0 and reported **54 passed**. Ten fresh runs of the four selected concurrency and collision checks also exited 0, 40/40 checks. Ruff lint and format checks exited 0 for all six Python files.
- The first combined concurrency run detected that a second writer could see `ALREADY_EXISTS` before the CAS condition. The final code checks publication progress and retries that collision with a fresh digest check. An initial manifest fingerprint check caught a transcribed Wrath SHA-256 and the manifest was corrected before the paired runs.

## Numeric results

Calibration native-vertex mean tile MAE was **2.774 yd** for fan and **2.880 yd** for smooth, the two methods that satisfy both anchor and seam gates. Holdout results below average per-tile metrics on the native-vertex mask. Each row scores 198,150 native vertices.

| Build | Outer bilinear MAE | Quincunx MAE | Fan MAE | Smooth MAE | Fan RMSE | Fan p95 absolute error | Fan slope MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.5.3.3368 | 3.317 yd | 2.801 yd | **2.661 yd** | 2.744 yd | 5.197 yd | 12.048 yd | 0.2843 yd/yd |
| 3.3.5.12340 | 2.808 yd | 2.370 yd | **2.325 yd** | 2.391 yd | 5.221 yd | 8.391 yd | 0.2677 yd/yd |

Quincunx achieved lower slope MAE in both holdouts and lower Wrath RMSE. Its boundaries were discontinuous on 20 of the 21 adjacent native tile pairs with matching WDL edges. The selected fan shows its planar facets on ridges and escarpments in the signed error views. The Alpha challenge tiles have fan MAE of 24.438, 216.223 and 216.628 yd. Their source WDL already differs from the indexed terrain at known anchors. A synthetic plane replay was exact and a second surface with the same WDL knots concealed up to 8 yd of relief between samples.

[Run A report](../../../output/wdl-refiner/run-a/benchmark.json) · [Run B report](../../../output/wdl-refiner/run-b/benchmark.json) · [Alpha comparison](../../../output/wdl-refiner/run-a/native/0_5_3_3368/kalidar/34_26/comparison.png) · [Wrath comparison](../../../output/wdl-refiner/run-a/native/3_3_5_12340/northrend/36_21/comparison.png) · [Alpha challenge comparison](../../../output/wdl-refiner/run-a/native/0_5_3_3368/kalidar/36_29/comparison.png)

## Criterion to evidence

| Criterion | Actual evidence |
| --- | --- |
| SC-001 · Shape, WDL anchors and seams | 52 selected-method files each have finite float32 257×257 height. Both eligible methods preserved all 545 anchors in all scored lanes. The fan's maximum edge discrepancy across 21 matching native WDL borders is 0 yd. |
| SC-002 · Deterministic output and idempotence | 208 matching method digests across two benchmark processes and 52 byte-identical NPY pairs. Two WDL-only Northrend replays matched each other and the benchmark at SHA-256 `4b4b349f3c905e7f4e22f80a9c0f24a99973c31b58108715c6611a750ad7cf91`. Native re-registration gave 56 + 1,131 unchanged and 0 written. |
| SC-003 · Real donor and control comparison | 26 independent native pairs and 26 terrain-derived controls scored, with zero unavailable requested pairs. Numeric results above and per-tile masks, hashes, metrics, slope counts and signed errors in the run reports. |
| SC-004 · Local indexed lookup | All 1,187 native payloads round-tripped byte-exact against the source MARE exports. Warm native exact-key reads took **2.58 ms median** in the benchmark, fan reconstruction **4.63 ms median**. Standalone first lookup was 17.81 and 19.08 ms in separate processes. Direct OCDBT reads confirmed raw Zarr v3 int16 arrays. |
| SC-005 · Secondary stage plan | [Stage 2 design](../research.md#stage-2-minimap-to-wdl) gives the source qualification, grouped splits, two existing RGB-only model candidates, datum handling and independent plus composed metrics. The Alpha map's authored-image coverage still needs the planned audit. |
| Viewer interchange | 104 exported grayscale PNGs verified at 16 bits with their sidecars, maximum measured reconstruction loss 0.01148 yd. A shared NPY edge can differ by up to 0.01273 yd after per-tile PNG quantization in the checked sample. The viewer import action remains operator-owned. |

[Artifact verifier](../../../output/wdl-refiner/verify_run.py) · [Verification output](../../../output/wdl-refiner/artifact-verification.json) · [Independent recalculation](../../../output/tmp/handoffs/wdl-refiner-independent-check.md) · [Runnable commands](../quickstart.md)
