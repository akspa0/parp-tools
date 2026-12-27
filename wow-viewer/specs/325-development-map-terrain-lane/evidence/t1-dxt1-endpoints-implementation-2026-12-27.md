# Wayfinder T1 — DXT1 Endpoint Field: Implementation & Operator Commands (2026-12-27)

**Question:** Extract raw mip-0 DXT1 blocks via `Dxt1TileCodec.ExtractRawDxt1Blocks` for the
1,241 paired `original_development` tiles; build the 64×64 endpoint-pair field (c0, c1 RGB565,
endpoint contrast, index entropy) and measure correlation with the 17×17 WDL lattice against the
grayscale luma17 baseline (|r| = 0.3866). Does endpoint contrast improve |r| or resolve the sign
inversion?

**Status:** RESOLVED 2026-12-27 — real-corpus measurement complete. **Answer: NO.** Raw DXT1
endpoint contrast does not improve |r| over grayscale luma17 and does not resolve the tile-dependent
sign inversion. Full per-tile output:
[`output/tmp/t1-dxt1-endpoints-2026-12-27.json`](../../../output/tmp/t1-dxt1-endpoints-2026-12-27.json).

### Operator runs 1–2 (2026-12-27) and final fix

- Run 1: `requested=1241 written=0 skipped=1241`, `not_blp2_dxt1` for all 1,241 — every BLP was
  resolved, but the strict `alphaEncoding == 1` check rejected them. Added
  [`Dxt1TileCodec.ExtractColorEndpointsBlocks`](../../../src/core/WowViewer.Core.IO/Blp/Dxt1TileCodec.cs)
  for DXT3/DXT5 colour halves plus encoding diagnostics.
- Run 2: `encodings=BLP2/DXTC/alpha0/256x256/0mip/noalpha=1241`, still `written=0`. The real
  encoding is `alphaEncoding=0`, `alphaDepth=0` — DXT1 with no alpha. SereniaBLPLib's decoder
  (`BlpFile.cs:308`) selects DXT1 whenever `alphaDepth <= 1`, regardless of `alphaEncoding`.
  Final fix: `ExtractRawDxt1Blocks` and `ExtractColorEndpointsBlocks` now follow that exact rule
  (`alphaDepth <= 1` → 8-byte DXT1 blocks; `alphaDepth > 1` → last 8 bytes of each 16-byte
  DXT3/DXT5 block). 20/20 C# Dxt1 tests pass, Converter build 0 errors. Re-run command 1 below.

## Implementation

- [`Dxt1TileCodec.ExtractRawDxt1Blocks`](../../../src/core/WowViewer.Core.IO/Blp/Dxt1TileCodec.cs:339):
  promoted from private `TryExtractDxt1Blocks` to public; returns raw mip-0 DXT1 block bytes for
  BLP2/DXTC/DXT1 containers, null otherwise.
- [`Dxt1EndpointField.cs`](../../../src/core/WowViewer.Core.IO/Blp/Dxt1EndpointField.cs): pure
  64×64 field from 32,768 raw block bytes — `c0`/`c1` RGB565 (`<u2`), `contrast` = mean absolute
  RGB565-expanded channel difference / 255 (`<f4`, 0..1), `index_entropy` = Shannon entropy of
  the 16 2-bit indices / 2 bits (`<f4`, 0..1).
- [`ExtractDxt1EndpointsCommand.cs`](../../../tools/converter/WowViewer.Tool.Converter/ExtractDxt1EndpointsCommand.cs):
  `converter extract-dxt1-endpoints` reads the frozen `dxt1_endpoints.manifest.json` (1,241 stems),
  resolves authored BLP2 bytes from client MPQs via `MpqArchiveCatalog` + `Md5TranslateResolver`
  (same primary candidate list as `extract-minimap-tiles`, no swapped-order fallback), and writes
  deterministic `<stem>.npz` files (`c0`, `c1`, `contrast`, `index_entropy`, each `(64, 64)`) plus
  `extraction.json`. `--blp-dir` allows synthetic verification without MPQs.
- [`dxt1_endpoint_probe.py`](../../../data-harvester/src/harvester/v60/dxt1_endpoint_probe.py) +
  [`v325_t1_dxt1_probe.py`](../../../data-harvester/scripts/v325_t1_dxt1_probe.py): align-corners
  64→17 and 256→17 sampling, per-tile Pearson r for 8 features (`luma`, `contrast`, `c0_luma`,
  `c1_luma`, `signed_endpoint_luma`, `index_entropy`, `luma_hp`, `contrast_hp`), shuffled and
  wrong-tile controls, leak-free train/val ridge fusion (`luma` vs `luma + contrast`), and an
  explicit `answer` block (`contrast_improves_abs_r`, `resolves_sign_inversion`,
  `sign_flip_frac_on_strong_luma_tiles`, `r_luma_vs_r_contrast`).

## Exact operator commands (PowerShell 7)

Set `$clientRoot` to an approved local client library (e.g. `H:\CLIENTS\...`); never hardcode it
into source. Step 1 is the operator-owned bounded MPQ read; step 2 is read-only measurement.

```powershell
$clientRoot = '<approved-client-root>'
$bench = 'I:/parp/parp-tools/wow-viewer/output/minimap-lab/benchmarks/no-wdl-v1'

dotnet run --project I:/parp/parp-tools/wow-viewer/tools/converter/WowViewer.Tool.Converter/WowViewer.Tool.Converter.csproj -c Debug -- `
  extract-dxt1-endpoints --client-root $clientRoot --benchmark "$bench/manifest.json"

Push-Location I:/parp/parp-tools/wow-viewer/data-harvester
uv run python scripts/v325_t1_dxt1_probe.py --benchmark $bench `
  --out-json ../output/tmp/t1-dxt1-endpoints-2026-12-27.json
Pop-Location
```

Expected step 1 output: `DXT1 endpoints: requested=1241 written=<n> skipped=<1241-n> encodings=... out=.../dxt1_endpoints`.
Step 2 prints the feature/control/fusion/answer summary and writes the full per-tile JSON.

## Real-corpus result (2026-12-27)

Operator run 3: `md5translate loaded: True (80956 entries)`,
`DXT1 endpoints: requested=1241 written=1241 skipped=0 encodings=BLP2/DXTC/alpha0/256x256/0mip/noalpha=1241`.
All 1,241 paired tiles are DXT1 with no alpha (`alphaDepth=0`, `alphaEncoding=0`).

Measurement over the frozen `no-wdl-v1` split: 1,172 non-blank paired tiles requested, **1,012
measured**, 160 skipped (`flat_or_invalid_wdl`). Controls: shuffled WDL17 and wrong-tile WDL17.

| Feature (17×17 vs WDL17) | mean r | mean \|r\| | median \|r\| | frac r < −0.5 | frac r > +0.5 | frac \|r\| > 0.5 |
|---|---:|---:|---:|---:|---:|---:|
| **luma (baseline)** | −0.1551 | **0.3531** | 0.2892 | 20.7% | 7.3% | **28.0%** |
| **contrast** | −0.0661 | 0.3023 | 0.2239 | 15.6% | 4.6% | 20.3% |
| c0_luma | −0.1359 | 0.3384 | 0.2773 | 18.5% | 7.1% | 25.6% |
| c1_luma | +0.0313 | 0.3295 | 0.2660 | 9.7% | 14.6% | 24.3% |
| signed_endpoint_luma | −0.0713 | 0.3005 | 0.2312 | 15.5% | 4.2% | 19.8% |
| **index_entropy** | **+0.2199** | 0.3375 | 0.2737 | 3.0% | **23.9%** | 26.9% |
| luma_hp (3×3) | −0.0321 | 0.1155 | 0.0589 | 2.7% | 0.9% | 3.6% |
| contrast_hp (3×3) | −0.0214 | 0.0986 | 0.0410 | 1.3% | 1.0% | 2.3% |

Controls (mean \|r\|): `luma_shuffled` 0.1880, `luma_wrong_tile` 0.1987, `contrast_shuffled`
0.1640, `contrast_wrong_tile` 0.1725. The luma baseline reproduces the earlier 0.3866 measurement
on a slightly different tile set (1,012 vs 1,033 tiles).

Leak-free ridge fusion (810 train / 202 val, frozen 4×4 blocks):

| Features | val r | Δ\|r\| vs luma-only |
|---|---:|---:|
| luma only | −0.1742 | — |
| luma + contrast | −0.0196 | **−0.1546** (worse) |
| luma + index_entropy | +0.1868 | +0.0126 (marginal) |

**Answer to T1:** **No.** Endpoint contrast is weaker than decoded grayscale luma (0.302 vs 0.353
mean \|r\|), degrades held-out fusion by 0.155 \|r\|, and does not resolve the sign inversion
(`resolves_sign_inversion=false`; 35.3% sign flips on strong-luma tiles, `r_luma_vs_r_contrast=+0.287`).
Index entropy is the one mildly complementary raw-block cue (mean r +0.220, anti-correlated with
luma's per-tile r at −0.472), but at 0.337 mean \|r\| and +0.013 fusion gain it is far below the
0.7 gate. DXT1 endpoints are ruled out as a primary shape route for T4; the 3×3 tile-context
minimap→WDL17 prior and PM4 Z anchors remain the live candidates.

## Commands and exit status (§9.2 — agent-owned gates)

| Command | Exit | Real output |
|---|---:|---|
| `dotnet test wow-viewer/tests/WowViewer.Core.Tests/WowViewer.Core.Tests.csproj -c Debug --nologo --filter "FullyQualifiedName~Dxt1"` | 0 | `Passed! - Failed: 0, Passed: 20, Skipped: 0, Total: 20` (after alphaDepth rule fix) |
| `dotnet build wow-viewer/tools/converter/WowViewer.Tool.Converter/WowViewer.Tool.Converter.csproj -c Debug --nologo -v q` | 0 | `Build succeeded. 0 Error(s)` |
| `dotnet build wow-viewer/WowViewer.slnx -c Debug --nologo -v q` | 0 | `149 Warning(s), 0 Error(s)` |
| `cd wow-viewer/data-harvester && uv run pytest tests/v60/test_v325_dxt1_endpoint_probe.py -q` | 0 | `4 passed in 1.88s` |
| `cd wow-viewer/data-harvester && uv run ruff check src/harvester/v60/dxt1_endpoint_probe.py scripts/v325_t1_dxt1_probe.py tests/v60/test_v325_dxt1_endpoint_probe.py` | 0 | `All checks passed!` |
| `cd wow-viewer/data-harvester && uv run pytest tests/v60 -q` | 0 | `356 passed, 1 skipped in 34.63s` |
| `cd wow-viewer/data-harvester && uv run python -u scripts/v325_t1_dxt1_probe.py --out-json ../output/tmp/t1-dxt1-endpoints-2026-12-27.json` | 0 | `measured=1012`, `skipped=160`, `contrast_improves_abs_r=false`, `resolves_sign_inversion=false` |
| Synthetic interop: `uv run python ../output/tmp/t1_synthetic_fixture.py` → `dotnet run ... extract-dxt1-endpoints --blp-dir ... --benchmark ...` → `uv run python scripts/v325_t1_dxt1_probe.py --benchmark ... --guide-root ...` | 0 | `DXT1 endpoints: requested=2 written=2 skipped=0 encodings=BLP2/DXTC/DXT3/0x0/0mip/noalpha=2`; Python read both NPZs, `counts.measured=2`, controls/fusion/answer emitted |

| Criterion | Evidence | Result |
|---|---|---|
| Public `ExtractRawDxt1Blocks` + 64×64 endpoint-pair field | `Dxt1TileCodecTests` + `Dxt1EndpointFieldTests` (14/14) | PASS |
| Frozen benchmark path contract | `extract-dxt1-endpoints` reads `dxt1_endpoints.manifest.json` and writes `<stem>.npz` to the frozen dir | PASS |
| C# NPZ ↔ Python loader interop | synthetic BLP2/DXT1 fixture end-to-end (2/2 written, 2/2 measured) | PASS |
| WDL17 correlation + controls + fusion | `test_measure_endpoint_signal_synthetic_corpus` (inverted luma, positive contrast, near-zero controls, fusion gain) | PASS |
| Real-corpus answer (T1 question) | [Real-corpus result](#real-corpus-result-2026-12-27); `output/tmp/t1-dxt1-endpoints-2026-12-27.json` | PASS (answer: NO) |

Proof boundary: operator-owned bounded MPQ read (1,241 BLP2/DXT1 minimaps) + agent-owned read-only
correlation measurement + focused C#/Python tests. No GPU training, viewer, or real-client proof is claimed.
