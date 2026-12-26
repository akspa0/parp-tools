# Quickstart — Spec 328

## 1. Author and export locks in the viewer

1. Load the development map and add a donor map layer in the Layers panel.
2. Use the fullscreen minimap Donor Tile Placer (`T`) or the Donor Tile Picker to place the earlier-version donor tile (or chunk-masked region) identified from the minimap.
3. Mark the placement `Locked`, choose its channels, and save the Cartography layer project (`Save Layers`).
4. Click `Export Locked Donors` in the Layers panel; choose the output path (default under `wow-viewer/output/`). This writes a v1 `DonorLockManifest` JSON containing only locked placements.

## 2. Assemble with locks

```powershell
dotnet run --project wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab/WowViewer.Tool.MinimapLab.csproj -c Debug -- `
  build-map --pred-dir <pred-dir> --map development --out <out-root> `
  --guide-map-dir wow-viewer/test_data/original_development/World/Maps/development `
  --donor-manifest <donor-match-manifest.json> `
  --donor-lock-manifest <locked-donors.json> `
  --pm4-placements <pm4-placements.json>
```

## 3. Verify

- Check the build log for `Lock transfer: applied=..., conflicted=..., unfulfilled=..., suppressedObjects=...`, `Surface transfer: ... liqRejected=..., dropouts=...`.
- Re-run with identical inputs and compare tile SHA-256 hashes (byte-identical required).
- Inspect a locked tile in the viewer; locked channels must come from the chosen donor and no liquid may float above local terrain.
