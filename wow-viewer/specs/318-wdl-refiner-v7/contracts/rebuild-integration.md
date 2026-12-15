# Contract — Rebuild Integration (v318)

CLI (C#, `WowViewer.Tool.Inspect`):

```text
development-refiner-apply
  --plan-json <region-plan.json>
  --base-dir <development-adt-dir>
  --height-dir <v318-height-dir>
  --donor-textures <donor-texture-manifest.json>
  --out <output-dir>
  [--tiles x_y,...] [--apply]
```

Behavior:
- The predicted `height_257` is the terrain; the Museum is never used as the base.
- All 256 chunks are written; `missing_chunks == 0`.
- Donor chunks carry the donor height and the donor MCLY/MCAL/MTEX.
- Missing textures are recorded with a named reason in the run manifest.
- MCCV is baked from the development minimap as in Spec 317.
- Two runs produce byte-identical ADTs.
