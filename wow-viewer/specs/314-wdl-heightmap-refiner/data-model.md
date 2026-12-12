# Data Model: WDL-to-Heightmap Refiner

| Entity.field | Contract |
| --- | --- |
| `TileKey.build`, `TileKey.map` | Nonempty safe path components. Build is the exact donor build ID. Map is case-insensitive for lookup. |
| `TileKey.x`, `TileKey.y` | Integer map indices in `0..63`. Array order is `[y,x]`. |
| `TileKey.lane` | `native`, `terrain-derived` or `analytic`. Separate keys preserve provenance. |
| `WdlTile.outer`, `WdlTile.inner` | Finite height samples in world yards. Shapes `17×17` and `16×16` respectively. Native payloads store signed 16-bit MARE values exactly. Controls store float32. |
| `WdlTile.source`, `WdlTile.digest` | Source locator and SHA-256 of canonical typed array bytes, outer then inner. Ingest also records WDL export digest. |
| `DonorTarget.height`, `DonorTarget.mask` | Float32 `height_257` in yards. Score finite valid positions. Report dense and native-vertex scopes. Use explicit native masks when available and otherwise canonical parity with the fallback recorded. |
| `DonorTarget.store`, `DonorTarget.row` | Exact existing Zarr location and physical row selected by indexed tile identity. Open the store read-only. |
| `RunTile.split` | `calibration`, `holdout` or `challenge`, declared before evaluation. Challenge cases expose known WDL-to-donor disagreement alongside the geographically separated accuracy split. Adjacent selected tiles for seam metrics stay in the same split. |
| `Result.height`, `Result.method`, `Result.digest` | Finite little-endian float32 `[257,257]` in world yards. Method name is versioned. Digest is SHA-256 over row-major height bytes. |
| `Result.metrics` | Height MAE, RMSE, absolute p95, slope MAE, source anchor and seam errors where applicable, sample counts and timings. Separate per-lane and per-split summaries. |

Source knot locations are `height[::16, ::16]` and `height[8::16, 8::16]`. `wdl/v1/<lane>/<build>/<map>/<x>_<y>` is the identity prefix. Publish the record after both immutable arrays are durable. Repeating the same payload reuses that record. Different payload under the same key raises a conflict.
