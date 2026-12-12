# Spec 314 amendment — Normal-guided height and indexed mesh donation

The operator asked for a compact alternative to the previous long image-model training run, with fast access to donor mesh data for matching and producing an output. This increment uses the existing 0.5.3 Kalidar and 3.3.5 Northrend donor corpora.

## Geometry and input contracts

- One ADT has 256 MCNK chunks, each containing 145 native height and normal records. A 4×4 chunk patch has **2,320 packed records** and 2,113 unique vertices. The full ADT has 37,120 packed records or 33,025 unique vertices.
- A native WDL gives 256 chunk-center samples and 289 chunk-corner samples over that same ADT. For a 4×4 patch this is 16 centers and 25 corners. Use every available WDL anchor.
- Mesh input uses exact build/map/tile IDs, indexed physical Zarr rows, `height_257`, `normal_xyz`, and `normal_mask`. Record the source normal frame. Alpha v50.1 and the legacy Wrath v16 export use different horizontal channel conventions. A donor height or authentic stored normal can serve as a diagnostic control for target reconstruction.

## Bounded implementation

1. **Normal integration.** Solve height from a raster-frame normal field on the native MCNK vertex graph using CPU least squares. Hold the existing fan values at the 545 WDL anchors and at the tile perimeter. Valid normals supply gradients in yards per yard. Missing or unusable normals contribute the existing fan gradients. Densify the native graph back to the 257×257 interchange. Measure native-vertex elevation and slope errors against fan, and evaluate the existing fixed minimap luminance-gradient proxy on authored Alpha pairs as a separate input.
2. **Mesh catalog.** Store a compact 545-value WDL descriptor array and exact mesh row index in TensorStore Zarr v3 over local OCDBT. Reuse the existing decoded high-resolution Zarr arrays through TensorStore. Rank native WDL shapes by vertically centered MAE, report absolute MAE/offset, and read full mesh arrays for a chosen donor. Keep an explicit source normal convention and the source index SHA with the catalog. The full Spec 313 plain-file C# interchange and embedding lane have their own plan.
3. **Donation.** On an explicit donor selection, transfer its fine height residual above its own height-sampled WDL fan. Restore the query WDL anchors and taper the residual at the tile perimeter. Recompute normals from the resulting heightfield. Write lossless height data, the existing viewer PNG/JSON and a 4×4 2,320-record mesh patch to a designated output. Receipt records both input identities, match metrics and output digests. This path creates a terrain artifact independently of map restoration.

## Acceptance

- **A1** · Analytic slopes reconstruct a known relief, including a plane and nontrivial curvature. Both real normal-source profiles are checked against donor slopes. WDL anchors and matching borders are exact. Report the six held-out native tiles from each build, WDL-only and MCNR-guided MAE and slope error. Report authored minimap proxy coverage and observed error separately.
- **A2** · Index both admitted maps and report descriptor load, warmed search, delivered mesh read and replay timing. Full mesh reads for sample keys match the original arrays and ranking is reproducible across processes. Exclude target identity for independent donor retrieval and expose ambiguous shape matches. 
- **A3** · An explicit matched donor produces a canonical 257×257 output and a `(16,145)` patch plus corresponding normals. The exact query anchors and preview perimeter agree with the fan. Record the error on a held-out donor target and distinguish a retrieved donor from known target MCNR.

Training and visual workbench acceptance remain operator-owned. Continue the image model from the authored-pair audit with true MCNR labels and the measured proxy as its baseline.

[Spec](spec.md) · [Tasks](tasks.md) · [Normal integration survey](https://arxiv.org/abs/1709.05940) · [Bas-relief ambiguity](https://www.cs.jhu.edu/~ayuille1/PubsJournal/J52BelhumeurKriegmanYuille99.pdf)
