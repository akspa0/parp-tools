# Spec 279 — local ruled-out register (Spec 324 additions, 2026-12-17)

**Type:** negative-results register. **Scope:** read-only. **Owning spec:** 279 (claim ledger).
**Source:** Spec 324 read-only probes over the 616-file development corpus. Every negative below
has a §9.2 receipt under `specs/324-pm4-slack-window-audit/evidence/`.

| # | Ruled-out hypothesis | Evidence | Receipt |
|---|---|---|---|
| R1 | A constant/reserved PM4 field carries hidden per-record signal (MSHD five zero `u32`s, MSLK `0x02`, MPRL `0x02`/`0x06`, MSUR `0x03`, MPRR leaf `0x06`) | Every field is `distinct=1` across 502 non-empty files: MSHD zeros `0x0:502`; MSLK `0x02` `0x0:1,273,335`; MPRL `0x02` `-1:178,588`; MPRL `0x06` `0x8000:178,588`; MSUR `0x03` `0x0:518,092`; MPRR leaf `0x06` `0x0:3,247,873` | `slack-field-audit-2026-12-17.md` |
| R2 | Inter-chunk padding or uncovered bytes hide data | `file=177,290,071` = `chunkCovered=177,290,071`, `uncovered=0`; no chunk-size-vs-record-sum mismatches | `chunk-coverage-2026-12-17.md` |
| R3 | MPRR carries a terrain Z beyond the leaf liquid height | Leaf-type correlations `0x19` 0.0049, `0x29` 0.0002, `0x20` 0 records; liquid height vs terrain Z 0.0158 (shuffled 0.0001) | `mprr-z-2026-12-17.md` |
| R4 | MPRR leaf types `0x19`/`0x29`/`0x20` encode a height-like signal | `0x19` 5,277 leaves, `0x29` 17,820 leaves, `0x20` 0 leaves; correlations at noise level; they are liquid/object classifications | `mprr-z-2026-12-17.md` |
| R5 | MPRR steep correlates with the companion ADT MCNR normal Z | `corr=-0.0290`, shuffled `-0.0003`, wrong-tile `-0.0042`, samples 73,400,320 | `mprr-terrain-signal-2026-12-17.md` |
| R6 | MPRR steep correlates with the ADT terrain mesh | `corr=-0.0240`, shuffled `0.0000`, wrong-tile `0.0015`, samples 72,828,000 | `mprr-terrain-signal-2026-12-17.md` |
| R7 | MPRR cell types correlate with MCAL/MCLY layer masks on the development corpus | Measured from the `_tex0.adt` companion (headerless MCNK `MCLY`/`MCAL`; 72 companions parsed, 49 tiles sampled): `corr=-0.0133`, shuffled `0.0008`, wrong-tile `-0.0100`, `samples=6,340,608` | `mprr-terrain-signal-2026-12-17.md` |
| R8 | MPRL Z + ADT terrain Z reconstructs the placement Z at 0.1 yd on the development corpus | MPRL Z − ADT terrain Z `medianAbs=24.7246`, `1,450/69,652` within 0.1 yd; MSUR placement Z − ADT terrain Z `medianAbs=15.7929`, `46/18,895`; MODF placement Z (`_obj0.adt` `position[1]`) − ADT terrain Z `medianAbs=49.1558`, `5/255` (shuffled `49.1558`, wrong-tile `48.6442`); MPRL Z − placement Z `medianAbs=3.1397`, `940/18,895` | `mprr-z-2026-12-17.md` |
| R9 | `_obj0.adt` object placements are enriched on MPRR object-covered cells | 1,993/58,338 placements (3.42%) on MPRR object-bit cells (`0x11`/`0x19`) vs 2,758 (4.73%) for the tile's permuted object-cover mask and 1,377 (2.36%) for the next tile's mask; 59,544 MDDF + 1,116 MODF over 218 tiles | `mprr-terrain-signal-2026-12-17.md` |

## Notes

- R1 re-confirms Spec 306 T007–T009 (MPRR `+0x06/+0x07` constant zero across 4,287,660 blocks);
  that probe was not re-run.
- R5/R6 are corpus-level mean-of-per-tile correlations; the shuffled and wrong-tile controls
  collapse to ~0, so the negative is not an artefact of the sample set.
- R7 supersedes the earlier "MCLY/MCAL structurally unavailable" wording: that claim came from
  reading only the split root ADT. The development map is a Cataclysm split family — `_tex0.adt`
  carries `MCLY`/`MCAL` in headerless MCNK chunks — and the re-run has real samples with controls.
- R8 reproduces the Spec 279 Q20 receipt (`phase-2w-msur-terrain-height-source-2026-12-07.md`:
  `median=24.7246`, `within=1450`); the register's prior 0.202-yd figure is not reproduced on this
  corpus. The MODF `position[1]` arm uses the `_obj0.adt` companion; its controls match the true
  arm (49.16 / 48.64), so the negative is not a sample artefact.
- R9 rival: MPRR `0x11` marks cells overlapped by the object's collision/footprint geometry, not
  its placement origin; the origin-point probe does not refute a footprint-level relationship.
- Positives (not ruled out): the MSUR → MSVI / MSLK / MSVT window layout is contiguous
  (`msur-window-2026-12-17.md`); the MSHD multi-tile rectangle holds (`mshd-rectangle-2026-12-17.md`);
  MPRR steep correlates with the minimap luminance gradient (`r=0.1771`, shuffled `0.0001`,
  wrong-tile `0.0159`; rival: both derive from the same terrain shading/normals).
