# Scaled-band / erasure-factor hypothesis — operator notation (2026-12-06)

**Status: OPERATOR HYPOTHESIS — NOT PROVEN.** This note records a claim, its arithmetic, and the
evidence classes that do and do not support it. It is not a §9.2 receipt and does not change any
spec status. No runtime, visual, FPS, audio or real-client proof is claimed here.

## Placement decision

A new file was created rather than appending to an existing hidden-residue document. At the time of
writing, `wow-viewer/docs/research/` contained only [`pm4-format-reference.md`](pm4-format-reference.md),
which is a decoded-format reference, not a hypothesis notebook. The parked pointer
[`memory-bank/weak-signal-tile-archaeology.md`](../../memory-bank/weak-signal-tile-archaeology.md)
links to this note; no whole-corpus campaign is scheduled.

## Premise correction (state plainly)

**The amplifier is NOT missing.** It is live in the Archaeology workbench via
`DrawTerrainControlsAdjustmentWeakSignalContent()` in
[`TerrainControlsPanelService.Sidebars.cs`](../../src/viewer/WoWViewer/Workbench/Services/TerrainControls/TerrainControlsPanelService.Sidebars.cs)
(called from
[`ArchaeologyPanelService.Sidebars.cs`](../../src/viewer/WoWViewer/Workbench/Services/Archaeology/ArchaeologyPanelService.Sidebars.cs)).
It already has a manual factor input, steppers, a 1x–512x log slider, presets
1x/3.33x/10x/16x/33.334x/64x/80x/128x/256x/512x, and quick Z ranges including `Packed +/-2.778`.
The real gap is that the constant-derived factors the hypothesis implies
(**192x = 533.333/2.778**, **100x = 533.333/5.333**) are NOT present as presets. Those two presets
were added by this bounded amendment slice; Spec 304 Phase 4C tasks T059–T060 remain open and are
not checked off by this note.

## Operator claim (attributed, 2026-12-06)

Verbatim key points supplied by the operator on 2026-12-06:

> PM4 liquid leaf data shows liquid layers around 2.7 Z units high; weak signals in 0.5.3 map data
> bounded into ±2.778 Z region; "-2.7 added to itself is 5.4, OR 5.333 repeating, which is
> precisely a fraction of the ADT's square, which is normally 533.333 x 533.333"; suggests every
> iota of data relates to these constants, including hiding erased terrain by scaling it down into
> that band; editor literally scales 'erased' data down into that band; amplification levels vary
> by how many times an area was erased; some hand-identified areas scaled down precisely 33.334
> times but included other data further scaled down; reminds of the MPRR rectangle grid; wants the
> weak signal amplifier to have actual set scaling factors in the UI to prove/disprove; operator
> already did it by hand and found the right band.

Attribution: **operator, 2026-12-06**. This is an operator-sourced observation and request, not a
local measurement or a generated receipt. The hand-verified band identification is the operator's;
this note does not reproduce or independently confirm it.

## VERIFIED ARITHMETIC

Arithmetic checked by the primary agent. These are exact evaluations of the stated expressions,
not evidence that the map data uses them.

| Expression | Value | Note |
|---|---|---|
| `1600 / 3` | `533.333…` | ADT tile span in world units |
| `533.333… / 192` | `2.7778` | rounded band half-width |
| `533.333… / 100` | `5.3333` | rounded doubled band |
| `533.333… / 16` | `33.3333` | chunk span; close to the 33.334x preset |
| `2.7 * 2` | `5.4` | operator's doubled liquid height — **approximate, not exact** |
| `2.778 * 192` | `533.376` | close to, but not equal to, `533.333…` |
| `5.333 * 100` | `533.3` | close to, but not equal to, `533.333…` |
| `33.334 * 16` | `533.344` | close to, but not equal to, `533.333…` |

**Do not assert `5.4 == 5.333…`.** They differ by `0.0667` (about 1.25%). The operator's "OR"
phrasing is preserved as a hypothesis about a constant relationship, not an equality. Likewise the
three products above are rounded-band approximations to the tile span, not exact identities; the
192x and 100x factors are derived from rounded band values (`2.778`, `5.333`), so they are test
settings, not decoded constants.

## OPERATOR OBSERVATION

- PM4 liquid leaves appear to the operator to sit around 2.7 Z units high.
- Weak signals in 0.5.3 map data appear to the operator bounded into a ±2.778 Z region.
- Hand-identified areas appear to the operator scaled down by ~33.334x, with some data further
  scaled down inside them; amplification level is guessed to track the number of erasure passes.
- The operator reports having found the right band by hand using the amplifier.
- The MPRR rectangle grid is cited by the operator as a resemblance, not as a measured link.

These remain operator observations until a local probe measures them with controls.

## LOCAL RECEIPTS

These receipts support adjacent facts only. Neither tests the scaled-band / erasure-factor claim.

- [`phase-2i-mshd-rectangle-origin-2026-12-06.md`](../../specs/279-decode-pm4-format/evidence/phase-2i-mshd-rectangle-origin-2026-12-06.md)
  — **Partially answered, leaning COMPUTED**: MSVT margins fall within one tile span in
  `223/242 = 0.9215` of cases with median `+28.53 yd`, reproducing the upstream `+28 yd` claim.
  This is a rectangle-geometry result, not a Z-band or erasure result.
- [`phase-2j-msur-placement-z-2026-12-06.md`](../../specs/279-decode-pm4-format/evidence/phase-2j-msur-placement-z-2026-12-06.md)
  — **Partially answered**: bit-0x04 liquid-height domain has min `4.709`, median `95.474`, max
  `172.275`; named canal `95.474`, moonwell `94.321`, ziggurat `167.567+4.709`. These are absolute
  liquid heights, not a 2.7-unit leaf thickness or a ±2.778 band.

Upstream naming/semantics authority: [Titi's PM4.md](https://github.com/T1ti/wowdecomp/blob/t1ti_main/docs/PM4.md).
Per workspace rules it must be re-fetched and diffed against the local snapshot at the start of any
PM4 work; this notation slice did not rely on new upstream text.

## UNTESTED INFERENCE

- That erased terrain is hidden by scaling it into the ±2.778 band.
- That the amplification factor encodes the number of erasure passes.
- That 192x and 100x are the correct restoration factors for any specific tile or area.
- That the 2.7-unit liquid-leaf height and the ±2.778 weak-signal band are the same phenomenon.
- That the MPRR rectangle grid shares a generative constant with the Z band.
- That the 33.334x factor and the tile/16 chunk span are causally related rather than numerically close.

None of the above is promoted to a decoded name, spec status, or code constant by this note.

## Falsifiable next tests

1. **Measure Z-band width of PM4 liquid leaves.** Compute the Z extent distribution of liquid leaf
   geometry with wrong-class and shuffled controls. Prediction under the hypothesis: a dominant
   mode near 2.7 (or 5.333 doubled). Falsified if the distribution is broad/unimodal elsewhere.
2. **Amplified 0.5.3 tile coherence at 192x/100x.** Apply the new presets to hand-identified tiles
   and compare against 33.334x, 80x and 1x controls using seam error and edge continuity against
   neighbouring active terrain. Prediction: coherent terrain appears at 192x/100x. Falsified if no
   improvement over controls. Operator owns the live visual confirmation.
3. **Repeated-erasure factor comparison.** For areas with an independently established erasure
   count, test whether the best-fit factor is a monotone function of that count. Falsified if
   best-fit factors are uncorrelated with count.
4. **Constant-ratio audit.** Test whether measured band half-widths cluster at `tile/192`,
   `tile/100`, `tile/16` more often than at matched random divisors. Falsified if no clustering.
5. **MPRR grid cross-check.** Compare MPRR cell spacing to the candidate Z-band constants with a
   shuffled-axis control. Falsified if the resemblance disappears under control.

## Hypothesis status

**NOT PROVEN.** This is an operator hypothesis with hand-verified observations, not a local
receipt. The two PM4 receipts cited above support adjacent facts (rectangle margins and liquid
height domain) and do not test the scaled-band claim. The added UI presets are an experiment
apparatus for prove/disprove, not evidence for the hypothesis. No status in any spec, coverage-gap
register or research manifest is changed by this note; the primary agent owns that integration.
