# Spec 324 US5 — MSHD rectangle receipt (2026-12-17)

**Type:** §9.2-style research receipt. **Scope:** read-only. **Owning spec:** 324 (US5, FR-005, SC-005).
**Question:** Does Titi's new lead hold — MSHD `a`/`c` behave like the overlap of a multi-tile
rectangle with the tile, and `b` is constant over a group of neighbouring tiles?

## Exact commands and exit status

All commands run from `i:/parp/parp-tools`.

| # | Command | Exit | Result |
|---|---|---|---|
| 1 | `dotnet build I:/parp/parp-tools/wow-viewer/WowViewer.slnx -c Debug --nologo -v q` | 0 | `0 Error(s)` |
| 2 | `dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll pm4 mshd-rectangle --input wow-viewer/test_data/original_development/World/Maps/development --output wow-viewer/output/pm4-research/spec324/mshd-rectangle.json` | 0 | real output below (re-run on `original_development`; identical numbers) |
| 3 | `dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll pm4 mshd-rectangle-origin --input wow-viewer/test_data/original_development/World/Maps/development --adt-dir wow-viewer/test_data/original_development/World/Maps/development --output wow-viewer/output/pm4-research/spec324/mshd-rectangle-origin.json` | 0 | real output below (re-run on `original_development`; identical numbers) |

## Real output — `mshd-rectangle`

```text
MSHD multi-tile-rectangle probe (read-only; Spec 279 Q02 rank 2)
input: I:\parp\parp-tools\wow-viewer\test_data\original_development\World\Maps\development
tile span: 534; shuffle seed: 20261206
files: 616 (nonzero 502, zero-byte 114, with MSHD 502)

=== FIT (shared rectangle overlap)
observed           axes= 127 pairs=   657 exact=   620 rate=0.9437 mae=10.10 max=533.00
observed-excluding-b1 axes= 125 pairs=   377 exact=   340 rate=0.9019 mae=17.60 max=533.00
shuffled-labels    axes= 144 pairs=   692 exact=   510 rate=0.7370 mae=65.48 max=533.00
random-rectangles  axes= 127 pairs=   657 exact=   327 rate=0.4977 mae=111.63 max=533.00

=== POSITIVE GROUPS (upstream claim)
31_38..31_42: present 5/5; B expected 974 match=True; A expected [209,209,209,209,209] found [209,209,209,209,209] match=True; C expected [376,534,534,534,440] found [376,534,534,534,440] match=True
30_38: present 1/1; B expected 974 match=True; A expected [534] found [534] match=True; C expected [376] found [376] match=True
27_29_49_50: present 6/6; B expected 3285 match=True; A expected [-] found [534,534,534,534,534,534] match=True; C expected [-] found [534,534,534,477,477,477] match=True

=== NO-GEOMETRY ARM (b = 1)
B=1 tiles: 140; with zero surfaces: 140; zero-surface tiles: 193; zero-surface with B=1: 140; B=1 with A/C nonzero: 140

=== TOP CORRELATIONS (Pearson r)
C ~ MsvtSpanX [geometry]: r=0.7298 (n=309)
C ~ MscnSpanX [geometry]: r=0.7284 (n=309)
A ~ MsvtSpanY [geometry]: r=0.7242 (n=309)
A ~ MscnSpanY [geometry]: r=0.7227 (n=309)
A ~ MprlSpanX [geometry]: r=0.5678 (n=309)
C ~ MscnSpanY [geometry]: r=0.4904 (n=309)
C ~ MsvtSpanY [geometry]: r=0.4885 (n=309)
A ~ MscnSpanX [geometry]: r=0.4681 (n=309)
A ~ MsvtSpanX [geometry]: r=0.4674 (n=309)
C ~ MprlSpanX [geometry]: r=0.3970 (n=309)
A ~ MprlSpanY [geometry]: r=0.3652 (n=309)
C ~ MprlSpanY [geometry]: r=0.2886 (n=309)

=== GROUPS (top 10 by tile count)
B=1: tiles=140 components=28 A[exact 140/140 mae 0.00] C[exact 140/140 mae 0.00]
B=974: tiles=13 components=1 A[exact 13/13 mae 0.00] C[exact 12/13 mae 8.38]
B=3262: tiles=13 components=3 A[exact 11/13 mae 17.46] C[exact 13/13 mae 0.00]
B=378: tiles=8 components=3 A[exact 7/8 mae 0.75] C[exact 4/8 mae 39.75]
B=3285: tiles=8 components=2 A[exact 8/8 mae 0.00] C[exact 8/8 mae 0.00]
B=249: tiles=5 components=4 A[exact 2/5 mae 109.20] C[exact 2/5 mae 119.20]
B=288: tiles=5 components=5 A[exact 2/5 mae 113.40] C[exact 3/5 mae 47.00]
B=2497: tiles=5 components=2 A[exact 5/5 mae 0.00] C[exact 5/5 mae 0.00]
B=295: tiles=4 components=4 A[exact 3/4 mae 12.50] C[exact 3/4 mae 1.25]
B=306: tiles=4 components=3 A[exact 4/4 mae 0.00] C[exact 3/4 mae 84.75]
```

## Real output — `mshd-rectangle-origin` (key lines)

```text
MSHD rectangle origin probe (read-only; Spec 279 Q02 follow-up)
files: 616 (zero-byte 114, with MSHD 502, with companion ADT 218)
fitted group/axis endpoints: 127

=== BASELINE FIT (reused from Pm4MshdRectangleProbe, excluding b=1)
axes=125 pairs=377 exact=340 rate=0.9019 mae=17.60

=== POSITIVE GROUPS (upstream claim)
31_38..31_42: present 5/5; B expected 974.0000 match=True; A expected [209,209,209,209,209] found [209,209,209,209,209] match=True; C expected [376,534,534,534,440] found [376,534,534,534,440] match=True
30_38: present 1/1; B expected 974.0000 match=True; A expected [534] found [534] match=True; C expected [376] found [376] match=True
27_29_49_50: present 6/6; B expected 3285.0000 match=True; A expected [-] found [534,534,534,534,534,534] match=True; C expected [-] found [534,534,534,477,477,477] match=True

=== CRITERIA (denominator / matches / rate / MAE / r)
stored-tile-aligned-endpoints      den=254 matches=100 rate=0.3937 mae=75.6063 verdict=refutes-naive-stored
stored-discrete-endpoints          den=127 matches=57  rate=0.4488 verdict=refutes-naive-stored
computed-Msvt-matching-axis        den=121 matches=0   mae=559.5739 r=0.9776 verdict=supports-computed
computed-Msvt-margin-within-tile-span den=242 matches=223 rate=0.9215 verdict=supports-computed
computed-Mscn-matching-axis        den=121 matches=0   mae=561.2280 r=0.9776 verdict=supports-computed
computed-Mscn-margin-within-tile-span den=242 matches=223 rate=0.9215 verdict=supports-computed
computed-Mprl-matching-axis        den=111 matches=0   mae=9719.6468 r=-0.0216 verdict=inconclusive
computed-AdtModf-matching-axis     den=82  matches=0   mae=2152.9331 r=0.8471 verdict=supports-computed
computed-AdtMddf-matching-axis     den=106 matches=0   mae=7379.4356 r=0.0815 verdict=inconclusive
computed-shuffled-labels           den=127 matches=0   verdict=supports-computed
stored-constant-same-b             den=6   matches=2   rate=0.3333 verdict=refutes-naive-stored

=== SAME-B COMPONENT CONSTANCY
b-values-with-multiple-components: 6; axes compared: 6; constant: 2
```

## Criterion → evidence

| Criterion | Measured output | Verdict |
|---|---|---|
| Shared rectangle fit (observed) | `exact=620/657 rate=0.9437 mae=10.10` | supports |
| Shared rectangle fit (excluding b=1) | `exact=340/377 rate=0.9019 mae=17.60` | supports |
| Shuffled-label control | `rate=0.7370 mae=65.48` | separates |
| Random-rectangle control | `rate=0.4977 mae=111.63` | separates |
| Named group `31_38..31_42` (`b=974`) | `present 5/5; B match=True; A match=True; C match=True` | PASS |
| Named group `30_38` (`b=974`) | `present 1/1; B match=True; A match=True; C match=True` | PASS |
| Named group `27_29_49_50` (`b=3285`) | `present 6/6; B match=True; A match=True; C match=True` | PASS |
| `b` constant over the group | `B=974: tiles=13 components=1`; `B=3285: tiles=8 components=2`; `B=1: tiles=140 components=28` | supports (with exceptions) |
| Object-extent correlation | `C ~ MsvtSpanX r=0.7298`, `A ~ MsvtSpanY r=0.7242` (n=309) | supports (r ≈ 0.72) |
| Stored vs computed origin | `stored-tile-aligned-endpoints rate=0.3937` (refutes naive stored); `computed-Msvt-matching-axis r=0.9776` (supports computed) | computed origin supported |
| Same-`b` component constancy | `b-values-with-multiple-components: 6; constant: 2` | partial (2/6) |

## Disposition

- **The MSHD multi-tile rectangle hypothesis holds on the named groups and the corpus fit.** The
  observed shared-rectangle fit is `620/657` exact (`rate=0.9437`, `mae=10.10`), well above the
  shuffled (`0.7370`) and random (`0.4977`) controls. The named groups `31_38..31_42` (`b=974`),
  `30_38` (`b=974`) and `27_29_49_50` (`b=3285`) all match on `a`, `b` and `c`.
- **`b` is constant over a group of neighbouring tiles** for the named groups (`B=974` is one
  connected component of 13 tiles; `B=3285` is 2 components of 8 tiles). The same-`b` component
  constancy is partial (2/6 axes constant), so `b` is a group marker, not a strict per-component
  constant.
- **`a`/`c` follow the object geometry extent** (`r ≈ 0.72` against `MsvtSpanX`/`MsvtSpanY`), and
  the computed origin (Msvt/Mscn) is supported over the naive stored-tile origin.
- No new negative beyond the existing Spec 279 Q02 disposition; the positive is recorded in the
  Spec 279 claim ledger.

## Limitations

- Read-only reuse of the existing `mshd-rectangle` / `mshd-rectangle-origin` probes; no duplicate
  implementation.
- The `b=1` no-geometry arm (140 tiles) is a trivial all-full fit and is excluded from the
  `observed-excluding-b1` summary.
- The `computed-Mprl` and `computed-AdtMddf` arms are inconclusive; they are not used for the
  disposition.
