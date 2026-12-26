# Amendment A1 — 2026-12-26: Donor Lock Contract and Validation Seam

**Approved by operator** in the 2026-12-26 `grill-with-docs` session (rounds 1–3). This amendment supersedes the conflicting wording in [`spec.md`](spec.md), [`contracts/donor-lock-manifest.md`](contracts/donor-lock-manifest.md), and [`data-model.md`](data-model.md) where they disagree with the decisions below.

## Decisions

1. **`channels` bitmask (FR-001/FR-002)**: v1 pins `channels` to the 10-bit `PhaseDataChannel` mask (`All = 1023`, including `WorldObjects` and `AreaId`). Any negative value or bit outside `0..1023` is reported with the named code `invalid_channels`. The contract example's `255` was an 8-bit omission and is corrected to `1023`; existing manifests with `channels: 255` remain valid as a subset.
2. **Single validation rule table (FR-005/FR-006)**: `DonorLockManifest.Validate()` in `WowViewer.Core.Maps` is the single rule table for entry validity (`invalid_coordinate`, `invalid_chunk_mask_hex`, `empty_chunk_mask`, `no_op_lock`, `invalid_channels`). `DonorLockResolver` calls it and appends only `unresolved_donor` and `superseded_by_index`. Load (`FromJson`) still checks only `schema_version`; individual bad locks remain non-fatal named `unfulfilled` diagnostics so the build continues.
3. **One diagnostic vocabulary**: `DonorLockValidationCodes` in Core owns all seven codes; the duplicate `DonorLockDiagnosticCodes` class in `WowViewer.Tool.MinimapLab` is removed.
4. **Precedence (US1 AC3 / FR-005)**: `(layer_index, list order)` ascending is the single authoritative precedence rule — later layer wins over earlier, then later placement within a layer. `CartographyDonorLockExportService.BuildManifest` already emits entries in that order; the contract's "list order" wording is corrected to match.
5. **Domain model**: canonical terms are recorded in [`GLOSSARY.md`](../../GLOSSARY.md); the resolution trade-off is recorded in [`docs/adr/0001-donor-lock-resolution.md`](../../docs/adr/0001-donor-lock-resolution.md).
6. **Scope boundary**: `MapBuilderCommand.cs` (1,997 lines, three below the ~2,000-line freeze) is left untouched in this slice; the headroom risk is logged, not refactored here.

## Proof boundary

Build + focused `DonorLock` core tests + `MinimapLab.Tests` only. Live viewer click-through, bounded real-corpus `build-map`, and two-run tile SHA-256 remain operator-owned (§9.2).
