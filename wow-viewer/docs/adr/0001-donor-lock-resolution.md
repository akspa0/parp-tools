# Authoritative donor locks resolve per-channel at the build boundary with non-fatal diagnostics

Spec 328 exports operator-authored **Lock Entries** from a **Cartography Layer Project** into a portable **Donor Lock Manifest** consumed by `MinimapLab build-map`. We resolve them at the `BuildGuided` boundary as per-`(target tile, chunk, Phase Data Channel)` winners ordered by `(layer_index, list order)`, and report invalid or unresolvable entries as named `unfulfilled` diagnostics while continuing the build, rather than rejecting the manifest on load or resolving whole tiles.

**Considered Options**: strict load-time rejection of any bad entry (rejected: one bad lock would abort the whole map build, violating FR-006); whole-tile last-writer-wins (rejected: an operator locking only liquid or objects on a tile would clobber automatic terrain on the other channels); raw list-order precedence (rejected: conflicts with the layer stack's visual order in the viewer).

**Consequences**: the exported manifest's list order must agree with `(layer_index, list order)`; `DonorLockManifest.Validate()` is the single entry-rule table shared by viewer pre-export checks and build diagnostics; `MapBuilderCommand.cs` stays at 1,997 lines (three below the ~2,000-line freeze) because lock reporting is not expanded here.
