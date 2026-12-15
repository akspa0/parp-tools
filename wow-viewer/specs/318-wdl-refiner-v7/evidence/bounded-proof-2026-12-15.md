# Bounded Proof — Spec 318 (2026-12-15)

**Status**: source/evidence level only. **No real model was trained** (operator-owned GPU lane), so no real inference → rebuild → `adt validate` proof exists yet. This file records what was verified and what remains operator-owned.

## Verified (exit 0)

| Check | Result |
|---|---|
| `uv run pytest tests/v318 -q` | 12 passed |
| `uv run ruff check src/harvester/v318 tests/v318 scripts/v318_*` | All checks passed |
| `dotnet build WowViewer.Tool.Inspect.csproj -c Debug` | 0 errors |
| `dotnet test WowViewer.Core.Tests --filter FullyQualifiedName~DevelopmentRefinerApply` | 4 passed |
| `v318_build_corpus.py --archive ../output/zarr/donor-archive --max-tiles 5 --apply` | 5 seen, 4 written, 1 named rejection (`missing_signal:height_257`), depth absent for all |
| `v318_train.py --corpus ../output/tmp/v318/corpus-smoke --epochs 1 --batch-size 2` | loss 20.45 (1 epoch, 4 CPU samples — plumbing only, not model quality) |

## Not verified (operator-owned or blocked)

- Real training: no GPU job was run; the operator owns training.
- Real inference over the development map: the smoke model is not usable.
- `adt validate` / determinism on a rebuilt map: no real model output exists.
- Viewer verdict (T042-equivalent): operator-owned.
- Depth prior: absent in all smoke samples; the operator will look for the ComfyUI output copies. No depth maps were regenerated.

## Next bounded step

Operator runs `v318_train.py` on the full clean corpus (exact command in [quickstart.md](../quickstart.md) §2), then the agent runs inference → rebuild → `adt validate` → evaluation on a bounded tile set and fills this file with the real gate table.
