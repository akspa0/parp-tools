"""Epic 311 T004/T006 — Phase 0 minimap quick filter (classification ledger only).

Wires EXISTING primitives; it does not implement a new matcher:

* ``multi_era_donor_matcher`` — ``embed()``, ``tile_of()``, ``DONORS`` era
  priority, 0.90 default threshold and cosine scoring.
* ``teacher_prior`` — ``build_prior_tensor()`` / ``pick_object_mask()`` with the
  unchanged ``DEFAULT_MASK_PRIORITY`` chain
  (object_precise_mask -> object_filtered_mask -> object_mask).
* ``asset_matcher`` — ``load_library_assets()``, ``load_library_index()``,
  ``build_thumbnails_from_captures()``, ``score_candidates()`` and
  ``build_hypothesis_from_bbox()`` as the second discriminator.

A tile is ``easy`` only when the minimap similarity clears ``--threshold`` AND
object-mask agreement clears ``--object-agreement-threshold``. Everything else
is ``hard`` with an explicit reason. This script never writes terrain, never
touches a gate and never lowers a threshold to force a classification.

Usage (from wow-viewer/data-harvester):
  uv run python scripts/phase0_quick_filter.py --tiles 20_30,20_6,58_28,13_13 \
      --out ../output/phase0_quick_filter_ledger.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import zarr
import zarr.storage
from PIL import Image

_SCRIPT_DIR = Path(__file__).resolve().parent
_HARVESTER_ROOT = _SCRIPT_DIR.parent
_WOW_ROOT = _HARVESTER_ROOT.parent
if str(_HARVESTER_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_HARVESTER_ROOT / "src"))

from multi_era_donor_matcher import DONORS, DEV_MINIMAP, embed, tile_of  # noqa: E402
from harvester.asset_matcher import (  # noqa: E402
    build_hypothesis_from_bbox,
    build_thumbnails_from_captures,
    load_library_assets,
    load_library_index,
    score_candidates,
)
from harvester.teacher_prior import DEFAULT_MASK_PRIORITY, build_prior_tensor  # noqa: E402

OUTPUT_ROOT = _WOW_ROOT / "output"
DEFAULT_OUT = OUTPUT_ROOT / "phase0_quick_filter_ledger.json"
DEFAULT_OBJECT_MASK_ROOT = OUTPUT_ROOT / "datasets" / "v60"
DEFAULT_LIBRARY = OUTPUT_ROOT / "old" / "object-library" / "objlib_0_5_3_3368.zarr"
DEFAULT_CAPTURE_CACHE = OUTPUT_ROOT / "tmp" / "phase0-quick-filter" / "captures"

# Defaults match the existing primitives; they are never silently reduced.
DEFAULT_MINIMAP_THRESHOLD = 0.90
DEFAULT_OBJECT_AGREEMENT_THRESHOLD = 0.50
DEFAULT_CANDIDATE_SCORE_FLOOR = 0.50
DEFAULT_LIBRARY_LIMIT = 512

# Build prefix used by the real object-mask zarr stores for each donor era.
ERA_STORE_PREFIX = {"3.0.1": "3_0_1_8303-", "3.3.5": "3_3_5_12340-"}
MASK_KEYS = ("object_precise_mask", "object_filtered_mask", "object_mask")


# ---------------------------------------------------------------------------
# CLI / selection
# ---------------------------------------------------------------------------

def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 0 minimap quick filter — classification ledger only."
    )
    parser.add_argument("--threshold", type=float, default=DEFAULT_MINIMAP_THRESHOLD,
                        help="Minimap cosine similarity floor (default: 0.90, the matcher default).")
    parser.add_argument("--object-agreement-threshold", type=float,
                        default=DEFAULT_OBJECT_AGREEMENT_THRESHOLD,
                        help="Fraction of mask components needing a candidate (default: 0.50).")
    parser.add_argument("--candidate-score-floor", type=float, default=DEFAULT_CANDIDATE_SCORE_FLOOR,
                        help="asset_matcher score floor for one agreeing component (default: 0.50).")
    parser.add_argument("--limit", type=int, default=None,
                        help="Cap the number of selected development tiles.")
    parser.add_argument("--tiles", type=str, default=None,
                        help="Comma-separated x_y tile ids, e.g. 20_30,20_6,58_28,13_13.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT,
                        help="Ledger path; must be under wow-viewer/output/.")
    parser.add_argument("--dev-dir", type=Path, default=DEV_MINIMAP,
                        help="Development minimap directory.")
    parser.add_argument("--donor-301", type=Path, default=None,
                        help="Override the 3.0.1 donor minimap directory.")
    parser.add_argument("--donor-335", type=Path, default=None,
                        help="Override the 3.3.5 donor minimap directory.")
    parser.add_argument("--object-mask-root", type=Path, default=DEFAULT_OBJECT_MASK_ROOT,
                        help="Root holding <build>-<map>.zarr object-mask stores.")
    parser.add_argument("--library", type=Path, default=DEFAULT_LIBRARY,
                        help="Object library zarr store (assets.parquet + capture arrays).")
    parser.add_argument("--library-limit", type=int, default=DEFAULT_LIBRARY_LIMIT,
                        help="Max captured assets materialised for the quick filter.")
    parser.add_argument("--capture-cache", type=Path, default=DEFAULT_CAPTURE_CACHE,
                        help="Directory for materialised <variant>_image.png/_mask.png captures.")
    return parser.parse_args(argv)


def _parse_tile_tokens(raw: str | None) -> set[tuple[int, int]]:
    if not raw:
        return set()
    out: set[tuple[int, int]] = set()
    for token in raw.split(","):
        token = token.strip()
        if not token:
            continue
        parts = token.split("_")
        if len(parts) < 2 or not parts[-1].isdigit() or not parts[-2].isdigit():
            raise ValueError(f"Bad --tiles token (expected x_y): {token!r}")
        out.add((int(parts[-2]), int(parts[-1])))
    return out


def _select_dev_files(dev_dir: Path, tiles: set[tuple[int, int]], limit: int | None) -> list[Path]:
    files = sorted(dev_dir.glob("development_*.png"))
    if tiles:
        files = [p for p in files if tile_of(p.stem) in tiles]
    if limit is not None:
        files = files[:limit]
    return files


def _donor_dirs(args: argparse.Namespace) -> list[tuple[str, Path, int]]:
    overrides = {"3.0.1": args.donor_301, "3.3.5": args.donor_335}
    return [
        (era, overrides.get(era) or directory, priority)
        for era, directory, priority in DONORS
    ]


# ---------------------------------------------------------------------------
# Signal 1 — reused minimap matcher
# ---------------------------------------------------------------------------

def _score_minimaps(
    dev_files: list[Path], donors: list[tuple[str, Path, int]], threshold: float
) -> dict[str, dict]:
    """Same embed/cosine/era-priority logic as multi_era_donor_matcher.main().

    Unlike that ledger, below-threshold tiles are kept with their best score so
    the quick-filter ledger has a row for every selected tile.
    """
    dev_feats, dev_stems = embed(dev_files)
    per_era: dict[str, dict[str, dict]] = {}
    for era, directory, _priority in donors:
        files = sorted(directory.glob("*.png")) if directory.is_dir() else []
        if not files:
            per_era[era] = {}
            continue
        donor_feats, donor_stems = embed(files)
        sim = dev_feats @ donor_feats.T
        best = np.argmax(sim, axis=1)
        era_rows: dict[str, dict] = {}
        for i, stem in enumerate(dev_stems):
            j = int(best[i])
            score = float(sim[i, j])
            era_rows[stem] = {
                "era": era,
                "donorTile": donor_stems[j],
                "similarity": round(score, 4),
                "clearsThreshold": score >= threshold,
            }
        per_era[era] = era_rows

    records: dict[str, dict] = {}
    for stem in dev_stems:
        era_best = {era: rows[stem] for era, rows in per_era.items() if stem in rows}
        all_matches = list(era_best.values())
        best_overall = max(all_matches, key=lambda m: m["similarity"]) if all_matches else None
        # Era priority: lower priority number wins ties, exactly as the matcher does.
        chosen = None
        for era, _directory, _priority in donors:
            candidate = era_best.get(era)
            if candidate is not None and candidate["clearsThreshold"]:
                chosen = candidate
                break
        effective = chosen or best_overall
        records[stem] = {
            "bestEra": effective["era"] if effective else None,
            "bestDonorTile": effective["donorTile"] if effective else None,
            "similarity": effective["similarity"] if effective else None,
            "clearsThreshold": bool(chosen is not None),
            "chosenEra": chosen["era"] if chosen else None,
            "eraBest": era_best,
        }
    return records


# ---------------------------------------------------------------------------
# Signal 2 — reused teacher_prior mask chain + asset_matcher
# ---------------------------------------------------------------------------

def _read_zarr_array(path: Path, key: str) -> np.ndarray | None:
    store = zarr.storage.LocalStore(str(path), read_only=True)
    root = zarr.open_group(store, mode="r")
    if key not in root:
        return None
    return np.asarray(root[key][:])


def _find_mask_store(
    object_mask_root: Path, era: str, donor_tile: str | None
) -> tuple[Path, int, dict] | None:
    """Map a donor minimap stem to a real object-mask zarr store + tile id."""
    if not donor_tile:
        return None
    xy = tile_of(donor_tile)
    if xy is None:
        return None
    parts = donor_tile.split("_")
    map_name = "_".join(parts[:-2])
    prefix = ERA_STORE_PREFIX.get(era)
    if not prefix or not map_name:
        return None
    store_path = object_mask_root / f"{prefix}{map_name}.zarr"
    index_path = store_path / "index.parquet"
    if not store_path.is_dir() or not index_path.exists():
        return None
    rows = pq.read_table(str(index_path)).to_pylist()
    match = next(
        (r for r in rows if int(r.get("tile_x") or -1) == xy[0]
         and int(r.get("tile_y") or -1) == xy[1]),
        None,
    )
    if match is None:
        return None
    tile_id = int(match.get("tile_id") or -1)
    precise = _read_zarr_array(store_path, "object_precise_mask")
    if precise is None or tile_id < 0 or tile_id >= precise.shape[0]:
        return None
    return store_path, tile_id, match


def _select_object_mask(
    minimap_rgb: np.ndarray, store_path: Path, tile_id: int
) -> tuple[np.ndarray, str, str]:
    """Use the unchanged teacher_prior preference chain on a real mask store."""
    arrays = {key: _read_zarr_array(store_path, key) for key in MASK_KEYS}
    slices = {
        key: (arr[tile_id] if arr is not None and tile_id < arr.shape[0] else None)
        for key, arr in arrays.items()
    }
    _tensor, mask_uint8, _confidence, source = build_prior_tensor(
        minimap_rgb,
        slices["object_filtered_mask"],
        slices["object_precise_mask"],
        slices["object_mask"],
    )
    origin = f"{store_path}#tile_id={tile_id}"
    return mask_uint8, source.value, origin


def _connected_components(mask: np.ndarray) -> list[tuple[tuple[int, int, int, int], int]]:
    """4-connected components as (bbox_xyxy, pixel_count); no matcher logic."""
    height, width = mask.shape
    seen = np.zeros_like(mask, dtype=bool)
    components: list[tuple[tuple[int, int, int, int], int]] = []
    ys, xs = np.nonzero(mask)
    for start_y, start_x in zip(ys, xs):
        if seen[start_y, start_x]:
            continue
        stack = [(int(start_y), int(start_x))]
        seen[start_y, start_x] = True
        min_x = max_x = int(start_x)
        min_y = max_y = int(start_y)
        count = 0
        while stack:
            y, x = stack.pop()
            count += 1
            min_x, max_x = min(min_x, x), max(max_x, x)
            min_y, max_y = min(min_y, y), max(max_y, y)
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                ny, nx = y + dy, x + dx
                if 0 <= ny < height and 0 <= nx < width and mask[ny, nx] and not seen[ny, nx]:
                    seen[ny, nx] = True
                    stack.append((ny, nx))
        components.append(((min_x, min_y, max_x + 1, max_y + 1), count))
    return components


def _materialize_captures(
    library: Path, cache_dir: Path, limit: int
) -> tuple[list, dict]:
    """Export zarr capture arrays to the PNG layout the reused primitive reads."""
    assets = load_library_assets(library)
    index_rows = load_library_index(library)
    info = {
        "library": str(library),
        "assetRows": len(assets),
        "indexRows": len(index_rows),
        "materialized": 0,
        "thumbnails": 0,
        "captureLayout": "zarr capture_rgb/capture_mask -> <variant>_image.png/_mask.png",
    }
    if not assets:
        return [], info
    root = zarr.open_group(zarr.storage.LocalStore(str(library), read_only=True), mode="r")
    if "capture_rgb" not in root or "capture_mask" not in root:
        return [], info
    rgb = root["capture_rgb"]
    mask = root["capture_mask"]
    cache_dir.mkdir(parents=True, exist_ok=True)
    selected: list[dict] = []
    for row_idx, asset in enumerate(assets):
        if len(selected) >= limit:
            break
        if str(asset.get("capture_status", "")) != "captured":
            continue
        variant_id = str(asset.get("preferred_variant_id", "") or "")
        if not variant_id or row_idx >= rgb.shape[0] or row_idx >= mask.shape[0]:
            continue
        image_path = cache_dir / f"{variant_id}_image.png"
        mask_path = cache_dir / f"{variant_id}_mask.png"
        if not image_path.exists():
            Image.fromarray(np.asarray(rgb[row_idx]).astype(np.uint8), "RGB").save(image_path)
        if not mask_path.exists():
            Image.fromarray(np.asarray(mask[row_idx]).astype(np.uint8), "L").save(mask_path)
        selected.append(asset)
    thumbnails = build_thumbnails_from_captures(cache_dir, selected)
    info["materialized"] = len(selected)
    info["thumbnails"] = len(thumbnails)
    return thumbnails, info


def _object_agreement(
    minimap_rgb: np.ndarray,
    mask: np.ndarray,
    thumbnails: list,
    candidate_floor: float,
) -> dict:
    """Run the reused asset_matcher over connected components of the chosen mask."""
    components = _connected_components(mask)
    result = {
        "componentCount": len(components),
        "agreeingComponents": 0,
        "agreement": 0.0,
        "bestCandidateScore": None,
        "bestComponentBbox": None,
        "hypothesis": None,
        "reason": None,
    }
    if not components:
        result["reason"] = "no_object_components"
        return result
    if not thumbnails:
        result["reason"] = "missing_asset_library"
        return result

    agreeing = 0
    best_score = -1.0
    best_bbox = None
    for bbox, _count in components:
        candidates = score_candidates(minimap_rgb, mask, bbox, thumbnails, top_k=5)
        top = float(candidates[0].score) if candidates else 0.0
        if top >= candidate_floor:
            agreeing += 1
        if top > best_score:
            best_score = top
            best_bbox = bbox
    result["agreeingComponents"] = agreeing
    result["agreement"] = round(agreeing / len(components), 4)
    result["bestCandidateScore"] = round(best_score, 4)
    result["bestComponentBbox"] = list(best_bbox) if best_bbox else None
    if best_bbox is not None:
        hypothesis = build_hypothesis_from_bbox(
            tile_id=0,
            instance_id=0,
            minimap_rgb=minimap_rgb,
            object_mask=mask,
            bbox_xyxy=best_bbox,
            thumbnails=thumbnails,
            top_k=5,
        )
        result["hypothesis"] = {
            "maskBbox": list(hypothesis.mask_bbox),
            "assetCandidatePaths": list(hypothesis.asset_candidate_paths),
            "assetCandidateScores": [round(float(s), 4) for s in hypothesis.asset_candidate_scores],
            "assetCandidateLibraryIds": list(hypothesis.asset_candidate_library_ids),
        }
    return result


# ---------------------------------------------------------------------------
# Ledger assembly
# ---------------------------------------------------------------------------

def _load_minimap(path: Path) -> np.ndarray:
    with Image.open(path) as img:
        return np.asarray(img.convert("RGB"), dtype=np.uint8)


def _classify_row(
    path: Path,
    minimap: dict,
    object_signal: dict,
    args: argparse.Namespace,
) -> dict:
    reasons: list[str] = []
    if not minimap.get("clearsThreshold"):
        reasons.append("minimap_below_threshold")
    if object_signal.get("reason"):
        reasons.append(object_signal["reason"])
    elif object_signal.get("agreement", 0.0) < args.object_agreement_threshold:
        reasons.append("object_agreement_below_threshold")
    easy = not reasons
    return {
        "tile": path.stem,
        "tileXY": list(tile_of(path.stem) or (None, None)),
        "classification": "easy" if easy else "hard",
        "reasons": reasons,
        "minimap": minimap,
        "object": object_signal,
    }


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    t0 = time.time()

    out_path = args.out.resolve()
    if OUTPUT_ROOT.resolve() not in out_path.parents:
        print(f"--out must be under {OUTPUT_ROOT}: {out_path}", file=sys.stderr)
        return 2

    selected = _select_dev_files(args.dev_dir, _parse_tile_tokens(args.tiles), args.limit)
    if not selected:
        print("No development tiles selected", file=sys.stderr)
        return 2

    donors = _donor_dirs(args)
    minimap_records = _score_minimaps(selected, donors, args.threshold)

    thumbnails, library_info = _materialize_captures(
        args.library, args.capture_cache, args.library_limit
    )
    print(f"selected tiles: {len(selected)}")
    print(f"library: {library_info['thumbnails']} thumbnails "
          f"from {library_info['assetRows']} asset rows")
    print(f"object-mask root: {args.object_mask_root}")

    rows: list[dict] = []
    for path in selected:
        minimap = minimap_records.get(path.stem, {})
        object_signal: dict = {
            "maskSource": None,
            "maskOrigin": None,
            "componentCount": 0,
            "agreeingComponents": 0,
            "agreement": None,
            "bestCandidateScore": None,
            "reason": "missing_object_mask",
        }
        try:
            located = _find_mask_store(
                args.object_mask_root, minimap.get("bestEra"), minimap.get("bestDonorTile")
            )
            if located is not None:
                store_path, tile_id, _index_row = located
                minimap_rgb = _load_minimap(path)
                mask, source, origin = _select_object_mask(minimap_rgb, store_path, tile_id)
                agreement = _object_agreement(
                    minimap_rgb, mask, thumbnails, args.candidate_score_floor
                )
                object_signal = {
                    "maskSource": source,
                    "maskOrigin": origin,
                    **agreement,
                }
        except Exception as exc:  # noqa: BLE001 — record as a hard tile, never drop it
            object_signal["reason"] = f"object_signal_error: {type(exc).__name__}: {exc}"
            print(f"[WARN] {path.stem}: {object_signal['reason']}")
        rows.append(_classify_row(path, minimap, object_signal, args))

    easy_count = sum(1 for r in rows if r["classification"] == "easy")
    hard_count = len(rows) - easy_count
    ledger = {
        "schema": "phase0-quick-filter-v1",
        "createdAt": datetime.now(timezone.utc).isoformat(),
        "purpose": "classification ledger only — no terrain, no gate, no threshold change",
        "inputs": {
            "developmentMinimaps": str(args.dev_dir),
            "donors": [
                {"era": era, "directory": str(directory), "priority": priority}
                for era, directory, priority in donors
            ],
            "objectMaskRoot": str(args.object_mask_root),
            "assetLibrary": library_info,
            "captureCache": str(args.capture_cache),
            "maskPriority": list(DEFAULT_MASK_PRIORITY),
        },
        "thresholds": {
            "minimapSimilarity": args.threshold,
            "objectAgreement": args.object_agreement_threshold,
            "candidateScoreFloor": args.candidate_score_floor,
        },
        "summary": {
            "selected": len(selected),
            "rowCount": len(rows),
            "rowCountCheck": "PASS" if len(rows) == len(selected) else "FAIL",
            "easy": easy_count,
            "hard": hard_count,
        },
        "rows": rows,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(ledger, indent=2), encoding="utf-8")

    print(f"easy={easy_count} hard={hard_count} total={len(rows)} "
          f"row_count_check={ledger['summary']['rowCountCheck']}")
    for row in rows:
        if row["classification"] == "hard":
            print(f"  hard {row['tile']}: {', '.join(row['reasons'])}")
    print(f"ledger: {out_path}")
    print(f"elapsed: {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
