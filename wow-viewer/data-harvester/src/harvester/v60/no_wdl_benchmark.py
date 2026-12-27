"""Spec 325 Wayfinder T5: canonical paired benchmark for the no-WDL development tiles.

Freezes one leak-free 4x4 spatial-block split over the authentic ``original_development``
guide packs, plus a manifest of PM4 Z anchors (T2) and the DXT1 endpoint files that T1
must produce. The split is anchored on the 266 non-flat ``h_mcvt`` tiles using the exact
algorithm and seed of ``v325_trestle_residual.spatial_block_split`` (212 train / 54 val),
then extended to every tile by its 4x4 block so no block crosses train/val anywhere in
the benchmark.

No datastores, no client-root loose ``development`` files, no GPU work.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

BENCHMARK_VERSION = "no-wdl-v1"
CANONICAL_CORPUS_TOKEN = "original_development"
BLOCK_SIZE = 4
VAL_FRACTION = 0.2
SPLIT_SEED = 325
FLAT_HEIGHT_STD = 1e-3
BLANK_LUMA_STD = 0.01
DXT1_ENDPOINT_DIR = "dxt1_endpoints"

SPLIT_FILES = (
    "train.txt",
    "val.txt",
    "paired_wdl.txt",
    "pseudo_wdl_eval.txt",
    "no_wdl_targets.txt",
    "tier1_neighbor.txt",
    "tier2_zero_neighbor.txt",
    "tier3_blank.txt",
)


@dataclass(frozen=True)
class BenchmarkTile:
    stem: str
    x: int
    y: int
    block: list[int]
    split: str
    role: str
    tier: int
    has_minimap: bool
    has_real_wdl: bool
    has_h_mcvt: bool
    h_mcvt_std: float
    luma_std: float
    cardinal_wdl_neighbors: int
    guide_dir: str
    dxt1_endpoint_file: str | None


def canonical_source_ok(meta: dict[str, Any]) -> bool:
    """True only when every declared source lies under ``original_development``."""
    sources = [meta.get("source_minimap"), meta.get("source_adt")]
    present = [str(s).replace("\\", "/").lower() for s in sources if s is not None and str(s) != ""]
    return bool(present) and all(CANONICAL_CORPUS_TOKEN in s for s in present)


def freeze_split(
    samples: list[dict[str, Any]],
    val_fraction: float = VAL_FRACTION,
    block_size: int = BLOCK_SIZE,
    seed: int = SPLIT_SEED,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Leak-free 4x4 spatial-block split; exact parity with ``v325_trestle_residual``."""
    blocks: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for s in samples:
        blocks.setdefault((int(s["x"]) // block_size, int(s["y"]) // block_size), []).append(s)
    keys = sorted(blocks)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(keys))
    target = max(1, int(len(samples) * val_fraction))
    val_keys: set[tuple[int, int]] = set()
    count = 0
    for idx in order:
        if count >= target:
            break
        val_keys.add(keys[idx])
        count += len(blocks[keys[idx]])
    val = [s for k in sorted(val_keys) for s in blocks[k]]
    train = [s for k in keys if k not in val_keys for s in blocks[k]]
    return train, val


def _luma_std(path: Path) -> float:
    gray = np.asarray(Image.open(path).convert("L"), dtype=np.float32) / 255.0
    return float(gray.std())


def _height_std(path: Path) -> float:
    return float(np.load(path, mmap_mode="r").astype(np.float32).std())


def discover_tiles(
    guide_root: Path,
    *,
    block_size: int = BLOCK_SIZE,
    val_fraction: float = VAL_FRACTION,
    seed: int = SPLIT_SEED,
) -> list[BenchmarkTile]:
    """Enumerate canonical guide-pack tiles and assign frozen split, role, and tier."""
    candidates: list[tuple[Path, dict[str, Any], int, int]] = []
    for tile_dir in sorted(guide_root.glob("*_*")):
        if not tile_dir.is_dir():
            continue
        meta_path = tile_dir / "meta.json"
        if not meta_path.is_file() or not (tile_dir / "i_real.png").is_file():
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if not canonical_source_ok(meta):
            continue
        parts = tile_dir.name.split("_")
        if len(parts) != 2 or not all(p.isdigit() for p in parts):
            continue
        candidates.append((tile_dir, meta, int(parts[0]), int(parts[1])))

    wdl_stems = {d.name for d, _, _, _ in candidates if (d / "h_wdl_257.npy").is_file()}
    wdl_coords = {(int(s.split("_")[0]), int(s.split("_")[1])) for s in wdl_stems}
    pseudo_samples: list[dict[str, Any]] = []
    for d, _, x, y in candidates:
        hp = d / "h_mcvt.npy"
        if hp.is_file() and _height_std(hp) >= FLAT_HEIGHT_STD:
            pseudo_samples.append({"x": x, "y": y, "stem": d.name})

    _, val_pseudo = freeze_split(pseudo_samples, val_fraction=val_fraction, block_size=block_size, seed=seed)
    val_blocks = {(int(s["x"]) // block_size, int(s["y"]) // block_size) for s in val_pseudo}

    tiles: list[BenchmarkTile] = []
    for d, _, x, y in candidates:
        hp = d / "h_mcvt.npy"
        has_h_mcvt = hp.is_file()
        h_std = _height_std(hp) if has_h_mcvt else 0.0
        l_std = _luma_std(d / "i_real.png")
        has_wdl = d.name in wdl_stems
        neighbors = sum(
            (x + dx, y + dy) in wdl_coords
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))
        )
        if l_std < BLANK_LUMA_STD:
            role, tier = "blank_minimap", 3
        elif has_h_mcvt and h_std >= FLAT_HEIGHT_STD:
            role, tier = "pseudo_wdl_eval", 1 if neighbors else 2
        elif has_wdl:
            role, tier = "paired_wdl", 1 if neighbors else 2
        else:
            role, tier = "no_wdl_target", 1 if neighbors else 2
        tiles.append(
            BenchmarkTile(
                stem=d.name,
                x=x,
                y=y,
                block=[x // block_size, y // block_size],
                split="val" if (x // block_size, y // block_size) in val_blocks else "train",
                role=role,
                tier=tier,
                has_minimap=True,
                has_real_wdl=has_wdl,
                has_h_mcvt=has_h_mcvt,
                h_mcvt_std=round(h_std, 6),
                luma_std=round(l_std, 6),
                cardinal_wdl_neighbors=neighbors,
                guide_dir=d.name,
                dxt1_endpoint_file=f"{DXT1_ENDPOINT_DIR}/{d.name}.npz" if has_wdl else None,
            )
        )
    return tiles


def _split_lists(tiles: list[BenchmarkTile]) -> dict[str, list[str]]:
    return {
        "train.txt": sorted(t.stem for t in tiles if t.split == "train"),
        "val.txt": sorted(t.stem for t in tiles if t.split == "val"),
        "paired_wdl.txt": sorted(t.stem for t in tiles if t.has_real_wdl),
        "pseudo_wdl_eval.txt": sorted(t.stem for t in tiles if t.role == "pseudo_wdl_eval"),
        "no_wdl_targets.txt": sorted(t.stem for t in tiles if t.role == "no_wdl_target"),
        "tier1_neighbor.txt": sorted(t.stem for t in tiles if t.tier == 1 and t.role == "no_wdl_target"),
        "tier2_zero_neighbor.txt": sorted(t.stem for t in tiles if t.tier == 2 and t.role == "no_wdl_target"),
        "tier3_blank.txt": sorted(t.stem for t in tiles if t.role == "blank_minimap"),
    }


def _relative_to_repo(path: Path) -> str:
    repo = Path(__file__).resolve().parents[3]
    try:
        return path.resolve().relative_to(repo).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def _build_payload(
    guide_root: Path,
    anchor_report: Path,
    tiles: list[BenchmarkTile],
    *,
    block_size: int,
    val_fraction: float,
    seed: int,
) -> tuple[dict[str, Any], dict[str, list[str]], dict[str, Any]]:
    anchors = json.loads(anchor_report.read_text(encoding="utf-8"))
    if "Corpus" not in anchors or "Coverage" not in anchors:
        raise ValueError(f"PM4 Z-anchor report missing Corpus/Coverage: {anchor_report}")
    splits = _split_lists(tiles)
    val_blocks = sorted({tuple(t.block) for t in tiles if t.split == "val"})
    counts = {
        "tiles": len(tiles),
        "train": len(splits["train.txt"]),
        "val": len(splits["val.txt"]),
        "paired_wdl": len(splits["paired_wdl.txt"]),
        "pseudo_wdl_eval": len(splits["pseudo_wdl_eval.txt"]),
        "no_wdl_target": len(splits["no_wdl_targets.txt"]),
        "tier1_neighbor": len(splits["tier1_neighbor.txt"]),
        "tier2_zero_neighbor": len(splits["tier2_zero_neighbor.txt"]),
        "tier3_blank": len(splits["tier3_blank.txt"]),
        "val_blocks": len(val_blocks),
    }
    manifest = {
        "version": BENCHMARK_VERSION,
        "canonical_corpus": CANONICAL_CORPUS_TOKEN,
        "guide_root": _relative_to_repo(guide_root),
        "anchor_report": _relative_to_repo(anchor_report),
        "split": {
            "block_size": block_size,
            "val_fraction": val_fraction,
            "seed": seed,
            "anchor_set": "non-flat h_mcvt tiles (266 on authentic corpus)",
            "val_blocks": [list(b) for b in val_blocks],
        },
        "counts": counts,
        "pm4_z_anchors": {
            "file": "pm4_z_anchors.json",
            "corpus": anchors["Corpus"],
            "coverage_all": {
                k: v for k, v in anchors["Coverage"]["ALL"].items() if not isinstance(v, list)
            },
        },
        "dxt1_endpoints": {
            "manifest": "dxt1_endpoints.manifest.json",
            "dir": DXT1_ENDPOINT_DIR,
            "status": "pending_t1",
            "count": len(splits["paired_wdl.txt"]),
        },
        "tiles": [asdict(t) for t in tiles],
    }
    dxt1_manifest = {
        "version": BENCHMARK_VERSION,
        "status": "pending_t1",
        "producer": "Wayfinder T1 (raw mip-0 DXT1 blocks from client MPQ BLP2 via MpqArchiveCatalog)",
        "files": [
            {"stem": t.stem, "path": t.dxt1_endpoint_file, "status": "pending_t1"}
            for t in tiles
            if t.dxt1_endpoint_file is not None
        ],
    }
    return manifest, splits, dxt1_manifest


def build_benchmark(
    guide_root: Path,
    anchor_report: Path,
    out_dir: Path,
    *,
    block_size: int = BLOCK_SIZE,
    val_fraction: float = VAL_FRACTION,
    seed: int = SPLIT_SEED,
) -> dict[str, Any]:
    """Write the frozen benchmark manifest, split lists, PM4 anchors, and DXT1 file manifest."""
    tiles = discover_tiles(guide_root, block_size=block_size, val_fraction=val_fraction, seed=seed)
    manifest, splits, dxt1_manifest = _build_payload(
        guide_root, anchor_report, tiles, block_size=block_size, val_fraction=val_fraction, seed=seed
    )
    manifest["generated_utc"] = datetime.now(UTC).isoformat()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (out_dir / "pm4_z_anchors.json").write_bytes(anchor_report.read_bytes())
    (out_dir / "dxt1_endpoints.manifest.json").write_text(
        json.dumps(dxt1_manifest, indent=2) + "\n", encoding="utf-8"
    )
    splits_dir = out_dir / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)
    for name, stems in splits.items():
        (splits_dir / name).write_text("".join(f"{s}\n" for s in stems), encoding="utf-8")
    return {"out_dir": str(out_dir), "counts": manifest["counts"], "version": BENCHMARK_VERSION}


def verify_benchmark(
    out_dir: Path,
    guide_root: Path,
    anchor_report: Path,
    *,
    block_size: int = BLOCK_SIZE,
    val_fraction: float = VAL_FRACTION,
    seed: int = SPLIT_SEED,
) -> list[str]:
    """Return a list of drift errors; empty means the frozen benchmark matches the corpus."""
    errors: list[str] = []
    manifest_path = out_dir / "manifest.json"
    if not manifest_path.is_file():
        return [f"missing {manifest_path}"]
    stored = json.loads(manifest_path.read_text(encoding="utf-8"))
    tiles = discover_tiles(guide_root, block_size=block_size, val_fraction=val_fraction, seed=seed)
    expected, splits, dxt1_manifest = _build_payload(
        guide_root, anchor_report, tiles, block_size=block_size, val_fraction=val_fraction, seed=seed
    )
    stored_no_ts = {k: v for k, v in stored.items() if k != "generated_utc"}
    if stored_no_ts != expected:
        errors.append("manifest.json drifted from canonical corpus")
    anchors_path = out_dir / "pm4_z_anchors.json"
    if not anchors_path.is_file() or anchors_path.read_bytes() != anchor_report.read_bytes():
        errors.append("pm4_z_anchors.json drifted from anchor report")
    dxt1_path = out_dir / "dxt1_endpoints.manifest.json"
    if not dxt1_path.is_file() or json.loads(dxt1_path.read_text(encoding="utf-8")) != dxt1_manifest:
        errors.append("dxt1_endpoints.manifest.json drifted")
    for name, stems in splits.items():
        path = out_dir / "splits" / name
        actual = path.read_text(encoding="utf-8").splitlines() if path.is_file() else None
        if actual != stems:
            errors.append(f"splits/{name} drifted")
    return errors
