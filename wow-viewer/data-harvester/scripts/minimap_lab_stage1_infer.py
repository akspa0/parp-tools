"""Fast seamless 8-neighbor halo inference CLI for Stage 1 CanonicalizerUNet (I_real -> I_clean, M_obj, M_water)."""

from __future__ import annotations

import argparse
import functools
import json
import os
import re
import sys
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

import numpy as np
import torch
from PIL import Image

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from minimap_lab.checkpoint import atomic_json_save, resolve_amp, resolve_device  # noqa: E402
from minimap_lab.dataset import TILE_SIZE  # noqa: E402
from minimap_lab.stage1.model import CanonicalizerConfig, CanonicalizerUNet  # noqa: E402

_COORD_RE = re.compile(r"(\d+)_(\d+)$")
_MINIMAP_NAMED_RE = re.compile(r"^(?P<map>.+)_(?P<x>\d{1,2})_(?P<y>\d{1,2})\.png$", re.IGNORECASE)
_MINIMAP_BARE_RE = re.compile(r"^(?P<x>\d{1,2})_(?P<y>\d{1,2})\.png$", re.IGNORECASE)


@dataclass(frozen=True)
class Stage1InputTile:
    """Single tile discovered from a guide pack or loose minimap directory."""

    tile_id: str
    map_name: str
    tile_x: int
    tile_y: int
    tile_dir: Path
    input_path: Path


def _parse_map_and_coords(meta: dict[str, Any], tile_dir: Path) -> tuple[str, int, int]:
    map_name = meta.get("map")
    tile_x = meta.get("tile_x")
    tile_y = meta.get("tile_y")
    if (
        isinstance(map_name, str)
        and map_name.strip()
        and isinstance(tile_x, int)
        and isinstance(tile_y, int)
    ):
        return map_name.strip(), int(tile_x), int(tile_y)

    match = _COORD_RE.search(tile_dir.name)
    if match:
        fallback_map = (
            map_name.strip()
            if isinstance(map_name, str) and map_name.strip()
            else tile_dir.parent.name
        )
        return fallback_map or "unknown", int(match.group(1)), int(match.group(2))
    return tile_dir.parent.name or "unknown", 0, 0


def discover_guide_pack_tiles(
    guide_pack_dir: str | Path,
    map_name_override: str | None = None,
) -> list[Stage1InputTile]:
    """Discover tiles under a C# `export-loose-factors` or factor-pack directory."""
    root = Path(guide_pack_dir)
    if not root.exists():
        raise FileNotFoundError(f"Guide pack directory does not exist: {root}")

    filter_map = (
        map_name_override.strip().lower()
        if map_name_override and map_name_override.strip()
        else None
    )
    tiles: list[Stage1InputTile] = []
    seen_dirs: set[Path] = set()

    for meta_path in sorted(root.rglob("meta.json")):
        tile_dir = meta_path.parent
        resolved = tile_dir.resolve()
        if resolved in seen_dirs:
            continue

        real_path = tile_dir / "i_real.png"
        clean_path = tile_dir / "i_clean.png"
        input_path = (
            real_path
            if real_path.is_file()
            else (clean_path if clean_path.is_file() else None)
        )
        if input_path is None:
            continue

        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(meta, dict):
            continue

        parsed_map, tx, ty = _parse_map_and_coords(meta, tile_dir)
        if filter_map is not None and parsed_map.lower() != filter_map:
            continue

        seen_dirs.add(resolved)
        tiles.append(
            Stage1InputTile(
                tile_id=f"{parsed_map}/{tx}_{ty}",
                map_name=parsed_map,
                tile_x=tx,
                tile_y=ty,
                tile_dir=tile_dir,
                input_path=input_path,
            )
        )

    tiles.sort(key=lambda t: (t.map_name, t.tile_x, t.tile_y, t.tile_dir.as_posix()))
    return tiles


def discover_loose_minimap_tiles(
    minimap_dir: str | Path,
    map_name: str | None = None,
) -> list[Stage1InputTile]:
    """Discover loose minimap PNGs (`<map>_<x>_<y>.png` or `<x>_<y>.png`)."""
    root = Path(minimap_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Minimap directory does not exist: {root}")

    filter_map = map_name.strip() if isinstance(map_name, str) and map_name.strip() else None
    filter_lower = filter_map.lower() if filter_map is not None else None
    tiles: list[Stage1InputTile] = []
    seen_keys: set[tuple[str, int, int]] = set()

    for path in sorted(root.iterdir(), key=lambda p: p.name.lower()):
        if not path.is_file():
            continue
        bare = _MINIMAP_BARE_RE.match(path.name)
        named = None if bare is not None else _MINIMAP_NAMED_RE.match(path.name)
        if bare is not None:
            parsed_map = filter_map if filter_map is not None else (root.name or "unknown")
            tx, ty = int(bare.group("x")), int(bare.group("y"))
        elif named is not None:
            parsed_map = named.group("map").strip()
            if not parsed_map:
                continue
            if filter_lower is not None:
                if parsed_map.lower() != filter_lower:
                    continue
                assert filter_map is not None
                parsed_map = filter_map
            tx, ty = int(named.group("x")), int(named.group("y"))
        else:
            continue

        if not (0 <= tx <= 63 and 0 <= ty <= 63):
            continue
        key = (parsed_map.lower(), tx, ty)
        if key in seen_keys:
            continue
        seen_keys.add(key)

        tiles.append(
            Stage1InputTile(
                tile_id=f"{parsed_map}/{tx}_{ty}",
                map_name=parsed_map,
                tile_x=tx,
                tile_y=ty,
                tile_dir=root,
                input_path=path,
            )
        )

    tiles.sort(key=lambda t: (t.map_name, t.tile_x, t.tile_y))
    return tiles


_T = TypeVar("_T")


def _threadsafe_lru_cache(maxsize: int) -> Callable[[Callable[..., _T]], Callable[..., _T]]:
    """Bounded thread-safe LRU cache locking only on lookup/insert, never during disk I/O."""

    def decorator(fn: Callable[..., _T]) -> Callable[..., _T]:
        cache: OrderedDict[tuple[Any, ...], _T] = OrderedDict()
        lock = threading.Lock()

        @functools.wraps(fn)
        def wrapper(*args: Any) -> _T:
            with lock:
                if args in cache:
                    cache.move_to_end(args)
                    return cache[args]
            value = fn(*args)
            with lock:
                if args in cache:
                    cache.move_to_end(args)
                    return cache[args]
                cache[args] = value
                if len(cache) > maxsize:
                    cache.popitem(last=False)
                return value

        def cache_clear() -> None:
            with lock:
                cache.clear()

        wrapper.cache_clear = cache_clear  # type: ignore[attr-defined]
        return wrapper

    return decorator


@_threadsafe_lru_cache(maxsize=256)
def _load_rgb_cached(path_str: str) -> np.ndarray:
    with Image.open(path_str) as img:
        rgb = img.convert("RGB")
        if rgb.size != (TILE_SIZE, TILE_SIZE):
            rgb = rgb.resize((TILE_SIZE, TILE_SIZE), Image.Resampling.BILINEAR)
        return np.asarray(rgb, dtype=np.float32) / 255.0


def assemble_halo_rgb(
    tile: Stage1InputTile,
    neighbor_lookup: dict[tuple[str, int, int], Stage1InputTile],
    halo: int,
) -> np.ndarray:
    """Assemble seamless `(3, 256 + 2*halo, 256 + 2*halo)` RGB tensor with 8-neighbor context."""
    center_rgb = _load_rgb_cached(str(tile.input_path))
    if halo == 0:
        return np.ascontiguousarray(center_rgb.transpose(2, 0, 1), dtype=np.float32)

    h_sz = TILE_SIZE
    w_sz = TILE_SIZE
    out_h = h_sz + 2 * halo
    out_w = w_sz + 2 * halo

    rgb_pad = np.pad(center_rgb, ((halo, halo), (halo, halo), (0, 0)), mode="reflect")
    row_slices = {
        -1: (slice(h_sz - halo, h_sz), slice(0, halo)),
        0: (slice(0, h_sz), slice(halo, halo + h_sz)),
        1: (slice(0, halo), slice(halo + h_sz, out_h)),
    }
    col_slices = {
        -1: (slice(w_sz - halo, w_sz), slice(0, halo)),
        0: (slice(0, w_sz), slice(halo, halo + w_sz)),
        1: (slice(0, halo), slice(halo + w_sz, out_w)),
    }
    map_key = tile.map_name.lower()

    for dy in (-1, 0, 1):
        src_r, dst_r = row_slices[dy]
        for dx in (-1, 0, 1):
            if dx == 0 and dy == 0:
                continue
            nbr = neighbor_lookup.get((map_key, tile.tile_x + dx, tile.tile_y + dy))
            if nbr is None:
                continue
            src_c, dst_c = col_slices[dx]
            nbr_rgb = _load_rgb_cached(str(nbr.input_path))
            rgb_pad[dst_r, dst_c, :] = nbr_rgb[src_r, src_c, :]

    return np.ascontiguousarray(rgb_pad.transpose(2, 0, 1), dtype=np.float32)


def _atomic_png_save(img: Image.Image, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    img.save(tmp, format="PNG")
    os.replace(tmp, path)


def _rgb_chw_to_pil(rgb_chw: np.ndarray) -> Image.Image:
    hw3 = np.nan_to_num(rgb_chw.transpose(1, 2, 0).astype(np.float32, copy=False), nan=0.0, posinf=1.0, neginf=0.0)
    u8 = np.clip(hw3 * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
    img = Image.fromarray(u8, mode="RGB")
    if img.size != (TILE_SIZE, TILE_SIZE):
        img = img.resize((TILE_SIZE, TILE_SIZE), Image.Resampling.BILINEAR)
    return img


def _mask_hw_to_pil(mask_hw: np.ndarray) -> Image.Image:
    clean = np.nan_to_num(mask_hw.astype(np.float32, copy=False), nan=0.0, posinf=1.0, neginf=0.0)
    u8 = np.clip(clean * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
    img = Image.fromarray(u8, mode="L")
    if img.size != (TILE_SIZE, TILE_SIZE):
        img = img.resize((TILE_SIZE, TILE_SIZE), Image.Resampling.BILINEAR)
    return img


def _load_stage1_model(
    ckpt_path: Path,
    device: torch.device,
) -> tuple[CanonicalizerUNet, CanonicalizerConfig, dict[str, Any]]:
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Stage 1 checkpoint not found: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg_dict = ckpt.get("config") or {}
    model_cfg = CanonicalizerConfig(
        in_channels=int(cfg_dict.get("in_channels", 3)),
        base_channels=int(cfg_dict.get("base_channels", 48)),
        levels=int(cfg_dict.get("levels", 4)),
    )
    model = CanonicalizerUNet(model_cfg).to(device)
    state = ckpt.get("ema_state") or ckpt["model_state"]
    model.load_state_dict(state)
    model.eval()
    return model, model_cfg, ckpt


def _write_stage1_tile_outputs(
    tile: Stage1InputTile,
    dest_root: Path,
    clean_chw: np.ndarray,
    obj_hw: np.ndarray,
    water_hw: np.ndarray,
) -> dict[str, Any]:
    tile_out = dest_root / tile.map_name / f"{tile.tile_x:02d}_{tile.tile_y:02d}"
    tile_out.mkdir(parents=True, exist_ok=True)

    _atomic_png_save(_rgb_chw_to_pil(clean_chw), tile_out / "i_clean_pred.png")
    _atomic_png_save(_mask_hw_to_pil(obj_hw), tile_out / "m_obj_pred.png")
    _atomic_png_save(_mask_hw_to_pil(water_hw), tile_out / "m_water_pred.png")

    obj_fraction = float(np.mean(obj_hw >= 0.5))
    water_fraction = float(np.mean(water_hw >= 0.5))

    meta_payload = {
        "map": tile.map_name,
        "tile_x": tile.tile_x,
        "tile_y": tile.tile_y,
        "obj_fraction": obj_fraction,
        "water_fraction": water_fraction,
        "source_input": str(tile.input_path),
    }
    atomic_json_save(meta_payload, tile_out / "meta.json")

    return {
        "tile_id": tile.tile_id,
        "map": tile.map_name,
        "tile_x": tile.tile_x,
        "tile_y": tile.tile_y,
        "output_dir": str(tile_out),
        "obj_fraction": obj_fraction,
        "water_fraction": water_fraction,
        "source_input": str(tile.input_path),
    }


def run_stage1_inference(
    ckpt_path: str | Path,
    out_dir: str | Path,
    guide_pack_dir: str | Path | None = None,
    minimap_dir: str | Path | None = None,
    map_name: str | None = None,
    halo: int = 64,
    batch_size: int = 16,
    io_workers: int = 8,
    device: str = "auto",
    amp_mode: str = "auto",
    no_amp: bool = False,
    limit: int | None = None,
) -> dict[str, Any]:
    """Run seamless halo Stage 1 inference and emit i_clean_pred/m_obj_pred/m_water_pred per tile."""
    if (guide_pack_dir is None) == (minimap_dir is None):
        raise ValueError("Specify exactly one of --guide-pack-dir or --minimap-dir.")
    if halo < 0 or halo > 128 or (halo % 16) != 0:
        raise ValueError(f"halo must be a multiple of 16 in [0, 128], got {halo}.")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}.")
    io_workers = max(1, int(io_workers))

    t_total_start = time.perf_counter()
    exec_device = resolve_device(device)
    use_cuda = exec_device.type == "cuda"
    amp_dtype, _ = resolve_amp(exec_device, no_amp=no_amp, amp_mode=amp_mode)
    model, _, _ = _load_stage1_model(Path(ckpt_path), exec_device)

    if guide_pack_dir is not None:
        all_tiles = discover_guide_pack_tiles(guide_pack_dir, map_name_override=map_name)
    else:
        assert minimap_dir is not None
        all_tiles = discover_loose_minimap_tiles(minimap_dir, map_name=map_name)

    if not all_tiles:
        raise RuntimeError("No input tiles discovered for Stage 1 inference.")

    selected = all_tiles[:limit] if (limit is not None and limit > 0) else list(all_tiles)
    total_tiles = len(selected)
    neighbor_lookup: dict[tuple[str, int, int], Stage1InputTile] = {
        (t.map_name.lower(), t.tile_x, t.tile_y): t for t in all_tiles
    }

    dest_root = Path(out_dir)
    dest_root.mkdir(parents=True, exist_ok=True)
    print(
        f"[stage1-infer] Tiles={total_tiles} | halo={halo}px | batch={batch_size} | "
        f"io_workers={io_workers} | device={exec_device} | amp={amp_dtype}",
        flush=True,
    )

    batches = [selected[i : i + batch_size] for i in range(0, total_tiles, batch_size)]

    def _submit_read_batch(
        pool: ThreadPoolExecutor,
        chunk: list[Stage1InputTile],
    ) -> list[Future[np.ndarray]]:
        return [pool.submit(assemble_halo_rgb, tile, neighbor_lookup, halo) for tile in chunk]

    t_infer_start = time.perf_counter()
    processed_tiles = 0
    last_infer_log = 0
    records_by_idx: list[dict[str, Any] | None] = [None] * total_tiles
    write_futures: dict[Future[dict[str, Any]], int] = {}

    with (
        torch.no_grad(),
        ThreadPoolExecutor(max_workers=io_workers) as read_pool,
        ThreadPoolExecutor(max_workers=io_workers) as write_pool,
    ):
        pending_reads = _submit_read_batch(read_pool, batches[0])
        tile_offset = 0
        for batch_idx, chunk in enumerate(batches):
            batch_inputs = [fut.result() for fut in pending_reads]
            if batch_idx + 1 < len(batches):
                pending_reads = _submit_read_batch(read_pool, batches[batch_idx + 1])

            batch_cpu = torch.from_numpy(np.ascontiguousarray(np.stack(batch_inputs, axis=0)))
            if use_cuda:
                batch_cpu = batch_cpu.pin_memory()
            batch_t = batch_cpu.to(exec_device, non_blocking=use_cuda)

            ctx = (
                torch.amp.autocast(device_type=exec_device.type, dtype=amp_dtype)
                if amp_dtype is not None
                else nullcontext()
            )
            with ctx:
                preds = model(batch_t)

            clean_t = preds["clean"].float()
            obj_t = torch.sigmoid(preds["obj_logits"].float())
            water_t = torch.sigmoid(preds["water_logits"].float())

            if halo > 0:
                clean_t = clean_t[:, :, halo : halo + TILE_SIZE, halo : halo + TILE_SIZE]
                obj_t = obj_t[:, :, halo : halo + TILE_SIZE, halo : halo + TILE_SIZE]
                water_t = water_t[:, :, halo : halo + TILE_SIZE, halo : halo + TILE_SIZE]

            clean_np = clean_t.cpu().numpy()
            obj_np = obj_t[:, 0].cpu().numpy()
            water_np = water_t[:, 0].cpu().numpy()

            for local_idx, tile in enumerate(chunk):
                global_idx = tile_offset + local_idx
                fut = write_pool.submit(
                    _write_stage1_tile_outputs,
                    tile,
                    dest_root,
                    clean_np[local_idx],
                    obj_np[local_idx],
                    water_np[local_idx],
                )
                write_futures[fut] = global_idx

            tile_offset += len(chunk)
            processed_tiles += len(chunk)
            if (
                total_tiles <= 64
                or processed_tiles == total_tiles
                or (processed_tiles - last_infer_log) >= 64
            ):
                infer_elapsed = max(time.perf_counter() - t_infer_start, 1e-6)
                rate = processed_tiles / infer_elapsed
                eta = max(total_tiles - processed_tiles, 0) / rate if rate > 0.0 else 0.0
                print(
                    f"[stage1-infer {processed_tiles}/{total_tiles} | {rate:.1f} tiles/s | "
                    f"elapsed {infer_elapsed:.1f}s | ETA {eta:.1f}s]",
                    flush=True,
                )
                last_infer_log = processed_tiles

        for fut in as_completed(write_futures):
            idx = write_futures[fut]
            records_by_idx[idx] = fut.result()

    per_tile_records: list[dict[str, Any]] = [r for r in records_by_idx if r is not None]
    mean_obj_fraction = (
        float(np.mean([r["obj_fraction"] for r in per_tile_records]))
        if per_tile_records
        else 0.0
    )
    mean_water_fraction = (
        float(np.mean([r["water_fraction"] for r in per_tile_records]))
        if per_tile_records
        else 0.0
    )
    total_elapsed = time.perf_counter() - t_total_start

    summary: dict[str, Any] = {
        "ckpt": str(ckpt_path),
        "guide_pack_dir": str(guide_pack_dir) if guide_pack_dir is not None else None,
        "minimap_dir": str(minimap_dir) if minimap_dir is not None else None,
        "halo_px": halo,
        "tile_count": total_tiles,
        "mean_obj_fraction": mean_obj_fraction,
        "mean_water_fraction": mean_water_fraction,
        "elapsed_sec": total_elapsed,
        "tiles": per_tile_records,
    }
    summary_path = dest_root / "stage1_infer_summary.json"
    atomic_json_save(summary, summary_path)
    print(
        f"[stage1-infer] Wrote {total_tiles} tile(s) "
        f"(mean_obj={mean_obj_fraction:.1%}, mean_water={mean_water_fraction:.1%}, "
        f"total={total_elapsed:.1f}s) -> {summary_path}",
        flush=True,
    )
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="minimap_lab_stage1_infer",
        description=(
            "Run seamless 8-neighbor halo inference with a trained Stage 1 CanonicalizerUNet "
            "checkpoint (I_real -> i_clean_pred, m_obj_pred, m_water_pred)."
        ),
    )
    parser.add_argument("--ckpt", type=str, required=True, help="Path to Stage 1 checkpoint (.pt).")
    parser.add_argument("--out", type=str, required=True, help="Output prediction directory.")
    parser.add_argument(
        "--guide-pack-dir",
        type=str,
        default=None,
        help="Directory containing guide-pack tile folders (i_real.png, meta.json).",
    )
    parser.add_argument(
        "--minimap-dir",
        type=str,
        default=None,
        help="Flat directory of loose minimap PNG tiles (<map>_<x>_<y>.png or <x>_<y>.png).",
    )
    parser.add_argument("--map-name", type=str, default=None, help="Optional map name filter/override.")
    parser.add_argument(
        "--halo",
        type=int,
        default=64,
        help="8-neighbor overlap halo in pixels (multiple of 16 in [0, 128], default: 64).",
    )
    parser.add_argument("--batch-size", type=int, default=16, help="Inference batch size (default: 16).")
    parser.add_argument(
        "--io-workers",
        type=int,
        default=8,
        help="Worker threads for parallel halo stitching and PNG writes (default: 8, clamped >= 1).",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "cpu"),
        default="auto",
        help="Execution device.",
    )
    parser.add_argument(
        "--amp",
        choices=("auto", "fp16", "bf16", "none"),
        default="auto",
        help="Mixed precision mode on CUDA.",
    )
    parser.add_argument("--no-amp", action="store_true", help="Disable AMP on CUDA.")
    parser.add_argument("--limit", type=int, default=None, help="Optional max tile count.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    run_stage1_inference(
        ckpt_path=args.ckpt,
        out_dir=args.out,
        guide_pack_dir=args.guide_pack_dir,
        minimap_dir=args.minimap_dir,
        map_name=args.map_name,
        halo=args.halo,
        batch_size=args.batch_size,
        io_workers=max(1, args.io_workers),
        device=args.device,
        amp_mode=args.amp,
        no_amp=args.no_amp,
        limit=args.limit,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
