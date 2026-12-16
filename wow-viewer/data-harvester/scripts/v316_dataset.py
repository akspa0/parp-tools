"""Spec 316 donor-archive CLI (T003).

Verbs: ``build``, ``finalize``, ``verify``, ``fetch``, ``correlate``, ``embed``,
``query``. Every write verb is dry-run by default; pass ``--apply`` to write.
PowerShell 7 compatible (no POSIX-only syntax in the documented commands).

Examples::

    uv run python scripts/v316_dataset.py build `
      --archive ../output/zarr/donor-archive `
      --build-id 3_0_1_8303 `
      --frames ../output/tmp/donor316/export-3_0_1_8303.d316 `
      --apply

    uv run python scripts/v316_dataset.py finalize `
      --archive ../output/zarr/donor-archive --rev-id <rev> --apply

    uv run python scripts/v316_dataset.py fetch `
      --archive ../output/zarr/donor-archive `
      --build-id 3_0_1_8303 --map Northrend --tile 12_28 --chunk 3,5 `
      --kinds mcvt,mcnr
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from harvester.v316.addressing import (
    Address,
    AddressError,
    AddressNotFoundError,
    fetch,
    query,
    resolve_revision,
)
from harvester.v316.contracts import SCHEMA_VERSION
from harvester.v316.correlate import query_blocks, run_correlation
from harvester.v316.store import (
    ArchiveContainmentError,
    DonorArchiveStore,
    RevisionStateError,
)
from harvester.v316.stream import StreamProtocolError, read_frames
from harvester.v316.verify import verify_archive

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_USAGE = 2
EXIT_PROTOCOL = 3


def _emit(payload: dict) -> None:
    print(json.dumps(payload, sort_keys=True))


def _parse_chunk(text: str | None) -> int | None:
    if text is None or text == "-":
        return None
    if "," in text:
        row_text, col_text = text.split(",", 1)
        row, col = int(row_text), int(col_text)
        if not (0 <= row < 16 and 0 <= col < 16):
            raise AddressError(f"chunk row,col must be 0..15, got {text!r}")
        return row * 16 + col
    value = int(text)
    if not 0 <= value < 256:
        raise AddressError(f"chunk must be 0..255, got {text!r}")
    return value


def _cmd_build(args: argparse.Namespace) -> int:
    store = DonorArchiveStore(
        args.archive,
        dry_run=not args.apply,
        compression=None if args.codec == "none" else args.codec,
    )
    rev = store.open_revision(
        args.build_id,
        rev_id=args.rev_id,
        patch_identity=args.patch_identity,
        source_fingerprint=args.source_fingerprint,
    )
    if args.frames == "-":
        stream = sys.stdin.buffer
        close_stream = False
    else:
        stream = Path(args.frames).open("rb")
        close_stream = True
    try:
        for frame in read_frames(stream):
            store.write_frame(rev, frame)
    finally:
        if close_stream:
            stream.close()
    summary = {
        "run_id": rev.run_id,
        "rev_id": rev.rev_id,
        "build_id": rev.build_id,
        "archive": str(store.root),
        "dry_run": not args.apply,
        "schema_version": SCHEMA_VERSION,
        **rev.counters.as_dict(),
    }
    if args.apply:
        store.flush(rev)
    store.close()
    if args.out_summary:
        Path(args.out_summary).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_summary).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _emit(summary)
    return EXIT_OK if rev.counters.objects_failed == 0 else EXIT_FAILED


def _cmd_finalize(args: argparse.Namespace) -> int:
    store = DonorArchiveStore(args.archive, dry_run=not args.apply)
    rev = store.open_revision(args.build_id, rev_id=args.rev_id)
    summary = store.finalize(rev)
    store.close()
    _emit(summary)
    return EXIT_OK


def _cmd_verify(args: argparse.Namespace) -> int:
    result = verify_archive(args.archive, args.rev_id, sample=args.sample)
    result["no_source_reads"] = bool(args.no_source_reads)
    _emit(result)
    return EXIT_OK if result["ok"] else EXIT_FAILED


def _cmd_fetch(args: argparse.Namespace) -> int:
    chunk = _parse_chunk(args.chunk)
    kinds = [k.strip() for k in args.kinds.split(",") if k.strip()]
    if kinds == ["all"]:
        from harvester.v316.addressing import list_present_kinds

        kinds = list_present_kinds(
            args.archive,
            args.build_id,
            args.map,
            int(args.tile.split("_")[0]),
            int(args.tile.split("_")[1]),
            chunk,
            rev_id=args.rev_id,
        )
    responses = []
    for kind in kinds:
        address = Address(
            build_id=args.build_id,
            map=args.map,
            tile_x=int(args.tile.split("_")[0]),
            tile_y=int(args.tile.split("_")[1]),
            chunk=chunk,
            kind=kind,
        )
        responses.append(
            fetch(args.archive, address, rev_id=args.rev_id, include_raw=args.include_raw)
        )
    payload = {
        "rev_id": resolve_revision(args.archive, args.build_id, args.rev_id),
        "schema_version": SCHEMA_VERSION,
        "addresses": responses,
    }
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    _emit(payload)
    return EXIT_OK


def _cmd_correlate(args: argparse.Namespace) -> int:
    rev_ids = [r.strip() for r in args.rev_ids.split(",") if r.strip()]
    maps = None if args.maps == "all" else {m.strip() for m in args.maps.split(",") if m.strip()}
    summary = run_correlation(
        args.archive,
        rev_ids,
        maps=maps,
        out_dir=args.out_dir,
        min_chunk_matches=args.min_chunk_matches,
        limit_pairs=args.limit_pairs,
        dry_run=not args.apply,
    )
    _emit(summary)
    return EXIT_OK


def _cmd_correlate_query(args: argparse.Namespace) -> int:
    provenance = (
        None
        if not args.provenance
        else {p.strip() for p in args.provenance.split(",") if p.strip()}
    )
    rows = query_blocks(
        args.archive,
        args.corr_run,
        dst_map=args.dst_map,
        src_map=args.src_map,
        min_coverage=args.min_coverage,
        provenance=provenance,
    )
    payload = {"corr_run": args.corr_run, "blocks": rows}
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    _emit(payload)
    return EXIT_OK


def _cmd_query(args: argparse.Namespace) -> int:
    request = json.loads(Path(args.request).read_text(encoding="utf-8"))
    if args.similar_to:
        request["similar_to"] = args.similar_to
    result = query(args.archive, request, rev_id=args.rev_id)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result, indent=2), encoding="utf-8")
    _emit(result)
    return EXIT_OK


def _cmd_embed(args: argparse.Namespace) -> int:
    import pyarrow.parquet as pq

    from harvester.v316.correlate import _tiles_in_revision, load_tile_signals
    from harvester.v316.embed import build_index, model_key, pattern_vector

    archive = Path(args.archive)
    revisions = pq.read_table(archive / "revisions.parquet").to_pylist()
    complete = [r["rev_id"] for r in revisions if r["state"] == "complete"]
    entries: list[tuple[str, object]] = []
    for rev_id in complete:
        for map_name, tile_x, tile_y in _tiles_in_revision(archive, rev_id, None):
            tile = load_tile_signals(archive, rev_id, map_name, tile_x, tile_y)
            if args.unit in ("cell-shape", "tile-shape") and tile.mcvt is not None:
                values, kind = tile.mcvt, "mcvt"
            elif args.unit == "minimap-descriptor" and tile.minimap is not None:
                values, kind = tile.minimap, "minimap_rgb"
            else:
                continue
            address = f"{tile.build_id}/{map_name}/{tile_x}_{tile_y}/-/{kind}"
            entries.append((address, pattern_vector(values)))
    if not args.apply:
        _emit({"unit": args.unit, "entries": len(entries), "dry_run": True})
        return EXIT_OK
    key = model_key(args.model_id, args.model_revision, args.finetune_run)
    meta = build_index(
        archive,
        key,
        args.unit,
        entries,
        model_id=args.model_id,
        model_revision=args.model_revision,
        finetune_run_id=args.finetune_run,
        embed_run_id=args.embed_run,
    )
    _emit(meta)
    return EXIT_OK


def _cmd_replay(args: argparse.Namespace) -> int:
    from harvester.v316.replay import reconstruct_map

    kinds = None if args.kinds == "all" else {
        k.strip() for k in args.kinds.split(",") if k.strip()
    }
    summary = reconstruct_map(
        args.archive,
        args.rev_id,
        args.map,
        args.out_dir,
        kinds=kinds,
        dry_run=not args.apply,
    )
    _emit(summary)
    return EXIT_OK


def _cmd_coverage(args: argparse.Namespace) -> int:
    from harvester.v316.coverage import coverage_report

    report = coverage_report(args.archive, args.rev_id)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    _emit(report)
    return EXIT_OK


def _cmd_dbc(args: argparse.Namespace) -> int:
    from harvester.v316.dbc import build_dbc_tables

    summary = build_dbc_tables(args.client_root, args.build_id, args.archive)
    _emit(summary)
    return EXIT_OK


def _cmd_names(args: argparse.Namespace) -> int:
    from harvester.v316.metadata import build_name_tables

    summary = build_name_tables(args.archive, args.build_id)
    _emit(summary)
    return EXIT_OK


def _cmd_area_crosswalk(args: argparse.Namespace) -> int:
    from harvester.v316.metadata import build_area_crosswalk

    summary = build_area_crosswalk(
        args.archive, args.src_build_id, args.dst_build_id, out_dir=args.out_dir
    )
    _emit(summary)
    return EXIT_OK


def _cmd_area_resolve(args: argparse.Namespace) -> int:
    from harvester.v316.metadata import resolve_tile_areas

    tile_x, tile_y = (int(v) for v in args.tile.split("_"))
    report = resolve_tile_areas(args.archive, args.rev_id, args.map, tile_x, tile_y)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    _emit(report)
    return EXIT_OK


def _cmd_texture(args: argparse.Namespace) -> int:
    from harvester.v316.textures import store_texture

    png_bytes = Path(args.png).read_bytes()
    row = store_texture(
        args.archive,
        args.build_id,
        png_bytes,
        texture_id=args.texture_id,
        scope=args.scope,
        model_path=args.model_path,
        texture_slot=args.texture_slot,
        source_blp_path=args.source_blp,
        source_blp_sha256=args.source_blp_sha,
        decode_profile=args.decode_profile,
    )
    _emit(row)
    return EXIT_OK


def _cmd_minimap(args: argparse.Namespace) -> int:
    import numpy as np

    from harvester.v316.minimaps import store_synthesized_minimap, synthesize_minimap

    height = np.load(args.height)
    rgb = synthesize_minimap(height)
    tile_x, tile_y = (int(v) for v in args.tile.split("_"))
    row = store_synthesized_minimap(
        args.archive,
        args.build_id,
        args.map,
        tile_x,
        tile_y,
        rgb,
        generator=args.generator,
    )
    _emit(row)
    return EXIT_OK


def _cmd_minimap_real(args: argparse.Namespace) -> int:
    import numpy as np

    from harvester.v316.minimap_real import write_real_minimap_stream

    rgb = np.load(args.rgb)
    tile_x, tile_y = (int(v) for v in args.tile.split("_"))
    out = Path(args.out_frames)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("wb") as stream:
        header = write_real_minimap_stream(
            stream,
            build_id=args.build_id,
            map_name=args.map,
            tile_x=tile_x,
            tile_y=tile_y,
            rgb=rgb,
            source_blp_path=args.source_blp,
            source_blp_sha256=args.source_blp_sha,
        )
    _emit({"out_frames": str(out), "kind": header["kind"], "shape": header["shape"]})
    return EXIT_OK


def _cmd_control(args: argparse.Namespace) -> int:
    from harvester.v316.control import build_control_corpus

    manifest = build_control_corpus(args.out_dir, count=args.count)
    _emit({"entries": len(manifest["entries"]), "out_dir": args.out_dir})
    return EXIT_OK


def _cmd_pastes(args: argparse.Namespace) -> int:
    from harvester.v316.pastes import build_paste_atlas

    maps = None if args.maps == "all" else {m.strip() for m in args.maps.split(",") if m.strip()}
    summary = build_paste_atlas(
        args.archive,
        args.rev_id,
        maps=maps,
        min_block_chunks=args.min_block_chunks,
        dry_run=not args.apply,
        out=args.out,
        signal=args.signal,
    )
    _emit(summary)
    return EXIT_OK


def _cmd_pastes_merge(args: argparse.Namespace) -> int:
    from harvester.v316.pastes import merge_paste_atlases

    rev_ids = [r.strip() for r in args.rev_ids.split(",") if r.strip()]
    atlas_dirs = (
        [d.strip() for d in args.atlas_dirs.split(",") if d.strip()]
        if args.atlas_dirs
        else None
    )
    if not rev_ids and not atlas_dirs:
        _emit({"error": "provide --rev-ids or --atlas-dirs"})
        return EXIT_USAGE
    summary = merge_paste_atlases(
        args.archive,
        rev_ids,
        out=args.out,
        dry_run=not args.apply,
        atlas_dirs=atlas_dirs,
    )
    _emit(summary)
    return EXIT_OK


def _cmd_minimap_atlas(args: argparse.Namespace) -> int:
    from harvester.v316.minimap_atlas import build_minimap_atlas

    maps = None if args.maps == "all" else {m.strip() for m in args.maps.split(",") if m.strip()}
    summary = build_minimap_atlas(
        args.archive,
        args.rev_id,
        maps=maps,
        dry_run=not args.apply,
    )
    _emit(summary)
    return EXIT_OK


def _cmd_object_masks(args: argparse.Namespace) -> int:
    from harvester.v316.object_masks import build_object_masks

    maps = None if args.maps == "all" else {m.strip() for m in args.maps.split(",") if m.strip()}
    summary = build_object_masks(
        args.archive,
        args.rev_id,
        maps=maps,
        radius=args.radius,
        dry_run=not args.apply,
    )
    _emit(summary)
    return EXIT_OK


def _cmd_tileset_ids(args: argparse.Namespace) -> int:
    from harvester.v316.tilesets import build_tileset_ids

    maps = None if args.maps == "all" else {m.strip() for m in args.maps.split(",") if m.strip()}
    summary = build_tileset_ids(
        args.archive,
        args.rev_id,
        maps=maps,
        dry_run=not args.apply,
    )
    _emit(summary)
    return EXIT_OK


def _cmd_completeness(args: argparse.Namespace) -> int:
    from harvester.v316.completeness import audit_map, audit_tile

    if args.tile:
        tile_x, tile_y = (int(v) for v in args.tile.split("_"))
        report = audit_tile(args.archive, args.rev_id, args.map, tile_x, tile_y)
    else:
        report = audit_map(args.archive, args.rev_id, args.map)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    _emit(report)
    return EXIT_OK


def _cmd_pm4_provenance(args: argparse.Namespace) -> int:
    from harvester.v316.provenance import (
        record_pm4_provenance,
        record_pm4_provenance_from_transfer,
    )

    if args.from_transfer:
        row = record_pm4_provenance_from_transfer(
            args.archive, args.build_id, args.from_transfer
        )
        _emit(row)
        return EXIT_OK

    if not args.tile or not args.map or not args.source_path or not args.source_sha:
        _emit(
            {
                "error": "pm4-provenance needs --tile/--map/--source-path/--source-sha "
                "or --from-transfer <summary.json>"
            }
        )
        return EXIT_USAGE

    tile_x, tile_y = (int(v) for v in args.tile.split("_"))
    row = record_pm4_provenance(
        args.archive,
        args.build_id,
        args.map,
        tile_x,
        tile_y,
        source_path=args.source_path,
        source_sha256=args.source_sha,
        decode_status=args.decode_status,
        mprr_rows=args.mprr_rows,
        mprl_rows=args.mprl_rows,
        notes=args.notes,
    )
    _emit(row)
    return EXIT_OK


def _cmd_not_implemented(args: argparse.Namespace) -> int:
    _emit(
        {
            "verb": args.verb,
            "status": "not_implemented",
            "phase": 5,
            "message": f"{args.verb} lands in a later Spec 316 phase",
        }
    )
    return EXIT_USAGE


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="v316_dataset",
        description="Spec 316 multi-era donor archive (donor-archive-v1)",
    )
    sub = parser.add_subparsers(dest="verb", required=True)

    build = sub.add_parser("build", help="ingest donor-stream-v1 frames (dry-run by default)")
    build.add_argument("--archive", required=True)
    build.add_argument("--build-id", required=True)
    build.add_argument("--frames", required=True, help="frame file path or '-' for stdin")
    build.add_argument("--rev-id", default=None, help="resume this staging revision")
    build.add_argument("--patch-identity", default="")
    build.add_argument("--source-fingerprint", default="")
    build.add_argument("--out-summary", default=None)
    build.add_argument(
        "--codec",
        choices=["zstd", "gzip", "none"],
        default="zstd",
        help="Zarr chunk codec (default: zstd level 3; gzip is the legacy level-4 form; none is uncompressed)",
    )
    build.add_argument("--apply", action="store_true", help="write (default: dry-run)")
    build.set_defaults(func=_cmd_build)

    finalize = sub.add_parser("finalize", help="publish a staging revision")
    finalize.add_argument("--archive", required=True)
    finalize.add_argument("--build-id", required=True)
    finalize.add_argument("--rev-id", required=True)
    finalize.add_argument("--apply", action="store_true", help="write (default: dry-run)")
    finalize.set_defaults(func=_cmd_finalize)

    verify = sub.add_parser("verify", help="re-read stored objects and recompute digests")
    verify.add_argument("--archive", required=True)
    verify.add_argument("--rev-id", required=True)
    verify.add_argument("--sample", type=int, default=None)
    verify.add_argument("--no-source-reads", action="store_true")
    verify.set_defaults(func=_cmd_verify)

    fetch_cmd = sub.add_parser("fetch", help="direct addressing")
    fetch_cmd.add_argument("--archive", required=True)
    fetch_cmd.add_argument("--build-id", required=True)
    fetch_cmd.add_argument("--map", required=True)
    fetch_cmd.add_argument("--tile", required=True, help="x_y")
    fetch_cmd.add_argument("--chunk", default="-", help="index, row,col, or '-'")
    fetch_cmd.add_argument("--kinds", required=True, help="comma list or 'all'")
    fetch_cmd.add_argument("--rev-id", default=None)
    fetch_cmd.add_argument("--include-raw", action="store_true")
    fetch_cmd.add_argument("--out", default=None)
    fetch_cmd.set_defaults(func=_cmd_fetch)

    correlate = sub.add_parser("correlate", help="run the three-stage correlation")
    correlate.add_argument("--archive", required=True)
    correlate.add_argument("--rev-ids", required=True, help="comma list of revision ids")
    correlate.add_argument("--maps", default="all")
    correlate.add_argument("--out-dir", default=None)
    correlate.add_argument("--min-chunk-matches", type=int, default=4)
    correlate.add_argument("--limit-pairs", type=int, default=None)
    correlate.add_argument("--apply", action="store_true", help="write (default: dry-run)")
    correlate.set_defaults(func=_cmd_correlate)

    correlate_query = sub.add_parser("correlate-query", help="query persisted PasteBlocks")
    correlate_query.add_argument("--archive", required=True)
    correlate_query.add_argument("--corr-run", required=True)
    correlate_query.add_argument("--dst-map", default=None)
    correlate_query.add_argument("--src-map", default=None)
    correlate_query.add_argument("--min-coverage", type=float, default=0.0)
    correlate_query.add_argument("--provenance", default=None)
    correlate_query.add_argument("--out", default=None)
    correlate_query.set_defaults(func=_cmd_correlate_query)

    query_cmd = sub.add_parser("query", help="resolve the single request object")
    query_cmd.add_argument("--archive", required=True)
    query_cmd.add_argument("--request", required=True)
    query_cmd.add_argument("--rev-id", default=None)
    query_cmd.add_argument("--similar-to", default=None)
    query_cmd.add_argument("--out", default=None)
    query_cmd.set_defaults(func=_cmd_query)

    embed = sub.add_parser("embed", help="build an embedding index")
    embed.add_argument("--archive", required=True)
    embed.add_argument(
        "--unit",
        required=True,
        choices=["cell-shape", "tile-shape", "texture-descriptor", "minimap-descriptor"],
    )
    embed.add_argument("--model-id", default="pattern-fallback")
    embed.add_argument("--model-revision", default="v1")
    embed.add_argument("--finetune-run", default="")
    embed.add_argument("--embed-run", default="")
    embed.add_argument("--apply", action="store_true", help="write (default: dry-run)")
    embed.set_defaults(func=_cmd_embed)

    replay = sub.add_parser("replay", help="archive-only tile reconstruction")
    replay.add_argument("--archive", required=True)
    replay.add_argument("--rev-id", required=True)
    replay.add_argument("--map", required=True)
    replay.add_argument("--out-dir", required=True)
    replay.add_argument("--kinds", default="all")
    replay.add_argument("--apply", action="store_true", help="write (default: dry-run)")
    replay.set_defaults(func=_cmd_replay)

    coverage = sub.add_parser("coverage", help="FR07 signal-coverage report")
    coverage.add_argument("--archive", required=True)
    coverage.add_argument("--rev-id", required=True)
    coverage.add_argument("--out", default=None)
    coverage.set_defaults(func=_cmd_coverage)

    dbc = sub.add_parser("dbc", help="build DBC name tables")
    dbc.add_argument("--client-root", required=True)
    dbc.add_argument("--build-id", required=True)
    dbc.add_argument("--archive", required=True)
    dbc.set_defaults(func=_cmd_dbc)

    names = sub.add_parser("names", help="resolve per-revision area/map name tables")
    names.add_argument("--archive", required=True)
    names.add_argument("--build-id", required=True)
    names.set_defaults(func=_cmd_names)

    area_crosswalk = sub.add_parser(
        "area-crosswalk", help="build the derived labelled cross-era AreaID mapping"
    )
    area_crosswalk.add_argument("--archive", required=True)
    area_crosswalk.add_argument("--src-build-id", required=True)
    area_crosswalk.add_argument("--dst-build-id", required=True)
    area_crosswalk.add_argument("--out-dir", default=None)
    area_crosswalk.set_defaults(func=_cmd_area_crosswalk)

    area_resolve = sub.add_parser(
        "area-resolve", help="resolve one tile's per-chunk AreaIDs to names"
    )
    area_resolve.add_argument("--archive", required=True)
    area_resolve.add_argument("--rev-id", required=True)
    area_resolve.add_argument("--map", required=True)
    area_resolve.add_argument("--tile", required=True, help="x_y")
    area_resolve.add_argument("--out", default=None)
    area_resolve.set_defaults(func=_cmd_area_resolve)

    texture = sub.add_parser("texture", help="store a decoded texture PNG")
    texture.add_argument("--archive", required=True)
    texture.add_argument("--build-id", required=True)
    texture.add_argument("--png", required=True)
    texture.add_argument("--texture-id", type=int, default=-1)
    texture.add_argument("--scope", default="tileset", choices=["tileset", "object"])
    texture.add_argument("--model-path", default="")
    texture.add_argument("--texture-slot", type=int, default=0)
    texture.add_argument("--source-blp", default="")
    texture.add_argument("--source-blp-sha", default="")
    texture.add_argument("--decode-profile", default="external")
    texture.set_defaults(func=_cmd_texture)

    minimap = sub.add_parser("minimap", help="synthesize and store a minimap")
    minimap.add_argument("--archive", required=True)
    minimap.add_argument("--build-id", required=True)
    minimap.add_argument("--map", required=True)
    minimap.add_argument("--tile", required=True, help="x_y")
    minimap.add_argument("--height", required=True, help="257x257 .npy")
    minimap.add_argument("--generator", default="hillshade-v1")
    minimap.set_defaults(func=_cmd_minimap)

    minimap_real = sub.add_parser(
        "minimap-real", help="import a decoded authored minimap BLP as a minimap_rgb frame"
    )
    minimap_real.add_argument("--build-id", required=True)
    minimap_real.add_argument("--map", required=True)
    minimap_real.add_argument("--tile", required=True, help="x_y")
    minimap_real.add_argument("--rgb", required=True, help="256x256x3 uint8 .npy")
    minimap_real.add_argument("--source-blp", required=True, help="authored BLP virtual path")
    minimap_real.add_argument("--source-blp-sha", required=True, help="SHA-256 of the BLP bytes")
    minimap_real.add_argument("--out-frames", required=True, help="output .d316 stream")
    minimap_real.set_defaults(func=_cmd_minimap_real)

    control = sub.add_parser("control", help="build the labeled control corpus")
    control.add_argument("--out-dir", required=True)
    control.add_argument("--count", type=int, default=4)
    control.set_defaults(func=_cmd_control)

    completeness = sub.add_parser("completeness", help="A2 complete-tile audit")
    completeness.add_argument("--archive", required=True)
    completeness.add_argument("--rev-id", required=True)
    completeness.add_argument("--map", required=True)
    completeness.add_argument("--tile", default=None, help="x_y (omit for the whole map)")
    completeness.add_argument("--out", default=None)
    completeness.set_defaults(func=_cmd_completeness)

    object_masks = sub.add_parser(
        "object-masks", help="rasterize mddf/modf placements into derived object masks"
    )
    object_masks.add_argument("--archive", required=True)
    object_masks.add_argument("--rev-id", required=True)
    object_masks.add_argument("--maps", default="all")
    object_masks.add_argument("--radius", type=int, default=2)
    object_masks.add_argument("--apply", action="store_true", help="write (default: dry-run)")
    object_masks.set_defaults(func=_cmd_object_masks)

    tileset_ids = sub.add_parser(
        "tileset-ids", help="resolve mcly_texture_ids to tileset ids (derived)"
    )
    tileset_ids.add_argument("--archive", required=True)
    tileset_ids.add_argument("--rev-id", required=True)
    tileset_ids.add_argument("--maps", default="all")
    tileset_ids.add_argument("--apply", action="store_true", help="write (default: dry-run)")
    tileset_ids.set_defaults(func=_cmd_tileset_ids)

    pastes = sub.add_parser("pastes", help="build the repeated-pattern paste atlas")
    pastes.add_argument("--archive", required=True)
    pastes.add_argument("--rev-id", required=True)
    pastes.add_argument("--maps", default="all")
    pastes.add_argument("--signal", choices=("mcvt", "alpha"), default="mcvt", help="chunk signature signal (default: mcvt)")
    pastes.add_argument("--min-block-chunks", type=int, default=2)
    pastes.add_argument("--out", type=Path, default=None, help="output directory (default: <archive>/pastes)")
    pastes.add_argument("--apply", action="store_true", help="write (default: dry-run)")
    pastes.set_defaults(func=_cmd_pastes)

    pastes_merge = sub.add_parser("pastes-merge", help="merge per-revision paste atlases into a cross-era rosetta atlas")
    pastes_merge.add_argument("--archive", required=True)
    pastes_merge.add_argument("--rev-ids", default="", help="comma-separated revision ids")
    pastes_merge.add_argument("--atlas-dirs", default=None, help="comma-separated explicit atlas directories (overrides --rev-ids)")
    pastes_merge.add_argument("--out", type=Path, default=None, help="output directory (default: <archive>/pastes)")
    pastes_merge.add_argument("--apply", action="store_true", help="write (default: dry-run)")
    pastes_merge.set_defaults(func=_cmd_pastes_merge)

    minimap_atlas = sub.add_parser("minimap-atlas", help="build the minimap tileset atlas")
    minimap_atlas.add_argument("--archive", required=True)
    minimap_atlas.add_argument("--rev-id", required=True)
    minimap_atlas.add_argument("--maps", default="all")
    minimap_atlas.add_argument("--apply", action="store_true", help="write (default: dry-run)")
    minimap_atlas.set_defaults(func=_cmd_minimap_atlas)

    pm4 = sub.add_parser("pm4-provenance", help="record PM4/MPRR provenance")
    pm4.add_argument("--archive", required=True)
    pm4.add_argument("--build-id", required=True)
    pm4.add_argument("--map", default=None)
    pm4.add_argument("--tile", default=None, help="x_y")
    pm4.add_argument("--source-path", default=None)
    pm4.add_argument("--source-sha", default=None)
    pm4.add_argument("--decode-status", default="decoded")
    pm4.add_argument("--mprr-rows", type=int, default=0)
    pm4.add_argument("--mprl-rows", type=int, default=0)
    pm4.add_argument("--notes", default="")
    pm4.add_argument(
        "--from-transfer",
        default=None,
        help="donor-archive-transfer summary JSON (PM4-sourced tile)",
    )
    pm4.set_defaults(func=_cmd_pm4_provenance)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (ArchiveContainmentError, AddressError, RevisionStateError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    except AddressNotFoundError as exc:
        print(f"not found: {exc}", file=sys.stderr)
        return EXIT_FAILED
    except StreamProtocolError as exc:
        print(f"protocol error: {exc}", file=sys.stderr)
        return EXIT_PROTOCOL


if __name__ == "__main__":
    raise SystemExit(main())
