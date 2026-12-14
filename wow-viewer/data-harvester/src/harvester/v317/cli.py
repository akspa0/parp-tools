"""Spec 317 CLI (T001).

Verbs: ``pair``, ``objects``, ``estimate``, ``curate``, ``plan-regions``,
``corpus``, ``evaluate``. Every write verb is dry-run by default; pass
``--apply`` to write. Verbs that land in a later task exit 2 with the task id.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .curation import curate_height_field, write_curation
from .evaluate import evaluate_manifest, write_report
from .heightio import read_height_index, read_height_npz
from .manifest import read_manifest
from .pairing import build_pairing

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_USAGE = 2
EXIT_INTERNAL = 3

DEFAULT_COMFYUI_URL = "http://localhost:8199"
DEFAULT_VLM_URL = "http://localhost:8090/v1"


def _emit(payload: dict[str, Any]) -> None:
    print(json.dumps(payload, sort_keys=True))


def _not_implemented(verb: str, task: str) -> int:
    print(f"{verb}: not implemented in this slice ({task})", file=sys.stderr)
    return EXIT_USAGE


def _cmd_pair(args: argparse.Namespace) -> int:
    summary = build_pairing(
        args.minimap_dir,
        args.inventory,
        args.out,
        apply=args.apply,
    )
    _emit(summary)
    return EXIT_OK


def _cmd_objects(args: argparse.Namespace) -> int:
    return _not_implemented("objects", "T016")


def _cmd_estimate(args: argparse.Namespace) -> int:
    from .comfy import ComfyClient, load_workflow
    from .wdl_helper import run_wdl_stage

    if args.stage != "wdl":
        return _not_implemented("estimate --stage height", "T013b")
    client = ComfyClient(args.comfyui_url)
    workflow = load_workflow(args.workflow)
    summary = run_wdl_stage(
        args.pairing,
        args.minimap_dir,
        client,
        workflow,
        ckpt_name=args.ckpt_name,
        resolution=args.resolution,
        out_dir=args.out,
        apply=args.apply,
        limit=args.limit,
    )
    _emit(summary)
    return EXIT_OK if summary["failed"] == 0 else EXIT_FAILED


def _cmd_plan_regions(args: argparse.Namespace) -> int:
    return _not_implemented("plan-regions", "T024")


def _cmd_corpus(args: argparse.Namespace) -> int:
    return _not_implemented("corpus", "T035")


def _cmd_curate(args: argparse.Namespace) -> int:
    index = read_height_index(args.height_index)
    records = []
    for row in index:
        tile = f"{row['tile_x']}_{row['tile_y']}"
        field = read_height_npz(Path(args.height_dir) / f"{tile}.npz")
        records.append(
            curate_height_field(
                field.height_257,
                subject=f"tile:{tile}",
                normals=None,
                flags=None,
            )
        )
    summary = {
        "tiles": len(records),
        "accepted": sum(1 for record in records if str(record.verdict) == "accepted"),
        "rejected": sum(1 for record in records if str(record.verdict) == "rejected"),
        "unavailable": sum(1 for record in records if str(record.verdict) == "unavailable"),
        "dry_run": not args.apply,
    }
    if args.apply:
        write_curation(Path(args.out) / "curation.parquet", records)
    _emit(summary)
    return EXIT_OK if summary["rejected"] == 0 else EXIT_FAILED


def _cmd_evaluate(args: argparse.Namespace) -> int:
    rows = read_manifest(args.manifest)
    second = read_manifest(args.second_manifest) if args.second_manifest else None
    report = evaluate_manifest(rows, second_rows=second)
    if args.apply:
        write_report(Path(args.out) / "evaluation.json", report)
    _emit(report.to_dict())
    return EXIT_OK if report.ok else EXIT_FAILED


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="v317_rebuild", description="Spec 317 development rebuild")
    sub = parser.add_subparsers(dest="verb", required=True)

    pair = sub.add_parser("pair", help="pair minimaps to tiles (FR-001)")
    pair.add_argument("--minimap-dir", required=True)
    pair.add_argument(
        "--inventory",
        required=True,
        help="tile-inventory.json from development-tile-inventory",
    )
    pair.add_argument("--out", required=True)
    pair.add_argument("--apply", action="store_true")
    pair.set_defaults(func=_cmd_pair)

    objects = sub.add_parser("objects", help="VLM + SAM 3.1 object masks (A1/A4)")
    objects.add_argument("--minimap-dir", required=True)
    objects.add_argument("--vlm-url", default=DEFAULT_VLM_URL)
    objects.add_argument("--vlm-model", default="qwen4-35b-a3b-deckard-q4-k-m")
    objects.add_argument("--sam-checkpoint", default="")
    objects.add_argument("--comfyui-url", default=DEFAULT_COMFYUI_URL)
    objects.add_argument("--out", required=True)
    objects.add_argument("--apply", action="store_true")
    objects.set_defaults(func=_cmd_objects)

    estimate = sub.add_parser("estimate", help="fused minimap->height estimate (FR-002)")
    estimate.add_argument("--pairing", required=True)
    estimate.add_argument("--minimap-dir", required=True)
    estimate.add_argument("--object-masks", default="")
    estimate.add_argument("--comfyui-url", default=DEFAULT_COMFYUI_URL)
    estimate.add_argument("--workflow", default="workflows/depthanything_v2.json")
    estimate.add_argument("--ckpt-name", default="depth_anything_v2_vitl.pth")
    estimate.add_argument("--resolution", type=int, default=512)
    estimate.add_argument("--stage", choices=("wdl", "height"), default="height")
    estimate.add_argument("--limit", type=int, default=None)
    estimate.add_argument("--out", required=True)
    estimate.add_argument("--apply", action="store_true")
    estimate.set_defaults(func=_cmd_estimate)

    curate = sub.add_parser("curate", help="v50/v60 curation gates (FR-005)")
    curate.add_argument("--height-index", required=True)
    curate.add_argument("--height-dir", required=True)
    curate.add_argument("--out", required=True)
    curate.add_argument("--apply", action="store_true")
    curate.set_defaults(func=_cmd_curate)

    regions = sub.add_parser("plan-regions", help="chunk assignment + donor patches (FR-003)")
    regions.add_argument("--height-index", required=True)
    regions.add_argument("--height-dir", required=True)
    regions.add_argument("--curation", required=True)
    regions.add_argument("--base-dir", required=True)
    regions.add_argument("--detail", default="")
    regions.add_argument("--out", required=True)
    regions.add_argument("--apply", action="store_true")
    regions.set_defaults(func=_cmd_plan_regions)

    corpus = sub.add_parser("corpus", help="paired training/eval corpus")
    corpus.add_argument("--pairing", required=True)
    corpus.add_argument("--height-dir", required=True)
    corpus.add_argument("--out", required=True)
    corpus.add_argument("--apply", action="store_true")
    corpus.set_defaults(func=_cmd_corpus)

    evaluate = sub.add_parser("evaluate", help="SC-001..SC-005 gates")
    evaluate.add_argument("--manifest", required=True)
    evaluate.add_argument("--second-manifest", default="")
    evaluate.add_argument("--out", required=True)
    evaluate.add_argument("--apply", action="store_true")
    evaluate.set_defaults(func=_cmd_evaluate)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except Exception as error:  # noqa: BLE001 - CLI boundary
        print(f"{args.verb}: {error}", file=sys.stderr)
        return EXIT_INTERNAL


if __name__ == "__main__":
    raise SystemExit(main())
