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

from .curation import curate_donors, curate_height_field, read_curation, write_curation
from .detail import build_detail
from .evaluate import evaluate_manifest, evaluate_region_plan, write_report
from .heightio import read_height_index, read_height_npz
from .manifest import read_manifest
from .pairing import build_pairing, read_pairing
from .regions import build_region_plan, load_donors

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

    # Depth maps are cached under the run's out dir: the WDL stage and the height stage share
    # them, so the GPU runs once per minimap and a re-run costs nothing.
    client = ComfyClient(args.comfyui_url, cache_dir=Path(args.out) / "depth-cache")
    workflow = load_workflow(args.workflow)
    if args.stage == "wdl":
        from .wdl_helper import run_wdl_stage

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
            workers=args.workers,
        )
    else:
        from .estimate import HeightStageError, run_height_stage
        from .inpaint import DEFAULT_INPAINT_PROMPT

        inpaint_workflow = (
            load_workflow(args.inpaint_workflow) if args.inpaint_workflow else None
        )
        try:
            summary = run_height_stage(
                args.pairing,
                args.minimap_dir,
                client,
                workflow,
                ckpt_name=args.ckpt_name,
                resolution=args.resolution,
                out_dir=args.out,
                apply=args.apply,
                limit=args.limit,
                workers=args.workers,
                object_masks_dir=args.object_masks or None,
                inpaint_workflow=inpaint_workflow,
                inpaint_prompt=args.inpaint_prompt or DEFAULT_INPAINT_PROMPT,
            )
        except HeightStageError as error:
            print(f"estimate: {error}", file=sys.stderr)
            return EXIT_USAGE
    _emit(summary)
    return EXIT_OK if summary["failed"] == 0 else EXIT_FAILED


def _cmd_detail(args: argparse.Namespace) -> int:
    summary = build_detail(args.minimap_dir, args.out, apply=args.apply)
    _emit(summary)
    return EXIT_OK


def _cmd_plan_regions(args: argparse.Namespace) -> int:
    donors = load_donors(args.donors) if args.donors else None
    summary = build_region_plan(
        args.height_index,
        args.height_dir,
        args.curation,
        args.out,
        apply=args.apply,
        base_dir=args.base_dir,
        pairing_path=args.pairing or None,
        detail_path=args.detail or None,
        donors=donors,
        run_id=args.run_id,
    )
    _emit(summary)
    return EXIT_OK if not summary["skipped"] else EXIT_FAILED


def _cmd_corpus(args: argparse.Namespace) -> int:
    return _not_implemented("corpus", "T035")


def _cmd_curate_donors(args: argparse.Namespace) -> int:
    donors = load_donors(args.donors)
    records = curate_donors(
        [
            {
                "build": donor.build,
                "map": donor.map_name,
                "tile_x": donor.tile_x,
                "tile_y": donor.tile_y,
                "height_257": donor.height_257,
            }
            for donor in donors
        ]
    )
    summary = {
        "donors": len(records),
        "accepted": sum(1 for record in records if str(record.verdict) == "accepted"),
        "rejected": sum(1 for record in records if str(record.verdict) == "rejected"),
        "unavailable": sum(1 for record in records if str(record.verdict) == "unavailable"),
        "dry_run": not args.apply,
    }
    if args.apply:
        write_curation(Path(args.out) / "donor-curation.parquet", records)
    _emit(summary)
    return EXIT_OK if summary["rejected"] == 0 else EXIT_FAILED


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
    curation = read_curation(args.curation) if args.curation else None
    pairing = read_pairing(args.pairing) if args.pairing else None
    report = evaluate_manifest(
        rows, second_rows=second, curation_rows=curation, pairing_rows=pairing
    )
    if args.assignments and args.patches:
        from .regions import read_assignments, read_patches

        plan_report = evaluate_region_plan(
            read_assignments(args.assignments), read_patches(args.patches)
        )
        report.checks.extend(plan_report.checks)
    if args.render_dir and args.minimap_dir:
        from .evaluate import evaluate_visual

        vlm = (
            json.loads(Path(args.vlm_verdicts).read_text(encoding="utf-8"))
            if args.vlm_verdicts
            else None
        )
        visual_report = evaluate_visual(
            rows, args.render_dir, args.minimap_dir, vlm_verdicts=vlm
        )
        report.checks.extend(visual_report.checks)
    if args.ab:
        from .evaluate import evaluate_ab

        ab_report = json.loads(Path(args.ab).read_text(encoding="utf-8"))
        ab_baseline = (
            json.loads(Path(args.ab_baseline).read_text(encoding="utf-8"))
            if args.ab_baseline
            else None
        )
        report.checks.extend(evaluate_ab(ab_report, baseline=ab_baseline).checks)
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
    estimate.add_argument(
        "--inpaint-workflow", default="workflows/qwen_image_2_1_inpaint.json"
    )
    estimate.add_argument("--inpaint-prompt", default="")
    estimate.add_argument("--ckpt-name", default="depth_anything_v2_vitl.pth")
    estimate.add_argument("--resolution", type=int, default=512)
    estimate.add_argument("--stage", choices=("wdl", "height"), default="height")
    estimate.add_argument("--limit", type=int, default=None)
    estimate.add_argument("--workers", type=int, default=8)
    estimate.add_argument("--out", required=True)
    estimate.add_argument("--apply", action="store_true")
    estimate.set_defaults(func=_cmd_estimate)

    curate = sub.add_parser("curate", help="v50/v60 curation gates (FR-005)")
    curate.add_argument("--height-index", required=True)
    curate.add_argument("--height-dir", required=True)
    curate.add_argument("--out", required=True)
    curate.add_argument("--apply", action="store_true")
    curate.set_defaults(func=_cmd_curate)

    curate_donors = sub.add_parser("curate-donors", help="donor-side curation gates (FR-005)")
    curate_donors.add_argument("--donors", required=True)
    curate_donors.add_argument("--out", required=True)
    curate_donors.add_argument("--apply", action="store_true")
    curate_donors.set_defaults(func=_cmd_curate_donors)

    detail = sub.add_parser("detail", help="per-chunk detail class (FR-003, A3)")
    detail.add_argument("--minimap-dir", required=True)
    detail.add_argument("--out", required=True)
    detail.add_argument("--apply", action="store_true")
    detail.set_defaults(func=_cmd_detail)

    regions = sub.add_parser("plan-regions", help="chunk assignment + donor patches (FR-003)")
    regions.add_argument("--height-index", required=True)
    regions.add_argument("--height-dir", required=True)
    regions.add_argument("--curation", required=True)
    regions.add_argument("--base-dir", required=True)
    regions.add_argument("--detail", default="")
    regions.add_argument("--pairing", default="")
    regions.add_argument("--donors", default="")
    regions.add_argument("--run-id", default="run")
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
    evaluate.add_argument("--assignments", default="")
    evaluate.add_argument("--patches", default="")
    evaluate.add_argument("--curation", default="")
    evaluate.add_argument("--pairing", default="")
    evaluate.add_argument("--render-dir", default="")
    evaluate.add_argument("--minimap-dir", default="")
    evaluate.add_argument("--vlm-verdicts", default="")
    evaluate.add_argument("--ab", default="", help="development-ab JSON report (Amendment A5)")
    evaluate.add_argument("--ab-baseline", default="", help="baseline development-ab JSON report")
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
