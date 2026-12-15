"""Evaluation gate harness for Spec 317 (T010).

Reads a run manifest and reports SC-001..SC-005 with named failures. The
determinism check compares two manifests produced from the same inputs.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .manifest import validate_manifest


@dataclass(frozen=True)
class CheckOutcome:
    name: str
    ok: bool
    detail: str = ""


@dataclass
class EvaluationReport:
    checks: list[CheckOutcome] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return all(check.ok for check in self.checks)

    def failures(self) -> list[CheckOutcome]:
        return [check for check in self.checks if not check.ok]

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "checks": [
                {"name": check.name, "ok": check.ok, "detail": check.detail}
                for check in self.checks
            ],
        }


def _check_row_count(rows: list[dict[str, Any]]) -> CheckOutcome:
    if not rows:
        return CheckOutcome("row_count", False, "manifest_empty")
    return CheckOutcome("row_count", True, f"{len(rows)} rows")


def _check_manifest(rows: list[dict[str, Any]]) -> CheckOutcome:
    failures = validate_manifest(rows)
    if failures:
        return CheckOutcome("manifest_valid", False, ";".join(failures[:10]))
    return CheckOutcome("manifest_valid", True)


def _check_coverage(rows: list[dict[str, Any]]) -> CheckOutcome:
    rebuilt = [row for row in rows if row.get("action") == "rebuilt"]
    if not rebuilt:
        return CheckOutcome("chunk_coverage", True, "no rebuilt tiles")
    bad = [
        f"{row['tile_x']}_{row['tile_y']}"
        for row in rebuilt
        if int(row.get("missing_chunks") or 0) != 0
    ]
    if bad:
        return CheckOutcome("chunk_coverage", False, "missing_chunks:" + ",".join(bad[:10]))
    return CheckOutcome("chunk_coverage", True, f"{len(rebuilt)} rebuilt tiles")


def _check_preservation(rows: list[dict[str, Any]]) -> CheckOutcome:
    preserved = [row for row in rows if row.get("action") == "preserved"]
    bad = [
        f"{row['tile_x']}_{row['tile_y']}"
        for row in preserved
        if str(row.get("adt_sha256") or "") != str(row.get("base_sha256") or "")
    ]
    if bad:
        return CheckOutcome("preservation", False, "hash_mismatch:" + ",".join(bad[:10]))
    return CheckOutcome("preservation", True, f"{len(preserved)} preserved tiles")


def _check_colour(rows: list[dict[str, Any]]) -> CheckOutcome:
    # A preserved tile is byte-identical to its base (FR-004), so its MCCV state is the base's.
    # The writer bakes MCCV on every rebuilt tile; that is the SC-002 surface.
    rebuilt = [row for row in rows if row.get("action") == "rebuilt"]
    gray = [f"{row['tile_x']}_{row['tile_y']}" for row in rebuilt if not row.get("mccv")]
    if gray:
        return CheckOutcome("colour", False, "missing_mccv:" + ",".join(gray[:10]))
    return CheckOutcome("colour", True, f"{len(rebuilt)} rebuilt tiles coloured")


def _check_assignment_coverage(assignments: list[dict[str, Any]]) -> CheckOutcome:
    by_tile: dict[tuple[int, int], set[int]] = {}
    for row in assignments:
        key = (int(row["tile_x"]), int(row["tile_y"]))
        by_tile.setdefault(key, set()).add(int(row["chunk"]))
    bad = [f"{x}_{y}" for (x, y), chunks in by_tile.items() if len(chunks) != 256]
    if bad:
        return CheckOutcome("assignment_coverage", False, "missing_chunks:" + ",".join(bad[:10]))
    return CheckOutcome("assignment_coverage", True, f"{len(by_tile)} tiles")


def _check_patch_extent(
    assignments: list[dict[str, Any]], patches: list[dict[str, Any]]
) -> CheckOutcome:
    patch_by_id = {str(patch["patch_id"]): patch for patch in patches}
    bad: list[str] = []
    for row in assignments:
        if str(row["source"]) != "donor":
            continue
        patch = patch_by_id.get(str(row.get("patch_id") or ""))
        tile = f"{row['tile_x']}_{row['tile_y']}:{row['chunk']}"
        if patch is None:
            bad.append(f"{tile}:unknown_patch")
        elif int(patch["min_extent_chunks"]) < 4:
            bad.append(f"{tile}:patch_too_small")
    if bad:
        return CheckOutcome("patch_extent", False, ";".join(bad[:10]))
    return CheckOutcome("patch_extent", True)


def _check_detail_agreement(
    assignments: list[dict[str, Any]], patches: list[dict[str, Any]]
) -> CheckOutcome:
    patch_by_id = {str(patch["patch_id"]): patch for patch in patches}
    bad: list[str] = []
    for row in assignments:
        if str(row["source"]) != "donor":
            continue
        patch = patch_by_id.get(str(row.get("patch_id") or ""))
        if patch is not None and int(patch["detail_class"]) != int(row["detail_class"]):
            bad.append(f"{row['tile_x']}_{row['tile_y']}:{row['chunk']}")
    if bad:
        return CheckOutcome("detail_agreement", False, ";".join(bad[:10]))
    return CheckOutcome("detail_agreement", True)


def evaluate_region_plan(
    assignments: Iterable[dict[str, Any]],
    patches: Iterable[dict[str, Any]],
) -> EvaluationReport:
    """SC-001 coverage + patch-extent + detail-agreement gates over a region plan."""
    assignment_rows = list(assignments)
    patch_rows = list(patches)
    report = EvaluationReport()
    report.checks.append(_check_assignment_coverage(assignment_rows))
    report.checks.append(_check_patch_extent(assignment_rows, patch_rows))
    report.checks.append(_check_detail_agreement(assignment_rows, patch_rows))
    return report


@dataclass(frozen=True)
class VisualGateResult:
    tile: str
    ssim: float
    gradient_correlation: float
    vlm: dict[str, Any] | None
    ok: bool
    reason: str


def load_grayscale(path: str | Path) -> np.ndarray:
    with Image.open(Path(path)) as image:
        return np.asarray(image.convert("L"), dtype=np.float64)


def _resize_to(values: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    if values.shape == shape:
        return values
    image = Image.fromarray(np.clip(values, 0, 255).astype(np.uint8), mode="L")
    return np.asarray(image.resize((shape[1], shape[0])), dtype=np.float64)


def ssim(a: Any, b: Any) -> float:
    """Global structural similarity on the 0-255 scale."""
    first = np.asarray(a, dtype=np.float64)
    second = np.asarray(b, dtype=np.float64)
    mu_a, mu_b = float(first.mean()), float(second.mean())
    var_a, var_b = float(first.var()), float(second.var())
    cov = float(((first - mu_a) * (second - mu_b)).mean())
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    numerator = (2.0 * mu_a * mu_b + c1) * (2.0 * cov + c2)
    denominator = (mu_a**2 + mu_b**2 + c1) * (var_a + var_b + c2)
    return float(numerator / denominator) if denominator else 0.0


def gradient_correlation(a: Any, b: Any) -> float:
    """Pearson correlation of the gradient magnitudes."""
    first = np.asarray(a, dtype=np.float64)
    second = np.asarray(b, dtype=np.float64)
    grad_a = np.gradient(first)
    grad_b = np.gradient(second)
    mag_a = np.hypot(grad_a[0], grad_a[1]).ravel()
    mag_b = np.hypot(grad_b[0], grad_b[1]).ravel()
    if mag_a.std() < 1e-9 or mag_b.std() < 1e-9:
        return 0.0
    return float(np.corrcoef(mag_a, mag_b)[0, 1])


def visual_gate(
    render_path: str | Path,
    minimap_path: str | Path,
    *,
    tile: str = "tile",
    vlm_verdict: dict[str, Any] | None = None,
    ssim_min: float = 0.5,
    gradient_min: float = 0.3,
) -> VisualGateResult:
    """Compare a rendered hillshade to the minimap and fold in the optional VLM verdict."""
    render = load_grayscale(render_path)
    minimap = _resize_to(load_grayscale(minimap_path), render.shape)
    score = ssim(render, minimap)
    gradient = gradient_correlation(render, minimap)
    reasons: list[str] = []
    if score < ssim_min:
        reasons.append(f"ssim:{score:.3f}")
    if gradient < gradient_min:
        reasons.append(f"gradient:{gradient:.3f}")
    if vlm_verdict:
        if vlm_verdict.get("patchwork"):
            reasons.append("vlm_patchwork")
        if vlm_verdict.get("cliff"):
            reasons.append("vlm_cliff")
        if vlm_verdict.get("gray"):
            reasons.append("vlm_gray")
        if not vlm_verdict.get("contiguous", True):
            reasons.append("vlm_not_contiguous")
    return VisualGateResult(tile, score, gradient, vlm_verdict, not reasons, ";".join(reasons))


def evaluate_visual(
    rows: Iterable[dict[str, Any]],
    render_dir: str | Path,
    minimap_dir: str | Path,
    *,
    vlm_verdicts: dict[str, dict[str, Any]] | None = None,
    ssim_min: float = 0.5,
    gradient_min: float = 0.3,
) -> EvaluationReport:
    """Per-tile visual gate: rendered hillshade vs minimap + optional VLM verdict."""
    report = EvaluationReport()
    for row in rows:
        tile = f"{int(row['tile_x'])}_{int(row['tile_y'])}"
        render = Path(render_dir) / f"render_{tile}.png"
        minimap = Path(minimap_dir) / f"development_{tile}.png"
        if not render.exists() or not minimap.exists():
            report.checks.append(CheckOutcome(f"visual:{tile}", False, "render_or_minimap_missing"))
            continue
        result = visual_gate(
            render,
            minimap,
            tile=tile,
            vlm_verdict=(vlm_verdicts or {}).get(tile),
            ssim_min=ssim_min,
            gradient_min=gradient_min,
        )
        detail = result.reason or f"ssim {result.ssim:.3f} grad {result.gradient_correlation:.3f}"
        report.checks.append(CheckOutcome(f"visual:{tile}", result.ok, detail))
    return report


def _row_signature(row: dict[str, Any]) -> tuple[tuple[str, str], ...]:
    """Every manifest field except the ADT hash (checked separately), as a stable tuple."""
    return tuple(
        sorted((str(key), str(value)) for key, value in row.items() if key != "adt_sha256")
    )


def _check_determinism(
    rows: list[dict[str, Any]],
    second_rows: list[dict[str, Any]] | None,
) -> CheckOutcome:
    if second_rows is None:
        return CheckOutcome("determinism", True, "not_requested")
    first = {(int(row["tile_x"]), int(row["tile_y"])): row for row in rows}
    second = {(int(row["tile_x"]), int(row["tile_y"])): row for row in second_rows}
    if set(first) != set(second):
        return CheckOutcome("determinism", False, "tile_set_differs")
    hash_diff = [
        f"{x}_{y}"
        for (x, y), row in first.items()
        if second[(x, y)].get("adt_sha256") != row.get("adt_sha256")
    ]
    if hash_diff:
        return CheckOutcome("determinism", False, "hash_differs:" + ",".join(hash_diff[:10]))
    row_diff = [
        f"{x}_{y}"
        for (x, y), row in first.items()
        if _row_signature(row) != _row_signature(second[(x, y)])
    ]
    if row_diff:
        return CheckOutcome("determinism", False, "row_differs:" + ",".join(row_diff[:10]))
    return CheckOutcome("determinism", True, f"{len(first)} tiles identical")


def _check_no_silent_drop(
    rows: list[dict[str, Any]],
    curation_rows: list[dict[str, Any]],
    pairing_rows: list[dict[str, Any]],
) -> CheckOutcome:
    written = {
        (int(row["tile_x"]), int(row["tile_y"]))
        for row in rows
        if str(row.get("action")) in {"rebuilt", "preserved"}
    }
    curated = {str(row["subject"]) for row in curation_rows}
    paired = {
        f"{int(row['tile_x'])}_{int(row['tile_y'])}"
        for row in pairing_rows
        if row.get("reason")
    }
    bad: list[str] = []
    for row in rows:
        tile = (int(row["tile_x"]), int(row["tile_y"]))
        if tile in written:
            continue
        tile_id = f"{tile[0]}_{tile[1]}"
        if f"tile:{tile_id}" not in curated and tile_id not in paired:
            bad.append(tile_id)
    if bad:
        return CheckOutcome("no_silent_drop", False, "unexplained:" + ",".join(bad[:10]))
    return CheckOutcome("no_silent_drop", True)


def evaluate_manifest(
    rows: Iterable[dict[str, Any]],
    *,
    second_rows: Iterable[dict[str, Any]] | None = None,
    curation_rows: Iterable[dict[str, Any]] | None = None,
    pairing_rows: Iterable[dict[str, Any]] | None = None,
) -> EvaluationReport:
    first = list(rows)
    second = list(second_rows) if second_rows is not None else None
    report = EvaluationReport()
    report.checks.append(_check_row_count(first))
    report.checks.append(_check_manifest(first))
    report.checks.append(_check_coverage(first))
    report.checks.append(_check_preservation(first))
    report.checks.append(_check_colour(first))
    report.checks.append(_check_determinism(first, second))
    if curation_rows is not None or pairing_rows is not None:
        report.checks.append(
            _check_no_silent_drop(first, list(curation_rows or []), list(pairing_rows or []))
        )
    return report


def evaluate_ab(
    report: dict[str, Any],
    *,
    baseline: dict[str, Any] | None = None,
    max_mae_yd: float = 8.0,
    max_seam_yd: float = 1.0,
    max_boundary_ratio: float = 2.0,
    max_anchor_error_yd: float = 0.01,
) -> EvaluationReport:
    """Spec 317 Amendment A5 gates on the ``development-ab`` JSON report.

    The rebuilt group is the gate target; the absolute gates are the SC-003 MAE threshold, the
    jigsaw seam threshold, the chunk-boundary ratio and the Museum anchor restore. When a baseline
    report (the old per-chunk output) is supplied, the new output must not be worse on MAE, seam,
    roughness or boundary curvature.
    """
    group = report.get("rebuilt") or report.get("all") or {}
    result = EvaluationReport()
    mae = float(group.get("heightMaeMeanYd", 0.0))
    result.checks.append(
        CheckOutcome("ab_mae", mae <= max_mae_yd, f"mae_mean {mae:.2f} yd <= {max_mae_yd}")
    )
    seam = float(group.get("rebuiltSeamMeanAbsDelta", 0.0))
    museum_seam = float(group.get("museumSeamMeanAbsDelta", 0.0))
    seam_limit = max(max_seam_yd, museum_seam * 1.1)
    result.checks.append(
        CheckOutcome("ab_seam", seam <= seam_limit, f"seam_mean {seam:.2f} yd <= {seam_limit:.2f}")
    )
    ratio = float(group.get("rebuiltBoundaryRatioMean", 0.0))
    museum_ratio = float(group.get("museumBoundaryRatioMean", 0.0))
    boundary_limit = max(max_boundary_ratio, museum_ratio * 1.1)
    result.checks.append(
        CheckOutcome(
            "ab_boundary",
            ratio <= boundary_limit,
            f"boundary_ratio {ratio:.2f} <= {boundary_limit:.2f} (museum {museum_ratio:.2f})",
        )
    )
    anchor = float(group.get("anchorMaxErrorMaxYd", 0.0))
    result.checks.append(
        CheckOutcome(
            "ab_anchor",
            anchor <= max_anchor_error_yd,
            f"anchor_max_error {anchor:.4f} yd <= {max_anchor_error_yd}",
        )
    )
    if baseline is not None:
        base = baseline.get("rebuilt") or baseline.get("all") or {}
        for name, key in (
            ("ab_mae_vs_baseline", "heightMaeMeanYd"),
            ("ab_seam_vs_baseline", "rebuiltSeamMeanAbsDelta"),
            ("ab_roughness_vs_baseline", "roughnessRatio"),
            ("ab_boundary_vs_baseline", "rebuiltBoundaryCurvatureMean"),
        ):
            current = float(group.get(key, 0.0))
            previous = float(base.get(key, 0.0))
            result.checks.append(
                CheckOutcome(name, current <= previous, f"{current:.4f} <= baseline {previous:.4f}")
            )
    return result


def write_report(path: str | Path, report: EvaluationReport) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report.to_dict(), indent=2, sort_keys=True), encoding="utf-8")
    lines = ["# Spec 317 evaluation", "", f"**ok:** {report.ok}", "", "| Check | OK | Detail |", "|---|---|---|"]
    for check in report.checks:
        lines.append(f"| {check.name} | {check.ok} | {check.detail} |")
    target.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
