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
    written = [row for row in rows if row.get("action") in {"rebuilt", "preserved"}]
    gray = [f"{row['tile_x']}_{row['tile_y']}" for row in written if not row.get("mccv")]
    if gray:
        return CheckOutcome("colour", False, "missing_mccv:" + ",".join(gray[:10]))
    return CheckOutcome("colour", True, f"{len(written)} coloured tiles")


def _check_determinism(
    rows: list[dict[str, Any]],
    second_rows: list[dict[str, Any]] | None,
) -> CheckOutcome:
    if second_rows is None:
        return CheckOutcome("determinism", True, "not_requested")
    first = {(int(row["tile_x"]), int(row["tile_y"])): row.get("adt_sha256") for row in rows}
    second = {(int(row["tile_x"]), int(row["tile_y"])): row.get("adt_sha256") for row in second_rows}
    if set(first) != set(second):
        return CheckOutcome("determinism", False, "tile_set_differs")
    differing = [f"{x}_{y}" for (x, y), digest in first.items() if second[(x, y)] != digest]
    if differing:
        return CheckOutcome("determinism", False, "hash_differs:" + ",".join(differing[:10]))
    return CheckOutcome("determinism", True, f"{len(first)} tiles identical")


def evaluate_manifest(
    rows: Iterable[dict[str, Any]],
    *,
    second_rows: Iterable[dict[str, Any]] | None = None,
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
    return report


def write_report(path: str | Path, report: EvaluationReport) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report.to_dict(), indent=2, sort_keys=True), encoding="utf-8")
    lines = ["# Spec 317 evaluation", "", f"**ok:** {report.ok}", "", "| Check | OK | Detail |", "|---|---|---|"]
    for check in report.checks:
        lines.append(f"| {check.name} | {check.ok} | {check.detail} |")
    target.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
