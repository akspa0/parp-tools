"""FR07 signal-coverage report (Spec 316 T028/T032).

Every kind in the FR07 baseline is reported as ``present``, ``recorded-absent``
(with reasons) or ``not-harvested`` (no rows at all). The last state is a gap,
never a silent zero.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from .contracts import SCHEMA_VERSION, SIGNAL_SPECS

#: The complete FR07 baseline (data-model §13).
FR07_BASELINE: tuple[str, ...] = tuple(sorted(SIGNAL_SPECS))


def coverage_report(archive: Path | str, rev_id: str) -> dict[str, Any]:
    root = Path(archive)
    catalog = root / "catalog.parquet"
    if not catalog.exists():
        raise FileNotFoundError(f"no catalog.parquet under {root}")
    rows = [r for r in pq.read_table(catalog).to_pylist() if r["rev_id"] == rev_id]
    present = Counter(r["kind"] for r in rows if bool(r["present"]))
    absent = Counter(r["kind"] for r in rows if not bool(r["present"]))
    reasons: dict[str, Counter[str]] = {}
    for row in rows:
        if not bool(row["present"]):
            reasons.setdefault(row["kind"], Counter())[row["absent_reason"] or "unspecified"] += 1

    kinds: dict[str, dict[str, Any]] = {}
    for kind in FR07_BASELINE:
        if present[kind]:
            status = "present"
        elif absent[kind]:
            status = "recorded-absent"
        else:
            status = "not-harvested"
        kinds[kind] = {
            "status": status,
            "present": present[kind],
            "absent": absent[kind],
            "reasons": dict(reasons.get(kind, Counter())),
        }
    totals = {
        "present": sum(1 for k in kinds.values() if k["status"] == "present"),
        "recorded_absent": sum(1 for k in kinds.values() if k["status"] == "recorded-absent"),
        "not_harvested": sum(1 for k in kinds.values() if k["status"] == "not-harvested"),
        "baseline": len(FR07_BASELINE),
    }
    return {
        "rev_id": rev_id,
        "schema_version": SCHEMA_VERSION,
        "kinds": kinds,
        "totals": totals,
    }
