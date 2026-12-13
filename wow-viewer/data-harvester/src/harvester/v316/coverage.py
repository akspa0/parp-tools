"""FR07 signal-coverage report (Spec 316 T028/T032, A12 T051).

A12 splits the registry into required / derived-optional / deferred tiers
(``contracts/signal-requirements.md``). A kind is reported as:

* ``present`` — rows exist;
* ``recorded-absent`` — rows exist with a named reason;
* ``deferred`` — registered ML-only kind that is not harvested (not a gap);
* ``derived-optional`` — cheap derived kind that is not harvested (not a gap);
* ``not-harvested`` — a **required** kind with no rows (the only gap state).

The gap baseline is the required set, not ``tuple(sorted(SIGNAL_SPECS))``.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from .contracts import (
    DEFERRED_KINDS,
    DERIVED_OPTIONAL_KINDS,
    REQUIRED_KINDS,
    SCHEMA_VERSION,
    SIGNAL_SPECS,
)

#: The A12 gap baseline: only required kinds can be ``not-harvested``.
FR07_BASELINE: tuple[str, ...] = tuple(sorted(REQUIRED_KINDS))


def _tier(kind: str) -> str:
    if kind in REQUIRED_KINDS:
        return "required"
    if kind in DERIVED_OPTIONAL_KINDS:
        return "derived-optional"
    return "deferred"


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
    for kind in sorted(SIGNAL_SPECS):
        tier = _tier(kind)
        if present[kind]:
            status = "present"
        elif absent[kind]:
            status = "recorded-absent"
        elif tier == "deferred":
            status = "deferred"
        elif tier == "derived-optional":
            status = "derived-optional"
        else:
            status = "not-harvested"
        kinds[kind] = {
            "status": status,
            "tier": tier,
            "is_gap": status == "not-harvested",
            "present": present[kind],
            "absent": absent[kind],
            "reasons": dict(reasons.get(kind, Counter())),
        }
    totals = {
        "present": sum(1 for k in kinds.values() if k["status"] == "present"),
        "recorded_absent": sum(1 for k in kinds.values() if k["status"] == "recorded-absent"),
        "deferred": sum(1 for k in kinds.values() if k["status"] == "deferred"),
        "derived_optional": sum(1 for k in kinds.values() if k["status"] == "derived-optional"),
        "not_harvested": sum(1 for k in kinds.values() if k["status"] == "not-harvested"),
        "required_gaps": sum(1 for k in kinds.values() if k["is_gap"]),
        "baseline": len(FR07_BASELINE),
        "registered": len(SIGNAL_SPECS),
    }
    return {
        "rev_id": rev_id,
        "schema_version": SCHEMA_VERSION,
        "kinds": kinds,
        "totals": totals,
    }
