"""Lighting provenance for Spec 318 deterministic inversion (Phase A, 2026-12-16).

Reads the JSON written by the C# ``inspect adt lighting-match`` verb and returns the
azimuth/elevation the inversion forward model needs. The C# side owns ADT parsing and
the shading match; Python never reads ADT binaries.

The C# verb calls ``MinimapShadingMatch.Evaluate`` (0.5.3.3368-only by Spec 111 FR-006)
and ``MinimapShadingMatch.SweepSolarAzimuth`` (not build-gated). For a 3.3.5 development
tile the status is ``not_evaluated`` and the azimuth/elevation come from the sweep.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class LightingMatch:
    azimuth_deg: float
    elevation_deg: float
    status: str
    hour: float | None
    confidence: float | None
    source: str


def load_lighting_match(source: Path | str | dict[str, Any]) -> LightingMatch:
    """Return azimuth/elevation from a C# ``lighting-match`` JSON record.

    ``source`` may be a path to the JSON file or an already-parsed dict. Raises
    ``ValueError`` when the record carries no usable angles (e.g. a flat tile whose
    sweep was not evaluable).
    """
    if isinstance(source, dict):
        record = source
    else:
        record = json.loads(Path(source).read_text(encoding="utf-8"))

    azimuth = record.get("azimuth_deg")
    elevation = record.get("elevation_deg")
    if azimuth is None or elevation is None:
        raise ValueError(
            "lighting-match record has no azimuth/elevation "
            f"(status={record.get('status')!r}, lighting_source={record.get('lighting_source')!r})"
        )

    return LightingMatch(
        azimuth_deg=float(azimuth),
        elevation_deg=float(elevation),
        status=str(record.get("status", "unknown")),
        hour=None if record.get("hour") is None else float(record["hour"]),
        confidence=None if record.get("confidence") is None else float(record["confidence"]),
        source=str(record.get("lighting_source", "unknown")),
    )
