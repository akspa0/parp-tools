"""Object-mask IO and plausibility gate for Spec 317 (T016/T017).

The VLM + SAM 3.1 lane (``vlm.py``) produces a soft 256x256 object mask per tile.
This module owns the on-disk artifact (``objects/<x>_<y>.npz``), the
``masked_fraction`` measure and the ``mask_implausible`` gate
(contracts/objects.md §4, contracts/height-estimate.md §4). It never fabricates a
mask: a missing file is ``None`` and the estimate runs unmasked.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

MASK_GRID = 256
MAX_MASKED_FRACTION = 0.5
MASK_IMPLAUSIBLE = "mask_implausible"


class ObjectMaskError(ValueError):
    """An object mask violates the Spec 317 contract."""


@dataclass(frozen=True)
class ObjectMask:
    """One tile's soft object mask plus its provenance."""

    mask_256: np.ndarray
    masked_fraction: float
    status: str
    sam_path: str
    concept_prompts: tuple[str, ...] = ()
    system_prompt_sha256: str | None = None


def masked_fraction(mask: Any) -> float:
    """Fraction of cells with ``mask > 0.5`` (the plausibility measure)."""
    values = np.asarray(mask, dtype=np.float64)
    if values.shape != (MASK_GRID, MASK_GRID):
        raise ObjectMaskError(f"mask_256 must be ({MASK_GRID}, {MASK_GRID}), got {values.shape}")
    if not np.isfinite(values).all():
        raise ObjectMaskError("non_finite_mask")
    return float((values > 0.5).mean())


def is_implausible(mask: Any) -> bool:
    """``masked_fraction > 0.5`` means the mask covers too much to trust."""
    return masked_fraction(mask) > MAX_MASKED_FRACTION


def load_object_mask(path: str | Path) -> ObjectMask | None:
    """Load ``object_mask_<x>_<y>.npz``; a missing file is ``None`` (unmasked)."""
    target = Path(path)
    if not target.exists():
        return None
    with np.load(target, allow_pickle=False) as payload:
        mask = np.asarray(payload["mask_256"], dtype=np.float32)
        status = str(payload["status"]) if "status" in payload else "present"
        sam_path = str(payload["sam_path"]) if "sam_path" in payload else "unknown"
        prompts = (
            tuple(str(value) for value in payload["concept_prompts"])
            if "concept_prompts" in payload
            else ()
        )
        sha = (
            str(payload["system_prompt_sha256"])
            if "system_prompt_sha256" in payload
            else None
        )
    return ObjectMask(mask, masked_fraction(mask), status, sam_path, prompts, sha)


def write_object_mask(
    path: str | Path,
    mask: Any,
    *,
    status: str = "present",
    sam_path: str = "unknown",
    concept_prompts: Iterable[str] = (),
    system_prompt_sha256: str | None = None,
) -> ObjectMask:
    """Write one tile's mask artifact and return the validated record."""
    values = np.ascontiguousarray(np.asarray(mask, dtype="<f4"))
    fraction = masked_fraction(values)
    prompts = tuple(str(value) for value in concept_prompts)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        target,
        mask_256=values,
        status=np.asarray(status),
        sam_path=np.asarray(sam_path),
        concept_prompts=np.asarray(list(prompts), dtype=str),
        system_prompt_sha256=np.asarray(system_prompt_sha256 or ""),
    )
    return ObjectMask(values, fraction, status, sam_path, prompts, system_prompt_sha256)
