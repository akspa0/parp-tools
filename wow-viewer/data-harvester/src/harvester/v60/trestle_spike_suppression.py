"""Spec 325 Wayfinder T6: deterministic post-hoc spike suppression for trestle residual heights.

Clamps the 5-point Laplacian of the predicted height field to ``spike_limit`` yards by relaxing
only offending vertices toward their 4-neighbour mean, while pinning the 17x17 WDL anchor nodes
exactly. No training, no GPU, no data source reads.
"""

from __future__ import annotations

import numpy as np

DEFAULT_SPIKE_LIMIT = 25.0
MAX_PASSES = 256


def laplacian_max_abs(height: np.ndarray) -> float:
    h = np.asarray(height, dtype=np.float64)
    lap = 4.0 * h[1:-1, 1:-1] - h[:-2, 1:-1] - h[2:, 1:-1] - h[1:-1, :-2] - h[1:-1, 2:]
    return float(np.max(np.abs(lap)))


def _relax_offending(delta: np.ndarray, spike_limit: float) -> int:
    """One Jacobi relaxation pass on interior vertices whose Laplacian exceeds the limit."""
    lap = (
        4.0 * delta[1:-1, 1:-1]
        - delta[:-2, 1:-1]
        - delta[2:, 1:-1]
        - delta[1:-1, :-2]
        - delta[1:-1, 2:]
    )
    bad = np.abs(lap) > spike_limit
    if not np.any(bad):
        return 0
    mean = 0.25 * (
        delta[:-2, 1:-1] + delta[2:, 1:-1] + delta[1:-1, :-2] + delta[1:-1, 2:]
    )
    interior = delta[1:-1, 1:-1]
    interior[:] = np.where(bad, mean, interior)
    return int(np.count_nonzero(bad))


def _relax_borders(delta: np.ndarray, spike_limit: float) -> int:
    """Clamp edge vertices using their 3 available neighbours (computed from a snapshot)."""
    snap = delta.copy()
    fixed = 0
    for sl, nb in (
        (delta[0, 1:-1], (snap[0, :-2], snap[0, 2:], snap[1, 1:-1])),
        (delta[-1, 1:-1], (snap[-1, :-2], snap[-1, 2:], snap[-2, 1:-1])),
        (delta[1:-1, 0], (snap[:-2, 0], snap[2:, 0], snap[1:-1, 1])),
        (delta[1:-1, -1], (snap[:-2, -1], snap[2:, -1], snap[1:-1, -2])),
    ):
        lap = 3.0 * sl - nb[0] - nb[1] - nb[2]
        bad = np.abs(lap) > spike_limit
        if np.any(bad):
            sl[bad] = ((nb[0] + nb[1] + nb[2]) / 3.0)[bad]
            fixed += int(np.count_nonzero(bad))
    return fixed


def suppress_spikes(
    pred: np.ndarray,
    wdl: np.ndarray,
    *,
    spike_limit: float = DEFAULT_SPIKE_LIMIT,
    residual_scale: float = 1.0,
    max_passes: int = MAX_PASSES,
) -> np.ndarray:
    """Return a spike-clamped height field with exact 17x17 WDL anchors.

    ``residual_scale`` (0..1) additionally attenuates the clamped residual ``pred - wdl`` to
    control broad roughness without touching the 17x17 WDL anchor nodes.
    """
    p = np.asarray(pred, dtype=np.float64)
    w = np.asarray(wdl, dtype=np.float64)
    if p.shape != (257, 257) or w.shape != (257, 257):
        raise ValueError(f"expected (257, 257) grids, got pred={p.shape} wdl={w.shape}")

    delta = p - w
    delta[::16, ::16] = 0.0  # exact WDL anchors
    target = spike_limit * 0.95  # margin for float32 rounding on return
    for _ in range(max_passes):
        changed = _relax_offending(delta, target) + _relax_borders(delta, target)
        delta[::16, ::16] = 0.0
        if changed == 0:
            break

    out = w + (float(residual_scale) * delta)
    out[::16, ::16] = w[::16, ::16]
    return out.astype(np.float32)
