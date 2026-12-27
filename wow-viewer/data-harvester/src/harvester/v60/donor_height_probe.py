"""Spec 325 Wayfinder T3: do the lineage ledger's donor real ADT heights match development WDL?

Reads the 257x257 donor height NPYs produced by `inspect donor-adt-height-probe` (from 3.0.1
Northrend ADT MCVT via MpqArchiveCatalog) and compares them against real `h_wdl_257.npy` on the
frozen no-wdl-v1 paired tiles. Separates a valid visual match with a buggy WDL transfer from a
wrong match altogether. No datastores, no GPU, no MPQ reads in this module.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from harvester.v60.dxt1_endpoint_probe import highpass_3x3, pearson


def _aggregate(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "n": int(arr.size),
        "mean": float(arr.mean()) if arr.size else 0.0,
        "median": float(np.median(arr)) if arr.size else 0.0,
        "frac_gt_0_7": float((arr > 0.7).mean()) if arr.size else 0.0,
        "frac_lt_minus_0_5": float((arr < -0.5).mean()) if arr.size else 0.0,
    }


def measure_donor_heights(
    benchmark_dir: Path,
    guide_root: Path,
    donor_dir: Path,
    ledger_path: Path,
    *,
    min_similarity: float = 0.85,
) -> dict[str, Any]:
    """Measure donor real-ADT height vs real development WDL17 on the frozen benchmark."""
    manifest = json.loads((benchmark_dir / "manifest.json").read_text(encoding="utf-8"))
    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    by_stem = {
        f"{int(e['dev_x'])}_{int(e['dev_y'])}": (int(e["nr_x"]), int(e["nr_y"]), float(e["similarity"]))
        for e in ledger
        if float(e["similarity"]) >= min_similarity
    }

    guide_by_stem = {str(r["stem"]): str(r["guide_dir"]) for r in manifest["tiles"]}
    per_tile: dict[str, dict[str, float]] = {}
    skipped: list[dict[str, str]] = []
    for row in manifest["tiles"]:
        stem = row["stem"]
        if not row.get("has_real_wdl") or row.get("is_blank_minimap", False):
            continue
        if stem not in by_stem:
            continue
        donor_path = donor_dir / f"{stem}.npy"
        wdl_path = guide_root / row["guide_dir"] / "h_wdl_257.npy"
        if not (donor_path.is_file() and wdl_path.is_file()):
            skipped.append({"stem": stem, "reason": "missing_input"})
            continue
        donor = np.load(donor_path).astype(np.float32)
        wdl = np.load(wdl_path).astype(np.float32)
        if donor.shape != (257, 257) or wdl.shape != (257, 257) or float(wdl.std()) < 1e-3:
            skipped.append({"stem": stem, "reason": "flat_or_invalid_grid"})
            continue
        d17 = donor[::16, ::16]
        w17 = wdl[::16, ::16]
        r = pearson(d17, w17)
        shape_r = pearson(highpass_3x3(d17), highpass_3x3(w17))
        design = np.stack([d17.ravel(), np.ones(d17.size, dtype=np.float64)], axis=1)
        slope, intercept = np.linalg.lstsq(design, w17.ravel().astype(np.float64), rcond=None)[0]
        affine_mae = float(np.mean(np.abs(w17 - ((slope * d17) + intercept))))
        per_tile[stem] = {
            "similarity": by_stem[stem][2],
            "donor_x": float(by_stem[stem][0]),
            "donor_y": float(by_stem[stem][1]),
            "r": r,
            "shape_r": shape_r,
            "raw_mae": float(np.mean(np.abs(w17 - d17))),
            "affine_mae": affine_mae,
            "slope": float(slope),
            "z_offset": float(np.mean(w17) - np.mean(d17)),
        }

    stems = sorted(per_tile)
    r_values = [per_tile[s]["r"] for s in stems]
    aggregate = {
        "mean_r": float(np.mean(r_values)) if r_values else 0.0,
        "mean_abs_r": float(np.mean(np.abs(r_values))) if r_values else 0.0,
        "median_r": float(np.median(r_values)) if r_values else 0.0,
        "frac_r_gt_0_7": float((np.asarray(r_values) > 0.7).mean()) if r_values else 0.0,
        "frac_r_lt_minus_0_5": float((np.asarray(r_values) < -0.5).mean()) if r_values else 0.0,
        "mean_shape_r": float(np.mean([per_tile[s]["shape_r"] for s in stems])) if stems else 0.0,
        "mean_raw_mae": float(np.mean([per_tile[s]["raw_mae"] for s in stems])) if stems else 0.0,
        "mean_affine_mae": float(np.mean([per_tile[s]["affine_mae"] for s in stems])) if stems else 0.0,
        "mean_z_offset": float(np.mean([per_tile[s]["z_offset"] for s in stems])) if stems else 0.0,
    }

    bins = {
        "ge_095": [s for s in stems if per_tile[s]["similarity"] >= 0.95],
        "090_095": [s for s in stems if 0.90 <= per_tile[s]["similarity"] < 0.95],
        "085_090": [s for s in stems if 0.85 <= per_tile[s]["similarity"] < 0.90],
    }
    similarity_bins = {
        name: {
            "n": len(group),
            "mean_r": float(np.mean([per_tile[s]["r"] for s in group])) if group else 0.0,
            "mean_abs_r": float(np.mean([abs(per_tile[s]["r"]) for s in group])) if group else 0.0,
            "mean_affine_mae": float(np.mean([per_tile[s]["affine_mae"] for s in group])) if group else 0.0,
        }
        for name, group in bins.items()
    }

    rng = np.random.default_rng(325)
    shuffled = []
    wrong_donor = []
    for i, s in enumerate(stems):
        w17 = np.load(guide_root / guide_by_stem[s] / "h_wdl_257.npy")[::16, ::16].astype(np.float32)
        d17 = np.load(donor_dir / f"{s}.npy")[::16, ::16].astype(np.float32)
        shuffled.append(pearson(d17, rng.permutation(w17)))
        other = stems[(i + 1) % len(stems)]
        wrong_donor.append(pearson(np.load(donor_dir / f"{other}.npy")[::16, ::16].astype(np.float32), w17))
    controls = {
        "shuffled": _aggregate(shuffled),
        "wrong_donor": _aggregate(wrong_donor),
    }

    answer = {
        "match_visually_valid_but_wdl_transfer_buggy": bool(
            aggregate["mean_r"] > 0.7 and aggregate["mean_affine_mae"] < 25.0
        ),
        "match_itself_wrong": bool(aggregate["mean_abs_r"] < 0.2),
        "synthesized_wdl_reference_r": -0.0079,
    }

    return {
        "version": "no-wdl-v1",
        "counts": {"ledger_ge_threshold": len(by_stem), "measured": len(stems), "skipped": len(skipped)},
        "skipped": skipped,
        "aggregate": aggregate,
        "similarity_bins": similarity_bins,
        "controls": controls,
        "answer": answer,
        "per_tile": per_tile,
    }
