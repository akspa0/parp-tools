"""Focused tests for the Spec 325 Wayfinder T3 donor real-ADT height probe."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

_HARVESTER = Path(__file__).resolve().parents[2] / "src"
if str(_HARVESTER) not in sys.path:
    sys.path.insert(0, str(_HARVESTER))

from harvester.v60.donor_height_probe import measure_donor_heights  # noqa: E402


def test_measure_donor_heights_valid_match(tmp_path: Path) -> None:
    bench = tmp_path / "benchmark"
    guide = tmp_path / "guide"
    donors = tmp_path / "donors"
    bench.mkdir()
    guide.mkdir()
    donors.mkdir()

    rng = np.random.default_rng(19)
    ledger = []
    tiles = []
    for i in range(6):
        stem = f"{i}_0"
        base = rng.normal(size=(5, 5)).astype(np.float32)
        w17 = np.repeat(np.repeat(base, 4, axis=0), 4, axis=1)[:17, :17]
        w17 = (w17 - w17.min()) / (w17.max() - w17.min()) * 200.0 + 50.0
        idx = np.rint(np.linspace(0, 16, 257)).astype(int)
        w257 = w17[idx[:, None], idx[None, :]]
        td = guide / stem
        td.mkdir()
        np.save(td / "h_wdl_257.npy", w257.astype(np.float32))
        # Donor real ADT height = same shape with a +30 yd vertical offset.
        np.save(donors / f"{stem}.npy", (w257 + 30.0).astype(np.float32))
        ledger.append(
            {
                "dev_x": i,
                "dev_y": 0,
                "nr_x": 40 + i,
                "nr_y": 15,
                "similarity": 0.99 if i < 4 else 0.87,
            }
        )
        tiles.append(
            {
                "stem": stem,
                "guide_dir": stem,
                "has_real_wdl": True,
                "is_blank_minimap": False,
                "split": "train" if i < 4 else "val",
            }
        )

    (bench / "manifest.json").write_text(json.dumps({"version": "no-wdl-v1", "tiles": tiles}), encoding="utf-8")
    ledger_path = tmp_path / "ledger.json"
    ledger_path.write_text(json.dumps(ledger), encoding="utf-8")

    result = measure_donor_heights(bench, guide, donors, ledger_path)
    assert result["counts"]["measured"] == 6
    assert result["aggregate"]["mean_r"] > 0.99
    assert abs(result["aggregate"]["mean_z_offset"] + 30.0) < 1e-3
    assert result["aggregate"]["mean_affine_mae"] < 1e-2
    assert abs(result["controls"]["shuffled"]["mean"]) < 0.3
    assert abs(result["controls"]["wrong_donor"]["mean"]) < 0.3
    assert result["answer"]["match_visually_valid_but_wdl_transfer_buggy"] is True
    assert result["answer"]["match_itself_wrong"] is False
    assert result["similarity_bins"]["ge_095"]["n"] == 4
    assert result["similarity_bins"]["085_090"]["n"] == 2
