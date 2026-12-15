"""Training dataset for the v318 refiner (T014)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from torch.utils.data import Dataset


class CorpusDataset(Dataset):
    """Loads accepted corpus samples; rejected rows are excluded with their reason recorded."""

    def __init__(self, manifest: Path, payload_root: Path | None = None) -> None:
        manifest = Path(manifest)
        self.payload_root = Path(payload_root) if payload_root else manifest.parent
        rows = pq.read_table(manifest).to_pylist()
        self.rejected = [r for r in rows if r.get("rejection_reason")]
        self.rows = [r for r in rows if not r.get("rejection_reason") and r.get("payload")]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        payload = np.load(self.payload_root / row["payload"], allow_pickle=False)
        return {key: np.asarray(payload[key]) for key in payload.files}
