"""Read-only inspection of harvested elevation corpora signal keys and shapes."""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ROOT.parent / "output" / "datasets"


def describe(name: str) -> None:
    path = DATASETS / f"{name}.npz"
    if not path.exists():
        print(f"{name}: MISSING {path}")
        return
    with np.load(path, allow_pickle=True) as data:
        print(f"{name}: files={data.files}")
        for split in data.files:
            arr = data[split]
            print(f"  {split}: shape={arr.shape} dtype={arr.dtype}")
            if arr.size == 0:
                continue
            item = arr[0]
            if isinstance(item, dict):
                for key, value in item.items():
                    shape = getattr(value, "shape", None)
                    print(f"    {key}: shape={shape} dtype={getattr(value, 'dtype', type(value).__name__)}")
            else:
                print(f"    item0 type={type(item).__name__} repr={str(item)[:200]}")


if __name__ == "__main__":
    for corpus in ("development_elevation_corpus", "residual_elevation_corpus", "trestle_elevation_corpus"):
        describe(corpus)
