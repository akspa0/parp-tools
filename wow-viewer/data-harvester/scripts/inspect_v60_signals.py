"""Read-only inspection of v60 zarr store arrays (current corpus)."""
from pathlib import Path

import zarr

ROOT = Path(__file__).resolve().parents[1]
V60 = ROOT.parent / "output" / "datasets" / "v60"


def walk(group, prefix="", depth=0):
    if depth > 2:
        return
    for key in sorted(group.array_keys()):
        arr = group[key]
        print(f"  {prefix}{key}: shape={arr.shape} dtype={arr.dtype}")
    for key in sorted(group.group_keys()):
        print(f"  {prefix}{key}/ (group)")
        walk(group[key], prefix + key + "/", depth + 1)


if __name__ == "__main__":
    stores = sorted(V60.glob("*.zarr"))
    print(f"v60 stores: {len(stores)}")
    for store in stores[:3]:
        print(f"\n=== {store.name} ===")
        try:
            root = zarr.open_group(str(store), mode="r")
            walk(root)
        except Exception as exc:
            print(f"  open failed: {type(exc).__name__}: {exc}")
