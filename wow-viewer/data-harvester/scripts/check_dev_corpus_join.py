"""Check whether harvested development corpus stems join to real PM4 tiles."""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT.parent / "output" / "datasets" / "development_elevation_corpus.npz"
PM4_DIR = ROOT.parent / "test_data" / "development" / "World" / "Maps" / "development"

with np.load(CORPUS, allow_pickle=True) as data:
    stems = [str(item["stem"]) for item in data["train"]] + [str(item["stem"]) for item in data["val"]]

print(f"corpus tiles: {len(stems)}")
print(f"sample stems: {stems[:12]}")

pm4_files = {p.stem for p in PM4_DIR.glob("development_*.pm4")}
print(f"pm4 tiles: {len(pm4_files)}")

matched = [s for s in stems if s in pm4_files]
print(f"joined stems: {len(matched)} / {len(stems)}")
print(f"sample joined: {matched[:12]}")
