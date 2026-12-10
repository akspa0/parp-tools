"""2-based sub-ADT window matcher with negative controls (Epic 311 T010/T011).

This is a FOCUSED EXTENSION of `wdl_cell_matcher_fast.py`. It reuses that module's proven,
brute-force-validated FFT SSD primitives (matcherVersion 2: unreversed patch, unsliced
correlation, correct antiTranspose) and adds:

  * whole-donor-field search for 2-based sub-ADT windows (2x2, 2x4, 4x4, 8x8, 16x16);
  * all 8 dihedral transforms and the same donor-coverage mask as the legacy matcher;
  * a non-flatness guard so flat-zero (vacuous) windows are reported but not counted as
    "real" matches — the legacy 17x17 ledger's exact matches are dominated by flat tiles;
  * shuffled and wrong-map negative controls with explicit denominators and separation.

The legacy script and its ledger are UNCHANGED. `wdl_cell_matcher_fast.py` still defaults to
the full 17x17 search and still writes `output/wdl_cell_matches_fast.json` in the schema the
C# adapter consumes. This script writes a SEPARATE ledger under `output/tmp/wdl-subwindow/`.

Usage (from data-harvester/, inside its uv environment):

  # Real 3.0.1 NPZ donor, bounded, with both controls:
  uv run python scripts/wdl_subwindow_matcher.py \
      --donor-npz ../output/tmp/three-way-real/allmaps-ledger/npz/Expansion01.npz \
      --wrong-donor-npz ../output/tmp/three-way-real/allmaps-ledger/npz/Northrend.npz \
      --limit 24 --out ../output/tmp/wdl-subwindow/subwindow-expansion01.json

  # Self-donor (development WDL as donor) — the arm with real non-flat pastes:
  uv run python scripts/wdl_subwindow_matcher.py \
      --donor-wdl ../test_data/development/World/Maps/development/development.wdl \
      --wrong-donor-npz ../output/tmp/three-way-real/allmaps-ledger/npz/Northrend.npz \
      --limit 24 --out ../output/tmp/wdl-subwindow/subwindow-self-donor.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import minimum_filter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from wdl_cell_matcher_fast import (  # noqa: E402
    DEV_WDL,
    FIELD,
    OUTER,
    PITCH,
    TRANSFORMS,
    build_field,
    read_donor_npz,
    read_wdl,
)

WOW = Path(__file__).resolve().parents[2]  # wow-viewer/
DEFAULT_NPZ_DIR = WOW / "output" / "tmp" / "three-way-real" / "allmaps-ledger" / "npz"
DEFAULT_OUT = WOW / "output" / "tmp" / "wdl-subwindow" / "subwindow-ledger.json"
DEFAULT_SIZES = "2x2,2x4,4x4,8x8,16x16"
NEAR_SSD = 64.0  # "near match" threshold in SSD units (sum over the sub-window)


def parse_sizes(spec: str) -> list[tuple[int, int]]:
    """Parse '2x2,2x4,4x4,8x8,16x16' into [(h, w), ...]. Reject odd/zero sizes."""
    sizes: list[tuple[int, int]] = []
    for token in spec.split(","):
        token = token.strip().lower()
        if not token:
            continue
        parts = token.split("x")
        if len(parts) != 2:
            raise SystemExit(f"bad window size '{token}' (expected HxW)")
        h, w = int(parts[0]), int(parts[1])
        if h < 2 or w < 2 or h % 2 or w % 2:
            raise SystemExit(f"window size {h}x{w} is not 2-based (both dims must be even >= 2)")
        if h > OUTER or w > OUTER:
            raise SystemExit(f"window size {h}x{w} exceeds the {OUTER}x{OUTER} WDL lattice")
        sizes.append((h, w))
    if not sizes:
        raise SystemExit("no window sizes given")
    return sizes


def size_name(h: int, w: int) -> str:
    return f"{h}x{w}"


def extract_sub(patch: np.ndarray, h: int, w: int, mode: str, oy: int, ox: int) -> np.ndarray:
    """Extract an h x w sub-window from a WDL lattice patch.

    mode='center'  — canonical centre crop (default; one crop per size per tile).
    mode='topleft' — top-left crop (the 16x16 case is the interior cell block).
    mode='scan'    — explicit (oy, ox) from the caller's stride scan.
    """
    ph, pw = patch.shape
    if mode == "center":
        oy, ox = (ph - h) // 2, (pw - w) // 2
    elif mode == "topleft":
        oy, ox = 0, 0
    elif mode != "scan":
        raise SystemExit(f"unknown offset mode {mode!r}")
    if oy < 0 or ox < 0 or oy + h > ph or ox + w > pw:
        raise SystemExit(f"sub-window ({oy},{ox}) {h}x{w} out of bounds for {ph}x{pw}")
    return patch[oy:oy + h, ox:ox + w]


def scan_offsets(ph: int, pw: int, h: int, w: int, stride: int) -> list[tuple[int, int]]:
    ys = list(range(0, ph - h + 1, stride))
    xs = list(range(0, pw - w + 1, stride))
    if ys[-1] != ph - h:
        ys.append(ph - h)
    if xs[-1] != pw - w:
        xs.append(pw - w)
    return [(y, x) for y in ys for x in xs]


def build_field_n(tiles: dict[tuple[int, int], np.ndarray], n: int) -> tuple[np.ndarray, np.ndarray]:
    """Same field assembly as the legacy matcher, with a configurable field size (self-test)."""
    field = np.zeros((n, n), dtype=np.float32)
    count = np.zeros((n, n), dtype=np.float32)
    for (tx, ty), patch in tiles.items():
        y0, x0 = ty * PITCH, tx * PITCH
        field[y0:y0 + OUTER, x0:x0 + OUTER] += patch
        count[y0:y0 + OUTER, x0:x0 + OUTER] += 1
    mask = count > 0
    field[mask] /= count[mask]
    return field, count


class FieldIndex:
    """Precomputed FFTs and per-shape coverage/sum-f^2 terms for one donor field."""

    def __init__(self, donor: dict[tuple[int, int], np.ndarray], n: int = FIELD) -> None:
        self.n = n
        self.field, self.count = build_field_n(donor, n)
        f = self.field.astype(np.float64)
        self.field_fft = np.fft.rfft2(f)
        self.field_sq_fft = np.fft.rfft2(f ** 2)
        self._cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    def terms(self, h: int, w: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (ones_fft, s2, min_count) indexed by window top-left for shape (h, w)."""
        key = (h, w)
        if key in self._cache:
            return self._cache[key]
        n = self.n
        ones = np.zeros((n, n), dtype=np.float64)
        ones[:h, :w] = 1.0
        ones_fft = np.fft.rfft2(ones)
        # sum(f_window^2): the (h-1, w-1) slice makes index = window top-left.
        s2 = np.fft.irfft2(ones_fft * self.field_sq_fft, s=(n, n))[h - 1:n, w - 1:n]
        # Coverage: minimum_filter(size=(h,w)) output index = top-left + h//2 (verified
        # empirically for even and odd sizes); slice back to top-left indexing.
        mc = minimum_filter(self.count, size=(h, w), mode="constant", cval=0.0)
        mc = mc[h // 2:n - h + h // 2 + 1, w // 2:n - w + w // 2 + 1]
        self._cache[key] = (ones_fft, s2, mc)
        return self._cache[key]

    def ssd(self, patch: np.ndarray) -> np.ndarray:
        """Whole-field SSD of an arbitrary (h, w) patch; invalid windows are +inf."""
        h, w = patch.shape
        n = self.n
        p = patch.astype(np.float64)
        p_sq = float((p * p).sum())
        p_padded = np.zeros((n, n), dtype=np.float64)
        p_padded[:h, :w] = p
        # Unreversed patch, correlation index d = window top-left, NO slice (matcherVersion 2).
        corr = np.fft.irfft2(np.conj(np.fft.rfft2(p_padded)) * self.field_fft, s=(n, n))
        corr = corr[0:n - h + 1, 0:n - w + 1]
        ones_fft, s2, mc = self.terms(h, w)
        ssd = np.maximum(p_sq - (2.0 * corr) + s2, 0.0)
        ssd[mc <= 0.0] = np.inf
        return ssd.astype(np.float32)


def shuffle_donor(donor: dict[tuple[int, int], np.ndarray], seed: int) -> dict[tuple[int, int], np.ndarray]:
    """Negative control: permute the cells WITHIN each donor tile.

    Tile positions and the coverage mask are preserved exactly, so any residual match can
    only come from the FFT/coverage pipeline itself, not from real spatial structure.
    """
    rng = np.random.default_rng(seed)
    out: dict[tuple[int, int], np.ndarray] = {}
    for key, patch in donor.items():
        flat = patch.ravel().copy()
        rng.shuffle(flat)
        out[key] = flat.reshape(patch.shape)
    return out


def match_arm(
    dev: dict[tuple[int, int], np.ndarray],
    donor: dict[tuple[int, int], np.ndarray],
    sizes: list[tuple[int, int]],
    offset_mode: str,
    scan_stride: int,
    min_std: float,
) -> tuple[list[dict], float]:
    """Match every development tile against one donor field. Returns (rows, seconds)."""
    index = FieldIndex(donor)
    t0 = time.time()
    rows: list[dict] = []
    dev_items = sorted(dev.items())
    for idx, ((tx, ty), patch) in enumerate(dev_items):
        for h, w in sizes:
            offsets = (scan_offsets(patch.shape[0], patch.shape[1], h, w, scan_stride)
                       if offset_mode == "scan" else [(0, 0)])
            for oy, ox in offsets:
                sub = extract_sub(patch, h, w, offset_mode, oy, ox)
                std = float(sub.std())
                flat = std < min_std
                best = (float("inf"), 0, 0, "identity")
                for name, transform in TRANSFORMS:
                    tp = transform(sub)
                    ssd = index.ssd(tp)
                    j = int(np.argmin(ssd))
                    wy, wx = divmod(j, ssd.shape[1])
                    value = float(ssd[wy, wx])
                    if value < best[0]:
                        best = (value, wy, wx, name)
                n = h * w
                rows.append({
                    "developmentTile": f"{tx}_{ty}",
                    "windowSize": size_name(h, w),
                    "subOffsetY": oy,
                    "subOffsetX": ox,
                    "windowY": best[1],
                    "windowX": best[2],
                    "ssd": round(best[0], 3),
                    "meanAbsZd": round((best[0] / n) ** 0.5, 4) if np.isfinite(best[0]) else None,
                    "transform": best[3],
                    "subStd": round(std, 4),
                    "flat": flat,
                    "exact": bool(best[0] == 0.0),
                    "near": bool(best[0] <= NEAR_SSD),
                })
        if (idx + 1) % 100 == 0:
            print(f"    {idx + 1}/{len(dev_items)} tiles", flush=True)
    return rows, time.time() - t0


def summarize(rows: list[dict], sizes: list[tuple[int, int]]) -> dict:
    """Per-size denominators and match counts, split by the non-flat guard."""
    out: dict[str, dict] = {}
    for h, w in sizes:
        name = size_name(h, w)
        sub = [r for r in rows if r["windowSize"] == name]
        nonflat = [r for r in sub if not r["flat"]]
        flat = [r for r in sub if r["flat"]]
        norms = [r["ssd"] / (h * w) for r in nonflat if np.isfinite(r["ssd"])]
        out[name] = {
            "evaluations": len(sub),
            "flatEvaluations": len(flat),
            "nonFlatEvaluations": len(nonflat),
            "flatExact": sum(1 for r in flat if r["exact"]),
            "nonFlatExact": sum(1 for r in nonflat if r["exact"]),
            "nonFlatNear": sum(1 for r in nonflat if r["near"]),
            "meanNormalizedSsd": round(float(np.mean(norms)), 4) if norms else None,
        }
    return out


def separation(real: dict, control: dict, sizes: list[tuple[int, int]]) -> dict:
    """Real-vs-control separation per size (non-flat exact counts and mean SSD)."""
    out: dict[str, dict] = {}
    for h, w in sizes:
        name = size_name(h, w)
        r, c = real[name], control[name]
        r_exact, c_exact = r["nonFlatExact"], c["nonFlatExact"]
        r_mean, c_mean = r["meanNormalizedSsd"], c["meanNormalizedSsd"]
        out[name] = {
            "realNonFlatExact": r_exact,
            "controlNonFlatExact": c_exact,
            "exactDelta": r_exact - c_exact,
            "realMeanNormalizedSsd": r_mean,
            "controlMeanNormalizedSsd": c_mean,
            "meanSsdDelta": (round(c_mean - r_mean, 4)
                             if r_mean is not None and c_mean is not None else None),
            "ssdRatioControlOverReal": (round(c_mean / r_mean, 3)
                                        if r_mean and c_mean and r_mean > 0 else None),
        }
    return out


def self_test() -> None:
    """Brute-force validate the generalized FFT SSD for every 2-based size and transform.

    Uses a small synthetic donor field so the O(windows x pixels) ground truth is cheap.
    Exits non-zero on any mismatch beyond float32 tolerance.
    """
    rng = np.random.default_rng(311)
    n = 4 * PITCH + OUTER  # 81
    donor = {}
    for ty in range(4):
        for tx in range(4):
            donor[(tx, ty)] = rng.normal(0, 50, (OUTER, OUTER)).astype(np.float32)
    index = FieldIndex(donor, n)
    field, count = index.field, index.count
    max_diff = 0.0
    comparisons = 0
    for h, w in parse_sizes(DEFAULT_SIZES) + [(17, 17)]:
        patch = rng.normal(0, 50, (h, w)).astype(np.float32)
        for name, transform in TRANSFORMS:
            tp = transform(patch)
            th, tw = tp.shape
            fft_ssd = index.ssd(tp)
            brute = np.full((n - th + 1, n - tw + 1), np.inf, dtype=np.float64)
            for y in range(n - th + 1):
                for x in range(n - tw + 1):
                    if np.all(count[y:y + th, x:x + tw] > 0):
                        win = field[y:y + th, x:x + tw].astype(np.float64)
                        brute[y, x] = float(((win - tp.astype(np.float64)) ** 2).sum())
            valid = np.isfinite(brute)
            if not np.array_equal(valid, np.isfinite(fft_ssd)):
                raise SystemExit(f"SELF-TEST FAIL: coverage mask mismatch for {h}x{w} {name}")
            diff = float(np.max(np.abs(fft_ssd[valid] - brute[valid])))
            max_diff = max(max_diff, diff)
            comparisons += int(valid.sum())
            if diff > 0.5:
                raise SystemExit(f"SELF-TEST FAIL: {h}x{w} {name} max diff {diff}")
    print(f"SELF-TEST PASS: {comparisons} window comparisons across 6 sizes x 8 transforms; "
          f"max|FFT-brute| = {max_diff:.6f} (tolerance 0.5)")


def load_donor(args: argparse.Namespace, which: str) -> tuple[dict, str]:
    """Load the real or wrong-map donor. Returns (tiles, description)."""
    npz = getattr(args, which + "_npz")
    wdl = getattr(args, which + "_wdl")
    if npz is not None:
        return read_donor_npz(npz), f"npz:{npz}"
    if wdl is not None:
        tiles = read_wdl(wdl)
        return tiles, f"wdl:{wdl}"
    raise SystemExit(f"no donor supplied for {which} (pass --{which.replace('_', '-')}-npz or -wdl)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--donor-npz", type=Path, default=None, help="real donor WDL NPZ")
    parser.add_argument("--donor-wdl", type=Path, default=None, help="real donor WDL file (self-donor)")
    parser.add_argument("--wrong-donor-npz", type=Path, default=None, help="wrong-map control NPZ")
    parser.add_argument("--wrong-donor-wdl", type=Path, default=None, help="wrong-map control WDL")
    parser.add_argument("--dev-wdl", type=Path, default=DEV_WDL)
    parser.add_argument("--divisor", type=float, default=1.0,
                        help="applied to BOTH dev and donor so exact-match equivalence is preserved")
    parser.add_argument("--sizes", default=DEFAULT_SIZES)
    parser.add_argument("--offset-mode", choices=("center", "topleft", "scan"), default="center")
    parser.add_argument("--scan-stride", type=int, default=2)
    parser.add_argument("--min-std", type=float, default=1.0,
                        help="sub-window std below this is flagged flat (vacuous)")
    parser.add_argument("--limit", type=int, default=0, help="0 = all development tiles")
    parser.add_argument("--tiles", default=None,
                        help="comma-separated explicit development tile ids (e.g. 16_40,17_30)")
    parser.add_argument("--seed", type=int, default=311, help="shuffle control RNG seed")
    parser.add_argument("--arms", default="real,shuffled,wrong-map",
                        help="comma list of arms to run")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--self-test", action="store_true",
                        help="brute-force validate the generalized FFT SSD and exit")
    args = parser.parse_args()

    if args.self_test:
        self_test()
        return

    sizes = parse_sizes(args.sizes)
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    unknown = [a for a in arms if a not in ("real", "shuffled", "wrong-map")]
    if unknown:
        raise SystemExit(f"unknown arms: {unknown}")

    dev = read_wdl(args.dev_wdl)
    if args.divisor != 1.0:
        dev = {k: v / args.divisor for k, v in dev.items()}
    if args.tiles:
        wanted = [tuple(int(v) for v in t.split("_")) for t in args.tiles.split(",")]
        missing = [t for t in wanted if t not in dev]
        if missing:
            raise SystemExit(f"tiles not in development WDL: {missing}")
        dev = {t: dev[t] for t in wanted}
    elif args.limit:
        dev = dict(sorted(dev.items())[:args.limit])
    print(f"development tiles: {len(dev)}  sizes: {[size_name(*s) for s in sizes]}  "
          f"offsetMode={args.offset_mode} divisor={args.divisor}", flush=True)

    real_donor, real_desc = load_donor(args, "donor")
    if args.divisor != 1.0:
        real_donor = {k: v / args.divisor for k, v in real_donor.items()}
    print(f"real donor: {real_desc} tiles={len(real_donor)}", flush=True)

    result: dict = {
        "matcher": "wdl_subwindow_matcher",
        "version": 1,
        "pitch": PITCH,
        "outer": OUTER,
        "field": FIELD,
        "sizes": [size_name(*s) for s in sizes],
        "offsetMode": args.offset_mode,
        "scanStride": args.scan_stride,
        "minStd": args.min_std,
        "nearSsdThreshold": NEAR_SSD,
        "divisor": args.divisor,
        "seed": args.seed,
        "devWdl": str(args.dev_wdl),
        "devTiles": len(dev),
        "arms": {},
    }

    summaries: dict[str, dict] = {}
    for arm in arms:
        print(f"[{arm}] matching ...", flush=True)
        if arm == "real":
            donor = real_donor
            desc = real_desc
        elif arm == "shuffled":
            donor = shuffle_donor(real_donor, args.seed)
            desc = f"shuffled({real_desc}, seed={args.seed})"
        else:  # wrong-map
            wd, wdesc = load_donor(args, "wrong_donor")
            if args.divisor != 1.0:
                wd = {k: v / args.divisor for k, v in wd.items()}
            donor, desc = wd, wdesc
        rows, secs = match_arm(dev, donor, sizes, args.offset_mode, args.scan_stride, args.min_std)
        summary = summarize(rows, sizes)
        summaries[arm] = summary
        result["arms"][arm] = {
            "donor": desc,
            "donorTiles": len(donor),
            "seconds": round(secs, 2),
            "evaluations": len(rows),
            "summary": summary,
            "rows": rows,
        }
        print(f"[{arm}] {len(rows)} evaluations in {secs:.1f}s", flush=True)
        for name in summary:
            s = summary[name]
            print(f"    {name}: eval={s['evaluations']} nonflat={s['nonFlatEvaluations']} "
                  f"exact(nonflat)={s['nonFlatExact']} near(nonflat)={s['nonFlatNear']} "
                  f"meanNormSSD={s['meanNormalizedSsd']}", flush=True)

    if "real" in summaries:
        result["separation"] = {}
        for arm in ("shuffled", "wrong-map"):
            if arm in summaries:
                result["separation"][arm] = separation(summaries["real"], summaries[arm], sizes)
                print(f"separation real vs {arm}:", flush=True)
                for name, sep in result["separation"][arm].items():
                    print(f"    {name}: exact {sep['realNonFlatExact']} vs "
                          f"{sep['controlNonFlatExact']} (delta {sep['exactDelta']}), "
                          f"meanSSD ratio {sep['ssdRatioControlOverReal']}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"ledger: {args.out}", flush=True)


if __name__ == "__main__":
    main()
