"""Thin CLI entrypoint for Spec 326 Stage 1 Canonicalizer training & evaluation."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from minimap_lab.stage1.trainer import (  # noqa: E402
    Stage1TrainConfig,
    evaluate_stage1_checkpoint,
    train_stage1,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="minimap_lab_stage1_train",
        description="Train or evaluate the Spec 326 Stage 1 Canonicalizer U-Net (I_real -> I_clean, M_obj, M_water).",
    )
    parser.add_argument(
        "--data-root",
        action="append",
        default=None,
        help="Root directory containing C# FactorExportWriter tile folders with i_real.png (repeatable).",
    )
    parser.add_argument(
        "--manifest",
        type=str,
        default=None,
        help="Path to a C# curate-coreset JSON manifest (skips --data-root discovery and splitting).",
    )
    parser.add_argument("--out", type=str, default=None, help="Output run directory.")
    parser.add_argument("--epochs", type=int, default=50, help="Total training epochs.")
    parser.add_argument("--batch-size", type=int, default=None, help="Batch size (default: 8).")
    parser.add_argument("--lr", type=float, default=3e-4, help="Peak learning rate.")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="AdamW weight decay.")
    parser.add_argument("--warmup-epochs", type=int, default=3, help="Linear LR warmup epochs.")
    parser.add_argument("--base-channels", type=int, default=48, help="U-Net base channel width.")
    parser.add_argument("--levels", type=int, default=4, help="Number of U-Net encoder/decoder levels.")
    parser.add_argument("--crop-size", type=int, default=256, help="Aligned square crop size (<=256).")
    parser.add_argument(
        "--num-workers",
        type=int,
        default=4,
        help="DataLoader worker processes (default: 4).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Global RNG seed.")
    parser.add_argument(
        "--val-fraction",
        type=float,
        default=None,
        help="Held-out validation fraction (default: 0.1; inferred in --eval-only).",
    )
    parser.add_argument("--val-every", type=int, default=5, help="Run validation & previews every N epochs.")
    parser.add_argument("--save-every", type=int, default=10, help="Save periodic epoch_NNNN.pt every N epochs.")
    parser.add_argument("--gallery-size", type=int, default=8, help="Max tiles rendered in contact sheet.")
    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "cpu"),
        default="auto",
        help="Target device ('cuda' fails loudly if CUDA is unavailable).",
    )
    parser.add_argument(
        "--no-amp",
        action="store_true",
        help="Disable automatic mixed precision on CUDA (alias for --amp none).",
    )
    parser.add_argument(
        "--amp",
        choices=("auto", "fp16", "bf16", "none"),
        default="auto",
        help="Mixed precision mode on CUDA (default: auto -> fp16+GradScaler; use 'none' for TF32 fp32).",
    )
    parser.add_argument("--ema-decay", type=float, default=0.995, help="EMA shadow weight decay.")
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Resume training from a checkpoint path or 'auto' (<out>/last.pt).",
    )
    parser.add_argument(
        "--eval-only",
        type=str,
        default=None,
        help="Evaluate an existing checkpoint and write eval_metrics.json + eval_contact_sheet.png.",
    )
    parser.add_argument(
        "--overfit-n",
        type=int,
        default=0,
        help="Sanity mode: train and validate on the first N sorted tiles.",
    )
    parser.add_argument(
        "--no-curate",
        action="store_true",
        help="Disable automatic ocean/whiteplate/flat tile curation during discovery.",
    )
    parser.add_argument(
        "--max-water",
        type=float,
        default=0.90,
        help="Drop tiles with water coverage >= this fraction when curation is enabled (default: 0.90).",
    )
    parser.add_argument(
        "--min-height-range",
        type=float,
        default=1.0,
        help="Drop tiles with height (max-min) < this value when curation is enabled (default: 1.0).",
    )
    parser.add_argument(
        "--min-shade-std",
        type=float,
        default=0.008,
        help="Drop tiles with shade std < this value when curation is enabled (default: 0.008).",
    )
    parser.add_argument(
        "--no-jitter",
        action="store_true",
        help="Disable training-only photometric jitter on i_real.",
    )
    parser.add_argument(
        "--jitter-strength",
        type=float,
        default=0.08,
        help="Photometric jitter scale on i_real during training (default: 0.08 -> ±8%%).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.eval_only:
        evaluate_stage1_checkpoint(
            ckpt_path=args.eval_only,
            data_roots=args.data_root,
            out_dir=args.out,
            device=args.device,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            gallery_size=args.gallery_size,
            val_fraction=args.val_fraction,
            overfit_n=args.overfit_n if args.overfit_n > 0 else None,
            no_amp=args.no_amp,
            amp_mode=args.amp,
            manifest=args.manifest,
        )
        return 0

    if not args.manifest and not args.data_root:
        parser.error("Either --manifest or --data-root is required unless --eval-only is set.")
    if not args.out:
        parser.error("--out is required for training.")

    config = Stage1TrainConfig(
        data_roots=list(args.data_root) if args.data_root else [],
        out_dir=args.out,
        manifest=args.manifest,
        epochs=args.epochs,
        batch_size=args.batch_size if args.batch_size is not None else 8,
        lr=args.lr,
        weight_decay=args.weight_decay,
        warmup_epochs=args.warmup_epochs,
        base_channels=args.base_channels,
        levels=args.levels,
        crop_size=args.crop_size,
        num_workers=args.num_workers,
        seed=args.seed,
        val_fraction=args.val_fraction if args.val_fraction is not None else 0.1,
        val_every=args.val_every,
        save_every=args.save_every,
        gallery_size=args.gallery_size,
        device=args.device,
        no_amp=args.no_amp,
        amp_mode=args.amp,
        ema_decay=args.ema_decay,
        overfit_n=args.overfit_n,
        curate=not args.no_curate,
        max_water_fraction=args.max_water,
        min_height_range=args.min_height_range,
        min_shade_std=args.min_shade_std,
        photometric_jitter=not args.no_jitter,
        jitter_strength=args.jitter_strength,
    )
    train_stage1(config, resume=args.resume)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
