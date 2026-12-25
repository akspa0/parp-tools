"""CLI entrypoint for Stage 3C Multi-Signal Terrain Synthesis & Realism Refiner training."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from minimap_lab.stage3c.losses import Stage3CLossConfig  # noqa: E402
from minimap_lab.stage3c.trainer import (  # noqa: E402
    Stage3CTrainConfig,
    evaluate_stage3c_checkpoint,
    train_stage3c,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="minimap_lab_stage3c_train",
        description=(
            "Train the Stage 3C 13-channel Multi-Signal Terrain Refiner U-Net with "
            "anti-play-doh geometric losses and Spectral-Norm PatchGAN discriminator."
        ),
    )
    parser.add_argument(
        "--data-root",
        action="append",
        default=None,
        help="Root directory containing tile folders (meta.json + h_mcvt.npy + i_real/i_clean; repeatable).",
    )
    parser.add_argument(
        "--manifest",
        type=str,
        default=None,
        help="Path to a C# curate-coreset JSON manifest (skips --data-root discovery and splitting).",
    )
    parser.add_argument("--out", type=str, default=None, help="Output run directory.")
    parser.add_argument(
        "--eval-only",
        type=str,
        default=None,
        help="Evaluate an existing checkpoint and write eval_metrics.json + eval_preview.png.",
    )
    parser.add_argument("--epochs", type=int, default=80, help="Total training epochs.")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size (default: 8).")
    parser.add_argument("--lr", type=float, default=3e-4, help="Generator peak learning rate.")
    parser.add_argument("--d-lr", type=float, default=1e-4, help="Discriminator peak learning rate.")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="AdamW weight decay.")
    parser.add_argument("--warmup-epochs", type=int, default=3, help="Linear LR warmup epochs.")
    parser.add_argument("--base-channels", type=int, default=48, help="U-Net base channel width.")
    parser.add_argument("--levels", type=int, default=4, help="Number of U-Net encoder/decoder levels.")
    parser.add_argument(
        "--adv-weight",
        type=float,
        default=0.15,
        help="Weight of the Spectral-Norm Geometry PatchGAN adversarial loss (0 disables GAN).",
    )
    parser.add_argument(
        "--fm-weight",
        type=float,
        default=2.0,
        help="Weight of Pix2PixHD discriminator feature matching L1 loss (0 disables FM).",
    )
    parser.add_argument(
        "--adv-start-epoch",
        type=int,
        default=4,
        help="Epoch at which adversarial discriminator training activates.",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "cpu"),
        default="auto",
        help="Target device ('cuda' fails loudly if CUDA is unavailable).",
    )
    parser.add_argument(
        "--amp",
        choices=("auto", "fp16", "bf16", "none"),
        default="auto",
        help="Mixed precision mode on CUDA (default: auto -> fp16+GradScaler).",
    )
    parser.add_argument(
        "--no-amp",
        action="store_true",
        help="Disable automatic mixed precision on CUDA (alias for --amp none).",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Resume training from a checkpoint path or 'auto' (<out>/latest.pt).",
    )
    parser.add_argument("--val-every", type=int, default=5, help="Validate & render hillshade previews every N epochs.")
    parser.add_argument("--save-every", type=int, default=10, help="Save epoch_NNNN.pt every N epochs.")
    parser.add_argument("--val-fraction", type=float, default=0.1, help="Stratified held-out val fraction per map.")
    parser.add_argument("--gallery-size", type=int, default=6, help="Max validation tiles per preview strip.")
    parser.add_argument(
        "--map-filter",
        type=str,
        default=None,
        help="Optional comma-separated map allowlist (e.g. 'Azeroth,Kalimdor,development').",
    )
    parser.add_argument("--num-workers", type=int, default=4, help="DataLoader worker processes.")
    parser.add_argument("--seed", type=int, default=42, help="Global RNG seed.")
    parser.add_argument("--ema-decay", type=float, default=0.995, help="EMA shadow weight decay.")
    parser.add_argument("--overfit-n", type=int, default=0, help="Overfit sanity mode on first N tiles.")
    parser.add_argument("--no-curate", action="store_true", help="Disable curation filtering.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.eval_only:
        evaluate_stage3c_checkpoint(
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

    map_filter = (
        [m.strip() for m in args.map_filter.split(",") if m.strip()]
        if args.map_filter
        else []
    )
    loss_cfg = Stage3CLossConfig(
        w_adv=float(args.adv_weight),
        w_fm=float(args.fm_weight),
        adv_start_epoch=int(args.adv_start_epoch),
    )

    config = Stage3CTrainConfig(
        data_roots=list(args.data_root) if args.data_root else [],
        out_dir=args.out,
        manifest=args.manifest,
        map_filter=map_filter,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        d_lr=args.d_lr,
        weight_decay=args.weight_decay,
        warmup_epochs=args.warmup_epochs,
        base_channels=args.base_channels,
        levels=args.levels,
        num_workers=args.num_workers,
        seed=args.seed,
        val_fraction=args.val_fraction,
        val_every=args.val_every,
        save_every=args.save_every,
        gallery_size=args.gallery_size,
        device=args.device,
        no_amp=args.no_amp,
        amp_mode=args.amp,
        ema_decay=args.ema_decay,
        overfit_n=args.overfit_n,
        curate=not args.no_curate,
        loss_config=asdict(loss_cfg),
    )
    train_stage3c(config, resume=args.resume)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
