"""
src/train.py
============
Unified training script for Stream A, Stream B, and Multimodal Fusion models
on the AI4Bharat INCLUDE (or WLASL) dataset.

Usage:
    python src/train.py --config configs/config.yaml --mode stream_a
    python src/train.py --config configs/config.yaml --mode stream_b
    python src/train.py --config configs/config.yaml --mode concat
    python src/train.py --config configs/config.yaml --mode cross_attention
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

# Ensure project root is on sys.path
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import keras

from src.data.dataset import load_split_generators
from src.models.architectures import MODEL_REGISTRY, build_model, compile_model
from src.utils.config import load_config
from src.utils.logger import get_logger

logger = get_logger("train")


def train(cfg, mode: str, epochs: int | None = None) -> Path:
    """Train a selected model architecture and save the best checkpoint."""
    keras.utils.set_random_seed(cfg.project.seed)

    train_seq, val_seq, class_names = load_split_generators(cfg=cfg, mode=mode)
    num_classes = len(class_names)

    model = build_model(mode, num_classes=num_classes, cfg=cfg)
    model = compile_model(model, cfg=cfg)

    ckpt_dir = Path("models/checkpoints")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"{mode}_best.keras"

    log_dir = Path(cfg.project.log_dir) / mode
    log_dir.mkdir(parents=True, exist_ok=True)

    callbacks = [
        keras.callbacks.ModelCheckpoint(
            filepath=str(ckpt_path),
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
            verbose=1,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            mode="max",
            patience=max(15, cfg.training.early_stopping_patience),
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=max(2, cfg.training.early_stopping_patience // 2),
            min_lr=1e-6,
            verbose=1,
        ),
        keras.callbacks.TensorBoard(log_dir=str(log_dir)),
    ]

    total_epochs = epochs or cfg.training.epochs
    logger.info("Starting training for '%s' (%d epochs, %d classes)...", mode, total_epochs, num_classes)

    model.fit(
        train_seq,
        validation_data=val_seq,
        epochs=total_epochs,
        callbacks=callbacks,
    )

    logger.info("Training complete. Best checkpoint saved to %s", ckpt_path)
    return ckpt_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train sign language recognition models.")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument(
        "--mode",
        type=str,
        default="cross_attention",
        choices=list(MODEL_REGISTRY.keys()),
        help="Model architecture to train.",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Override epochs from config.yaml")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    train(cfg, mode=args.mode, epochs=args.epochs)


if __name__ == "__main__":
    main()
