"""
src/data/dataset.py
===================
Keras Sequence dataset loader for preprocessed INCLUDE / WLASL splits.
Supports single-stream (stream_a, stream_b) and dual-stream fusion modes,
with optional on-the-fly synchronized augmentation for training batches.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, List, Optional, Tuple

import keras
import numpy as np

from src.data.augmentation import augment_sample
from src.utils.config import load_config
from src.utils.logger import get_logger

logger = get_logger("dataset")


class SignLanguageSequence(keras.utils.Sequence):
    """Memory-efficient batch generator for sign-language recognition."""

    def __init__(
        self,
        landmarks: Optional[np.ndarray],
        crops: Optional[np.ndarray],
        labels: np.ndarray,
        num_classes: int,
        mode: str = "stream_a",
        batch_size: int = 16,
        shuffle: bool = True,
        augment: bool = False,
        cfg=None,
    ):
        super().__init__()
        self.landmarks = landmarks
        self.crops = crops
        self.labels = labels
        self.num_classes = num_classes
        self.mode = mode
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.augment = augment
        self.cfg = cfg or load_config()
        self.rng = np.random.default_rng(self.cfg.project.seed)

        self.indices = np.arange(len(self.labels))
        if self.shuffle:
            self.rng.shuffle(self.indices)

    def __len__(self) -> int:
        return int(np.ceil(len(self.labels) / self.batch_size))

    def on_epoch_end(self) -> None:
        if self.shuffle:
            self.rng.shuffle(self.indices)

    def __getitem__(self, idx: int) -> Tuple[Any, np.ndarray]:
        batch_idx = self.indices[idx * self.batch_size : (idx + 1) * self.batch_size]

        # One-hot encode labels
        y_raw = self.labels[batch_idx]
        if y_raw.ndim == 1:
            y_batch = np.zeros((len(y_raw), self.num_classes), dtype=np.float32)
            y_batch[np.arange(len(y_raw)), y_raw.astype(int)] = 1.0
        else:
            y_batch = y_raw.astype(np.float32)

        need_lm = self.mode in ("stream_a", "concat", "cross_attention", "late_fusion")
        need_cr = self.mode in ("stream_b", "concat", "cross_attention", "late_fusion")

        lm_batch = self.landmarks[batch_idx].copy() if (need_lm and self.landmarks is not None) else None
        cr_batch = self.crops[batch_idx].copy() if (need_cr and self.crops is not None) else None
        if cr_batch is not None and cr_batch.dtype == np.uint8:
            cr_batch = cr_batch.astype(np.float32) / 255.0

        if self.augment and self.cfg.augmentation.enabled:
            aug_cfg = self.cfg.augmentation
            for i in range(len(batch_idx)):
                lm_i = lm_batch[i] if lm_batch is not None else None
                cr_i = cr_batch[i] if cr_batch is not None else None
                aug_lm, aug_cr = augment_sample(
                    lm_i,
                    cr_i,
                    scale_range=tuple(aug_cfg.scale_range),
                    rotation_range=tuple(aug_cfg.rotation_range),
                    brightness_range=tuple(aug_cfg.brightness_range),
                    speed_jitter_range=tuple(aug_cfg.speed_jitter_range),
                    horizontal_flip=aug_cfg.horizontal_flip,
                    use_velocity=self.cfg.landmarks.use_velocity,
                    rng=self.rng,
                )
                if lm_batch is not None and aug_lm is not None:
                    lm_batch[i] = aug_lm
                if cr_batch is not None and aug_cr is not None:
                    cr_batch[i] = aug_cr

        if self.mode == "stream_a":
            return lm_batch, y_batch
        elif self.mode == "stream_b":
            return cr_batch, y_batch
        else:
            return [lm_batch, cr_batch], y_batch


def load_split_generators(
    cfg=None,
    mode: str = "stream_a",
) -> Tuple[SignLanguageSequence, SignLanguageSequence, List[str]]:
    """Load train and val SignLanguageSequence generators from ``splits_dir``."""
    cfg = cfg or load_config()
    splits_dir = Path(cfg.data.splits_dir)

    class_path = splits_dir / "class_names.json"
    if class_path.exists():
        with open(class_path, "r", encoding="utf-8") as f:
            class_names = json.load(f)
    else:
        class_names = [f"class_{i}" for i in range(cfg.data.num_classes)]

    num_classes = len(class_names)

    def _load_array(name: str, mmap: bool = False) -> Optional[np.ndarray]:
        p = splits_dir / name
        if not p.exists():
            return None
        return np.load(str(p), mmap_mode="r" if mmap else None)

    tr_lm = _load_array("train_landmarks.npy")
    tr_cr = _load_array("train_crops.npy", mmap=True)
    tr_y = _load_array("train_labels.npy")

    va_lm = _load_array("val_landmarks.npy")
    va_cr = _load_array("val_crops.npy", mmap=True)
    va_y = _load_array("val_labels.npy")

    if tr_y is None or va_y is None:
        raise FileNotFoundError(
            f"Preprocessed train/val splits not found in {splits_dir}. "
            "Run `python src/data/extract_features.py` first."
        )

    train_seq = SignLanguageSequence(
        landmarks=tr_lm,
        crops=tr_cr,
        labels=tr_y,
        num_classes=num_classes,
        mode=mode,
        batch_size=cfg.training.batch_size,
        shuffle=True,
        augment=cfg.augmentation.enabled,
        cfg=cfg,
    )
    val_seq = SignLanguageSequence(
        landmarks=va_lm,
        crops=va_cr,
        labels=va_y,
        num_classes=num_classes,
        mode=mode,
        batch_size=cfg.training.batch_size,
        shuffle=False,
        augment=False,
        cfg=cfg,
    )

    logger.info(
        "Loaded generators (mode=%s): train=%d batches, val=%d batches, classes=%d",
        mode, len(train_seq), len(val_seq), num_classes,
    )
    return train_seq, val_seq, class_names
