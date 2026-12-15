"""
src/data/augmentation.py
========================
Data augmentation utilities for synchronized landmark sequences (Stream A)
and RGB upper-body/hand crop sequences (Stream B).

Supports:
    - Random spatial scaling
    - Random 2D rotation around shoulder center
    - Brightness / contrast jitter on RGB crops
    - Temporal speed jitter (resampling)
    - Horizontal flip with proper Left <-> Right hand & pose landmark swapping
"""

from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np


# MediaPipe Pose symmetric left/right landmark index pairs (33 pose points)
POSE_FLIP_PAIRS = [
    (1, 4), (2, 5), (3, 6),       # eyes
    (7, 8),                       # ears
    (9, 10),                      # mouth
    (11, 12),                     # shoulders
    (13, 14),                     # elbows
    (15, 16),                     # wrists
    (17, 18), (19, 20), (21, 22), # pinky, index, thumb
    (23, 24),                     # hips
    (25, 26),                     # knees
    (27, 28),                     # ankles
    (29, 30),                     # heels
    (31, 32),                     # foot index
]


def compute_velocity(coords: np.ndarray) -> np.ndarray:
    """Compute frame-to-frame velocity and concatenate with position coordinates.

    Parameters
    ----------
    coords : np.ndarray
        Normalized landmark coordinates of shape ``(T, 225)``.

    Returns
    -------
    np.ndarray
        Position + velocity array of shape ``(T, 450)``.
    """
    vel = np.zeros_like(coords, dtype=np.float32)
    if coords.shape[0] > 1:
        vel[1:] = coords[1:] - coords[:-1]
    return np.concatenate([coords.astype(np.float32), vel], axis=-1)


def horizontal_flip_landmarks(coords_225: np.ndarray) -> np.ndarray:
    """Horizontally flip normalized (T, 225) landmarks and swap L/R joints.

    Layout of 225 features per frame:
        - [0 : 99]     -> 33 pose landmarks * 3 (x, y, z)
        - [99 : 162]   -> 21 left-hand landmarks * 3
        - [162 : 225]  -> 21 right-hand landmarks * 3
    """
    T = coords_225.shape[0]
    pts = coords_225.reshape(T, 75, 3).copy()

    # Mirror x-coordinate around shoulder midpoint (origin)
    pts[:, :, 0] *= -1.0

    # Swap symmetric pose pairs
    for left_idx, right_idx in POSE_FLIP_PAIRS:
        tmp = pts[:, left_idx, :].copy()
        pts[:, left_idx, :] = pts[:, right_idx, :]
        pts[:, right_idx, :] = tmp

    # Swap Left Hand (33..54) <-> Right Hand (54..75)
    left_hand = pts[:, 33:54, :].copy()
    pts[:, 33:54, :] = pts[:, 54:75, :]
    pts[:, 54:75, :] = left_hand

    return pts.reshape(T, 225)


def scale_landmarks(coords_225: np.ndarray, scale: float) -> np.ndarray:
    """Scale x, y, z coordinates around the origin."""
    return (coords_225 * scale).astype(np.float32)


def rotate_landmarks_2d(coords_225: np.ndarray, angle_deg: float) -> np.ndarray:
    """Rotate (x, y) coordinates in-plane by ``angle_deg`` degrees."""
    T = coords_225.shape[0]
    pts = coords_225.reshape(T, 75, 3).copy()
    theta = np.deg2rad(angle_deg)
    c, s = np.cos(theta), np.sin(theta)

    x = pts[:, :, 0]
    y = pts[:, :, 1]
    pts[:, :, 0] = c * x - s * y
    pts[:, :, 1] = s * x + c * y
    return pts.reshape(T, 225)


def speed_jitter_sequence(seq: np.ndarray, factor: float, target_len: int) -> np.ndarray:
    """Resample a temporal sequence (T, ...) by ``factor`` and resize to ``target_len``."""
    T = seq.shape[0]
    if T <= 1 or abs(factor - 1.0) < 1e-3:
        return seq

    new_len = max(2, int(round(T / factor)))
    src_idx = np.linspace(0, T - 1, new_len).astype(int)
    warped = seq[src_idx]

    # Resample back to target_len
    out_idx = np.linspace(0, len(warped) - 1, target_len).astype(int)
    return warped[out_idx]


def augment_sample(
    landmarks_seq: Optional[np.ndarray],
    crops_seq: Optional[np.ndarray],
    scale_range: Tuple[float, float] = (0.85, 1.15),
    rotation_range: Tuple[float, float] = (-15.0, 15.0),
    brightness_range: Tuple[float, float] = (0.8, 1.2),
    speed_jitter_range: Tuple[float, float] = (0.8, 1.2),
    horizontal_flip: bool = True,
    use_velocity: bool = True,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Apply synchronized augmentations to a landmark sequence and/or crop sequence.

    Parameters
    ----------
    landmarks_seq : np.ndarray or None
        Shape ``(T, 450)`` (position + velocity) or ``(T, 225)``.
    crops_seq : np.ndarray or None
        Shape ``(T, H, W, 3)`` float32 in ``[0, 1]`` or uint8 in ``[0, 255]``.
    """
    rng = rng or np.random.default_rng()

    do_flip = horizontal_flip and (rng.random() < 0.5)
    scale = float(rng.uniform(*scale_range))
    angle = float(rng.uniform(*rotation_range))
    brightness = float(rng.uniform(*brightness_range))
    speed = float(rng.uniform(*speed_jitter_range))

    aug_lm = None
    if landmarks_seq is not None:
        T = landmarks_seq.shape[0]
        coords = landmarks_seq[:, :225].copy()
        if do_flip:
            coords = horizontal_flip_landmarks(coords)
        coords = scale_landmarks(coords, scale)
        coords = rotate_landmarks_2d(coords, angle)
        coords = speed_jitter_sequence(coords, speed, T)
        aug_lm = compute_velocity(coords) if use_velocity else coords

    aug_cr = None
    if crops_seq is not None:
        T, H, W, C = crops_seq.shape
        cr = crops_seq.copy()
        if do_flip:
            cr = cr[:, :, ::-1, :]

        # Brightness jitter
        cr = np.clip(cr * brightness, 0.0, 1.0 if cr.max() <= 1.0 else 255.0)

        # Affine scale + rotation per frame
        M = cv2.getRotationMatrix2D((W / 2.0, H / 2.0), angle, scale)
        cr_warped = np.empty_like(cr)
        for t in range(T):
            cr_warped[t] = cv2.warpAffine(
                cr[t], M, (W, H), borderMode=cv2.BORDER_REFLECT_101
            )

        aug_cr = speed_jitter_sequence(cr_warped, speed, T)

    return aug_lm, aug_cr
