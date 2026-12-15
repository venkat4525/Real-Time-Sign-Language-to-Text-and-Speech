"""Unit tests for INCLUDE preprocessing, normalization, and augmentation."""

import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.data.augmentation import (
    augment_sample,
    compute_velocity,
    horizontal_flip_landmarks,
)
from src.data.extract_features import normalize_to_shoulders


def test_shoulder_normalization_invariance():
    pts = np.zeros((75, 3), dtype=np.float32)
    pts[11] = [0.4, 0.5, 0.0]  # left shoulder
    pts[12] = [0.6, 0.5, 0.0]  # right shoulder (width = 0.2)
    pts[33] = [0.5, 0.3, 0.1]  # left wrist/hand point

    norm = normalize_to_shoulders(pts).reshape(75, 3)
    # Shoulder midpoint (0.5, 0.5, 0.0) should map to (0, 0, 0)
    assert np.allclose(0.5 * (norm[11] + norm[12]), [0.0, 0.0, 0.0], atol=1e-5)
    # Shoulder distance should be scaled to 1.0
    assert np.isclose(np.linalg.norm(norm[11, :2] - norm[12, :2]), 1.0, atol=1e-5)
    # Unobserved zeros stay zero
    assert np.allclose(norm[54], [0.0, 0.0, 0.0])


def test_horizontal_flip_swaps_hands():
    coords = np.zeros((30, 225), dtype=np.float32)
    pts = coords.reshape(30, 75, 3)
    pts[:, 33, :] = [0.2, 0.1, 0.0]   # left hand landmark 0
    pts[:, 54, :] = [-0.4, 0.3, 0.0]  # right hand landmark 0

    flipped = horizontal_flip_landmarks(pts.reshape(30, 225)).reshape(30, 75, 3)
    # Former right hand (-0.4, 0.3) mirrored in x -> (+0.4, 0.3) and moved to left hand (33)
    assert np.allclose(flipped[0, 33], [0.4, 0.3, 0.0], atol=1e-5)
    # Former left hand (0.2, 0.1) mirrored in x -> (-0.2, 0.1) and moved to right hand (54)
    assert np.allclose(flipped[0, 54], [-0.2, 0.1, 0.0], atol=1e-5)


def test_augment_sample_shapes():
    lm = np.random.randn(30, 450).astype(np.float32)
    cr = np.random.rand(30, 224, 224, 3).astype(np.float32)
    aug_lm, aug_cr = augment_sample(lm, cr)
    assert aug_lm is not None and aug_lm.shape == (30, 450)
    assert aug_cr is not None and aug_cr.shape == (30, 224, 224, 3)


def test_compute_velocity_shape():
    coords = np.ones((30, 225), dtype=np.float32)
    vel = compute_velocity(coords)
    assert vel.shape == (30, 450)
    assert np.allclose(vel[:, 225:], 0.0)
