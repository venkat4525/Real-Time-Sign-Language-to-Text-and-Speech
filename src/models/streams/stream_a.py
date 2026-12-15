"""
Stream A — Skeletal motion model.

This module re-exports :class:`LandmarkBiLSTM` from the unified
``architectures`` module so that existing imports still work::

    from src.models.streams.stream_a import LandmarkBiLSTM
"""

from src.models.architectures import LandmarkBiLSTM  # noqa: F401
