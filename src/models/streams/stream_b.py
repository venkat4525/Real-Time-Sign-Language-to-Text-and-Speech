"""
Stream B — Spatial appearance model.

This module re-exports :class:`FrameCNNLSTM` from the unified
``architectures`` module so that existing imports still work::

    from src.models.streams.stream_b import FrameCNNLSTM
"""

from src.models.architectures import FrameCNNLSTM  # noqa: F401
