"""
Fusion factory: build fusion model from config.

Re-exports the factory function and all fusion classes from the
unified ``architectures`` module::

    from src.models.fusion.factory import build_model
"""

from src.models.architectures import (  # noqa: F401
    FeatureFusionModel,
    CrossAttentionFusionModel,
    build_model,
    compile_model,
    MODEL_REGISTRY,
)
