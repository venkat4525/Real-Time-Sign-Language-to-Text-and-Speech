"""
src/inference
=============
Real-time sliding window inference, post-processing, NLP gloss-to-sentence,
and asynchronous text-to-speech pipelines.
"""

from src.inference.pipeline import RealTimePipeline, SlidingWindowBuffer

__all__ = ["RealTimePipeline", "SlidingWindowBuffer"]
