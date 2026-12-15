"""
Integration test for the full real-time inference, NLP, and TTS pipeline.
"""

from tests.test_phase4_pipeline import (
    test_sliding_window_buffer,
    test_prediction_buffer_and_idle,
    test_word_buffer_stability_and_dedup,
    test_gloss_to_sentence,
    test_async_tts,
    test_real_time_pipeline_integration,
)


def test_full_pipeline_suite():
    test_sliding_window_buffer()
    test_prediction_buffer_and_idle()
    test_word_buffer_stability_and_dedup()
    test_gloss_to_sentence()
    test_async_tts()
    test_real_time_pipeline_integration()
