"""
Tests for Phase 4: Real-time Sliding Window, Post-Processing, NLP, and Async TTS.
"""

import os
import sys
import time
import numpy as np

# Ensure project root is on sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.postprocessing.prediction_buffer import PredictionBuffer, WordBuffer
from src.postprocessing.gloss_to_sentence import RuleBasedGlossTranslator, get_gloss_translator
from src.tts.tts_engine import AsyncTTSEngine
from src.inference.pipeline import SlidingWindowBuffer, RealTimePipeline


def test_sliding_window_buffer():
    print("Testing SlidingWindowBuffer...", end=" ")
    buf = SlidingWindowBuffer(window_size=30, stride=1)
    assert not buf.is_ready()

    for i in range(29):
        ready = buf.add(landmark_vec=np.zeros((450,)))
        assert not ready

    ready = buf.add(landmark_vec=np.zeros((450,)))
    assert ready
    assert buf.is_ready()

    win = buf.get_landmarks_window()
    assert win.shape == (1, 30, 450)
    print("PASSED")


def test_prediction_buffer_and_idle():
    print("Testing PredictionBuffer & Idle rejection...", end=" ")
    pb = PredictionBuffer(buffer_size=5, confidence_threshold=0.6, idle_class_index=0)

    # 1. Add low confidence predictions
    for _ in range(5):
        pb.add(class_idx=5, confidence=0.4, class_name="STORE")
    res = pb.get_majority_vote()
    assert not res["is_valid"]
    assert res["reason"] == "low_confidence"

    # 2. Add high confidence idle
    pb.clear()
    for _ in range(5):
        pb.add(class_idx=0, confidence=0.95, class_name="IDLE")
    res = pb.get_majority_vote()
    assert not res["is_valid"]
    assert res["is_idle"]
    assert res["reason"] == "idle_state"

    # 3. Add valid sign
    pb.clear()
    for _ in range(4):
        pb.add(class_idx=2, confidence=0.85, class_name="HELLO")
    pb.add(class_idx=3, confidence=0.5, class_name="OTHER")
    res = pb.get_majority_vote()
    assert res["is_valid"]
    assert res["class_name"] == "HELLO"
    print("PASSED")


def test_word_buffer_stability_and_dedup():
    print("Testing WordBuffer stability & deduplication...", end=" ")
    wb = WordBuffer(stability_count=3, dedup_window=2)

    valid_vote = {"is_valid": True, "class_name": "HELLO"}
    # Hits 1 & 2: not stable yet
    assert wb.update(valid_vote) is None
    assert wb.update(valid_vote) is None
    # Hit 3: stable!
    assert wb.update(valid_vote) == "HELLO"
    assert wb.get_glosses() == ["HELLO"]

    # Immediate next hit should be deduplicated
    for _ in range(3):
        assert wb.update(valid_vote) is None
    assert wb.get_glosses() == ["HELLO"]

    # Add different sign
    valid_vote2 = {"is_valid": True, "class_name": "FRIEND"}
    assert wb.update(valid_vote2) is None
    assert wb.update(valid_vote2) is None
    assert wb.update(valid_vote2) == "FRIEND"
    assert wb.get_glosses() == ["HELLO", "FRIEND"]
    print("PASSED")


def test_gloss_to_sentence():
    print("Testing GlossToSentenceTranslator...", end=" ")
    trans = get_gloss_translator(method="rule_based")

    assert trans.translate(["HELLO"]) == "Hello!"
    assert trans.translate(["HELLO", "HOW", "YOU"]) == "Hello, how are you?"
    assert trans.translate(["ME", "STORE", "GO"]) == "I am going to the store."
    assert trans.translate(["THANK", "YOU"]) == "Thank you."
    print("PASSED")


def test_async_tts():
    print("Testing AsyncTTSEngine (non-blocking)...", end=" ")
    engine = AsyncTTSEngine()
    # Enqueue a message, verify it does not block execution
    t0 = time.time()
    success = engine.speak("Testing sign language speech synthesis", block=False)
    elapsed = time.time() - t0
    assert success
    assert elapsed < 0.1  # Must return immediately without blocking!
    engine.stop()
    print("PASSED")


def test_real_time_pipeline_integration():
    print("Testing Full RealTimePipeline...", end=" ")

    # Mock model that predicts class 1 ("THANK") with 90% confidence
    def mock_model(x):
        probs = np.zeros((1, 5))
        probs[0, 1] = 0.90
        return probs

    class_names = ["IDLE", "THANK", "YOU", "STORE", "GO"]
    pipeline = RealTimePipeline(
        model=mock_model,
        class_names=class_names,
        enable_tts=False,
    )

    # Feed 45 frames (stride=2 -> 8 inferences after window=30 fills)
    new_glosses = []
    for f in range(45):
        status = pipeline.process_frame(landmark_vec=np.random.randn(450).astype(np.float32))
        if status["new_gloss_added"]:
            new_glosses.append(status["new_gloss_added"])

    assert "THANK" in new_glosses
    assert pipeline.word_buffer.get_glosses() == ["THANK"]
    print("PASSED")


if __name__ == "__main__":
    print("=" * 60)
    print("RUNNING PHASE 4 VALIDATION SUITE")
    print("=" * 60)
    test_sliding_window_buffer()
    test_prediction_buffer_and_idle()
    test_word_buffer_stability_and_dedup()
    test_gloss_to_sentence()
    test_async_tts()
    test_real_time_pipeline_integration()
    print("=" * 60)
    print("ALL PHASE 4 TESTS COMPLETED SUCCESSFULLY!")
    print("=" * 60)
