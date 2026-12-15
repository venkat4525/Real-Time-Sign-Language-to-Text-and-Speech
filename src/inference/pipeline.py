"""
src/inference/pipeline.py
=========================
Real-time multimodal inference pipeline for Sign Language Recognition.

Integrates:
    1. SlidingWindowBuffer: 30-frame temporal buffer (~1s webcam video)
    2. PredictionBuffer: majority voting, confidence thresholding, idle-class rejection
    3. WordBuffer: stable sign accumulation with debounce deduplication
    4. GlossToSentenceTranslator: rule-based / T5-small grammar normalizer
    5. AsyncTTSEngine: non-blocking audio playback (pyttsx3 & gTTS)
"""

from __future__ import annotations

import collections
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np

from src.utils.config import load_config
from src.utils.logger import get_logger
from src.postprocessing.prediction_buffer import PredictionBuffer, WordBuffer
from src.postprocessing.gloss_to_sentence import get_gloss_translator, RuleBasedGlossTranslator
from src.tts.tts_engine import AsyncTTSEngine

logger = get_logger("inference_pipeline")


# ================================================================== #
#  1. SLIDING WINDOW BUFFER (TEMPORAL ACCUMULATION)                  #
# ================================================================== #

class SlidingWindowBuffer:
    """Maintains a rolling FIFO queue of the last ``window_size`` frames
    (e.g., 30 frames ~ 1 second of 30 FPS video).

    Supports both single-stream (landmarks or crops) and dual-stream inputs.

    Parameters
    ----------
    window_size : int
        Number of frames required for a complete inference window (default: 30).
    stride : int
        Frame stride between consecutive model inferences (default: 1).
    """

    def __init__(self, window_size: int = 30, stride: int = 1):
        self.window_size = window_size
        self.stride = stride

        self.landmark_queue: collections.deque = collections.deque(maxlen=window_size)
        self.crop_queue: collections.deque = collections.deque(maxlen=window_size)
        self._frame_count = 0

    def add(
        self,
        landmark_vec: Optional[np.ndarray] = None,
        crop_img: Optional[np.ndarray] = None,
    ) -> bool:
        """Add a frame's features to the temporal buffer.

        Parameters
        ----------
        landmark_vec : np.ndarray, optional
            Extracted normalized 3D landmarks + velocity, shape (450,).
        crop_img : np.ndarray, optional
            Preprocessed upper-body / hand crop, shape (224, 224, 3).

        Returns
        -------
        bool
            True if the buffer contains ``window_size`` frames and the current
            frame satisfies the stride requirement.
        """
        if landmark_vec is not None:
            self.landmark_queue.append(landmark_vec)
        if crop_img is not None:
            self.crop_queue.append(crop_img)

        self._frame_count += 1

        is_full = (
            (landmark_vec is None or len(self.landmark_queue) == self.window_size) and
            (crop_img is None or len(self.crop_queue) == self.window_size)
        )
        should_infer = is_full and (self._frame_count % self.stride == 0)
        return should_infer

    def get_landmarks_window(self) -> Optional[np.ndarray]:
        """Return stacked landmarks window with batch dimension: (1, 30, D)."""
        if len(self.landmark_queue) < self.window_size:
            return None
        arr = np.array(self.landmark_queue, dtype=np.float32)
        return np.expand_dims(arr, axis=0)

    def get_crops_window(self) -> Optional[np.ndarray]:
        """Return stacked crops window with batch dimension: (1, 30, 224, 224, 3)."""
        if len(self.crop_queue) < self.window_size:
            return None
        arr = np.array(self.crop_queue, dtype=np.float32)
        return np.expand_dims(arr, axis=0)

    def is_ready(self) -> bool:
        """Check if buffer has accumulated enough frames."""
        lm_ready = len(self.landmark_queue) == self.window_size if self.landmark_queue else True
        cr_ready = len(self.crop_queue) == self.window_size if self.crop_queue else True
        return lm_ready and cr_ready and (len(self.landmark_queue) > 0 or len(self.crop_queue) > 0)

    def clear(self) -> None:
        """Flush the temporal window."""
        self.landmark_queue.clear()
        self.crop_queue.clear()
        self._frame_count = 0


# ================================================================== #
#  2. REAL-TIME MULTIMODAL INFERENCE PIPELINE                        #
# ================================================================== #

class RealTimePipeline:
    """Master end-to-end pipeline connecting model inference, temporal
    smoothing, word stability gating, NLP grammar formation, and asynchronous
    voice output.

    Parameters
    ----------
    model : callable or tf.keras.Model, optional
        Inference model or function taking window input and returning (1, C) probabilities.
    class_names : list of str, optional
        Vocabulary gloss labels.
    cfg : SimpleNamespace, optional
        Loaded project configuration.
    enable_tts : bool
        Whether to enable speech synthesis.
    """

    def __init__(
        self,
        model: Optional[Any] = None,
        class_names: Optional[List[str]] = None,
        cfg=None,
        enable_tts: bool = True,
    ):
        self.cfg = cfg or load_config()
        self.model = model
        self.class_names = class_names or [f"GLOSS_{i}" for i in range(self.cfg.data.num_classes)]
        self.num_classes = len(self.class_names)

        # 1. Temporal sliding window
        window_size = getattr(self.cfg.data, "window_size", 30)
        self.window_buffer = SlidingWindowBuffer(window_size=window_size, stride=2)

        # 2. Prediction voting & debouncing
        self.prediction_buffer = PredictionBuffer(cfg=self.cfg)
        self.word_buffer = WordBuffer(
            stability_count=6,
            dedup_window=getattr(self.cfg.postprocessing, "dedup_window", 4),
            max_words=20,
            cooldown_seconds=2.5,
        )

        # 3. NLP sentence translator
        self.translator = get_gloss_translator(cfg=self.cfg)

        # 4. Asynchronous Text-to-Speech
        self.enable_tts = enable_tts
        self.tts = AsyncTTSEngine(cfg=self.cfg) if enable_tts else None

        # State tracking
        self.current_sentence: str = ""
        self.last_prediction: Dict[str, Any] = {}
        self.auto_speak: bool = False

    # -------------------------------------------------------------- #
    #  Inference Processing Loop                                     #
    # -------------------------------------------------------------- #

    def process_frame(
        self,
        landmark_vec: Optional[np.ndarray] = None,
        crop_img: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """Process a single incoming frame through the entire pipeline.

        Parameters
        ----------
        landmark_vec : np.ndarray, optional
            Extracted landmarks vector (450,).
        crop_img : np.ndarray, optional
            Cropped image (224, 224, 3).

        Returns
        -------
        dict
            Comprehensive state dictionary for UI display and audio triggers.
        """
        ready = self.window_buffer.add(landmark_vec, crop_img)

        # Default frame state
        status: Dict[str, Any] = {
            "window_ready": self.window_buffer.is_ready(),
            "raw_class_idx": None,
            "raw_confidence": 0.0,
            "raw_gloss": None,
            "majority_class_idx": None,
            "majority_gloss": None,
            "majority_confidence": 0.0,
            "vote_ratio": 0.0,
            "is_valid": False,
            "is_idle": True,
            "reason": "accumulating_frames",
            "new_gloss_added": None,
            "accumulated_glosses": self.word_buffer.get_glosses(),
            "formed_sentence": self.current_sentence,
            "is_speaking": self.tts.is_speaking() if self.tts else False,
        }

        if not ready or self.model is None:
            return status

        # 1. Prepare model input
        X_lm = self.window_buffer.get_landmarks_window()
        X_cr = self.window_buffer.get_crops_window()

        model_input = self._format_model_input(X_lm, X_cr)

        # 2. Model inference
        try:
            if callable(self.model):
                probs = self.model(model_input)
            elif hasattr(self.model, "predict"):
                probs = self.model.predict(model_input, verbose=0)
            else:
                probs = np.zeros((1, self.num_classes))

            # Squeeze batch dimension
            if isinstance(probs, list):
                probs = probs[0]
            probs = np.squeeze(probs)

            raw_idx = int(np.argmax(probs))
            raw_conf = float(probs[raw_idx])
            raw_name = self._get_class_name(raw_idx)

            status["raw_class_idx"] = raw_idx
            status["raw_confidence"] = raw_conf
            status["raw_gloss"] = raw_name

            # 3. Add to prediction buffer for majority voting
            self.prediction_buffer.add(raw_idx, raw_conf, raw_name)
            vote_result = self.prediction_buffer.get_majority_vote()

            status.update({
                "majority_class_idx": vote_result["class_idx"],
                "majority_gloss": vote_result["class_name"],
                "majority_confidence": vote_result["confidence"],
                "vote_ratio": vote_result["vote_ratio"],
                "is_valid": vote_result["is_valid"],
                "is_idle": vote_result["is_idle"],
                "reason": vote_result["reason"],
            })

            # 4. Word stability accumulation
            new_word = self.word_buffer.update(vote_result)
            status["new_gloss_added"] = new_word
            status["accumulated_glosses"] = self.word_buffer.get_glosses()

            # 5. Update sentence translation if new word registered
            if new_word:
                self.prediction_buffer.clear()  # clear stale votes after registering a sign
                self.current_sentence = self.translator.translate(self.word_buffer.get_glosses())
                status["formed_sentence"] = self.current_sentence

                if self.auto_speak and self.tts:
                    self.tts.speak(new_word)

        except Exception as e:
            logger.error("Error during real-time inference: %s", e)
            status["reason"] = f"inference_error: {e}"

        self.last_prediction = status
        return status

    # -------------------------------------------------------------- #
    #  Sentence Formation & Voice Output                             #
    # -------------------------------------------------------------- #

    def form_sentence(self) -> str:
        """Trigger gloss-to-sentence translation on current words."""
        glosses = self.word_buffer.get_glosses()
        self.current_sentence = self.translator.translate(glosses)
        return self.current_sentence

    def speak(
        self,
        text: Optional[str] = None,
        lang: Optional[str] = None,
        block: bool = False,
    ) -> bool:
        """Vocalize the formed sentence or specified text asynchronously."""
        if not self.tts:
            logger.warning("TTS is disabled on this pipeline instance.")
            return False

        to_speak = text or self.current_sentence or self.word_buffer.get_text()
        if not to_speak:
            return False

        return self.tts.speak(to_speak, lang=lang, block=block)

    def set_auto_speak(self, enabled: bool) -> None:
        """Toggle auto-speaking individual signs as they stabilize."""
        self.auto_speak = enabled
        logger.info("Auto-speak set to: %s", enabled)

    def clear(self) -> None:
        """Clear the accumulated words and sentence."""
        self.word_buffer.clear()
        self.current_sentence = ""

    def reset(self) -> None:
        """Complete reset of all sliding windows, predictions, and buffers."""
        self.window_buffer.clear()
        self.prediction_buffer.clear()
        self.word_buffer.clear()
        self.current_sentence = ""

    # -------------------------------------------------------------- #
    #  Internal Helpers                                              #
    # -------------------------------------------------------------- #

    def _format_model_input(
        self,
        X_lm: Optional[np.ndarray],
        X_cr: Optional[np.ndarray],
    ) -> Any:
        """Format inputs according to model expectation (single vs dual stream)."""
        if X_lm is not None and X_cr is not None:
            # Check if model takes a list of two inputs
            if hasattr(self.model, "inputs") and len(self.model.inputs) == 2:
                return [X_lm, X_cr]
            elif X_lm is not None:
                return X_lm
            else:
                return X_cr
        elif X_lm is not None:
            return X_lm
        else:
            return X_cr

    def _get_class_name(self, class_idx: int) -> str:
        """Map class index to human-readable gloss name."""
        if 0 <= class_idx < len(self.class_names):
            return self.class_names[class_idx]
        return f"GLOSS_{class_idx}"
