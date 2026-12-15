"""
src/postprocessing/prediction_buffer.py
=======================================
Temporal smoothing, confidence gating, idle-class rejection,
and stable word accumulation for sign-language recognition.
"""

from __future__ import annotations

import collections
import time
from typing import List, Optional, Tuple, Dict, Any

from src.utils.config import load_config
from src.utils.logger import get_logger

logger = get_logger("prediction_buffer")


class PredictionBuffer:
    """Sliding window buffer over the last N frame predictions.
    Computes majority voting, verifies confidence threshold, and
    rejects the idle/neutral resting state.

    Parameters
    ----------
    buffer_size : int
        Number of consecutive predictions to retain (default: 10).
    confidence_threshold : float
        Minimum confidence required to accept a prediction (default: 0.6).
    idle_class_index : int
        Index denoting the idle / no-sign resting class (default: 0).
    idle_class_names : list of str, optional
        Class names to treat as idle (e.g. ['idle', 'no_sign', 'neutral']).
    """

    def __init__(
        self,
        buffer_size: Optional[int] = None,
        confidence_threshold: Optional[float] = None,
        idle_class_index: Optional[int] = None,
        idle_class_names: Optional[List[str]] = None,
        cfg=None,
    ):
        cfg = cfg or load_config()
        pp = getattr(cfg, "postprocessing", None)

        self.buffer_size = buffer_size or (pp.buffer_size if pp else 10)
        self.confidence_threshold = (
            confidence_threshold if confidence_threshold is not None
            else (pp.confidence_threshold if pp else 0.6)
        )
        self.idle_class_index = (
            idle_class_index if idle_class_index is not None
            else (pp.idle_class_index if pp else 0)
        )
        self.idle_class_names = [
            name.lower() for name in (idle_class_names or ["idle", "no_sign", "none", "background", "rest"])
        ]

        # Deque of (class_idx, confidence, class_name)
        self.buffer: collections.deque = collections.deque(maxlen=self.buffer_size)

    def add(
        self,
        class_idx: int,
        confidence: float,
        class_name: Optional[str] = None,
    ) -> None:
        """Add a single-window prediction to the buffer."""
        name = class_name or f"class_{class_idx}"
        self.buffer.append((class_idx, float(confidence), name))

    def get_majority_vote(self) -> Dict[str, Any]:
        """Compute the majority vote across the prediction buffer.

        Returns
        -------
        dict
            {
                "class_idx": int or None,
                "class_name": str or None,
                "confidence": float,
                "vote_ratio": float,
                "is_valid": bool,
                "is_idle": bool,
                "reason": str
            }
        """
        if not self.buffer:
            return {
                "class_idx": None,
                "class_name": None,
                "confidence": 0.0,
                "vote_ratio": 0.0,
                "is_valid": False,
                "is_idle": True,
                "reason": "buffer_empty",
            }

        # Count frequencies of class_idx
        counts: Dict[int, int] = collections.Counter()
        conf_sums: Dict[int, float] = collections.defaultdict(float)
        name_map: Dict[int, str] = {}

        for c_idx, conf, c_name in self.buffer:
            counts[c_idx] += 1
            conf_sums[c_idx] += conf
            name_map[c_idx] = c_name

        # Winning class
        best_class_idx, top_count = counts.most_common(1)[0]
        avg_confidence = conf_sums[best_class_idx] / top_count
        vote_ratio = top_count / len(self.buffer)
        best_name = name_map[best_class_idx]

        # Check idle
        is_idle = (
            best_class_idx == self.idle_class_index or
            best_name.lower() in self.idle_class_names
        )

        if is_idle:
            return {
                "class_idx": best_class_idx,
                "class_name": best_name,
                "confidence": avg_confidence,
                "vote_ratio": vote_ratio,
                "is_valid": False,
                "is_idle": True,
                "reason": "idle_state",
            }

        # Check confidence threshold and vote consensus (>= 70% of buffer)
        if avg_confidence < self.confidence_threshold or (len(self.buffer) >= 3 and vote_ratio < 0.70):
            return {
                "class_idx": best_class_idx,
                "class_name": best_name,
                "confidence": avg_confidence,
                "vote_ratio": vote_ratio,
                "is_valid": False,
                "is_idle": False,
                "reason": "low_confidence",
            }

        # Valid prediction
        return {
            "class_idx": best_class_idx,
            "class_name": best_name,
            "confidence": avg_confidence,
            "vote_ratio": vote_ratio,
            "is_valid": True,
            "is_idle": False,
            "reason": "accepted",
        }

    def clear(self) -> None:
        """Clear the prediction history."""
        self.buffer.clear()


class WordBuffer:
    """Maintains sequence of stable recognized sign glosses.
    Appends a new sign only when it has stabilized across consecutive
    frames and prevents immediate duplicates (deduplication debounce).

    Parameters
    ----------
    stability_count : int
        Number of consecutive matching valid votes required to trigger a sign (default: 3).
    dedup_window : int
        Number of seconds or consecutive items to suppress duplicate glosses (default: 5).
    max_words : int
        Maximum number of words stored before auto-trimming (default: 20).
    """

    def __init__(
        self,
        stability_count: int = 3,
        dedup_window: int = 5,
        max_words: int = 20,
        cooldown_seconds: float = 0.0,
    ):
        self.stability_count = stability_count
        self.dedup_window = dedup_window
        self.max_words = max_words
        self.cooldown_seconds = cooldown_seconds

        self.words: List[str] = []
        self.timestamps: List[float] = []

        # Internal debounce state
        self._current_candidate: Optional[str] = None
        self._consecutive_hits: int = 0
        self._last_added_word: Optional[str] = None
        self._last_added_time: float = 0.0
        self._cooldown_until: float = 0.0

    def update(self, vote_result: Dict[str, Any]) -> Optional[str]:
        """Update buffer with current majority vote. If a sign meets
        stability and deduplication criteria, it is appended and returned.

        Returns
        -------
        str or None
            The newly appended gloss, or None if no sign was registered.
        """
        now = time.time()
        if now < self._cooldown_until:
            return None

        if not vote_result.get("is_valid", False):
            # Reset current candidate if invalid/idle
            self._current_candidate = None
            self._consecutive_hits = 0
            return None

        gloss = vote_result["class_name"].strip().upper()

        # Stability counter
        if gloss == self._current_candidate:
            self._consecutive_hits += 1
        else:
            self._current_candidate = gloss
            self._consecutive_hits = 1

        # Check if stability threshold reached
        if self._consecutive_hits >= self.stability_count:
            # Suppress consecutive identical glosses or rapid repeats within dedup_window
            is_consecutive_repeat = bool(self.words and self.words[-1] == gloss)
            is_duplicate = is_consecutive_repeat or (
                gloss == self._last_added_word and
                (now - self._last_added_time) < self.dedup_window
            )

            if not is_duplicate:
                self.words.append(gloss)
                self.timestamps.append(now)
                self._last_added_word = gloss
                self._last_added_time = now
                self._cooldown_until = now + self.cooldown_seconds

                # Trim if exceeded
                if len(self.words) > self.max_words:
                    self.words.pop(0)
                    self.timestamps.pop(0)

                logger.info("Stabilized sign registered: '%s'", gloss)
                self._consecutive_hits = 0
                self._current_candidate = None
                return gloss

        return None

    def get_glosses(self) -> List[str]:
        """Return list of accumulated gloss strings."""
        return list(self.words)

    def get_text(self) -> str:
        """Return space-separated glosses."""
        return " ".join(self.words)

    def clear(self) -> None:
        """Clear accumulated words and reset debouncers."""
        self.words.clear()
        self.timestamps.clear()
        self._current_candidate = None
        self._consecutive_hits = 0
        self._last_added_word = None
        self._last_added_time = 0.0

    def pop_last(self) -> Optional[str]:
        """Remove and return the most recently appended gloss."""
        if self.words:
            self.timestamps.pop()
            return self.words.pop()
        return None
