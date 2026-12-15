"""
src/tts/tts_engine.py
=====================
Asynchronous, non-blocking Text-to-Speech (TTS) engine.

Supports:
    1. pyttsx3  — ultra-low latency offline speech (English).
    2. gTTS     — online regional multilingual speech (Tamil 'ta', Hindi 'hi', English 'en').

Runs speech synthesis on an asynchronous background queue worker so audio
generation and playback never block the real-time webcam inference loop.
"""

from __future__ import annotations

import os
import queue
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Optional, Callable

from src.utils.config import load_config
from src.utils.logger import get_logger

logger = get_logger("tts_engine")

# Safe optional imports with type: ignore to prevent IDE/Pylance unresolved import warnings
try:
    from gtts import gTTS  # type: ignore
    HAS_GTTS = True
except (ImportError, ModuleNotFoundError):
    gTTS = None  # type: ignore
    HAS_GTTS = False

try:
    import pyttsx3  # type: ignore
    HAS_PYTTSX3 = True
except (ImportError, ModuleNotFoundError):
    pyttsx3 = None  # type: ignore
    HAS_PYTTSX3 = False


class AsyncTTSEngine:
    """Non-blocking background TTS engine.

    Parameters
    ----------
    engine_type : str ('pyttsx3' | 'gtts')
    rate : int (speech rate for pyttsx3, default: 150)
    lang : str (default language, 'en', 'ta', 'hi')
    """

    def __init__(
        self,
        engine_type: Optional[str] = None,
        rate: Optional[int] = None,
        lang: Optional[str] = None,
        cfg=None,
    ):
        cfg = cfg or load_config()
        tts_cfg = getattr(cfg, "tts", None)

        self.engine_type = (engine_type or (tts_cfg.engine if tts_cfg else "pyttsx3")).lower()
        self.rate = rate or (tts_cfg.pyttsx3_rate if tts_cfg else 150)
        self.lang = lang or (tts_cfg.gtts_lang if tts_cfg else "en")

        self.queue: queue.Queue = queue.Queue(maxsize=10)
        self._running = True
        self._is_speaking = False
        self._lock = threading.Lock()

        # Initialize background worker
        self._worker_thread = threading.Thread(
            target=self._worker_loop,
            name="AsyncTTSWorker",
            daemon=True,
        )
        self._worker_thread.start()
        logger.info(
            "AsyncTTSEngine initialized (engine=%s, default_lang=%s, rate=%d)",
            self.engine_type, self.lang, self.rate,
        )

    # -------------------------------------------------------------- #
    #  Public API                                                    #
    # -------------------------------------------------------------- #

    def speak(
        self,
        text: str,
        lang: Optional[str] = None,
        block: bool = False,
    ) -> bool:
        """Enqueue speech generation for non-blocking playback.

        Parameters
        ----------
        text : str
            The sentence or word to vocalize.
        lang : str, optional
            Language code (e.g. 'en', 'ta', 'hi').
        block : bool
            If True, blocks until this specific speech item finishes.

        Returns
        -------
        bool
            True if successfully enqueued or played, False if rejected/full.
        """
        text = text.strip()
        if not text:
            return False

        target_lang = lang or self.lang

        if block:
            self._synthesize_and_play(text, target_lang)
            return True

        try:
            # Drop old items if queue is backing up to avoid out-of-sync playback
            if self.queue.full():
                try:
                    self.queue.get_nowait()
                except queue.Empty:
                    pass
            self.queue.put_nowait((text, target_lang))
            return True
        except queue.Full:
            logger.warning("TTS Queue full, dropping speech: '%s'", text)
            return False

    def is_speaking(self) -> bool:
        """Return True if audio playback is currently in progress."""
        with self._lock:
            return self._is_speaking

    def set_language(self, lang: str) -> None:
        """Set default language code ('en', 'ta', 'hi')."""
        self.lang = lang.strip().lower()
        logger.info("TTS Language set to: %s", self.lang)

    def stop(self) -> None:
        """Stop background worker thread."""
        self._running = False
        with self._lock:
            # Clear remaining queue
            while not self.queue.empty():
                try:
                    self.queue.get_nowait()
                except queue.Empty:
                    break

    # -------------------------------------------------------------- #
    #  Worker Loop & Synthesis Handlers                              #
    # -------------------------------------------------------------- #

    def _worker_loop(self) -> None:
        """Background thread pulling and speaking messages."""
        while self._running:
            try:
                item = self.queue.get(timeout=0.2)
                if item is None:
                    continue
                text, lang = item
                with self._lock:
                    self._is_speaking = True

                self._synthesize_and_play(text, lang)

                with self._lock:
                    self._is_speaking = False
                self.queue.task_done()
            except queue.Empty:
                continue
            except Exception as e:
                logger.error("TTS worker loop exception: %s", e)
                with self._lock:
                    self._is_speaking = False

    def _synthesize_and_play(self, text: str, lang: str) -> None:
        """Direct synthesis handler dispatching to pyttsx3 or gTTS."""
        logger.info("Vocalizing [%s]: '%s'", lang, text)

        # 1. Use gTTS for regional languages (ta, hi) or when configured
        if self.engine_type == "gtts" or lang in ("ta", "hi"):
            success = self._play_gtts(text, lang)
            if success:
                return

        # 2. Try pyttsx3 for offline English
        success = self._play_pyttsx3(text)
        if success:
            return

        # 3. Fallback OS sound / log
        self._fallback_beep_or_log(text)

    def _play_pyttsx3(self, text: str) -> bool:
        """Synthesize via pyttsx3."""
        if not HAS_PYTTSX3 or pyttsx3 is None:
            logger.debug("pyttsx3 not installed. Install with: pip install pyttsx3")
            return False

        try:
            # Initialize fresh per speech event to avoid COM threading deadlocks on Windows
            engine = pyttsx3.init()
            engine.setProperty("rate", self.rate)
            engine.say(text)
            engine.runAndWait()
            engine.stop()
            return True
        except Exception as e:
            logger.warning("pyttsx3 speech error: %s", e)
            return False

    def _play_gtts(self, text: str, lang: str) -> bool:
        """Synthesize via Google Text-to-Speech (gTTS)."""
        if not HAS_GTTS or gTTS is None:
            logger.debug("gTTS not installed. Install with: pip install gTTS")
            return False

        temp_file = None
        try:
            tts = gTTS(text=text, lang=lang, slow=False)

            with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
                temp_file = f.name
                tts.save(temp_file)

            # Play audio file on Windows / Linux
            self._play_audio_file(temp_file)
            return True
        except Exception as e:
            logger.warning("gTTS speech error: %s", e)
            return False
        finally:
            if temp_file and os.path.exists(temp_file):
                try:
                    os.remove(temp_file)
                except Exception:
                    pass

    def _play_audio_file(self, file_path: str) -> None:
        """Platform-independent non-interactive audio playback."""
        try:
            if sys.platform == "win32":
                # PowerShell Media.SoundPlayer or playsound
                import winsound
                # Windows native media player call
                cmd = f'powershell -c "(New-Object Media.SoundPlayer \'{file_path}\').PlaySync()"'
                os.system(cmd)
            elif sys.platform == "darwin":
                os.system(f"afplay '{file_path}'")
            else:
                os.system(f"mpg123 -q '{file_path}' || ffplay -nodisp -autoexit '{file_path}'")
        except Exception as e:
            logger.debug("Audio file player error: %s", e)

    def _fallback_beep_or_log(self, text: str) -> None:
        """Fallback when audio engines are unavailable."""
        logger.info("[AUDIO SIMULATION] Spoken: '%s'", text)
        if sys.platform == "win32":
            try:
                import winsound
                winsound.MessageBeep(winsound.MB_ICONASTERISK)
            except Exception:
                pass
