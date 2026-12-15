"""
FastAPI Real-Time Sign Language Recognition Backend Server.
Provides:
    1. WebSocket endpoint (/ws/predict) for low-latency live streaming.
    2. REST endpoints for single-shot predictions, vocabulary, audio, and reset.
    3. Seamless TFLite / ONNX Runtime / Keras model execution.
"""

from __future__ import annotations

import base64
import io
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from src.utils.config import load_config
from src.utils.logger import get_logger
from src.inference.pipeline import RealTimePipeline
from src.inference.basic_sign_recognizer import recognize_basic_sign
from api.inference import ModelRunner, load_class_names
from api.schemas import (
    LandmarkFrameRequest,
    PredictionResponse,
    SpeakRequest,
    VocabularyResponse,
)

logger = get_logger("fastapi_server")

# ================================================================== #
#  FastAPI Application Setup                                         #
# ================================================================== #

app = FastAPI(
    title="Sign Language to Text and Speech API",
    description="Real-time multimodal sign language recognition with T5 NLP and asynchronous TTS.",
    version="1.0.0",
)

# Enable CORS for React frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global pipeline instance
cfg = load_config()
class_names = load_class_names(cfg)
runner = ModelRunner(cfg)
pipeline = RealTimePipeline(
    model=runner,
    class_names=class_names,
    cfg=cfg,
    enable_tts=True,
)
# When using the 250-class Kaggle ASL model, index 0 is 'TV' (not 'IDLE'),
# so disable index-0 idle suppression and raise confidence threshold to reduce false positives.
if len(class_names) == 250 and class_names[0] != "IDLE":
    pipeline.prediction_buffer.idle_class_index = -1
    pipeline.prediction_buffer.confidence_threshold = 0.70

logger.info(
    "Pipeline initialized: engine=%s, classes=%d, window=%d",
    runner.engine_type, len(class_names), cfg.data.window_size,
)


# ================================================================== #
#  REST Endpoints                                                    #
# ================================================================== #

@app.get("/")
def root():
    """Healthcheck and runtime status."""
    return {
        "status": "online",
        "service": "Real-Time Sign Language to Text & Speech",
        "engine": runner.engine_type,
        "vocabulary_size": len(class_names),
        "target_latency": "< 300ms",
        "window_size": cfg.data.window_size,
        "tts_engine": cfg.tts.engine,
        "default_lang": cfg.tts.gtts_lang,
    }


@app.get("/api/vocabulary", response_model=VocabularyResponse)
def get_vocabulary():
    """Retrieve the active sign language gloss vocabulary."""
    return VocabularyResponse(
        num_classes=len(class_names),
        classes=class_names,
    )


@app.post("/api/predict", response_model=PredictionResponse)
def predict_frame(payload: LandmarkFrameRequest):
    """Single-frame REST prediction endpoint."""
    t0 = time.perf_counter()
    lm_vec = np.array(payload.landmarks, dtype=np.float32)

    crop_img = None
    if payload.crop_base64:
        try:
            from PIL import Image
            img_data = base64.b64decode(payload.crop_base64)
            img = Image.open(io.BytesIO(img_data)).convert("RGB").resize((224, 224))
            crop_img = np.array(img, dtype=np.float32) / 255.0
        except Exception as e:
            logger.debug("Failed to decode crop_base64: %s", e)

    status = pipeline.process_frame(landmark_vec=lm_vec, crop_img=crop_img)
    latency_ms = (time.perf_counter() - t0) * 1000.0

    return PredictionResponse(
        window_ready=status["window_ready"],
        raw_gloss=status["raw_gloss"],
        raw_confidence=status["raw_confidence"],
        majority_gloss=status["majority_gloss"],
        majority_confidence=status["majority_confidence"],
        vote_ratio=status["vote_ratio"],
        is_valid=status["is_valid"],
        is_idle=status["is_idle"],
        new_gloss_added=status["new_gloss_added"],
        accumulated_glosses=status["accumulated_glosses"],
        formed_sentence=status["formed_sentence"],
        is_speaking=status["is_speaking"],
        latency_ms=round(latency_ms, 2),
    )


@app.post("/api/speak")
def trigger_speech(payload: SpeakRequest):
    """Trigger speech synthesis asynchronously."""
    text_to_speak = payload.text or pipeline.current_sentence or pipeline.word_buffer.get_text()
    if not text_to_speak:
        raise HTTPException(status_code=400, detail="No sentence or words available to vocalize.")

    success = pipeline.speak(text=text_to_speak, lang=payload.lang)
    return {
        "success": success,
        "text": text_to_speak,
        "lang": payload.lang,
        "engine": cfg.tts.engine,
    }


@app.post("/api/reset")
def reset_pipeline():
    """Reset the temporal window and accumulated word sequence."""
    pipeline.reset()
    return {"status": "cleared", "accumulated_glosses": [], "formed_sentence": ""}


class WindowRequest(BaseModel):
    """Complete 30-frame window payload for isolated sign capture."""
    frames: List[List[float]]
    mode: str = "basic"


@app.post("/api/predict_window")
def predict_window(payload: WindowRequest):
    """Run single-shot isolated sign prediction on a captured 30-frame clip."""
    t0 = time.perf_counter()
    arr = np.array(payload.frames, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] == 0:
        raise HTTPException(status_code=400, detail="Expected non-empty 2D frames array.")

    if payload.mode == "basic" and arr.shape[1] == 543 * 3:
        votes = {}
        confs = {}
        for f_idx in range(arr.shape[0]):
            g, c = recognize_basic_sign(arr[f_idx].reshape(543, 3))
            if g != "IDLE":
                votes[g] = votes.get(g, 0) + 1
                confs[g] = confs.get(g, 0.0) + c
        if votes:
            ranked = sorted(votes.items(), key=lambda kv: kv[1], reverse=True)[:3]
            top3 = [
                {"gloss": g, "confidence": round(confs[g] / cnt, 3)}
                for g, cnt in ranked
            ]
        else:
            top3 = [{"gloss": "IDLE", "confidence": 0.0}]
    else:
        # Resample to cfg.data.window_size (30) frames
        target_len = cfg.data.window_size
        if arr.shape[0] != target_len:
            idx = np.linspace(0, arr.shape[0] - 1, target_len).astype(int)
            arr = arr[idx]

        probs = np.squeeze(runner(np.expand_dims(arr, axis=0)))
        top_indices = np.argsort(-probs)[:3]
        top3 = [
            {
                "gloss": class_names[int(i)] if int(i) < len(class_names) else f"GLOSS_{i}",
                "confidence": round(float(probs[int(i)]), 3),
            }
            for i in top_indices
        ]

    best_gloss = top3[0]["gloss"]
    best_conf = top3[0]["confidence"]

    # Append to word buffer if not IDLE and not consecutive duplicate
    if best_gloss != "IDLE":
        if not pipeline.word_buffer.words or pipeline.word_buffer.words[-1] != best_gloss:
            pipeline.word_buffer.words.append(best_gloss)
            pipeline.current_sentence = pipeline.translator.translate(pipeline.word_buffer.get_glosses())

    latency_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "gloss": best_gloss,
        "confidence": best_conf,
        "top3": top3,
        "accumulated_glosses": pipeline.word_buffer.get_glosses(),
        "formed_sentence": pipeline.current_sentence,
        "latency_ms": round(latency_ms, 1),
    }


# ================================================================== #
#  WebSocket Streaming Endpoint (/ws/predict)                        #
# ================================================================== #

@app.websocket("/ws/predict")
@app.websocket("/ws")
async def websocket_predict_endpoint(websocket: WebSocket):
    """High-throughput WebSocket endpoint for streaming webcam frames
    and landmarks in real time.
    """
    await websocket.accept()
    logger.info("WebSocket client connected.")

    try:
        while True:
            # 1. Receive JSON message from client
            raw_msg = await websocket.receive_text()
            t0 = time.perf_counter()

            try:
                data = json.loads(raw_msg)
            except json.JSONDecodeError:
                await websocket.send_json({"error": "invalid_json"})
                continue

            # Check for control commands
            action = data.get("action")
            if action == "reset":
                pipeline.reset()
                await websocket.send_json({"status": "cleared", "formed_sentence": ""})
                continue
            elif action == "speak":
                lang = data.get("lang", cfg.tts.gtts_lang)
                text = data.get("text")
                pipeline.speak(text=text, lang=lang)
                continue

            # Extract landmarks
            landmarks_raw = data.get("landmarks")
            if landmarks_raw is None or len(landmarks_raw) == 0:
                await websocket.send_json({"error": "missing_landmarks"})
                continue

            lm_vec = np.array(landmarks_raw, dtype=np.float32)
            rec_mode = data.get("mode", "basic")

            # Fast Basic Chart Sign Recognizer (for I LOVE YOU, HELLO, YES, NO, etc.)
            if rec_mode == "basic" and lm_vec.size == 543 * 3:
                gloss, conf = recognize_basic_sign(lm_vec.reshape(543, 3))
                idx = 0 if gloss == "IDLE" else (abs(hash(gloss)) % 1000 + 1)
                pipeline.prediction_buffer.add(idx, conf, gloss)
                vote_res = pipeline.prediction_buffer.get_majority_vote()
                new_word = pipeline.word_buffer.update(vote_res)
                if new_word:
                    pipeline.prediction_buffer.clear()
                    pipeline.current_sentence = pipeline.translator.translate(pipeline.word_buffer.get_glosses())
                    if pipeline.auto_speak and pipeline.tts:
                        pipeline.tts.speak(new_word)
                latency_ms = (time.perf_counter() - t0) * 1000.0
                await websocket.send_json({
                    "window_ready": True,
                    "raw_gloss": gloss,
                    "raw_confidence": round(conf, 3),
                    "majority_gloss": vote_res["class_name"] or "IDLE",
                    "majority_confidence": round(vote_res["confidence"], 3),
                    "vote_ratio": round(vote_res["vote_ratio"], 2),
                    "is_valid": vote_res["is_valid"],
                    "is_idle": vote_res["is_idle"],
                    "new_gloss_added": new_word,
                    "accumulated_glosses": pipeline.word_buffer.get_glosses(),
                    "formed_sentence": pipeline.current_sentence,
                    "is_speaking": pipeline.tts.is_speaking() if pipeline.tts else False,
                    "latency_ms": round(latency_ms, 1),
                })
                continue

            # Optional crop decoding
            crop_img = None
            crop_b64 = data.get("crop_base64")
            if crop_b64:
                try:
                    from PIL import Image
                    img_data = base64.b64decode(crop_b64)
                    img = Image.open(io.BytesIO(img_data)).convert("RGB").resize((224, 224))
                    crop_img = np.array(img, dtype=np.float32) / 255.0
                except Exception:
                    pass

            # 2. Process frame through real-time pipeline
            status = pipeline.process_frame(landmark_vec=lm_vec, crop_img=crop_img)
            latency_ms = (time.perf_counter() - t0) * 1000.0

            # 3. Stream back prediction response
            resp = {
                "window_ready": status["window_ready"],
                "raw_gloss": status["raw_gloss"],
                "raw_confidence": round(status["raw_confidence"], 3),
                "majority_gloss": status["majority_gloss"],
                "majority_confidence": round(status["majority_confidence"], 3),
                "vote_ratio": round(status["vote_ratio"], 2),
                "is_valid": status["is_valid"],
                "is_idle": status["is_idle"],
                "new_gloss_added": status["new_gloss_added"],
                "accumulated_glosses": status["accumulated_glosses"],
                "formed_sentence": status["formed_sentence"],
                "is_speaking": status["is_speaking"],
                "latency_ms": round(latency_ms, 1),
            }

            await websocket.send_json(resp)

    except WebSocketDisconnect:
        logger.info("WebSocket client disconnected.")
    except Exception as e:
        logger.error("WebSocket server exception: %s", e)
