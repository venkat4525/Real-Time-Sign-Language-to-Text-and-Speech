"""
src/inference/model_loader.py / api/inference.py
================================================
Unified model loader supporting:
    1. ONNX Runtime (fastest CPU inference, < 30ms latency)
    2. TensorFlow Lite (quantized edge execution)
    3. Native Keras 3 model checkpoint (.keras / .h5)
    4. Mock/calibration fallback for development & UI testing
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np

from src.utils.config import load_config
from src.utils.logger import get_logger
from src.models.architectures import build_model, MODEL_REGISTRY

logger = get_logger("model_loader")

# Safe optional import to prevent IDE/Pylance unresolved import warnings
try:
    import onnxruntime as ort  # type: ignore
    HAS_ORT = True
except (ImportError, ModuleNotFoundError):
    ort = None  # type: ignore
    HAS_ORT = False


class ModelRunner:
    """Wrapper exposing a unified predict(input_tensor) -> np.ndarray (1, C) interface
    across ONNX Runtime, TFLite, and native Keras.
    """

    def __init__(self, cfg=None):
        self.cfg = cfg or load_config()
        self.num_classes = self.cfg.data.num_classes
        self.engine_type = "simulation"
        self._runner: Optional[Callable] = None

        self._initialize()

    def _initialize(self) -> None:
        """Attempt loading based on cfg.inference.runtime (tflite -> keras -> onnx -> untrained)."""
        preferred_runtime = getattr(getattr(self.cfg, "inference", None), "runtime", "keras")

        if preferred_runtime != "tflite":
            # 0. Prefer user-trained Keras checkpoint if splits/class_names.json exists
            ckpt_dir = Path("models/checkpoints")
            splits_classes = Path(self.cfg.data.splits_dir) / "class_names.json"
            if ckpt_dir.exists() and splits_classes.exists():
                keras_files = sorted(ckpt_dir.glob("*_best.keras")) or sorted(ckpt_dir.glob("*.keras"))
                if keras_files:
                    try:
                        with open(splits_classes, "r", encoding="utf-8") as f:
                            num_cls = len(json.load(f))
                        ckpt_path = keras_files[0]
                        mode = ckpt_path.stem.replace("_best", "")
                        if mode not in MODEL_REGISTRY:
                            mode = self.cfg.fusion.strategy if hasattr(self.cfg, "fusion") else "stream_a"
                        model = build_model(mode, num_cls, self.cfg)
                        model.load_weights(str(ckpt_path))
                        logger.info("Loaded trained Keras checkpoint: %s (mode=%s, classes=%d)", ckpt_path, mode, num_cls)

                        import tensorflow as tf

                        @tf.function(reduce_retracing=True)
                        def _fast_infer(inp):
                            return model(inp, training=False)

                        def predict_keras(x):
                            arr = x[0] if isinstance(x, list) else x
                            # Convert 543*3 (1629) holistic vector from frontend -> 450 shoulder-normalized + velocity
                            if isinstance(arr, np.ndarray) and arr.ndim == 3 and arr.shape[-1] == 543 * 3:
                                from src.data.extract_features import normalize_to_shoulders
                                from src.data.augmentation import compute_velocity
                                T = arr.shape[1]
                                raw_543 = arr[0].reshape(T, 543, 3)
                                pts_75 = np.concatenate(
                                    [raw_543[:, 489:522, :], raw_543[:, 468:489, :], raw_543[:, 522:543, :]],
                                    axis=1,
                                )
                                norm_225 = np.stack([normalize_to_shoulders(pts_75[t]) for t in range(T)], axis=0)
                                vec_450 = compute_velocity(norm_225)
                                x = np.expand_dims(vec_450, axis=0)
                            return _fast_infer(tf.convert_to_tensor(x, dtype=tf.float32)).numpy()

                        self._runner = predict_keras
                        self.engine_type = f"keras ({mode})"
                        return
                    except Exception as e:
                        logger.warning("Failed to load trained Keras checkpoint: %s", e)

        # 1. Try ONNX Runtime
        onnx_dir = Path("models/exported/onnx")
        onnx_files = list(onnx_dir.glob("*.onnx")) if onnx_dir.exists() else []
        if onnx_files and HAS_ORT and ort is not None:
            try:
                model_path = str(onnx_files[0])
                session = ort.InferenceSession(
                    model_path,
                    providers=["CPUExecutionProvider"],
                )
                input_names = [i.name for i in session.get_inputs()]
                logger.info("Loaded ONNX model: %s (inputs=%s)", model_path, input_names)

                def predict_onnx(x):
                    if isinstance(x, list):
                        feeds = {name: x[i] for i, name in enumerate(input_names)}
                    else:
                        feeds = {input_names[0]: x}
                    outputs = session.run(None, feeds)
                    return outputs[0]

                self._runner = predict_onnx
                self.engine_type = "onnx"
                return
            except Exception as e:
                logger.warning("Failed to initialize ONNX Runtime: %s", e)

        # 2. Try TFLite
        tflite_dir = Path("models/exported/tflite")
        tflite_files = list(tflite_dir.glob("*.tflite")) if tflite_dir.exists() else []
        if tflite_files:
            try:
                import tensorflow as tf
                model_path = str(tflite_files[0])
                interpreter = tf.lite.Interpreter(model_path=model_path)
                interpreter.allocate_tensors()
                input_details = interpreter.get_input_details()
                output_details = interpreter.get_output_details()
                logger.info("Loaded TFLite model: %s", model_path)

                def predict_tflite(x):
                    # Handle Kaggle asl-signs signature-based TFLite model (inputs: [T, 543, 3])
                    sig_list = interpreter.get_signature_list()
                    if "serving_default" in sig_list and "inputs" in sig_list["serving_default"].get("inputs", []):
                        pred_fn = interpreter.get_signature_runner("serving_default")
                        arr = x[0] if isinstance(x, list) else x
                        # arr shape: (1, T, D) or (T, D)
                        if arr.ndim == 3:
                            arr = arr[0]
                        T = arr.shape[0]
                        if arr.shape[1] == 543 * 3:
                            xyz = arr.reshape(T, 543, 3).astype(np.float32)
                        elif arr.shape[1] >= 225:
                            # Map 75 landmarks (33 pose, 21 lhand, 21 rhand) into 543-landmark layout
                            xyz = np.full((T, 543, 3), np.nan, dtype=np.float32)
                            pts = arr[:, :225].reshape(T, 75, 3)
                            xyz[:, 489:522, :] = pts[:, 0:33, :]
                            xyz[:, 468:489, :] = pts[:, 33:54, :]
                            xyz[:, 522:543, :] = pts[:, 54:75, :]
                        else:
                            xyz = arr.astype(np.float32)

                        # Replace all-zero undetected points with NaN so InputNet ignores them
                        zero_mask = np.all(xyz == 0.0, axis=-1)
                        xyz[zero_mask] = np.nan
                        out = pred_fn(inputs=xyz)["outputs"]
                        if out.ndim == 1:
                            out = np.expand_dims(out, axis=0)
                        # Apply softmax if model outputs raw logits
                        if out.min() < 0.0 or abs(float(out.sum()) - 1.0) > 1e-2:
                            exp_x = np.exp(out - np.max(out, axis=-1, keepdims=True))
                            out = exp_x / np.sum(exp_x, axis=-1, keepdims=True)
                        return out

                    if isinstance(x, list):
                        for i, tensor in enumerate(x):
                            interpreter.set_tensor(input_details[i]["index"], tensor.astype(np.float32))
                    else:
                        interpreter.set_tensor(input_details[0]["index"], x.astype(np.float32))
                    interpreter.invoke()
                    return interpreter.get_tensor(output_details[0]["index"])

                self._runner = predict_tflite
                self.engine_type = "tflite"
                return
            except Exception as e:
                logger.warning("Failed to initialize TFLite: %s", e)

        # 3. Try Keras checkpoint
        ckpt_dir = Path("models/checkpoints")
        if ckpt_dir.exists():
            keras_files = list(ckpt_dir.glob("*_best.keras")) or list(ckpt_dir.glob("*.keras"))
            if keras_files:
                try:
                    mode = self.cfg.fusion.strategy if hasattr(self.cfg, "fusion") else "stream_a"
                    model = build_model(mode, self.num_classes, self.cfg)
                    model.load_weights(str(keras_files[0]))
                    logger.info("Loaded Keras checkpoint: %s (mode=%s)", keras_files[0], mode)

                    def predict_keras(x):
                        return model.predict(x, verbose=0)

                    self._runner = predict_keras
                    self.engine_type = "keras"
                    return
                except Exception as e:
                    logger.warning("Failed to load Keras checkpoint: %s", e)

        # 4. Fallback: No trained model found — return IDLE instead of fake cycling predictions
        logger.warning(
            "No trained/exported model found in models/. Returning IDLE until a model is trained."
        )
        self._runner = self._idle_predict
        self.engine_type = "untrained"

    def _idle_predict(self, x: Any) -> np.ndarray:
        """Return 100% IDLE when no trained model weights are loaded."""
        probs = np.zeros((1, self.num_classes), dtype=np.float32)
        probs[0, 0] = 1.0  # IDLE
        return probs

    def __call__(self, x: Any) -> np.ndarray:
        if self._runner is None:
            raise RuntimeError("ModelRunner is not initialized.")
        return self._runner(x)


def load_class_names(cfg) -> List[str]:
    """Load vocabulary class names matching the active runtime."""
    preferred_runtime = getattr(getattr(cfg, "inference", None), "runtime", "keras")
    asl_class_path = Path("models/exported/tflite/asl_class_names.json")
    if preferred_runtime == "tflite" and asl_class_path.exists():
        try:
            with open(asl_class_path, "r", encoding="utf-8") as f:
                names = json.load(f)
                if names:
                    return names
        except Exception:
            pass

    splits_dir = Path(cfg.data.splits_dir)
    class_path = splits_dir / "class_names.json"
    ckpt_dir = Path("models/checkpoints")
    has_trained_ckpt = ckpt_dir.exists() and (any(ckpt_dir.glob("*_best.keras")) or any(ckpt_dir.glob("*.keras")))

    if has_trained_ckpt and class_path.exists():
        try:
            with open(class_path, "r", encoding="utf-8") as f:
                names = json.load(f)
                if names:
                    return names
        except Exception:
            pass

    if asl_class_path.exists():
        try:
            with open(asl_class_path, "r", encoding="utf-8") as f:
                names = json.load(f)
                if names:
                    return names
        except Exception:
            pass

    if class_path.exists():
        try:
            with open(class_path, "r", encoding="utf-8") as f:
                names = json.load(f)
                return names
        except Exception:
            pass

    # Standard functional default vocabulary for demo
    defaults = [
        "IDLE", "HELLO", "THANK_YOU", "ME", "STORE", "GO",
        "PLEASE", "HELP", "DOCTOR", "WATER", "FOOD", "YES",
        "NO", "WHAT", "WHERE", "NAME", "FAMILY", "HOSPITAL",
        "FRIEND", "GOOD", "MORNING", "NIGHT", "SEE_YOU"
    ]
    # Pad up to num_classes
    num_classes = cfg.data.num_classes
    while len(defaults) < num_classes:
        defaults.append(f"SIGN_{len(defaults)}")
    return defaults[:num_classes]
