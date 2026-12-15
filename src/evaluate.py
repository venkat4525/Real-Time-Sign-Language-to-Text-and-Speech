"""
src/evaluate.py
===============
Ablation-study evaluation script for all trained model configurations.

Evaluates every model checkpoint found under ``models/checkpoints/`` on the
unseen-signer test set and produces:

    1. Per-model metrics   — Top-1 accuracy, Top-5 accuracy, Macro-F1,
                             per-class F1, inference latency (ms / window)
    2. Comparison table    — CSV + Markdown (publication-ready)
    3. Confusion matrices  — One PNG per model + a combined grid

Usage
-----
    # Evaluate all discovered checkpoints
    python src/evaluate.py --config configs/config.yaml

    # Evaluate a single model
    python src/evaluate.py --config configs/config.yaml --mode stream_a \
                           --weights models/checkpoints/stream_a_best.keras

    # Evaluate with custom output directory
    python src/evaluate.py --config configs/config.yaml --out results/

CLI arguments override config.yaml values when provided.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
#  Ensure project root is on sys.path regardless of invocation directory
# ---------------------------------------------------------------------------
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"  # suppress TF info/warnings

import keras
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    top_k_accuracy_score,
)

import matplotlib
matplotlib.use("Agg")  # non-interactive backend for headless servers
import matplotlib.pyplot as plt
import seaborn as sns

from src.utils.config import load_config
from src.utils.logger import get_logger
from src.models.architectures import build_model, compile_model, MODEL_REGISTRY

logger = get_logger("evaluate")


# ================================================================== #
#  1.  DATA LOADING                                                    #
# ================================================================== #

def load_test_data(
    cfg,
    mode: str,
) -> Tuple[Any, np.ndarray, List[str]]:
    """Load test-set arrays and class labels.

    The function supports three data layouts so it works whether
    preprocessing has been run or not (falls back to synthetic data
    for structure validation).

    Parameters
    ----------
    cfg : SimpleNamespace
        Project configuration.
    mode : str
        ``"stream_a"`` → landmark .npy,
        ``"stream_b"`` → crop .npy,
        ``"concat"`` / ``"cross_attention"`` / ``"late_fusion"`` → both.

    Returns
    -------
    X_test : np.ndarray or list[np.ndarray]
        Test inputs (single array for single-stream, list for fusion).
    y_test : np.ndarray
        One-hot encoded labels, shape ``(N, num_classes)``.
    class_names : list[str]
        Human-readable class (gloss) names.
    """
    splits_dir = Path(cfg.data.splits_dir)
    num_classes = cfg.data.num_classes
    window = cfg.data.window_size
    img_size = cfg.data.img_size

    # ---- Try loading real preprocessed splits ----------------------
    landmark_path = splits_dir / "test_landmarks.npy"
    crop_path = splits_dir / "test_crops.npy"
    label_path = splits_dir / "test_labels.npy"
    class_path = splits_dir / "class_names.json"

    real_data_available = label_path.exists()

    if real_data_available:
        logger.info("Loading preprocessed test split from %s", splits_dir)
        y_test = np.load(str(label_path))

        if class_path.exists():
            with open(class_path, "r") as f:
                class_names = json.load(f)
        else:
            class_names = [f"class_{i}" for i in range(num_classes)]

        # Ensure one-hot
        if y_test.ndim == 1:
            y_onehot = np.zeros((len(y_test), num_classes), dtype=np.float32)
            y_onehot[np.arange(len(y_test)), y_test.astype(int)] = 1.0
            y_test = y_onehot

        # Load input arrays depending on mode
        if mode == "stream_a":
            X_test = np.load(str(landmark_path))
        elif mode == "stream_b":
            X_test = np.load(str(crop_path))
        else:  # concat / cross_attention
            X_test = [np.load(str(landmark_path)),
                      np.load(str(crop_path))]
    else:
        # ---- Synthetic fallback for structure / CI testing ----------
        logger.warning(
            "No preprocessed splits found at %s — generating synthetic data "
            "for structural validation only.", splits_dir,
        )
        n_samples = 64
        class_names = [f"class_{i}" for i in range(num_classes)]

        y_int = np.random.randint(0, num_classes, size=n_samples)
        y_test = np.zeros((n_samples, num_classes), dtype=np.float32)
        y_test[np.arange(n_samples), y_int] = 1.0

        # Determine Stream A input dim from config
        lm = cfg.landmarks
        feat_dim = (lm.num_pose + 2 * lm.num_hand) * 3
        if lm.use_velocity:
            feat_dim *= 2

        X_lm = np.random.randn(n_samples, window, feat_dim).astype(np.float32)
        X_cr = np.random.randint(
            0, 256, (n_samples, window, img_size, img_size, 3),
        ).astype(np.float32) / 255.0

        if mode == "stream_a":
            X_test = X_lm
        elif mode == "stream_b":
            X_test = X_cr
        else:
            X_test = [X_lm, X_cr]

    return X_test, y_test, class_names


# ================================================================== #
#  2.  MODEL LOADING                                                   #
# ================================================================== #

def load_or_build_model(
    mode: str,
    num_classes: int,
    weights_path: Optional[str],
    cfg,
) -> tf.keras.Model:
    """Build the architecture and optionally load trained weights.

    Parameters
    ----------
    mode : str
        Architecture key (``stream_a``, ``stream_b``, ``concat``,
        ``cross_attention``).
    num_classes : int
    weights_path : str or None
        Path to ``.keras`` / ``.h5`` checkpoint.  If ``None``, the model
        is returned with random weights (useful for latency benchmarking
        or structural validation).
    cfg : SimpleNamespace

    Returns
    -------
    tf.keras.Model
    """
    logger.info("Building model '%s' (num_classes=%d)", mode, num_classes)
    model = build_model(mode, num_classes, cfg)
    model = compile_model(model, cfg)

    if weights_path and Path(weights_path).exists():
        logger.info("Loading weights from %s", weights_path)
        model.load_weights(weights_path)
    elif weights_path:
        logger.warning("Weights file not found: %s — using random weights", weights_path)
    else:
        logger.info("No weights path supplied — evaluating with random weights")

    return model


# ================================================================== #
#  3.  METRICS COMPUTATION                                             #
# ================================================================== #

def compute_metrics(
    model: tf.keras.Model,
    X_test,
    y_test: np.ndarray,
    class_names: List[str],
    num_warmup: int = 3,
    num_latency_runs: int = 20,
) -> Dict[str, Any]:
    """Run inference and compute all evaluation metrics.

    Parameters
    ----------
    model : tf.keras.Model
    X_test : np.ndarray or list[np.ndarray]
    y_test : np.ndarray
        One-hot labels ``(N, C)``.
    class_names : list[str]
    num_warmup : int
        Warm-up forward passes before timing.
    num_latency_runs : int
        Number of timed single-window inferences for latency estimation.

    Returns
    -------
    dict
        Keys: ``top1_acc``, ``top5_acc``, ``macro_f1``, ``per_class_f1``,
        ``classification_report``, ``confusion_matrix``,
        ``latency_mean_ms``, ``latency_std_ms``, ``y_true``, ``y_pred``,
        ``y_prob``.
    """
    # ---- Forward pass on full test set -----------------------------
    logger.info("Running inference on %d samples …", y_test.shape[0])
    y_prob = model.predict(X_test, verbose=0)         # (N, C)
    y_pred = np.argmax(y_prob, axis=1)                 # (N,)
    y_true = np.argmax(y_test, axis=1)                 # (N,)

    # ---- Standard metrics ------------------------------------------
    num_classes = y_prob.shape[1]
    all_labels = list(range(num_classes))
    target_names = class_names[:num_classes]

    top1 = accuracy_score(y_true, y_pred)
    top5 = top_k_accuracy_score(
        y_true, y_prob, k=min(5, num_classes), labels=all_labels,
    )
    macro_f1 = f1_score(y_true, y_pred, average="macro", labels=all_labels, zero_division=0)
    per_class = f1_score(y_true, y_pred, average=None, labels=all_labels, zero_division=0)

    cls_report = classification_report(
        y_true, y_pred,
        labels=all_labels,
        target_names=target_names,
        zero_division=0,
        output_dict=True,
    )

    cm = confusion_matrix(y_true, y_pred, labels=all_labels)

    # ---- Inference latency -----------------------------------------
    # Prepare a single-sample input for latency measurement
    if isinstance(X_test, list):
        single = [x[:1] for x in X_test]
    else:
        single = X_test[:1]

    # Warm-up passes (JIT compilation, cache warming)
    for _ in range(num_warmup):
        model.predict(single, verbose=0)

    # Timed passes
    latencies: List[float] = []
    for _ in range(num_latency_runs):
        t0 = time.perf_counter()
        model.predict(single, verbose=0)
        t1 = time.perf_counter()
        latencies.append((t1 - t0) * 1000.0)  # ms

    lat_mean = float(np.mean(latencies))
    lat_std = float(np.std(latencies))

    logger.info(
        "Top-1=%.4f  Top-5=%.4f  Macro-F1=%.4f  Latency=%.1f±%.1f ms",
        top1, top5, macro_f1, lat_mean, lat_std,
    )

    return {
        "top1_acc": top1,
        "top5_acc": top5,
        "macro_f1": macro_f1,
        "per_class_f1": per_class.tolist(),
        "classification_report": cls_report,
        "confusion_matrix": cm,
        "latency_mean_ms": lat_mean,
        "latency_std_ms": lat_std,
        "y_true": y_true,
        "y_pred": y_pred,
        "y_prob": y_prob,
    }


# ================================================================== #
#  4.  CONFUSION MATRIX PLOTTING                                       #
# ================================================================== #

def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: List[str],
    title: str,
    save_path: str,
    figsize: Tuple[int, int] = (12, 10),
    normalize: bool = True,
    top_n: Optional[int] = 30,
) -> None:
    """Save a publication-quality confusion matrix heatmap.

    Parameters
    ----------
    cm : np.ndarray
        Raw confusion matrix ``(C, C)``.
    class_names : list[str]
    title : str
    save_path : str
        Path for the output PNG.
    figsize : tuple
    normalize : bool
        If ``True``, normalize rows to show recall percentages.
    top_n : int, optional
        If the number of classes exceeds ``top_n``, only the first
        ``top_n`` classes are plotted to keep the figure readable.
        Set to ``None`` to always show all classes.
    """
    # Optionally truncate for readability
    n_classes = cm.shape[0]
    if top_n and n_classes > top_n:
        cm = cm[:top_n, :top_n]
        class_names = class_names[:top_n]
        title += f" (top {top_n} classes)"

    if normalize:
        row_sums = cm.sum(axis=1, keepdims=True)
        row_sums = np.where(row_sums == 0, 1, row_sums)  # avoid /0
        cm_plot = cm.astype(float) / row_sums
        fmt = ".2f"
        vmin, vmax = 0.0, 1.0
    else:
        cm_plot = cm
        fmt = "d"
        vmin, vmax = None, None

    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(
        cm_plot,
        annot=True if cm_plot.shape[0] <= 30 else False,
        fmt=fmt,
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        square=True,
        vmin=vmin,
        vmax=vmax,
        cbar_kws={"label": "Recall" if normalize else "Count"},
        ax=ax,
    )
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("True", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    plt.tight_layout()

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved confusion matrix → %s", save_path)


def plot_combined_confusion_matrices(
    all_results: Dict[str, Dict],
    class_names: List[str],
    save_path: str,
    top_n: int = 20,
) -> None:
    """Plot confusion matrices for all models in a single grid figure.

    Parameters
    ----------
    all_results : dict
        ``{mode_name: metrics_dict, ...}``
    class_names : list[str]
    save_path : str
    top_n : int
        Max classes per subplot.
    """
    n = len(all_results)
    if n == 0:
        return

    cols = min(n, 2)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(12 * cols, 10 * rows))

    if n == 1:
        axes = [axes]
    else:
        axes = axes.flatten()

    for idx, (mode, metrics) in enumerate(all_results.items()):
        ax = axes[idx]
        cm = metrics["confusion_matrix"]

        # Truncate
        cm_sub = cm[:top_n, :top_n]
        names_sub = class_names[:top_n]

        row_sums = cm_sub.sum(axis=1, keepdims=True)
        row_sums = np.where(row_sums == 0, 1, row_sums)
        cm_norm = cm_sub.astype(float) / row_sums

        sns.heatmap(
            cm_norm,
            annot=True if cm_norm.shape[0] <= 20 else False,
            fmt=".2f",
            cmap="Blues",
            xticklabels=names_sub,
            yticklabels=names_sub,
            square=True,
            vmin=0, vmax=1,
            ax=ax,
        )
        ax.set_title(
            f"{mode}\n"
            f"Top-1={metrics['top1_acc']:.3f}  F1={metrics['macro_f1']:.3f}",
            fontsize=11, fontweight="bold",
        )
        ax.set_xlabel("Predicted", fontsize=9)
        ax.set_ylabel("True", fontsize=9)
        ax.tick_params(axis="both", labelsize=7)

    # Hide unused subplots
    for idx in range(n, len(axes)):
        axes[idx].set_visible(False)

    plt.suptitle("Ablation Study — Confusion Matrices", fontsize=16,
                 fontweight="bold", y=1.02)
    plt.tight_layout()

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved combined confusion matrix grid → %s", save_path)


# ================================================================== #
#  5.  PER-CLASS F1 BAR CHART                                          #
# ================================================================== #

def plot_per_class_f1(
    all_results: Dict[str, Dict],
    class_names: List[str],
    save_path: str,
    top_n: int = 30,
) -> None:
    """Grouped bar chart of per-class F1 scores across models.

    Parameters
    ----------
    all_results : dict
        ``{mode_name: metrics_dict, ...}``
    class_names : list[str]
    save_path : str
    top_n : int
        Max classes to show.
    """
    names_sub = class_names[:top_n]
    n_classes = len(names_sub)

    fig, ax = plt.subplots(figsize=(max(14, n_classes * 0.5), 6))

    x = np.arange(n_classes)
    width = 0.8 / max(len(all_results), 1)

    for i, (mode, metrics) in enumerate(all_results.items()):
        f1_vals = metrics["per_class_f1"][:n_classes]
        ax.bar(x + i * width, f1_vals, width, label=mode, alpha=0.85)

    ax.set_xticks(x + width * (len(all_results) - 1) / 2)
    ax.set_xticklabels(names_sub, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("F1 Score", fontsize=12)
    ax.set_title("Per-Class F1 Score Comparison", fontsize=14,
                 fontweight="bold")
    ax.legend(fontsize=10)
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved per-class F1 chart → %s", save_path)


# ================================================================== #
#  6.  COMPARISON TABLE EXPORT                                         #
# ================================================================== #

def build_comparison_table(
    all_results: Dict[str, Dict],
) -> pd.DataFrame:
    """Build a DataFrame comparing all model configurations.

    Returns
    -------
    pd.DataFrame
        Columns: Model, Top-1 (%), Top-5 (%), Macro-F1, Latency (ms),
        Params.
    """
    rows = []
    for mode, metrics in all_results.items():
        rows.append({
            "Model": mode,
            "Top-1 Acc (%)": round(metrics["top1_acc"] * 100, 2),
            "Top-5 Acc (%)": round(metrics["top5_acc"] * 100, 2),
            "Macro-F1": round(metrics["macro_f1"], 4),
            "Latency (ms)": round(metrics["latency_mean_ms"], 1),
            "Latency Std (ms)": round(metrics["latency_std_ms"], 1),
            "Parameters": metrics.get("num_params", "—"),
        })

    df = pd.DataFrame(rows)

    # Sort by Top-1 descending
    df = df.sort_values("Top-1 Acc (%)", ascending=False).reset_index(drop=True)
    return df


def export_table(
    df: pd.DataFrame,
    out_dir: str,
    basename: str = "ablation_comparison",
) -> Tuple[str, str]:
    """Export the comparison table as CSV and Markdown.

    Returns
    -------
    csv_path, md_path : str, str
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    csv_path = str(out / f"{basename}.csv")
    md_path = str(out / f"{basename}.md")

    df.to_csv(csv_path, index=False)
    logger.info("Saved CSV table  → %s", csv_path)

    # Markdown table
    md_lines = [
        f"# Ablation Study — Model Comparison",
        "",
        f"| {'| '.join(df.columns)} |",
        f"| {'| '.join(['---'] * len(df.columns))} |",
    ]
    for _, row in df.iterrows():
        vals = " | ".join(str(v) for v in row.values)
        md_lines.append(f"| {vals} |")
    md_lines.append("")

    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))
    logger.info("Saved Markdown table → %s", md_path)

    return csv_path, md_path


def export_per_class_report(
    metrics: Dict[str, Any],
    class_names: List[str],
    save_path: str,
) -> None:
    """Export the full sklearn classification report as CSV.

    Parameters
    ----------
    metrics : dict
        Single model's metrics dict (from ``compute_metrics``).
    class_names : list[str]
    save_path : str
    """
    report = metrics["classification_report"]

    rows = []
    for cls_name in class_names:
        if cls_name in report:
            r = report[cls_name]
            rows.append({
                "Class": cls_name,
                "Precision": round(r["precision"], 4),
                "Recall": round(r["recall"], 4),
                "F1-Score": round(r["f1-score"], 4),
                "Support": int(r["support"]),
            })

    # Add summary rows
    for key in ["macro avg", "weighted avg"]:
        if key in report:
            r = report[key]
            rows.append({
                "Class": key,
                "Precision": round(r["precision"], 4),
                "Recall": round(r["recall"], 4),
                "F1-Score": round(r["f1-score"], 4),
                "Support": int(r["support"]),
            })

    df = pd.DataFrame(rows)
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(save_path, index=False)
    logger.info("Saved per-class report → %s", save_path)


# ================================================================== #
#  7.  AUTO-DISCOVERY OF CHECKPOINTS                                   #
# ================================================================== #

def discover_checkpoints(
    ckpt_dir: str,
) -> Dict[str, str]:
    """Scan ``models/checkpoints/`` for model weights and map each to
    its architecture mode.

    Naming convention expected:
        ``<mode>_best.keras``  or  ``<mode>_best.h5``
        e.g. ``stream_a_best.keras``, ``cross_attention_best.keras``

    Returns
    -------
    dict
        ``{mode: weights_path}`` for every discovered checkpoint.
    """
    ckpt_path = Path(ckpt_dir)
    found: Dict[str, str] = {}

    if not ckpt_path.exists():
        logger.warning("Checkpoint directory does not exist: %s", ckpt_dir)
        return found

    for f in sorted(ckpt_path.iterdir()):
        if f.suffix not in (".keras", ".h5", ".weights.h5"):
            continue

        stem = f.stem.replace("_best", "").replace("_final", "")

        # Match against known modes
        for mode_key in MODEL_REGISTRY:
            if stem == mode_key or stem.startswith(mode_key):
                found[mode_key] = str(f)
                logger.info("Discovered checkpoint: %s → %s", mode_key, f.name)
                break

    return found


# ================================================================== #
#  8.  MAIN EVALUATION PIPELINE                                        #
# ================================================================== #

def evaluate_single(
    mode: str,
    weights_path: Optional[str],
    cfg,
    out_dir: str,
    class_names: List[str],
    X_test=None,
    y_test: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Evaluate a single model configuration end-to-end.

    Parameters
    ----------
    mode : str
    weights_path : str or None
    cfg : SimpleNamespace
    out_dir : str
    class_names : list[str]
    X_test, y_test : optional
        Pre-loaded data (avoids reloading for each model in a sweep).

    Returns
    -------
    dict
        Full metrics dictionary.
    """
    num_classes = cfg.data.num_classes

    # Load data if not provided
    if X_test is None or y_test is None:
        X_test, y_test, class_names = load_test_data(cfg, mode)

    # Build / load model
    model = load_or_build_model(mode, num_classes, weights_path, cfg)

    # Compute metrics
    metrics = compute_metrics(model, X_test, y_test, class_names)
    metrics["num_params"] = model.count_params()

    # --- Individual confusion matrix ---
    cm_path = str(Path(out_dir) / f"confusion_matrix_{mode}.png")
    plot_confusion_matrix(
        metrics["confusion_matrix"],
        class_names,
        title=f"Confusion Matrix — {mode}",
        save_path=cm_path,
    )

    # --- Per-class report ---
    report_path = str(Path(out_dir) / f"classification_report_{mode}.csv")
    export_per_class_report(metrics, class_names, report_path)

    return metrics


def evaluate_all(
    cfg,
    modes: Optional[List[str]] = None,
    weights_map: Optional[Dict[str, str]] = None,
    out_dir: str = "results",
) -> None:
    """Run the full ablation evaluation across multiple models.

    Parameters
    ----------
    cfg : SimpleNamespace
    modes : list[str], optional
        Model keys to evaluate.  Defaults to all keys in MODEL_REGISTRY.
    weights_map : dict, optional
        ``{mode: weights_path}``.  If not provided, auto-discovers
        checkpoints under ``models/checkpoints/``.
    out_dir : str
        Output directory for tables and plots.
    """
    if modes is None:
        modes = list(MODEL_REGISTRY.keys())

    if weights_map is None:
        weights_map = discover_checkpoints("models/checkpoints")

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    all_results: Dict[str, Dict] = {}

    for mode in modes:
        logger.info("=" * 60)
        logger.info("EVALUATING: %s", mode)
        logger.info("=" * 60)

        wp = weights_map.get(mode)

        try:
            metrics = evaluate_single(
                mode=mode,
                weights_path=wp,
                cfg=cfg,
                out_dir=out_dir,
                class_names=[],  # will be loaded inside
            )
            all_results[mode] = metrics
        except Exception as e:
            logger.error("Failed to evaluate '%s': %s", mode, e, exc_info=True)
            continue

        # Clear session to free GPU/CPU memory between models
        keras.backend.clear_session()

    if not all_results:
        logger.error("No models were successfully evaluated.")
        return

    # ---- Get class names from the last successful run ----
    # (all runs use the same test set, so class_names are identical)
    sample_metrics = next(iter(all_results.values()))
    num_classes = cfg.data.num_classes
    class_names_path = Path(cfg.data.splits_dir) / "class_names.json"
    if class_names_path.exists():
        with open(class_names_path, "r") as f:
            class_names = json.load(f)
    else:
        class_names = [f"class_{i}" for i in range(num_classes)]

    # ---- Comparison table ----
    df = build_comparison_table(all_results)
    csv_path, md_path = export_table(df, out_dir)

    # Print to console
    print("\n" + "=" * 70)
    print("  ABLATION STUDY — MODEL COMPARISON")
    print("=" * 70)
    print(df.to_string(index=False))
    print("=" * 70 + "\n")

    # ---- Combined confusion matrix grid ----
    combined_cm_path = str(out / "confusion_matrices_combined.png")
    plot_combined_confusion_matrices(all_results, class_names, combined_cm_path)

    # ---- Per-class F1 comparison chart ----
    f1_chart_path = str(out / "per_class_f1_comparison.png")
    plot_per_class_f1(all_results, class_names, f1_chart_path)

    # ---- Save raw results as JSON (for downstream analysis) ----
    json_results = {}
    for mode, m in all_results.items():
        json_results[mode] = {
            "top1_acc": m["top1_acc"],
            "top5_acc": m["top5_acc"],
            "macro_f1": m["macro_f1"],
            "per_class_f1": m["per_class_f1"],
            "latency_mean_ms": m["latency_mean_ms"],
            "latency_std_ms": m["latency_std_ms"],
            "num_params": m.get("num_params"),
        }

    json_path = str(out / "ablation_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(json_results, f, indent=2)
    logger.info("Saved raw results JSON → %s", json_path)

    logger.info("Evaluation complete. All outputs in %s/", out_dir)


# ================================================================== #
#  9.  CLI ENTRY POINT                                                 #
# ================================================================== #

def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Evaluate trained sign-language recognition models.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python src/evaluate.py
  python src/evaluate.py --mode stream_a --weights models/checkpoints/stream_a_best.keras
  python src/evaluate.py --mode stream_a stream_b --out results/ablation/
  python src/evaluate.py --all
        """,
    )
    parser.add_argument(
        "--config", type=str, default="configs/config.yaml",
        help="Path to config.yaml (default: configs/config.yaml)",
    )
    parser.add_argument(
        "--mode", type=str, nargs="+", default=None,
        choices=list(MODEL_REGISTRY.keys()),
        help="Model(s) to evaluate. Omit or use --all for all models.",
    )
    parser.add_argument(
        "--all", action="store_true",
        help="Evaluate all models in MODEL_REGISTRY.",
    )
    parser.add_argument(
        "--weights", type=str, default=None,
        help="Path to .keras/.h5 weights (single-model mode only).",
    )
    parser.add_argument(
        "--out", type=str, default="results",
        help="Output directory for tables and plots (default: results/).",
    )
    parser.add_argument(
        "--latency-runs", type=int, default=20,
        help="Number of single-sample inferences for latency measurement.",
    )
    return parser.parse_args()


def main() -> None:
    """Main entry point."""
    args = parse_args()
    cfg = load_config(args.config)

    if args.mode and len(args.mode) == 1 and args.weights:
        # Single-model evaluation with explicit weights
        mode = args.mode[0]
        logger.info("Single-model evaluation: %s", mode)
        X_test, y_test, class_names = load_test_data(cfg, mode)

        metrics = evaluate_single(
            mode=mode,
            weights_path=args.weights,
            cfg=cfg,
            out_dir=args.out,
            class_names=class_names,
            X_test=X_test,
            y_test=y_test,
        )

        # Build a single-row comparison table
        df = build_comparison_table({mode: metrics})
        export_table(df, args.out)

        print("\n" + df.to_string(index=False) + "\n")
    else:
        # Multi-model ablation sweep
        modes = args.mode if args.mode else list(MODEL_REGISTRY.keys())
        evaluate_all(cfg, modes=modes, out_dir=args.out)


if __name__ == "__main__":
    main()
