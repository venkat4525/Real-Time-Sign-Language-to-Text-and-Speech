"""
src/data/extract_features.py
============================
Phase 1: Data Preprocessing & Signer-Independent Split for AI4Bharat INCLUDE (and WLASL/ISL).

Processes raw video datasets into:
    1. Normalized 3D MediaPipe Holistic landmark + velocity sequences: (30, 450)
       (33 pose + 21 left hand + 21 right hand = 75 landmarks * 3 coords = 225,
        normalized to shoulder midpoint & scaled by shoulder width, + 225 velocity)
    2. Cropped upper-body / hand RGB frames resized to 224x224: (30, 224, 224, 3)
    3. Signer-independent (or official INCLUDE CSV) train / val / test splits
       saved to ``data/processed/splits/``.

Usage:
    python src/data/extract_features.py --config configs/config.yaml
    python src/data/extract_features.py --config configs/config.yaml --subset INCLUDE50 --augment-train 1
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from tqdm import tqdm

# Ensure project root is on sys.path
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.data.augmentation import augment_sample, compute_velocity
from src.utils.config import load_config
from src.utils.logger import get_logger

logger = get_logger("extract_features")

# Guarded MediaPipe import for static analysis safety
try:
    import mediapipe as mp  # type: ignore
    HAS_MEDIAPIPE = True
except (ImportError, ModuleNotFoundError):
    mp = None  # type: ignore
    HAS_MEDIAPIPE = False


VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


# ================================================================== #
#  1. MEDIAPIPE EXTRACTION & SHOULDER NORMALIZATION                  #
# ================================================================== #

def extract_holistic_landmarks(results) -> Tuple[np.ndarray, Optional[Tuple[int, int, int, int]]]:
    """Extract 75 3D landmarks (225 floats) and a normalized [0,1] bounding box.

    Layout:
        - Pose:       33 * 3 = 99
        - Left hand:  21 * 3 = 63
        - Right hand: 21 * 3 = 63
        Total = 225 coordinates.
    """
    pose = np.zeros((33, 3), dtype=np.float32)
    lh = np.zeros((21, 3), dtype=np.float32)
    rh = np.zeros((21, 3), dtype=np.float32)

    xs: List[float] = []
    ys: List[float] = []

    if results.pose_landmarks:
        for i, lm in enumerate(results.pose_landmarks.landmark):
            pose[i] = [lm.x, lm.y, lm.z]
            if i <= 24:  # upper body + hips
                xs.append(lm.x)
                ys.append(lm.y)

    if results.left_hand_landmarks:
        for i, lm in enumerate(results.left_hand_landmarks.landmark):
            lh[i] = [lm.x, lm.y, lm.z]
            xs.append(lm.x)
            ys.append(lm.y)

    if results.right_hand_landmarks:
        for i, lm in enumerate(results.right_hand_landmarks.landmark):
            rh[i] = [lm.x, lm.y, lm.z]
            xs.append(lm.x)
            ys.append(lm.y)

    all_pts = np.concatenate([pose, lh, rh], axis=0)  # (75, 3)

    bbox_norm = None
    if xs and ys:
        x_min, x_max = max(0.0, min(xs) - 0.08), min(1.0, max(xs) + 0.08)
        y_min, y_max = max(0.0, min(ys) - 0.08), min(1.0, max(ys) + 0.08)
        bbox_norm = (x_min, y_min, x_max, y_max)

    return all_pts, bbox_norm


def normalize_to_shoulders(pts: np.ndarray) -> np.ndarray:
    """Normalize (75, 3) coordinates relative to shoulder midpoint & shoulder width.

    MediaPipe Pose landmark 11 = Left Shoulder, 12 = Right Shoulder.
    """
    left_sh = pts[11]
    right_sh = pts[12]

    # Check if shoulders were detected
    if np.allclose(left_sh, 0.0) and np.allclose(right_sh, 0.0):
        return pts.reshape(-1)

    center = 0.5 * (left_sh + right_sh)
    shoulder_width = float(np.linalg.norm(left_sh[:2] - right_sh[:2]))
    scale = shoulder_width if shoulder_width > 1e-4 else 1.0

    norm_pts = pts.copy()
    # Only shift/scale non-zero landmarks so missing hands stay 0
    nonzero_mask = np.any(pts != 0.0, axis=-1)
    norm_pts[nonzero_mask] = (pts[nonzero_mask] - center) / scale
    return norm_pts.reshape(225).astype(np.float32)


def crop_upper_body_and_hands(
    frame_rgb: np.ndarray,
    bbox_norm: Optional[Tuple[float, float, float, float]],
    img_size: int = 224,
) -> np.ndarray:
    """Crop the upper-body/hand region using normalized MediaPipe coordinates."""
    H, W, _ = frame_rgb.shape
    if bbox_norm is not None:
        x1 = max(0, int(bbox_norm[0] * W))
        y1 = max(0, int(bbox_norm[1] * H))
        x2 = min(W, int(bbox_norm[2] * W))
        y2 = min(H, int(bbox_norm[3] * H))
        if (x2 - x1) >= 16 and (y2 - y1) >= 16:
            crop = frame_rgb[y1:y2, x1:x2]
            resized = cv2.resize(crop, (img_size, img_size), interpolation=cv2.INTER_AREA)
            return (resized.astype(np.float32) / 255.0)

    # Fallback: center-square crop of the frame
    side = min(H, W)
    cy, cx = H // 2, W // 2
    crop = frame_rgb[cy - side // 2 : cy + side // 2, cx - side // 2 : cx + side // 2]
    resized = cv2.resize(crop, (img_size, img_size), interpolation=cv2.INTER_AREA)
    return (resized.astype(np.float32) / 255.0)


def process_video(
    video_path: Path,
    holistic,
    window_size: int = 30,
    img_size: int = 224,
    use_velocity: bool = True,
    normalize: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Read a video, uniformly sample ``window_size`` frames, and extract
    both landmark sequences and 224x224 RGB crops.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {video_path}")

    frames_rgb: List[np.ndarray] = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames_rgb.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()

    if not frames_rgb:
        raise ValueError(f"Empty video: {video_path}")

    # Uniformly sample or pad to window_size frames
    indices = np.linspace(0, len(frames_rgb) - 1, window_size).astype(int)

    coords_list: List[np.ndarray] = []
    crops_list: List[np.ndarray] = []

    for idx in indices:
        frame = frames_rgb[idx]
        results = holistic.process(frame)
        pts, bbox_norm = extract_holistic_landmarks(results)
        vec = normalize_to_shoulders(pts) if normalize else pts.reshape(225).astype(np.float32)
        crop = crop_upper_body_and_hands(frame, bbox_norm, img_size=img_size)
        coords_list.append(vec)
        crops_list.append(crop)

    coords_arr = np.stack(coords_list, axis=0)  # (30, 225)
    crops_arr = np.stack(crops_list, axis=0)    # (30, 224, 224, 3)

    if use_velocity:
        landmarks_arr = compute_velocity(coords_arr)  # (30, 450)
    else:
        landmarks_arr = coords_arr

    return landmarks_arr, crops_arr


# ================================================================== #
#  2. INCLUDE DATASET DISCOVERY & SIGNER-INDEPENDENT SPLITTING       #
# ================================================================== #

def _clean_gloss_label(raw_label: str) -> str:
    """Normalize INCLUDE class folder/label names (e.g. '1. Dog' -> 'DOG')."""
    cleaned = re.sub(r"^\d+\.\s*", "", raw_label.strip())
    return cleaned.upper().replace(" ", "_")


def _infer_signer_id(video_path: Path) -> str:
    """Infer signer ID from filename/parent metadata for signer-independent split."""
    stem = video_path.stem
    # ISL40 naming pattern: <word>__<dataset>__<id>__<signer_or_yt_id>
    if "__" in stem:
        tokens = stem.split("__")
        if len(tokens) >= 4:
            return tokens[3].split("_")[0]
        return tokens[-1]
    # Common INCLUDE naming patterns: MVI_xxxx_signer1, S01_..., or signer token
    match = re.search(r"(?:signer|subj|s)[_-]?(\d+)", stem, re.IGNORECASE)
    if match:
        return f"signer_{match.group(1)}"
    # Fallback to stem so each clip isn't grouped by class name
    return stem


def discover_include_samples(
    raw_dir: Path,
    subset: str = "INCLUDE50",
    max_classes: Optional[int] = None,
) -> pd.DataFrame:
    """Discover videos and labels in AI4Bharat INCLUDE directory structure.

    Supports:
        1. Official CSV manifests inside ``raw_dir/INCLUDE_repo/``
           (e.g., ``include50_train.csv`` / ``include50_test.csv`` or ``include_train.csv``)
        2. Directory hierarchy ``raw_dir/**/Category/Word/video.mp4`` or ``Word/video.mp4``
    """
    records: List[Dict[str, str]] = []

    # 1. Check for official INCLUDE_repo train_test_paths (.txt) or CSV manifests
    repo_dir = raw_dir / "INCLUDE_repo"
    txt_candidates: List[Path] = []
    csv_candidates: List[Path] = []
    if repo_dir.exists():
        paths_dir = repo_dir / "train_test_paths"
        if paths_dir.exists():
            prefix = "include50_" if subset.upper() == "INCLUDE50" else "include_"
            txt_candidates = sorted(paths_dir.glob(f"{prefix}*.txt"))
        pattern = "*50*.csv" if subset.upper() == "INCLUDE50" else "*.csv"
        csv_candidates = sorted(repo_dir.rglob(pattern))

    # Index all available local video files by filename & relative path
    video_root = raw_dir / "videos" if (raw_dir / "videos").exists() else raw_dir
    all_videos = [
        p for p in video_root.rglob("*")
        if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
    ]

    if not all_videos:
        logger.warning("No video files found under %s", video_root)
        return pd.DataFrame(columns=["video_path", "label", "signer_id", "official_split"])

    by_name = {p.name: p for p in all_videos}

    if txt_candidates:
        logger.info("Found INCLUDE split manifests: %s", [t.name for t in txt_candidates])
        for txt_file in txt_candidates:
            split_tag = "test" if "test" in txt_file.stem.lower() else (
                "val" if "val" in txt_file.stem.lower() else "train"
            )
            with open(txt_file, "r", encoding="utf-8") as f:
                for line in f:
                    rel = line.strip()
                    if not rel:
                        continue
                    fname = Path(rel).name
                    if fname not in by_name:
                        continue
                    vpath = by_name[fname]
                    raw_lbl = Path(rel).parent.name
                    records.append({
                        "video_path": str(vpath),
                        "label": _clean_gloss_label(raw_lbl),
                        "signer_id": _infer_signer_id(vpath),
                        "official_split": split_tag,
                    })

    if not records and csv_candidates:
        logger.info("Found INCLUDE CSV manifests: %s", [c.name for c in csv_candidates])
        for csv_file in csv_candidates:
            split_tag = "test" if "test" in csv_file.stem.lower() else (
                "val" if "val" in csv_file.stem.lower() else "train"
            )
            try:
                df_csv = pd.read_csv(csv_file)
            except Exception:
                continue

            # Identify path/label columns flexibly
            cols = {c.lower(): c for c in df_csv.columns}
            path_col = cols.get("video_path") or cols.get("path") or cols.get("file") or list(df_csv.columns)[0]
            label_col = cols.get("label") or cols.get("word") or cols.get("gloss") or (
                list(df_csv.columns)[1] if len(df_csv.columns) > 1 else None
            )
            signer_col = cols.get("signer") or cols.get("signer_id")

            for _, row in df_csv.iterrows():
                rel = str(row[path_col])
                fname = Path(rel).name
                if fname not in by_name:
                    continue
                vpath = by_name[fname]
                raw_lbl = str(row[label_col]) if label_col else vpath.parent.name
                signer = str(row[signer_col]) if signer_col else _infer_signer_id(vpath)
                records.append({
                    "video_path": str(vpath),
                    "label": _clean_gloss_label(raw_lbl),
                    "signer_id": signer,
                    "official_split": split_tag,
                })

    # 2. Fallback: scan directory tree directly (Word/video.mp4)
    if not records:
        logger.info("Scanning video directories directly under %s ...", video_root)
        for vpath in all_videos:
            raw_lbl = vpath.parent.name
            records.append({
                "video_path": str(vpath),
                "label": _clean_gloss_label(raw_lbl),
                "signer_id": _infer_signer_id(vpath),
                "official_split": "",
            })

    df = pd.DataFrame(records).drop_duplicates(subset=["video_path"]).reset_index(drop=True)

    # Optionally cap to top-N most frequent classes (e.g. 50 for INCLUDE50)
    if max_classes and df["label"].nunique() > max_classes:
        top_labels = df["label"].value_counts().head(max_classes).index.tolist()
        df = df[df["label"].isin(top_labels)].reset_index(drop=True)

    logger.info(
        "Discovered %d videos across %d sign classes.",
        len(df), df["label"].nunique(),
    )
    return df


def signer_independent_split(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> pd.DataFrame:
    """Assign each sample to train / val / test without signer overlap."""
    df = df.copy()

    # If official INCLUDE split is present for all rows, carve val from train by signer
    if (df["official_split"] != "").all() and "test" in df["official_split"].values:
        train_mask = df["official_split"] == "train"
        train_df = df[train_mask]
        if "val" not in df["official_split"].values and len(train_df) > 10 and train_df["signer_id"].nunique() > 1:
            gss = GroupShuffleSplit(n_splits=1, test_size=val_ratio / (train_ratio + val_ratio), random_state=seed)
            tr_idx, va_idx = next(gss.split(train_df, groups=train_df["signer_id"]))
            df.loc[train_df.iloc[va_idx].index, "split"] = "val"
            df.loc[train_df.iloc[tr_idx].index, "split"] = "train"
            df.loc[~train_mask, "split"] = df.loc[~train_mask, "official_split"]
            return df
        df["split"] = df["official_split"]
        return df

    # Otherwise perform full GroupShuffleSplit by signer_id
    if df["signer_id"].nunique() >= 3:
        gss1 = GroupShuffleSplit(n_splits=1, test_size=(val_ratio + test_ratio), random_state=seed)
        tr_idx, temp_idx = next(gss1.split(df, groups=df["signer_id"]))
        df.loc[df.index[tr_idx], "split"] = "train"

        temp_df = df.iloc[temp_idx]
        rel_test = test_ratio / (val_ratio + test_ratio)
        if temp_df["signer_id"].nunique() >= 2:
            gss2 = GroupShuffleSplit(n_splits=1, test_size=rel_test, random_state=seed)
            va_idx, te_idx = next(gss2.split(temp_df, groups=temp_df["signer_id"]))
            df.loc[temp_df.index[va_idx], "split"] = "val"
            df.loc[temp_df.index[te_idx], "split"] = "test"
        else:
            df.loc[temp_df.index, "split"] = "test"
    else:
        # Stratified/random fallback when signer metadata is missing
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(df))
        n_tr = int(len(df) * train_ratio)
        n_va = int(len(df) * val_ratio)
        df.loc[df.index[perm[:n_tr]], "split"] = "train"
        df.loc[df.index[perm[n_tr:n_tr + n_va]], "split"] = "val"
        df.loc[df.index[perm[n_tr + n_va:]], "split"] = "test"

    return df


# ================================================================== #
#  3. MAIN EXTRACTION PIPELINE                                       #
# ================================================================== #

class _HolisticResult:
    """Minimal container matching MediaPipe Holistic result attributes."""
    def __init__(self, pose_landmarks=None, left_hand_landmarks=None, right_hand_landmarks=None):
        self.pose_landmarks = pose_landmarks
        self.left_hand_landmarks = left_hand_landmarks
        self.right_hand_landmarks = right_hand_landmarks


class _PoseAndHandsDetector:
    """Combines mp.solutions.pose.Pose + mp.solutions.hands.Hands.

    Avoids the Windows MediaPipe 0.10.14 Holistic protobuf backslash bug
    while producing identical 33 pose + 21 left-hand + 21 right-hand landmarks.
    """

    def __init__(self):
        self.pose = mp.solutions.pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            smooth_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.hands = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.pose.close()
        self.hands.close()

    def process(self, frame_rgb: np.ndarray) -> _HolisticResult:
        pose_res = self.pose.process(frame_rgb)
        hands_res = self.hands.process(frame_rgb)

        lh = None
        rh = None
        if hands_res.multi_hand_landmarks:
            # Match each detected hand wrist (landmark 0) to Pose left/right wrist (15/16)
            # so handedness matches MediaPipe Holistic (browser) without selfie-flip mismatch.
            pose_lms = pose_res.pose_landmarks.landmark if pose_res.pose_landmarks else None
            for idx_h, hand_lms in enumerate(hands_res.multi_hand_landmarks):
                if pose_lms is not None:
                    hw = hand_lms.landmark[0]
                    lw = pose_lms[15]
                    rw = pose_lms[16]
                    d_left = (hw.x - lw.x) ** 2 + (hw.y - lw.y) ** 2
                    d_right = (hw.x - rw.x) ** 2 + (hw.y - rw.y) ** 2
                    if d_left <= d_right and lh is None:
                        lh = hand_lms
                    elif rh is None:
                        rh = hand_lms
                    elif lh is None:
                        lh = hand_lms
                elif hands_res.multi_handedness and idx_h < len(hands_res.multi_handedness):
                    # Fallback if pose isn't detected
                    label = hands_res.multi_handedness[idx_h].classification[0].label.lower()
                    if label == "right" and lh is None:
                        lh = hand_lms
                    elif rh is None:
                        rh = hand_lms

        return _HolisticResult(
            pose_landmarks=pose_res.pose_landmarks,
            left_hand_landmarks=lh,
            right_hand_landmarks=rh,
        )


def run_extraction(
    cfg,
    augment_train_copies: int = 0,
    max_videos: Optional[int] = None,
    landmarks_only: bool = False,
) -> None:
    """Extract landmarks and RGB crops for all discovered videos and save splits."""
    if not HAS_MEDIAPIPE or mp is None:
        raise RuntimeError(
            "mediapipe is required for feature extraction. Install with: pip install mediapipe"
        )

    raw_dir = Path(cfg.data.raw_dir)
    splits_dir = Path(cfg.data.splits_dir)
    splits_dir.mkdir(parents=True, exist_ok=True)

    subset = getattr(cfg.data, "include_subset", "INCLUDE50")
    df = discover_include_samples(
        raw_dir=raw_dir,
        subset=subset,
        max_classes=cfg.data.num_classes,
    )
    if df.empty:
        logger.error(
            "No videos found in %s. Run `python scripts/download_dataset.py --out %s` first.",
            raw_dir, raw_dir,
        )
        return

    if max_videos:
        df = df.head(max_videos).reset_index(drop=True)

    df = signer_independent_split(
        df,
        train_ratio=cfg.data.split.train,
        val_ratio=cfg.data.split.val,
        test_ratio=cfg.data.split.test,
        seed=cfg.project.seed,
    )

    # Reserve index 0 for IDLE class
    unique_labels = sorted(df["label"].unique().tolist())
    class_names = ["IDLE"] + [lbl for lbl in unique_labels if lbl != "IDLE"]
    label_to_idx = {name: i for i, name in enumerate(class_names)}

    with open(splits_dir / "class_names.json", "w", encoding="utf-8") as f:
        json.dump(class_names, f, indent=2)
    df.to_csv(splits_dir / "manifest.csv", index=False)
    logger.info("Saved class_names.json (%d classes including IDLE) and manifest.csv", len(class_names))

    window_size = cfg.data.window_size
    img_size = cfg.data.img_size
    use_velocity = cfg.landmarks.use_velocity
    normalize = cfg.landmarks.normalize
    aug_cfg = cfg.augmentation

    buckets: Dict[str, Dict[str, List[np.ndarray]]] = {
        s: {"lm": [], "cr": [], "y": []} for s in ("train", "val", "test")
    }

    with _PoseAndHandsDetector() as holistic:
        for _, row in tqdm(df.iterrows(), total=len(df), desc="Extracting INCLUDE features"):
            vpath = Path(row["video_path"])
            split = row["split"]
            cls_idx = label_to_idx[row["label"]]

            try:
                lm_seq, cr_seq = process_video(
                    vpath,
                    holistic,
                    window_size=window_size,
                    img_size=img_size,
                    use_velocity=use_velocity,
                    normalize=normalize,
                )
            except Exception as e:
                logger.warning("Skipping %s: %s", vpath.name, e)
                continue

            buckets[split]["lm"].append(lm_seq)
            if not landmarks_only:
                buckets[split]["cr"].append((cr_seq * 255.0).clip(0, 255).astype(np.uint8))
            buckets[split]["y"].append(cls_idx)

            # Optional offline augmentation for training split
            if split == "train" and aug_cfg.enabled and augment_train_copies > 0:
                for _ in range(augment_train_copies):
                    aug_lm, aug_cr = augment_sample(
                        lm_seq,
                        None if landmarks_only else cr_seq,
                        scale_range=tuple(aug_cfg.scale_range),
                        rotation_range=tuple(aug_cfg.rotation_range),
                        brightness_range=tuple(aug_cfg.brightness_range),
                        speed_jitter_range=tuple(aug_cfg.speed_jitter_range),
                        horizontal_flip=aug_cfg.horizontal_flip,
                        use_velocity=use_velocity,
                    )
                    buckets["train"]["lm"].append(aug_lm)
                    if not landmarks_only and aug_cr is not None:
                        buckets["train"]["cr"].append((aug_cr * 255.0).clip(0, 255).astype(np.uint8))
                    buckets["train"]["y"].append(cls_idx)

    # Add synthetic IDLE (resting zero-landmark) samples so class 0 is represented
    feat_dim = 450 if use_velocity else 225
    for split, count in (("train", 16), ("val", 4), ("test", 4)):
        for _ in range(count):
            buckets[split]["lm"].append(np.zeros((window_size, feat_dim), dtype=np.float32))
            if not landmarks_only:
                buckets[split]["cr"].append(np.zeros((window_size, img_size, img_size, 3), dtype=np.uint8))
            buckets[split]["y"].append(0)

    # Save .npy split files
    for split, data in buckets.items():
        if not data["y"]:
            logger.warning("Split '%s' has 0 samples; skipping save.", split)
            continue
        np.save(splits_dir / f"{split}_landmarks.npy", np.stack(data["lm"]).astype(np.float32))
        if not landmarks_only and data["cr"]:
            np.save(splits_dir / f"{split}_crops.npy", np.stack(data["cr"]).astype(np.uint8))
        np.save(splits_dir / f"{split}_labels.npy", np.array(data["y"], dtype=np.int32))
        logger.info("Saved %s split: %d samples", split, len(data["y"]))


def run_image_folder_extraction(
    cfg,
    image_dir: Path,
    augment_train_copies: int = 2,
    landmarks_only: bool = False,
) -> None:
    """Extract landmarks & 224x224 crops from an image-sequence phrase folder.

    Expected layout:
        <image_dir>/<phrase_name>/<1.png, 2.png, ...>
        (automatically unwraps a single nested wrapper folder if present).
    """
    if not HAS_MEDIAPIPE or mp is None:
        raise RuntimeError("mediapipe is required. Install with: pip install mediapipe")

    IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}

    # Unwrap nested folder e.g. "images for phrases/images for phrases/<class>/"
    subdirs = [d for d in sorted(image_dir.iterdir()) if d.is_dir()]
    if len(subdirs) == 1 and not any(p.suffix.lower() in IMAGE_EXTS for p in subdirs[0].iterdir() if p.is_file()):
        image_dir = subdirs[0]
        subdirs = [d for d in sorted(image_dir.iterdir()) if d.is_dir()]

    if not subdirs:
        logger.error("No class subdirectories found in %s", image_dir)
        return

    splits_dir = Path(cfg.data.splits_dir)
    splits_dir.mkdir(parents=True, exist_ok=True)

    raw_classes = [_clean_gloss_label(d.name) for d in subdirs]
    class_names = ["IDLE"] + [c for c in raw_classes if c != "IDLE"]
    label_to_idx = {name: i for i, name in enumerate(class_names)}

    with open(splits_dir / "class_names.json", "w", encoding="utf-8") as f:
        json.dump(class_names, f, indent=2)
    logger.info("Found %d phrase classes (+ IDLE = %d total) in %s", len(subdirs), len(class_names), image_dir)

    window_size = cfg.data.window_size
    img_size = cfg.data.img_size
    use_velocity = cfg.landmarks.use_velocity
    normalize = cfg.landmarks.normalize
    aug_cfg = cfg.augmentation

    buckets: Dict[str, Dict[str, List[np.ndarray]]] = {
        s: {"lm": [], "cr": [], "y": []} for s in ("train", "val", "test")
    }

    def _sort_key(p: Path):
        m = re.search(r"(\d+)", p.stem)
        return (int(m.group(1)) if m else 0, p.name)

    with _PoseAndHandsDetector() as holistic:
        for class_dir in tqdm(subdirs, desc="Extracting phrase image folders"):
            cls_idx = label_to_idx[_clean_gloss_label(class_dir.name)]
            img_files = sorted(
                [p for p in class_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS],
                key=_sort_key,
            )
            if not img_files:
                continue

            coords_list: List[np.ndarray] = []
            crops_list: List[np.ndarray] = []
            for img_path in img_files:
                bgr = cv2.imread(str(img_path))
                if bgr is None:
                    continue
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                res = holistic.process(rgb)
                pts, bbox_norm = extract_holistic_landmarks(res)
                vec = normalize_to_shoulders(pts) if normalize else pts.reshape(225).astype(np.float32)
                coords_list.append(vec)
                if not landmarks_only:
                    crop = crop_upper_body_and_hands(rgb, bbox_norm, img_size=img_size)
                    crops_list.append((crop * 255.0).clip(0, 255).astype(np.uint8))

            if not coords_list:
                continue

            # Pad if fewer than window_size frames
            while len(coords_list) < window_size:
                coords_list.append(coords_list[-1].copy())
                if not landmarks_only:
                    crops_list.append(crops_list[-1].copy())

            coords_arr = np.stack(coords_list, axis=0)
            crops_arr = np.stack(crops_list, axis=0) if not landmarks_only else None

            # Build sliding 30-frame windows (stride 2)
            starts = list(range(0, len(coords_arr) - window_size + 1, 2))
            if not starts:
                starts = [0]

            windows_lm: List[np.ndarray] = []
            windows_cr: List[Optional[np.ndarray]] = []
            for st in starts:
                c_win = coords_arr[st : st + window_size]
                lm_win = compute_velocity(c_win) if use_velocity else c_win
                cr_win = crops_arr[st : st + window_size] if crops_arr is not None else None
                windows_lm.append(lm_win)
                windows_cr.append(cr_win)

            # Split windows: last -> test, second-to-last -> val, rest -> train
            if len(windows_lm) >= 3:
                train_indices = list(range(len(windows_lm) - 2))
                val_indices = [len(windows_lm) - 2]
                test_indices = [len(windows_lm) - 1]
            else:
                train_indices = [0]
                val_indices = [0]
                test_indices = [0]

            for idx in train_indices:
                lm_seq, cr_seq = windows_lm[idx], windows_cr[idx]
                buckets["train"]["lm"].append(lm_seq)
                if not landmarks_only and cr_seq is not None:
                    buckets["train"]["cr"].append(cr_seq)
                buckets["train"]["y"].append(cls_idx)
                if aug_cfg.enabled and augment_train_copies > 0:
                    for _ in range(augment_train_copies):
                        aug_lm, aug_cr = augment_sample(
                            lm_seq,
                            cr_seq,
                            scale_range=tuple(aug_cfg.scale_range),
                            rotation_range=tuple(aug_cfg.rotation_range),
                            brightness_range=tuple(aug_cfg.brightness_range),
                            speed_jitter_range=tuple(aug_cfg.speed_jitter_range),
                            horizontal_flip=aug_cfg.horizontal_flip,
                            use_velocity=use_velocity,
                        )
                        buckets["train"]["lm"].append(aug_lm)
                        if not landmarks_only and aug_cr is not None:
                            buckets["train"]["cr"].append(aug_cr.astype(np.uint8))
                        buckets["train"]["y"].append(cls_idx)

            for idx in val_indices:
                buckets["val"]["lm"].append(windows_lm[idx])
                if not landmarks_only and windows_cr[idx] is not None:
                    buckets["val"]["cr"].append(windows_cr[idx])
                buckets["val"]["y"].append(cls_idx)

            for idx in test_indices:
                buckets["test"]["lm"].append(windows_lm[idx])
                if not landmarks_only and windows_cr[idx] is not None:
                    buckets["test"]["cr"].append(windows_cr[idx])
                buckets["test"]["y"].append(cls_idx)

    # Add synthetic IDLE (resting zero-landmark) samples so class 0 is represented
    feat_dim = 450 if use_velocity else 225
    for split, count in (("train", 12), ("val", 2), ("test", 2)):
        for _ in range(count):
            buckets[split]["lm"].append(np.zeros((window_size, feat_dim), dtype=np.float32))
            if not landmarks_only:
                buckets[split]["cr"].append(np.zeros((window_size, img_size, img_size, 3), dtype=np.uint8))
            buckets[split]["y"].append(0)

    for split, data in buckets.items():
        if not data["y"]:
            continue
        np.save(splits_dir / f"{split}_landmarks.npy", np.stack(data["lm"]).astype(np.float32))
        if not landmarks_only and data["cr"]:
            np.save(splits_dir / f"{split}_crops.npy", np.stack(data["cr"]).astype(np.uint8))
        np.save(splits_dir / f"{split}_labels.npy", np.array(data["y"], dtype=np.int32))
        logger.info("Saved %s split: %d samples", split, len(data["y"]))


def run_realsign_extraction(
    cfg,
    realsign_dir: Path,
    landmarks_only: bool = True,
    max_per_class: Optional[int] = None,
) -> None:
    """Extract landmarks (and optional crops) from RealSign A-Z dataset.

    Expected layout:
        <realsign_dir>/Training/<A-Z>/*.jpg|png
        <realsign_dir>/Validation/<A-Z>/*.jpg|png
        <realsign_dir>/Testing/<A-Z>/*.jpg|png
    Each static alphabet image is converted into a 30-frame sequence.
    """
    if not HAS_MEDIAPIPE or mp is None:
        raise RuntimeError("mediapipe is required. Install with: pip install mediapipe")

    IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
    split_folders = {"train": "Training", "val": "Validation", "test": "Testing"}

    train_root = realsign_dir / "Training"
    if not train_root.exists():
        logger.error(
            "RealSign Training folder not found at %s. "
            "Note: the GitHub repo only contains README/LICENSE; extract Dataset.zip into %s first.",
            train_root, realsign_dir,
        )
        return

    splits_dir = Path(cfg.data.splits_dir)
    splits_dir.mkdir(parents=True, exist_ok=True)

    raw_classes = sorted([d.name.upper() for d in train_root.iterdir() if d.is_dir()])
    class_names = ["IDLE"] + [c for c in raw_classes if c != "IDLE"]
    label_to_idx = {name: i for i, name in enumerate(class_names)}

    with open(splits_dir / "class_names.json", "w", encoding="utf-8") as f:
        json.dump(class_names, f, indent=2)

    window_size = cfg.data.window_size
    img_size = cfg.data.img_size
    use_velocity = cfg.landmarks.use_velocity
    normalize = cfg.landmarks.normalize

    buckets: Dict[str, Dict[str, List[np.ndarray]]] = {
        s: {"lm": [], "cr": [], "y": []} for s in ("train", "val", "test")
    }

    with _PoseAndHandsDetector() as holistic:
        for split, folder_name in split_folders.items():
            split_root = realsign_dir / folder_name
            if not split_root.exists():
                continue
            for cls_dir in sorted(split_root.iterdir()):
                if not cls_dir.is_dir():
                    continue
                cls_name = cls_dir.name.upper()
                if cls_name not in label_to_idx:
                    continue
                cls_idx = label_to_idx[cls_name]
                imgs = [p for p in sorted(cls_dir.iterdir()) if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
                if max_per_class:
                    imgs = imgs[:max_per_class]

                for img_path in tqdm(imgs, desc=f"RealSign {folder_name}/{cls_name}", leave=False):
                    bgr = cv2.imread(str(img_path))
                    if bgr is None:
                        continue
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    res = holistic.process(rgb)
                    pts, bbox_norm = extract_holistic_landmarks(res)
                    vec = normalize_to_shoulders(pts) if normalize else pts.reshape(225).astype(np.float32)

                    # Repeat static frame across window_size frames
                    coords_seq = np.repeat(vec[np.newaxis, :], window_size, axis=0)
                    lm_seq = compute_velocity(coords_seq) if use_velocity else coords_seq
                    buckets[split]["lm"].append(lm_seq)
                    if not landmarks_only:
                        crop = crop_upper_body_and_hands(rgb, bbox_norm, img_size=img_size)
                        cr_u8 = (crop * 255.0).clip(0, 255).astype(np.uint8)
                        buckets[split]["cr"].append(np.repeat(cr_u8[np.newaxis, :, :, :], window_size, axis=0))
                    buckets[split]["y"].append(cls_idx)

    feat_dim = 450 if use_velocity else 225
    for split, count in (("train", 20), ("val", 5), ("test", 5)):
        for _ in range(count):
            buckets[split]["lm"].append(np.zeros((window_size, feat_dim), dtype=np.float32))
            if not landmarks_only:
                buckets[split]["cr"].append(np.zeros((window_size, img_size, img_size, 3), dtype=np.uint8))
            buckets[split]["y"].append(0)

    for split, data in buckets.items():
        if not data["y"]:
            continue
        np.save(splits_dir / f"{split}_landmarks.npy", np.stack(data["lm"]).astype(np.float32))
        if not landmarks_only and data["cr"]:
            np.save(splits_dir / f"{split}_crops.npy", np.stack(data["cr"]).astype(np.uint8))
        np.save(splits_dir / f"{split}_labels.npy", np.array(data["y"], dtype=np.int32))
        logger.info("Saved RealSign %s split: %d samples", split, len(data["y"]))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract INCLUDE, RealSign, or image-phrase landmarks & RGB crops.")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--subset", type=str, default=None, help="INCLUDE50 | INCLUDE")
    parser.add_argument("--image-dir", type=str, default=None, help="Path to phrase image folder dataset.")
    parser.add_argument("--raw-dir", type=str, default=None, help="Override raw video directory.")
    parser.add_argument("--realsign-dir", type=str, default=None, help="Path to RealSign Training/Validation/Testing folder.")
    parser.add_argument("--landmarks-only", action="store_true", help="Skip RGB crop saving to save RAM/disk.")
    parser.add_argument("--augment-train", type=int, default=0, help="Augmented copies per train clip.")
    parser.add_argument("--max-videos", type=int, default=None, help="Cap total videos (for quick tests).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    if args.subset:
        cfg.data.include_subset = args.subset
    if args.raw_dir:
        cfg.data.raw_dir = args.raw_dir
    if args.realsign_dir:
        run_realsign_extraction(cfg, Path(args.realsign_dir), landmarks_only=args.landmarks_only)
    elif args.image_dir:
        run_image_folder_extraction(
            cfg,
            Path(args.image_dir),
            augment_train_copies=args.augment_train or 2,
            landmarks_only=args.landmarks_only,
        )
    else:
        run_extraction(
            cfg,
            augment_train_copies=args.augment_train,
            max_videos=args.max_videos,
            landmarks_only=args.landmarks_only,
        )


if __name__ == "__main__":
    main()
