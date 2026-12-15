"""
scripts/download_dataset.py
===========================
Download and organize the AI4Bharat INCLUDE (Indian Sign Language) dataset.

Sources:
    - Official GitHub repo (metadata, train/test split CSVs, INCLUDE-50 lists):
      https://github.com/AI4Bharat/INCLUDE.git
    - Official Zenodo archive (raw video zip files):
      https://zenodo.org/api/records/4010759

Usage:
    # 1. Clone metadata repo + download only selected Zenodo categories (or all)
    python scripts/download_dataset.py --out data/raw/INCLUDE

    # 2. Metadata only (useful if downloading videos manually)
    python scripts/download_dataset.py --metadata-only --out data/raw/INCLUDE

    # 3. Download specific zip files (e.g. Greetings, Pronouns)
    python scripts/download_dataset.py --out data/raw/INCLUDE --filter Greetings Pronouns
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path
from typing import List, Optional

from tqdm import tqdm

# Add project root to path
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.utils.logger import get_logger

logger = get_logger("download_dataset")

INCLUDE_REPO_URL = "https://github.com/AI4Bharat/INCLUDE.git"
ZENODO_RECORD_API = "https://zenodo.org/api/records/4010759"


def clone_include_metadata(dest_dir: Path) -> Path:
    """Clone AI4Bharat/INCLUDE repository for official split CSVs and docs."""
    repo_dir = dest_dir / "INCLUDE_repo"
    if repo_dir.exists() and (repo_dir / ".git").exists():
        logger.info("AI4Bharat/INCLUDE repo already exists at %s", repo_dir)
        return repo_dir

    dest_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Cloning %s into %s ...", INCLUDE_REPO_URL, repo_dir)
    subprocess.run(
        ["git", "clone", "--depth", "1", INCLUDE_REPO_URL, str(repo_dir)],
        check=True,
    )
    logger.info("Cloned AI4Bharat/INCLUDE metadata repository.")
    return repo_dir


def _fetch_json(url: str) -> dict:
    """Fetch JSON via curl.exe (avoids Zenodo urllib 403) with urllib fallback."""
    try:
        res = subprocess.run(
            ["curl.exe", "-sSL", "--fail", url],
            capture_output=True,
            text=True,
            check=True,
        )
        return json.loads(res.stdout)
    except Exception:
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
                "Accept": "application/json",
            },
        )
        with urllib.request.urlopen(req) as resp:
            return json.loads(resp.read().decode("utf-8"))


def _download_with_progress(url: str, dest_file: Path, max_retries: int = 5) -> None:
    """Stream a file download using curl.exe with automatic resume retries."""
    import time

    for attempt in range(1, max_retries + 1):
        try:
            subprocess.run(
                [
                    "curl.exe", "-L", "-C", "-", "--fail", "--progress-bar",
                    "--retry", "3", "--retry-delay", "3",
                    "-o", str(dest_file), url,
                ],
                check=True,
            )
            return
        except subprocess.CalledProcessError as e:
            if attempt < max_retries:
                logger.warning(
                    "curl.exe interrupted (exit %s, attempt %d/%d). Resuming in 3s...",
                    e.returncode, attempt, max_retries,
                )
                time.sleep(3)
            else:
                raise RuntimeError(
                    f"Download failed after {max_retries} attempts for {dest_file.name}"
                ) from e


def download_zenodo_videos(
    dest_dir: Path,
    filters: Optional[List[str]] = None,
    keep_zips: bool = False,
) -> None:
    """Fetch file list from Zenodo record 4010759, download, and extract."""
    logger.info("Fetching Zenodo metadata from %s ...", ZENODO_RECORD_API)
    metadata = _fetch_json(ZENODO_RECORD_API)

    files = metadata.get("files", [])
    if not files:
        logger.warning("No files returned from Zenodo API.")
        return

    zips_dir = dest_dir / "_zips"
    videos_dir = dest_dir / "videos"
    zips_dir.mkdir(parents=True, exist_ok=True)
    videos_dir.mkdir(parents=True, exist_ok=True)

    selected = []
    for item in files:
        fname = item.get("key", "")
        if not fname.lower().endswith(".zip"):
            continue
        if filters:
            if not any(flt.lower() in fname.lower() for flt in filters):
                continue
        selected.append(item)

    logger.info("Found %d archive(s) to download.", len(selected))

    for item in selected:
        fname = item["key"]
        url = item["links"]["self"]
        zip_path = zips_dir / fname
        done_marker = zips_dir / f"{fname}.done"
        extract_target = videos_dir / Path(fname).stem

        if done_marker.exists() or (extract_target.exists() and any(extract_target.rglob("*"))):
            logger.info("Skipping %s (already extracted)", fname)
            continue

        if not zip_path.exists():
            logger.info("Downloading %s ...", fname)
        else:
            logger.info("Resuming / verifying %s ...", fname)
        _download_with_progress(url, zip_path)

        logger.info("Extracting %s -> %s ...", fname, videos_dir)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(videos_dir)

        done_marker.touch()
        if not keep_zips and zip_path.exists():
            zip_path.unlink()

    logger.info("Dataset download & extraction complete in %s", videos_dir)


def download_hf_dataset(repo_id: str, dest_dir: Path) -> Path:
    """Download a Hugging Face video dataset (e.g. Vaibhav-2876/isl-isolated-40words)."""
    from huggingface_hub import snapshot_download

    dest_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading Hugging Face dataset %s -> %s ...", repo_id, dest_dir)
    snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        local_dir=str(dest_dir),
        allow_patterns=["*.mp4", "*.json", "*.parquet", "*.csv"],
    )
    logger.info("Hugging Face dataset download complete: %s", dest_dir)
    return dest_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download and organize INCLUDE or Hugging Face ISL datasets.",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="data/raw/INCLUDE",
        help="Target directory for dataset (default: data/raw/INCLUDE)",
    )
    parser.add_argument(
        "--hf-dataset",
        type=str,
        default=None,
        help="Hugging Face dataset repo ID (e.g. Vaibhav-2876/isl-isolated-40words).",
    )
    parser.add_argument(
        "--metadata-only",
        action="store_true",
        help="Only clone the AI4Bharat/INCLUDE GitHub repo (skip Zenodo video zips).",
    )
    parser.add_argument(
        "--filter",
        type=str,
        nargs="+",
        default=None,
        help="Only download Zenodo zip files matching these substrings (e.g. Greetings Pronouns).",
    )
    parser.add_argument(
        "--keep-zips",
        action="store_true",
        help="Keep downloaded .zip archives after extraction.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dest = Path(args.out)

    if args.hf_dataset:
        download_hf_dataset(args.hf_dataset, dest)
        return

    clone_include_metadata(dest)
    if not args.metadata_only:
        download_zenodo_videos(dest, filters=args.filter, keep_zips=args.keep_zips)
    else:
        logger.info("Metadata-only mode: skipped Zenodo video downloads.")


if __name__ == "__main__":
    main()
