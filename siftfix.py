#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
siftfix.py – Multi-metric deduplication to catch slight angle variations

UPDATED BEHAVIOR: Now more aggressive to catch "slight angle variations of same shot"
  ✗ DROP: Same angle retakes AND slight angle variations (small repositioning)
  ✓ KEEP: Clearly different angles/perspectives

Strategy (ADJUSTED for angle variations):
  • SIFT > 300: Same/similar angle → DROP FIRST (high confidence)
  • SIFT 80-300: Ambiguous zone → Use composite score (threshold 0.48)
  • SIFT < 80: Clearly different angle → KEEP (unless other metrics very high)
  • CLIP weight INCREASED (0.30): Semantic similarity catches same room with angle changes
  • Thresholds LOWERED: More aggressive duplicate detection

IMPORTANT: Drops the EARLIER/FIRST image in duplicate pairs (keeps the refined shot)

Current weights (tuned for slight angle variations):
  • SIFT: 0.35 - Feature matching (lower weight since angles vary)
  • CLIP: 0.30 - Semantic similarity (PRIMARY - catches same room/scene)
  • MTB: 0.15 - Luminance patterns
  • PDQ: 0.15 - Perceptual hash
  • SSIM: 0.05 - Structural similarity

------------------------------------------------------------
Dependencies
------------------------------------------------------------
    pip install opencv-python-headless numpy pillow
    pip install scikit-image           # <-- for SSIM
    pip install pdqhash-lite           # <-- optional PDQ
    pip install open_clip_torch torch  # <-- only if you enable CLIP
"""

from __future__ import annotations

import logging
from imagehash import phash, average_hash, dhash
from PIL import Image
import os
import io
import sys
import threading
from datetime import datetime
from pathlib import Path
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Tuple, Dict, Any, Optional

import cv2
import numpy as np

# ─── optional deps ────────────────────────────────────────────────────────────
try:
    import pdqhash
except ImportError:
    pdqhash = None

try:
    from skimage.metrics import structural_similarity as _ssim
except ImportError:
    _ssim = None

try:
    from PIL import Image
    _pil_available = True
except ImportError:
    _pil_available = False

USE_CLIP = True
if USE_CLIP:
    try:
        import torch, open_clip
        _clip_model = _clip_pre = _clip_device = None
        _clip_lock = threading.Lock()
    except ImportError:
        USE_CLIP = False

# ─── logging ──────────────────────────────────────────────────────────────────
logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")

# ─── experiment logging ───────────────────────────────────────────────────────
EXPERIMENT_LOG_FILE = "experiment_logs.md"

class ExperimentLogger:
    """Captures log output and writes experiment results to markdown"""

    def __init__(self):
        self.log_capture = io.StringIO()
        self.handler: Optional[logging.Handler] = None
        self.comparison_results: List[Dict[str, Any]] = []
        self.input_count = 0
        self.output_count = 0

    def start_capture(self) -> None:
        self.handler = logging.StreamHandler(self.log_capture)
        self.handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
        logger.addHandler(self.handler)

    def stop_capture(self) -> str:
        if self.handler:
            logger.removeHandler(self.handler)
        return self.log_capture.getvalue()

    def add_comparison(self, img_a: str, img_b: str, mtb: float, edge: float,
                       ssim: float, clip: float, pdq_hd: int, sift_matches: int,
                       score: float, dropped: bool, drop_reason: str) -> None:
        self.comparison_results.append({
            "img_a": Path(img_a).stem,
            "img_b": Path(img_b).stem,
            "mtb": mtb,
            "edge": edge,
            "ssim": ssim,
            "clip": clip,
            "pdq_hd": pdq_hd,
            "sift_matches": sift_matches,
            "score": score,
            "dropped": dropped,
            "drop_reason": drop_reason
        })

    def write_experiment_log(self, experiment_name: str, terminal_output: str, log_file: str) -> None:
        log_path = Path(log_file)

        # Build the complete markdown file
        entry = f"""# {experiment_name}

**Date:** {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}

## Configuration (SIFT-Focused Approach)

| Parameter | Value | Note |
|-----------|-------|------|
| USE_CLIP | {USE_CLIP} | |
| WEIGHT_SIFT | {WEIGHT_SIFT} | 🔥 **PRIMARY** (was 0.15) |
| WEIGHT_MTB | {WEIGHT_MTB} | Reduced (was 0.4) |
| WEIGHT_CLIP | {WEIGHT_CLIP} | Reduced (was 0.2) - not angle-aware |
| WEIGHT_PDQ | {WEIGHT_PDQ} | Reduced |
| WEIGHT_SSIM | {WEIGHT_SSIM} | Reduced |
| COMPOSITE_DUP_THRESHOLD | {COMPOSITE_DUP_THRESHOLD} | Stricter (was 0.55) |
| SIFT_HIGH_GATE | {SIFT_HIGH_GATE} | Auto-drop if exceeded |
| SIFT_LOW_GATE | {SIFT_LOW_GATE} | Auto-keep if below (unless extreme) |
| MTB_HARD_FLOOR | {MTB_HARD_FLOOR} | |
| PDQ_HD_CEIL | {PDQ_HD_CEIL} | |

## SIFT-Based Decision Logic (ADJUSTED for slight angle variations)

```
SIFT > 300:        Same/similar angle → DROP FIRST (keep refined shot)
SIFT 80-300:       Ambiguous → Use composite score (threshold 0.48) → DROP FIRST if dup
SIFT < 80:         Clearly different angle → KEEP (unless composite > 0.70)

CLIP weight = 0.30 (PRIMARY): Catches same room/scene with angle variations
Composite threshold = 0.48: More aggressive detection of slight variations

NOTE: When duplicates detected, FIRST/EARLIER image is dropped (photographer refines shot)
```

## Results

| Image A | Image B | MTB % | Edge % | SSIM % | CLIP % | PDQ HD | SIFT | SCORE | Decision | Reason |
|---------|---------|-------|--------|--------|--------|--------|------|-------|----------|--------|
"""
        for r in self.comparison_results:
            dropped_str = f"DROP ({r['drop_reason']})" if r["dropped"] else "KEEP"
            if not r["dropped"] and r["drop_reason"]:
                dropped_str = f"KEEP ({r['drop_reason']})"
            entry += f"| {r['img_a']} | {r['img_b']} | {r['mtb']:.1f} | {r['edge']:.1f} | {r['ssim']:.1f} | {r['clip']:.1f} | {r['pdq_hd']} | {r['sift_matches']} | {r['score']:.2f} | {dropped_str} | |\n"

        entry += f"""
## Summary

- **Input:** {self.input_count} groups
- **Output:** {self.output_count} groups
- **Duplicates removed:** {self.input_count - self.output_count}

## Terminal Output

```
{terminal_output.strip()}
```
"""
        # Write to file (overwrite)
        with open(log_path, "w", encoding="utf-8") as f:
            f.write(entry)

        logger.info(f"Experiment logged to {log_path}")

_experiment_logger: Optional[ExperimentLogger] = None

# ─── tuning knobs (SIFT-FOCUSED) ──────────────────────────────────────────────
MTB_SIZE, EDGE_SIZE, SSIM_SIZE = 640, 640, 320
BLUR_SIZE, CANNY1, CANNY2 = 5, 50, 150
USE_AUTO_CANNY, SIGMA, USE_CLAHE = True, 0.33, True

# safety guardrails - RELAXED to catch slight angle variations
MTB_HARD_FLOOR = 45.0  # Lowered from 58.0
PDQ_HD_CEIL    = 125   # Lowered from 140

# ADJUSTED weights to prioritize semantic similarity (CLIP) for slight angle variations
WEIGHT_SIFT = 0.35  # Reduced from 0.5 (slight angles have lower SIFT)
WEIGHT_MTB  = 0.15  # Reduced from 0.2
WEIGHT_CLIP = 0.30  # INCREASED from 0.15 (same room/scene even with angle change)
WEIGHT_PDQ  = 0.15  # Increased from 0.1
WEIGHT_SSIM = 0.05  # Keep low

# Balanced threshold to catch duplicates while reducing false positives
COMPOSITE_DUP_THRESHOLD = 0.52  # Raised from 0.48 to reduce false positives

# SIFT gating thresholds - ADJUSTED for angle variations
SIFT_HIGH_GATE = 500   # OPTION 1-4: Raised for better precision
SIFT_LOW_GATE = 80     # Lowered from 150 (narrower "different angle" zone)

# aerial photo settings - ADJUSTED for slight angle variations
AERIAL_WEIGHT_SIFT = 0.30  # Lowered (angle changes common in aerial)
AERIAL_WEIGHT_MTB  = 0.15
AERIAL_WEIGHT_CLIP = 0.35  # Increased for semantic similarity
AERIAL_WEIGHT_PDQ  = 0.15
AERIAL_WEIGHT_SSIM = 0.05
AERIAL_COMPOSITE_DUP_THRESHOLD = 0.46  # Raised from 0.42 to reduce false positives
AERIAL_SIFT_HIGH_GATE = 250  # Lowered
AERIAL_SIFT_LOW_GATE = 70    # Lowered
AERIAL_MTB_HARD_FLOOR = 40.0 # More relaxed
AERIAL_PDQ_HD_CEIL = 120     # Stricter

MAX_WORKERS = 16

# ─── helpers: I/O / resize / CLAHE / metadata ─────────────────────────────────
@lru_cache(maxsize=512)
def _load_gray(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise IOError(f"Failed to read {path}")
    return img

def _resize_keep_aspect(img: np.ndarray, target: int) -> np.ndarray:
    h, w = img.shape[:2]
    if max(h, w) <= target:
        return img
    scale = target / max(h, w)
    new_w, new_h = int(w*scale), int(h*scale)
    return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)

def _resize_to_exact_size(img: np.ndarray, target_size: int) -> np.ndarray:
    """Resize image to exact target size by cropping to square, no padding"""
    h, w = img.shape[:2]
    if h == target_size and w == target_size:
        return img

    scale = target_size / max(h, w)
    new_h, new_w = int(h * scale), int(w * scale)

    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)

    if new_h != new_w:
        min_dim = min(new_h, new_w)
        start_h = (new_h - min_dim) // 2
        start_w = (new_w - min_dim) // 2
        resized = resized[start_h:start_h+min_dim, start_w:start_w+min_dim]

    if resized.shape[0] != target_size or resized.shape[1] != target_size:
        resized = cv2.resize(resized, (target_size, target_size), interpolation=cv2.INTER_AREA)

    return resized

def _apply_clahe(img: np.ndarray) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(img)

# ─── metadata extraction ──────────────────────────────────────────────────────
def _is_aerial(path: str, metadata_dict: Dict[str, Dict[str, Any]]) -> bool:
    """Check if photo is aerial (drone/aircraft) based on filename and metadata"""
    filename = os.path.basename(path).upper()
    make = metadata_dict.get(path, {}).get('make', '')
    model = metadata_dict.get(path, {}).get('model', '')
    if 'DJI' in filename or (make and ('DJI' in make.upper() or ('HASSELBLAD' in make.upper() and model and 'X1D' not in model.upper()) or 'AUTEL ROBOTICS' in make.upper())):
        return True
    return False

# ─── bitmap / edge / SSIM ─────────────────────────────────────────────────────
def _compute_mtb(gray: np.ndarray) -> np.ndarray:
    return gray > np.median(gray)

def _compute_edges(gray: np.ndarray) -> np.ndarray:
    if BLUR_SIZE > 0:
        gray = cv2.medianBlur(gray, BLUR_SIZE)
    c1, c2 = CANNY1, CANNY2
    if USE_AUTO_CANNY:
        v = np.median(gray)
        c1 = int(max(0, (1.0 - SIGMA) * v))
        c2 = int(min(255, (1.0 + SIGMA) * v))
    return (cv2.Canny(gray, c1, c2) > 0)

def overlap_percent(a: np.ndarray, b: np.ndarray) -> float:
    if a.sum() == 0 or b.sum() == 0:
        return 0.0
    return 100.0 * np.logical_and(a, b).sum() / min(a.sum(), b.sum())

def _compute_ssim(gA: np.ndarray, gB: np.ndarray) -> float:
    """Return SSIM in 0–100 (%). 0 if skimage unavailable."""
    if _ssim is None:
        return 0.0
    H, W = max(gA.shape[0], gB.shape[0]), max(gA.shape[1], gB.shape[1])
    padA = np.pad(gA, ((0, H-gA.shape[0]), (0, W-gA.shape[1])), constant_values=0)
    padB = np.pad(gB, ((0, H-gB.shape[0]), (0, W-gB.shape[1])), constant_values=0)
    return 100.0 * float(_ssim(padA, padB, data_range=255))

# ─── PDQ helpers ──────────────────────────────────────────────────────────────
def _pdq_bits(path: str) -> Optional[np.ndarray]:
    if pdqhash is None:
        return None
    try:
        from PIL import Image
        bits, _ = pdqhash.compute(np.asarray(Image.open(path).convert("RGB")))
        return np.array(bits, np.uint8)
    except Exception:
        return None

def _pdq_hd(a: np.ndarray, b: np.ndarray) -> int:
    if a is None or b is None or a.shape != b.shape:
        return 999
    return int(np.count_nonzero(a ^ b))

# ─── CLIP helpers ─────────────────────────────────────────────────────────────
_clip_failed = False

def _safe_clip_embed(path: str) -> Optional[np.ndarray]:
    if not USE_CLIP:
        return None
    global _clip_model, _clip_pre, _clip_device, _clip_failed

    if _clip_failed:
        return None

    try:
        import PIL.Image as Image
        if _clip_model is None:
            with _clip_lock:
                if _clip_model is None:
                    if torch.cuda.is_available():
                        try:
                            _clip_device = "cuda"
                            _clip_model, _clip_pre, _ = open_clip.create_model_and_transforms(
                                "ViT-B-32", pretrained="openai", device=_clip_device)
                            _clip_model.eval()
                            test_tensor = torch.randn(1, 3, 224, 224).to(_clip_device)
                            with torch.no_grad():
                                test_emb = _clip_model.encode_image(test_tensor)
                            logger.info(f"CLIP model loaded on CUDA successfully")
                        except Exception as cuda_err:
                            logger.warning(f"CLIP CUDA failed ({cuda_err}), falling back to CPU")
                            _clip_device = "cpu"
                            _clip_model, _clip_pre, _ = open_clip.create_model_and_transforms(
                                "ViT-B-32", pretrained="openai", device=_clip_device)
                            _clip_model.eval()
                            logger.info(f"CLIP model loaded on CPU successfully")
                    else:
                        _clip_device = "cpu"
                        _clip_model, _clip_pre, _ = open_clip.create_model_and_transforms(
                            "ViT-B-32", pretrained="openai", device=_clip_device)
                        _clip_model.eval()
                        logger.info(f"CLIP model loaded on CPU (CUDA not available)")

        img = Image.open(path).convert("RGB")
        t = _clip_pre(img).unsqueeze(0).to(_clip_device)
        with torch.no_grad():
            emb = _clip_model.encode_image(t).cpu().squeeze()

        if emb is None or emb.numel() == 0 or torch.isnan(emb).any():
            logger.error(f"CLIP produced invalid embedding for {path}")
            return None

        return (emb / (emb.norm() + 1e-8)).numpy()
    except Exception as e:
        logger.error(f"CLIP embedding failed for {path}: {e}")
        if "CUDA" in str(e) or "device" in str(e).lower():
            logger.error("CLIP appears to have device issues, disabling for this session")
            _clip_failed = True
        return None

def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    if a is None or b is None:
        return 0.0
    return float(np.dot(a, b))

# ─── SIFT helpers ─────────────────────────────────────────────────────────────
def _compute_sift_matches(path_a: str, path_b: str, min_matches: int = 50) -> int:
    """
    Compute SIFT feature matches between two images.
    Returns the number of good matches after Lowe's ratio test.
    """
    try:
        img1 = cv2.imread(path_a, cv2.IMREAD_GRAYSCALE)
        img2 = cv2.imread(path_b, cv2.IMREAD_GRAYSCALE)

        if img1 is None or img2 is None:
            return 0

        sift = cv2.SIFT_create()
        kp1, des1 = sift.detectAndCompute(img1, None)
        kp2, des2 = sift.detectAndCompute(img2, None)

        if des1 is None or des2 is None or len(des1) < 2 or len(des2) < 2:
            return 0

        FLANN_INDEX_KDTREE = 1
        index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
        search_params = dict(checks=50)
        flann = cv2.FlannBasedMatcher(index_params, search_params)

        matches = flann.knnMatch(des1, des2, k=2)

        good_matches = []
        for match_pair in matches:
            if len(match_pair) == 2:
                m, n = match_pair
                if m.distance < 0.7 * n.distance:
                    good_matches.append(m)

        return len(good_matches)
    except Exception as e:
        logger.debug(f"SIFT computation failed for {path_a} vs {path_b}: {e}")
        return 0

# ─── metric worker & cache ────────────────────────────────────────────────────
def _metric_worker(path: str) -> Dict[str, Any]:
    gray = _load_gray(path)
    if USE_CLAHE:
        gray = _apply_clahe(gray)

    return dict(
        path=path,
        filename=Path(path).name,
        mtb=_compute_mtb(_resize_to_exact_size(gray, MTB_SIZE)),
        edges=_compute_edges(_resize_to_exact_size(gray, EDGE_SIZE)),
        gray_ssim=_resize_keep_aspect(gray, SSIM_SIZE),
        pdq=_pdq_bits(path),
        clip=_safe_clip_embed(path)
    )

_metric_store: Dict[str, Dict[str, Any]] = {}

@lru_cache(maxsize=4096)
def _pair_sim(path_a: str, path_b: str) -> Tuple[float, float, int, float, float, int]:
    """Return (mtb %, edge %, PDQ-HD, SSIM %, CLIP %, SIFT matches)"""
    mA, mB = _metric_store[path_a], _metric_store[path_b]

    if mA["mtb"].shape != mB["mtb"].shape:
        logger.warning("MTB shape mismatch: %s vs %s", mA["mtb"].shape, mB["mtb"].shape)
        return 0.0, 0.0, 999, 0.0, 0.0, 0
    if mA["edges"].shape != mB["edges"].shape:
        logger.warning("Edge shape mismatch: %s vs %s", mA["edges"].shape, mB["edges"].shape)
        return 0.0, 0.0, 999, 0.0, 0.0, 0

    mtb  = overlap_percent(mA["mtb"],   mB["mtb"])
    edge = overlap_percent(mA["edges"], mB["edges"])
    hd   = _pdq_hd(mA["pdq"],           mB["pdq"])
    ssim = _compute_ssim(mA["gray_ssim"], mB["gray_ssim"])
    clip = 100.0 * _cosine(mA["clip"],     mB["clip"])
    sift_matches = _compute_sift_matches(path_a, path_b)
    return mtb, edge, hd, ssim, clip, sift_matches

# ─── main deduper (SIFT-FOCUSED) ──────────────────────────────────────────────

def get_phash_similarity(img1_path: str, img2_path: str) -> dict:
    """
    Calculate perceptual hash similarity between two images.

    Returns dict with:
    - phash: pHash similarity (0-1)
    - ahash: Average hash similarity (0-1)
    - dhash: Difference hash similarity (0-1)
    - average: Average of all three (0-1)
    """
    try:
        img1 = Image.open(img1_path)
        img2 = Image.open(img2_path)

        # Calculate multiple hash types for robustness
        phash1 = phash(img1, hash_size=8)
        phash2 = phash(img2, hash_size=8)
        phash_sim = 1 - (phash1 - phash2) / 64.0

        ahash1 = average_hash(img1, hash_size=8)
        ahash2 = average_hash(img2, hash_size=8)
        ahash_sim = 1 - (ahash1 - ahash2) / 64.0

        dhash1 = dhash(img1, hash_size=8)
        dhash2 = dhash(img2, hash_size=8)
        dhash_sim = 1 - (dhash1 - dhash2) / 64.0

        avg_sim = (phash_sim + ahash_sim + dhash_sim) / 3.0

        return {
            'phash': phash_sim,
            'ahash': ahash_sim,
            'dhash': dhash_sim,
            'average': avg_sim
        }
    except Exception as e:
        logger.warning(f"pHash calculation failed: {e}")
        return {
            'phash': 0.0,
            'ahash': 0.0,
            'dhash': 0.0,
            'average': 0.0
        }



def get_phash_similarity(img1_path: str, img2_path: str) -> dict:
    """
    Calculate perceptual hash similarity between two images.

    Returns dict with:
    - phash: pHash similarity (0-1)
    - ahash: Average hash similarity (0-1)
    - dhash: Difference hash similarity (0-1)
    - average: Average of all three (0-1)
    """
    try:
        img1 = Image.open(img1_path)
        img2 = Image.open(img2_path)

        # Calculate multiple hash types for robustness
        phash1 = phash(img1, hash_size=8)
        phash2 = phash(img2, hash_size=8)
        phash_sim = 1 - (phash1 - phash2) / 64.0

        ahash1 = average_hash(img1, hash_size=8)
        ahash2 = average_hash(img2, hash_size=8)
        ahash_sim = 1 - (ahash1 - ahash2) / 64.0

        dhash1 = dhash(img1, hash_size=8)
        dhash2 = dhash(img2, hash_size=8)
        dhash_sim = 1 - (dhash1 - dhash2) / 64.0

        avg_sim = (phash_sim + ahash_sim + dhash_sim) / 3.0

        return {
            'phash': phash_sim,
            'ahash': ahash_sim,
            'dhash': dhash_sim,
            'average': avg_sim
        }
    except Exception as e:
        logger.warning(f"pHash calculation failed: {e}")
        return {
            'phash': 0.0,
            'ahash': 0.0,
            'dhash': 0.0,
            'average': 0.0
        }


def remove_near_duplicates(
    groups: List[List[str]],
    deduplication_flag: int = 0,
    metadata_dict: Dict[str, Dict[str, Any]] = None,
    threshold: float = 0.0,
    full_scan: bool = False
) -> List[List[str]]:
    if deduplication_flag != 1 or len(groups) < 2:
        return groups

    mids = [g[len(g)//2] for g in groups]
    logger.info("[STEP] Pre-computing metrics for %d middles…", len(mids))
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        for fut in as_completed(pool.submit(_metric_worker, p) for p in mids):
            m = fut.result()
            _metric_store[m["path"]] = m

    if metadata_dict is None:
        logger.warning("No metadata_dict provided, using empty dict for aerial detection")
        metadata_dict = {}

    logger.info("[STEP] SIFT-focused dedup (full_scan=%s)", full_scan)
    keep = [True] * len(groups)
    stats = {"mtb": [], "edge": [], "hd": [], "ssim": [], "clip": [], "sift": [], "score": []}

    def _log_pair(i: int, j: int, mtb: float, edge: float, hd: int,
                  ssim: float, clip: float, sift_matches: int, score: float, is_aerial_pair: bool):
        weight_type = "AERIAL" if is_aerial_pair else "REGULAR"
        logger.info(
            "  • %s ↔ %s : MTB=%.1f  Edge=%.1f  SSIM=%.1f  CLIP=%.1f  PDQ=%d  🔥SIFT=%d  SCORE=%.2f [%s]",
            Path(mids[i]).stem, Path(mids[j]).stem,
            mtb, edge, ssim, clip, hd, sift_matches, score, weight_type
        )
        logger.info("     Comparing: %s", mids[i])
        logger.info("     With:      %s", mids[j])

    def _drop(idx: int, mtb: float, edge: float, hd: int,
              ssim: float, clip: float, score: float,
              trigger_metrics: List[str], is_aerial_img: bool):
        mean = {k: (np.mean(v) if v else 0.0) for k, v in stats.items()}

        uuid = next((p for p in Path(mids[idx]).parts
                     if len(p) == 36 and p.count('-') == 4), "unknown")

        weight_type = "AERIAL" if is_aerial_img else "REGULAR"
        logger.info(
            "       → DROPPING stack %s (UUID: %s) [%s]   ΔMTB=%.1f  ΔEdge=%.1f  ΔSSIM=%.1f  "
            "ΔCLIP=%.1f  ΔPDQ_HD=%+.0f  ΔSCORE=%.2f  "
            "(means MTB=%.1f Edge=%.1f SSIM=%.1f CLIP=%.1f PDQ_HD=%.0f SCORE=%.2f)",
            Path(mids[idx]).stem, uuid, weight_type,
            mtb - mean["mtb"], edge - mean["edge"],
            ssim - mean["ssim"], clip - mean["clip"], hd - mean["hd"],
            score - mean["score"],
            mean["mtb"], mean["edge"], mean["ssim"], mean["clip"],
            mean["hd"], mean["score"]
        )
        logger.info("       → Triggered by: %s", ", ".join(trigger_metrics))
        logger.info("       → Dropped image: %s", mids[idx])
        keep[idx] = False

    # comparison schedule
    idx_pairs = ([(i, j) for i in range(len(groups)-1)
                           for j in range(i+1, len(groups))]
                 if full_scan else [(i, i+1) for i in range(len(groups)-1)])

    for i, j in idx_pairs:
        if not keep[i] or not keep[j]:
            continue

        if mids[i] == mids[j]:
            logger.debug("Skipping self-comparison: %s", mids[i])
            continue

        mtb, edge, hd, ssim, clip, sift_matches = _pair_sim(mids[i], mids[j])
        if hd == 999:
            continue

        # Check if aerial
        is_aerial_i = _is_aerial(mids[i], metadata_dict)
        is_aerial_j = _is_aerial(mids[j], metadata_dict)
        is_aerial_pair = is_aerial_i or is_aerial_j

        # Select appropriate weights and thresholds
        if is_aerial_pair:
            w_mtb, w_ssim, w_clip, w_pdq, w_sift = AERIAL_WEIGHT_MTB, AERIAL_WEIGHT_SSIM, AERIAL_WEIGHT_CLIP, AERIAL_WEIGHT_PDQ, AERIAL_WEIGHT_SIFT
            dup_threshold = AERIAL_COMPOSITE_DUP_THRESHOLD
            sift_high = AERIAL_SIFT_HIGH_GATE
            sift_low = AERIAL_SIFT_LOW_GATE
            mtb_floor = AERIAL_MTB_HARD_FLOOR
            pdq_ceil = AERIAL_PDQ_HD_CEIL
        else:
            w_mtb, w_ssim, w_clip, w_pdq, w_sift = WEIGHT_MTB, WEIGHT_SSIM, WEIGHT_CLIP, WEIGHT_PDQ, WEIGHT_SIFT
            dup_threshold = COMPOSITE_DUP_THRESHOLD
            sift_high = SIFT_HIGH_GATE
            sift_low = SIFT_LOW_GATE
            mtb_floor = MTB_HARD_FLOOR
            pdq_ceil = PDQ_HD_CEIL

        # Normalize SIFT matches to 0-1 scale (cap at 800 matches = 1.0 for weighting)
        sift_score = min(sift_matches / 800.0, 1.0) if sift_matches > 0 else 0.0

        # composite score
        score = (
            w_mtb  * (mtb  / 100.0) +
            w_ssim * (ssim / 100.0) +
            w_clip * (clip / 100.0) +
            w_pdq  * (0.0 if hd >= pdq_ceil else 1.0 - hd / pdq_ceil) +
            w_sift * sift_score
        )

        # stats + logging
        for k, v in zip(("mtb", "edge", "hd", "ssim", "clip", "sift", "score"),
                        (mtb, edge, hd, ssim, clip, sift_matches, score)):
            stats[k].append(v)
        _log_pair(i, j, mtb, edge, hd, ssim, clip, sift_matches, score, is_aerial_pair)

        # ═══════════════════════════════════════════════════════════════════════════
        # OPTION 1-4: TIERED SIFT DECISION LOGIC
        # ═══════════════════════════════════════════════════════════════════════════
        trigger_metrics = []
        drop_reason = ""
        dup = False

        # TIER 1: SIFT > 800 - Very high confidence, auto drop
        if sift_matches > 800:
            logger.info("       → TIER 1: SIFT VERY HIGH (%d > 800) - auto drop", sift_matches)
            trigger_metrics.append(f"SIFT_VERY_HIGH({sift_matches}>800)")
            # Still check MTB floor as safety
            if mtb >= mtb_floor or score >= 0.70:
                dup = True
                drop_reason = f"SIFT VERY HIGH ({sift_matches})"
            else:
                logger.info("       → BUT MTB TOO LOW (%.1f < %.1f), keeping as safety", mtb, mtb_floor)
                drop_reason = f"SIFT very high but MTB < {mtb_floor}"

        # TIER 2: SIFT 500-800 - High confidence with composite confirmation
        elif sift_matches > 500:
            logger.info("       → TIER 2: SIFT HIGH (%d > 500) - checking composite", sift_matches)
            if score > 0.55:
                logger.info("       → Composite score %.2f > 0.55, DROP", score)
                trigger_metrics.append(f"SIFT_HIGH({sift_matches}>500)+SCORE({score:.2f}>0.55)")
                dup = True
                drop_reason = f"SIFT HIGH ({sift_matches}) + composite {score:.2f}"
            else:
                logger.info("       → Composite score %.2f ≤ 0.55, KEEP", score)
                drop_reason = f"SIFT high but score {score:.2f} ≤ 0.55"

        # TIER 3: SIFT 300-500 - Medium-high needs strong confirmation
        elif 300 < sift_matches <= 500:
            logger.info("       → TIER 3: SIFT MED-HIGH (%d in 300-500) - checking strong composite", sift_matches)
            if score > 0.60:
                logger.info("       → Composite score %.2f > 0.60, DROP", score)
                trigger_metrics.append(f"SIFT_MED_HIGH({sift_matches}>300)+SCORE({score:.2f}>0.60)")
                dup = True
                drop_reason = f"SIFT MED-HIGH ({sift_matches}) + strong composite {score:.2f}"
            else:
                logger.info("       → Composite score %.2f ≤ 0.60, KEEP", score)
                drop_reason = f"SIFT med-high but score {score:.2f} ≤ 0.60"

        # TIER 4: SIFT 150-300 - Ambiguous needs very strong confirmation
        elif 150 < sift_matches <= 300:
            logger.info("       → TIER 4: SIFT AMBIGUOUS (%d in 150-300) - checking very strong composite", sift_matches)
            # Check MTB floor and PDQ ceiling
            if mtb < mtb_floor:
                trigger_metrics.append(f"MTB_FLOOR_FAIL({mtb:.1f}<{mtb_floor})")
                drop_reason = f"MTB < {mtb_floor}"
            elif hd >= pdq_ceil:
                trigger_metrics.append(f"PDQ_HD({hd:.0f}≥{pdq_ceil})")
                drop_reason = f"PDQ >= {pdq_ceil}"
            elif score > 0.65:
                logger.info("       → Composite score %.2f > 0.65, DROP", score)
                trigger_metrics.append(f"SIFT_AMBIGUOUS({sift_matches})+SCORE({score:.2f}>0.65)")
                dup = True
                drop_reason = f"SIFT AMBIGUOUS ({sift_matches}) + very strong composite {score:.2f}"
            else:
                logger.info("       → Composite score %.2f ≤ 0.65, KEEP", score)
                drop_reason = f"SIFT ambiguous but score {score:.2f} ≤ 0.65"

        # TIER 5: SIFT < 150 - Different angles, keep unless extreme score
        else:  # sift_matches <= 150
            logger.info("       → TIER 5: SIFT LOW (%d ≤ 150) - different angle, likely keep", sift_matches)
            if score >= 0.80:
                logger.info("       → BUT COMPOSITE SCORE VERY HIGH (%.2f ≥ 0.80), drop anyway", score)
                trigger_metrics.append(f"SCORE_EXTREME({score:.2f}≥0.80)")
                dup = True
                drop_reason = f"SIFT low but extreme composite {score:.2f}"
            else:
                drop_reason = f"SIFT ≤ 150 (different angle)"

        # Execute decision - DROP THE FIRST/EARLIER IMAGE (keep refined shot)
                # Execute decision - DROP THE FIRST/EARLIER IMAGE (keep refined shot)
                # Execute decision - DROP THE FIRST/EARLIER IMAGE (keep refined shot)
        
        # ═══════════════════════════════════════════════════════════════════════════
        # OPTION C: pHASH VALIDATION LAYER
        # ═══════════════════════════════════════════════════════════════════════════
        # Use pHash to validate SIFT candidates and filter false positives
        # Strategy:
        # 1. If SIFT says DROP, check pHash for confirmation
        # 2. Very high pHash (>0.95) can trigger drop even if SIFT uncertain
        # 3. Low pHash (<0.88) rejects SIFT candidates (prevents FPs)
        # ═══════════════════════════════════════════════════════════════════════════

        
        # ═══════════════════════════════════════════════════════════════════════════
        # OPTION C: pHASH VALIDATION LAYER
        # ═══════════════════════════════════════════════════════════════════════════
        # Use pHash to validate SIFT candidates and filter false positives
        # Strategy:
        # 1. If SIFT says DROP, check pHash for confirmation
        # 2. Very high pHash (>0.95) can trigger drop even if SIFT uncertain
        # 3. Low pHash (<0.88) rejects SIFT candidates (prevents FPs)
        # ═══════════════════════════════════════════════════════════════════════════

        if dup:
            # SIFT proposed to drop - validate with pHash
            hash_scores = get_phash_similarity(mids[i], mids[j])
            phash_avg = hash_scores['average']

            logger.info(f"       -> pHash validation: avg={phash_avg:.3f} (p={hash_scores['phash']:.3f}, a={hash_scores['ahash']:.3f}, d={hash_scores['dhash']:.3f})")

            # Validation logic based on SIFT tier and pHash confidence
            # ADJUSTED THRESHOLDS for real-world HDR/exposure variations
            if phash_avg > 0.85:
                # Near-identical - definitely keep the drop decision
                logger.info(f"       -> pHash CONFIRMS (>0.85): Near-identical images")
                drop_reason += f" + pHash={phash_avg:.3f} (near-identical)"

            elif phash_avg > 0.75:
                # Very similar - confirm drop
                logger.info(f"       -> pHash CONFIRMS (>0.75): Very similar images")
                drop_reason += f" + pHash={phash_avg:.3f} (very-similar)"

            elif phash_avg > 0.60:
                # High similarity - confirm if SIFT is strong
                if sift_matches > 400:
                    logger.info(f"       -> pHash CONFIRMS (>0.60 + SIFT>400): Likely duplicate")
                    drop_reason += f" + pHash={phash_avg:.3f} (likely-dup)"
                else:
                    # Moderate SIFT + moderate pHash = borderline, keep to be safe
                    logger.info(f"       -> pHash BORDERLINE (0.60-0.75 + SIFT<400): Too uncertain, KEEPING")
                    dup = False
                    drop_reason = f"pHash borderline ({phash_avg:.3f}) + weak SIFT ({sift_matches}) - keeping to be safe"

            elif phash_avg > 0.50:
                # Moderate similarity - only confirm if SIFT very strong
                if sift_matches > 600:
                    logger.info(f"       -> pHash WEAK but SIFT VERY STRONG (>600): Accepting")
                    drop_reason += f" + pHash={phash_avg:.3f} (weak-but-strong-sift)"
                else:
                    # Reject - too much uncertainty
                    logger.info(f"       -> pHash WEAK (0.50-0.60): REJECTING SIFT candidate (likely FP)")
                    dup = False
                    drop_reason = f"pHash weak ({phash_avg:.3f}) - rejecting SIFT candidate (likely false positive)"

            else:
                # Low similarity - reject SIFT candidate (definitely different images)
                logger.info(f"       -> pHash LOW (<0.50): REJECTING - images are different")
                dup = False
                drop_reason = f"pHash low ({phash_avg:.3f}) - images are different (SIFT false positive)"

        else:
            # SIFT said KEEP - check if pHash suggests otherwise
            hash_scores = get_phash_similarity(mids[i], mids[j])
            phash_avg = hash_scores['average']

            logger.info(f"       -> pHash check (SIFT said keep): avg={phash_avg:.3f}")

            # Very high pHash can override SIFT KEEP decision (catches missed duplicates)
            # ADJUSTED: Lower threshold from 0.95 to 0.85 for real-world HDR variations
            if phash_avg > 0.85 and score > 0.50:
                logger.info(f"       -> pHash VERY HIGH (>0.85) + score>0.50: OVERRIDING SIFT, DROP")
                dup = True
                drop_reason = f"pHash override ({phash_avg:.3f}) - near-identical despite low SIFT"
                trigger_metrics.append(f"PHASH_OVERRIDE({phash_avg:.3f}>0.85)")

        
        if dup:
            # SIFT proposed to drop - validate with pHash
            hash_scores = get_phash_similarity(mids[i], mids[j])
            phash_avg = hash_scores['average']

            logger.info(f"       -> pHash validation: avg={phash_avg:.3f} (p={hash_scores['phash']:.3f}, a={hash_scores['ahash']:.3f}, d={hash_scores['dhash']:.3f})")

            # Validation logic based on SIFT tier and pHash confidence
            # ADJUSTED THRESHOLDS for real-world HDR/exposure variations
            if phash_avg > 0.85:
                # Near-identical - definitely keep the drop decision
                logger.info(f"       -> pHash CONFIRMS (>0.85): Near-identical images")
                drop_reason += f" + pHash={phash_avg:.3f} (near-identical)"

            elif phash_avg > 0.75:
                # Very similar - confirm drop
                logger.info(f"       -> pHash CONFIRMS (>0.75): Very similar images")
                drop_reason += f" + pHash={phash_avg:.3f} (very-similar)"

            elif phash_avg > 0.60:
                # High similarity - confirm if SIFT is strong
                if sift_matches > 400:
                    logger.info(f"       -> pHash CONFIRMS (>0.60 + SIFT>400): Likely duplicate")
                    drop_reason += f" + pHash={phash_avg:.3f} (likely-dup)"
                else:
                    # Moderate SIFT + moderate pHash = borderline, keep to be safe
                    logger.info(f"       -> pHash BORDERLINE (0.60-0.75 + SIFT<400): Too uncertain, KEEPING")
                    dup = False
                    drop_reason = f"pHash borderline ({phash_avg:.3f}) + weak SIFT ({sift_matches}) - keeping to be safe"

            elif phash_avg > 0.50:
                # Moderate similarity - only confirm if SIFT very strong
                if sift_matches > 600:
                    logger.info(f"       -> pHash WEAK but SIFT VERY STRONG (>600): Accepting")
                    drop_reason += f" + pHash={phash_avg:.3f} (weak-but-strong-sift)"
                else:
                    # Reject - too much uncertainty
                    logger.info(f"       -> pHash WEAK (0.50-0.60): REJECTING SIFT candidate (likely FP)")
                    dup = False
                    drop_reason = f"pHash weak ({phash_avg:.3f}) - rejecting SIFT candidate (likely false positive)"

            else:
                # Low similarity - reject SIFT candidate (definitely different images)
                logger.info(f"       -> pHash LOW (<0.50): REJECTING - images are different")
                dup = False
                drop_reason = f"pHash low ({phash_avg:.3f}) - images are different (SIFT false positive)"

        else:
            # SIFT said KEEP - check if pHash suggests otherwise
            hash_scores = get_phash_similarity(mids[i], mids[j])
            phash_avg = hash_scores['average']

            logger.info(f"       -> pHash check (SIFT said keep): avg={phash_avg:.3f}")

            # Very high pHash can override SIFT KEEP decision (catches missed duplicates)
            # ADJUSTED: Lower threshold from 0.95 to 0.85 for real-world HDR variations
            if phash_avg > 0.85 and score > 0.50:
                logger.info(f"       -> pHash VERY HIGH (>0.85) + score>0.50: OVERRIDING SIFT, DROP")
                dup = True
                drop_reason = f"pHash override ({phash_avg:.3f}) - near-identical despite low SIFT"
                trigger_metrics.append(f"PHASH_OVERRIDE({phash_avg:.3f}>0.85)")

        
        if dup:
            _drop(i, mtb, edge, hd, ssim, clip, score, trigger_metrics, is_aerial_i)
            if _experiment_logger:
                _experiment_logger.add_comparison(
                    mids[i], mids[j], mtb, edge, ssim, clip, hd, sift_matches, score,
                    dropped=True, drop_reason=drop_reason
                )
        else:
            if _experiment_logger:
                _experiment_logger.add_comparison(
                    mids[i], mids[j], mtb, edge, ssim, clip, hd, sift_matches, score,
                    dropped=False, drop_reason=drop_reason
                )

    final_groups = [g for g, k in zip(groups, keep) if k]
    logger.info("[RESULT] stacks: %d → %d", len(groups), len(final_groups))
    return final_groups


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="SIFT-focused near-duplicate remover")
    parser.add_argument("--log-experiment", type=str, default=None,
                        help="Name for this experiment")
    parser.add_argument("--log-file", type=str, default="sift_experiment_logs.md",
                        help="File to log experiment results to")
    args = parser.parse_args()

    # Test on folder 1 (20 images)
    groups = []
    folder = "1/processed"
    if Path(folder).exists():
        folder_images = sorted(Path(folder).glob("*.jpg"))
        for img in folder_images:
            groups.append([str(img)])

    if not groups:
        logger.error("No images found in test folder")
        sys.exit(1)

    # Setup experiment logging if requested
    if args.log_experiment:
        _experiment_logger = ExperimentLogger()
        _experiment_logger.start_capture()
        _experiment_logger.input_count = len(groups)

    logger.info(f"Number of groups before deduplication: {len(groups)}")
    logger.info(f"Using SIFT-focused approach:")
    logger.info(f"  • SIFT > {SIFT_HIGH_GATE}: Auto-drop (same angle)")
    logger.info(f"  • SIFT < {SIFT_LOW_GATE}: Auto-keep (different angle)")
    logger.info(f"  • SIFT {SIFT_LOW_GATE}-{SIFT_HIGH_GATE}: Use strict composite (threshold {COMPOSITE_DUP_THRESHOLD})")
    filtered = remove_near_duplicates(groups, deduplication_flag=1, full_scan=False)
    logger.info(f"Number of groups after deduplication: {len(filtered)}")

    # Write experiment log if requested
    if args.log_experiment and _experiment_logger:
        _experiment_logger.output_count = len(filtered)
        terminal_output = _experiment_logger.stop_capture()
        _experiment_logger.write_experiment_log(args.log_experiment, terminal_output, args.log_file)
