#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
siftfix-labelled.py – Multi-metric deduplication to catch slight angle variations
(Run on labelled ground truth images from CSV)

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
        self.evaluation_metrics: Optional[Dict[str, Any]] = None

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
                       score: float, dropped: bool, drop_reason: str,
                       ground_truth: Optional[bool] = None, pair_index: Optional[str] = None) -> None:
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
            "drop_reason": drop_reason,
            "ground_truth": ground_truth,
            "pair_index": pair_index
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

| Pair | Image A | Image B | MTB % | Edge % | SSIM % | CLIP % | PDQ HD | SIFT | SCORE | Ground Truth | Algorithm | Match |
|------|---------|---------|-------|--------|--------|--------|--------|------|-------|--------------|-----------|-------|
"""
        for r in self.comparison_results:
            dropped_str = "DUPLICATE" if r["dropped"] else "NOT DUPLICATE"
            ground_truth_val = r.get('ground_truth')
            if ground_truth_val is None:
                ground_truth_str = "N/A"
                match_str = "N/A"
            else:
                ground_truth_str = "DUPLICATE" if ground_truth_val else "NOT DUPLICATE"
                match_str = "MATCH" if (r["dropped"] == ground_truth_val) else "MISMATCH"
            pair_idx = r.get('pair_index', 'N/A')
            entry += f"| {pair_idx} | {r['img_a']} | {r['img_b']} | {r['mtb']:.1f} | {r['edge']:.1f} | {r['ssim']:.1f} | {r['clip']:.1f} | {r['pdq_hd']} | {r['sift_matches']} | {r['score']:.2f} | {ground_truth_str} | {dropped_str} | {match_str} |\n"

        # Add evaluation metrics if available
        eval_section = ""
        if self.evaluation_metrics:
            eval_section = f"""
## Evaluation Metrics (vs Ground Truth)

| Metric | Value |
|--------|-------|
| Total Pairs | {self.evaluation_metrics['total']} |
| True Positives (TP) | {self.evaluation_metrics['tp']} |
| True Negatives (TN) | {self.evaluation_metrics['tn']} |
| False Positives (FP) | {self.evaluation_metrics['fp']} |
| False Negatives (FN) | {self.evaluation_metrics['fn']} |
| **Accuracy** | {self.evaluation_metrics['accuracy']:.4f} ({self.evaluation_metrics['accuracy']*100:.2f}%) |
| **Precision** | {self.evaluation_metrics['precision']:.4f} ({self.evaluation_metrics['precision']*100:.2f}%) |
| **Recall** | {self.evaluation_metrics['recall']:.4f} ({self.evaluation_metrics['recall']*100:.2f}%) |
| **F1 Score** | {self.evaluation_metrics['f1']:.4f} ({self.evaluation_metrics['f1']*100:.2f}%) |

## Confusion Matrix

"""
        if self.evaluation_metrics.get('confusion_matrix_path'):
            cm_path = self.evaluation_metrics['confusion_matrix_path']
            entry += f"![Confusion Matrix]({cm_path})\n\n"
        else:
            # Text-based confusion matrix
            entry += f"""
| | Predicted: Not Duplicate | Predicted: Duplicate |
|---|---|---|
| **Actual: Not Duplicate** | {self.evaluation_metrics['tn']} (TN) | {self.evaluation_metrics['fp']} (FP) |
| **Actual: Duplicate** | {self.evaluation_metrics['fn']} (FN) | {self.evaluation_metrics['tp']} (TP) |

"""
        
        entry += f"""
## Summary

- **Input:** {self.input_count} image pairs
- **Output:** {self.output_count} comparisons completed
{eval_section}

## Terminal Output

```
{terminal_output.strip()}
```
"""
        # Write to file (overwrite)
        with open(log_path, "w", encoding="utf-8") as f:
            f.write(entry)

        logger.info(f"Experiment logged to {log_path}")
        if self.evaluation_metrics.get('confusion_matrix_path'):
            logger.info(f"Confusion matrix image: {self.evaluation_metrics['confusion_matrix_path']}")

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
def _imread_utf8(path: str, flags: int = cv2.IMREAD_COLOR) -> np.ndarray:
    """
    Read image with UTF-8 filename support (fixes Windows encoding issues).
    Uses numpy.fromfile + cv2.imdecode instead of cv2.imread for non-ASCII paths.
    """
    # Check if path contains non-ASCII characters
    # If so, skip cv2.imread (which will fail on Windows) and go straight to UTF-8 safe method
    try:
        path.encode('ascii')
        # Path is ASCII-safe, try cv2.imread first (faster)
        img = cv2.imread(path, flags)
        if img is not None:
            return img
    except (UnicodeEncodeError, AttributeError):
        # Path contains non-ASCII characters, skip cv2.imread to avoid warnings
        pass
    except Exception:
        # Other exception, continue to fallback
        pass
    
    # Use numpy.fromfile + cv2.imdecode (UTF-8 safe method)
    try:
        nparr = np.fromfile(path, dtype=np.uint8)
        img = cv2.imdecode(nparr, flags)
        if img is None:
            raise IOError(f"Failed to decode image from {path}")
        return img
    except Exception as e:
        raise IOError(f"Failed to read {path}: {e}")

@lru_cache(maxsize=512)
def _load_gray(path: str) -> np.ndarray:
    img = _imread_utf8(path, cv2.IMREAD_GRAYSCALE)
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
        img1 = _imread_utf8(path_a, cv2.IMREAD_GRAYSCALE)
        img2 = _imread_utf8(path_b, cv2.IMREAD_GRAYSCALE)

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
        # OPTION 1-4-5: BALANCED PRECISION-RECALL TIERED SIFT LOGIC
        # ═══════════════════════════════════════════════════════════════════════════
        # Improvements: CLIP as confidence modifier, not hard gate
        # ═══════════════════════════════════════════════════════════════════════════
        trigger_metrics = []
        drop_reason = ""
        dup = False

        CLIP_STRONG = 90.0   # Strong semantic similarity
        CLIP_MODERATE = 85.0 # Moderate semantic similarity

        # TIER 1: SIFT > 800 - Very high confidence
        if sift_matches > 800:
            logger.info("       → TIER 1: SIFT VERY HIGH (%d > 800)", sift_matches)
            trigger_metrics.append(f"SIFT_VERY_HIGH({sift_matches}>800)")
            if mtb >= mtb_floor and score >= 0.70:
                dup = True
                drop_reason = f"SIFT VERY HIGH ({sift_matches}) + MTB≥{mtb_floor} + score≥0.70"
            elif score >= 0.75:
                dup = True
                drop_reason = f"SIFT VERY HIGH ({sift_matches}) + very high score {score:.2f}"
            else:
                failed_conditions = []
                if mtb < mtb_floor:
                    failed_conditions.append(f"MTB={mtb:.1f}<{mtb_floor}")
                if score < 0.70:
                    failed_conditions.append(f"score={score:.2f}<0.70")
                logger.info("       → Safety checks failed (%s)", ", ".join(failed_conditions))
                drop_reason = f"SIFT very high but safety checks failed ({', '.join(failed_conditions)})"

        # TIER 2: SIFT 500-800 - High confidence
        elif sift_matches > 500:
            logger.info("       → TIER 2: SIFT HIGH (%d > 500)", sift_matches)
            pdq_penalty = hd >= (pdq_ceil - 5)
            base_score_threshold = 0.60 if pdq_penalty else 0.58

            if clip >= CLIP_STRONG and score > 0.55:
                logger.info("       → CLIP %.1f%% ≥ 90%% + score %.2f > 0.55, DROP", clip, score)
                trigger_metrics.append(f"SIFT_HIGH({sift_matches}>500)+CLIP({clip:.1f}≥90)+SCORE({score:.2f}>0.55)")
                dup = True
                drop_reason = f"SIFT HIGH ({sift_matches}) + strong CLIP {clip:.1f}% + score {score:.2f}"
            elif clip >= CLIP_MODERATE and score > base_score_threshold:
                logger.info("       → CLIP %.1f%% ≥ 85%% + score %.2f > %.2f, DROP", clip, score, base_score_threshold)
                trigger_metrics.append(f"SIFT_HIGH({sift_matches}>500)+CLIP({clip:.1f}≥85)+SCORE({score:.2f}>{base_score_threshold})")
                dup = True
                drop_reason = f"SIFT HIGH ({sift_matches}) + CLIP {clip:.1f}% + score {score:.2f}"
            elif score > 0.65:
                logger.info("       → Score %.2f > 0.65, DROP", score)
                trigger_metrics.append(f"SIFT_HIGH({sift_matches}>500)+SCORE({score:.2f}>0.65)")
                dup = True
                drop_reason = f"SIFT HIGH ({sift_matches}) + very high composite {score:.2f}"
            else:
                failed_conditions = []
                if clip < CLIP_MODERATE:
                    failed_conditions.append(f"CLIP={clip:.1f}%<85%")
                if score <= base_score_threshold:
                    failed_conditions.append(f"score={score:.2f}≤{base_score_threshold:.2f}")
                logger.info("       → Conditions not met (%s)", ", ".join(failed_conditions))
                drop_reason = f"SIFT high but {' and '.join(failed_conditions)}"

        # TIER 3: SIFT 300-500 - Medium-high
        elif 300 < sift_matches <= 500:
            logger.info("       → TIER 3: SIFT MED-HIGH (%d in 300-500)", sift_matches)
            pdq_penalty = hd >= (pdq_ceil - 5)
            base_score_threshold = 0.63 if pdq_penalty else 0.60

            if clip >= CLIP_STRONG and score > 0.58:
                logger.info("       → CLIP %.1f%% ≥ 90%% + score %.2f > 0.58, DROP", clip, score)
                trigger_metrics.append(f"SIFT_MED_HIGH({sift_matches}>300)+CLIP({clip:.1f}≥90)+SCORE({score:.2f}>0.58)")
                dup = True
                drop_reason = f"SIFT MED-HIGH ({sift_matches}) + strong CLIP {clip:.1f}% + score {score:.2f}"
            elif clip >= CLIP_MODERATE and score > base_score_threshold:
                logger.info("       → CLIP %.1f%% ≥ 85%% + score %.2f > %.2f, DROP", clip, score, base_score_threshold)
                trigger_metrics.append(f"SIFT_MED_HIGH({sift_matches}>300)+CLIP({clip:.1f}≥85)+SCORE({score:.2f}>{base_score_threshold})")
                dup = True
                drop_reason = f"SIFT MED-HIGH ({sift_matches}) + CLIP {clip:.1f}% + score {score:.2f}"
            elif score > 0.68:
                logger.info("       → Score %.2f > 0.68, DROP", score)
                trigger_metrics.append(f"SIFT_MED_HIGH({sift_matches}>300)+SCORE({score:.2f}>0.68)")
                dup = True
                drop_reason = f"SIFT MED-HIGH ({sift_matches}) + very high composite {score:.2f}"
            else:
                failed_conditions = []
                if clip < CLIP_MODERATE:
                    failed_conditions.append(f"CLIP={clip:.1f}%<85%")
                if score <= base_score_threshold:
                    failed_conditions.append(f"score={score:.2f}≤{base_score_threshold:.2f}")
                logger.info("       → Conditions not met (%s)", ", ".join(failed_conditions))
                drop_reason = f"SIFT med-high but {' and '.join(failed_conditions)}"

        # TIER 4: SIFT 150-300 - Ambiguous
        elif 150 < sift_matches <= 300:
            logger.info("       → TIER 4: SIFT AMBIGUOUS (%d in 150-300)", sift_matches)
            if mtb < mtb_floor:
                trigger_metrics.append(f"MTB_FLOOR_FAIL({mtb:.1f}<{mtb_floor})")
                drop_reason = f"MTB < {mtb_floor}"
            elif hd >= pdq_ceil:
                trigger_metrics.append(f"PDQ_HD({hd:.0f}≥{pdq_ceil})")
                drop_reason = f"PDQ >= {pdq_ceil}"
            elif clip >= CLIP_STRONG and score > 0.65:
                logger.info("       → CLIP %.1f%% ≥ 90%% + score %.2f > 0.65, DROP", clip, score)
                trigger_metrics.append(f"SIFT_AMBIGUOUS({sift_matches})+CLIP({clip:.1f}≥90)+SCORE({score:.2f}>0.65)")
                dup = True
                drop_reason = f"SIFT AMBIGUOUS ({sift_matches}) + strong CLIP {clip:.1f}% + score {score:.2f}"
            elif clip >= CLIP_MODERATE and score > 0.68:
                logger.info("       → CLIP %.1f%% ≥ 85%% + score %.2f > 0.68, DROP", clip, score)
                trigger_metrics.append(f"SIFT_AMBIGUOUS({sift_matches})+CLIP({clip:.1f}≥85)+SCORE({score:.2f}>0.68)")
                dup = True
                drop_reason = f"SIFT AMBIGUOUS ({sift_matches}) + CLIP {clip:.1f}% + score {score:.2f}"
            elif score > 0.75:
                logger.info("       → Score %.2f > 0.75, DROP", score)
                trigger_metrics.append(f"SIFT_AMBIGUOUS({sift_matches})+SCORE({score:.2f}>0.75)")
                dup = True
                drop_reason = f"SIFT AMBIGUOUS ({sift_matches}) + extreme composite {score:.2f}"
            else:
                failed_conditions = []
                if clip < CLIP_MODERATE:
                    failed_conditions.append(f"CLIP={clip:.1f}%<85%")
                if score <= 0.68:
                    failed_conditions.append(f"score={score:.2f}≤0.68")
                logger.info("       → Conditions not met (%s)", ", ".join(failed_conditions))
                drop_reason = f"SIFT ambiguous but {' and '.join(failed_conditions)}"

        # TIER 5: SIFT < 150 - Different angles
        else:
            logger.info("       → TIER 5: SIFT LOW (%d ≤ 150)", sift_matches)
            if score >= 0.80:
                logger.info("       → COMPOSITE SCORE VERY HIGH (%.2f ≥ 0.80), DROP", score)
                trigger_metrics.append(f"SCORE_EXTREME({score:.2f}≥0.80)")
                dup = True
                drop_reason = f"SIFT low but extreme composite {score:.2f}"
            else:
                drop_reason = f"SIFT ≤ 150 (different angle)"

        # Execute decision - DROP THE FIRST/EARLIER IMAGE (keep refined shot)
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
    import csv

    parser = argparse.ArgumentParser(description="SIFT-focused near-duplicate remover for labelled ground truth data")
    parser.add_argument("--csv", type=str, default="project-11-at-2026-01-25-06-12-29ec1f66.csv",
                        help="Path to CSV file with image pairs")
    parser.add_argument("--labelled-dir", type=str, default="labelled",
                        help="Directory containing labelled images organized by UUID folders")
    parser.add_argument("--log-experiment", type=str, default=None,
                        help="Name for this experiment")
    parser.add_argument("--log-file", type=str, default="sift_labelled_experiment_logs.md",
                        help="File to log experiment results to")
    parser.add_argument("--start-row", type=int, default=None,
                        help="Resume processing from this row number (1-indexed, row 1 is header)")
    args = parser.parse_args()

    # Read CSV to get UUID folders
    csv_path = Path(args.csv)
    labelled_dir = Path(args.labelled_dir)
    
    if not csv_path.exists():
        logger.error(f"CSV file not found: {csv_path}")
        sys.exit(1)
    
    if not labelled_dir.exists():
        logger.error(f"Labelled directory not found: {labelled_dir}")
        sys.exit(1)

    # Read CSV and extract image pairs in order
    logger.info(f"Reading CSV file: {csv_path}")
    image_pairs = []
    missing_pairs = []
    
    def extract_filename_from_s3_path(s3_path: str) -> str:
        """Extract just the filename from an S3 path"""
        return Path(s3_path).name
    
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row_idx, row in enumerate(reader, start=2):  # Start at 2 because row 1 is header
            img1_s3 = row.get('img1', '').strip()
            img2_s3 = row.get('img2', '').strip()
            uuid_folder = row.get('uuid_folder', '').strip()
            ground_truth = row.get('duplicate_images', '').strip().lower() == 'yes'
            pair_index = row.get('pair_index', '').strip()
            
            if not img1_s3 or not img2_s3 or not uuid_folder:
                logger.warning(f"Row {row_idx}: Missing required fields, skipping")
                continue
            
            # Extract filenames from S3 paths
            img1_filename = extract_filename_from_s3_path(img1_s3)
            img2_filename = extract_filename_from_s3_path(img2_s3)
            
            # Find local files in labelled directory
            uuid_path = labelled_dir / uuid_folder
            if not uuid_path.exists():
                missing_pairs.append((row_idx, uuid_folder, "UUID folder not found"))
                continue
            
            img1_path = uuid_path / img1_filename
            img2_path = uuid_path / img2_filename
            
            # Check if both images exist
            if not img1_path.exists():
                missing_pairs.append((row_idx, img1_filename, "img1 not found"))
                continue
            if not img2_path.exists():
                missing_pairs.append((row_idx, img2_filename, "img2 not found"))
                continue
            
            image_pairs.append({
                'row': row_idx,
                'pair_index': pair_index,
                'img1': str(img1_path),
                'img2': str(img2_path),
                'uuid_folder': uuid_folder,
                'ground_truth': ground_truth,
                'img1_name': img1_filename,
                'img2_name': img2_filename
            })
    
    logger.info(f"Found {len(image_pairs)} valid image pairs from CSV")
    if missing_pairs:
        logger.warning(f"{len(missing_pairs)} pairs had missing images/files")
        for row, item, reason in missing_pairs[:5]:  # Show first 5
            logger.warning(f"  Row {row}: {item} - {reason}")
        if len(missing_pairs) > 5:
            logger.warning(f"  ... and {len(missing_pairs) - 5} more")
    
    # Filter to start from specified row if --start-row is provided
    if args.start_row is not None:
        original_count = len(image_pairs)
        image_pairs = [pair for pair in image_pairs if pair['row'] >= args.start_row]
        logger.info(f"Resuming from row {args.start_row}: {len(image_pairs)} pairs remaining (skipped {original_count - len(image_pairs)} pairs)")
    
    if not image_pairs:
        logger.error("No valid image pairs found")
        sys.exit(1)

    # Setup experiment logging if requested
    if args.log_experiment:
        _experiment_logger = ExperimentLogger()
        _experiment_logger.start_capture()
        _experiment_logger.input_count = len(image_pairs)

    logger.info(f"Comparing {len(image_pairs)} image pairs in CSV order")
    logger.info(f"Using SIFT-focused approach:")
    logger.info(f"  • SIFT > {SIFT_HIGH_GATE}: Auto-drop (same angle)")
    logger.info(f"  • SIFT < {SIFT_LOW_GATE}: Auto-keep (different angle)")
    logger.info(f"  • SIFT {SIFT_LOW_GATE}-{SIFT_HIGH_GATE}: Use strict composite (threshold {COMPOSITE_DUP_THRESHOLD})")
    
    # Compare each pair in order
    results = []
    metadata_dict = {}  # Empty for now, can be extended if needed
    
    for pair in image_pairs:
        img1_path = pair['img1']
        img2_path = pair['img2']
        
        # Pre-compute metrics for both images if not already cached
        if img1_path not in _metric_store:
            _metric_store[img1_path] = _metric_worker(img1_path)
        if img2_path not in _metric_store:
            _metric_store[img2_path] = _metric_worker(img2_path)
        
        # Compute similarity metrics
        mtb, edge, hd, ssim, clip, sift_matches = _pair_sim(img1_path, img2_path)
        
        if hd == 999:
            logger.warning(f"Pair {pair['pair_index']} (row {pair['row']}): Could not compute metrics")
            continue
        
        # Check if aerial
        is_aerial_i = _is_aerial(img1_path, metadata_dict)
        is_aerial_j = _is_aerial(img2_path, metadata_dict)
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
        
        # Normalize SIFT matches to 0-1 scale
        sift_score = min(sift_matches / 800.0, 1.0) if sift_matches > 0 else 0.0
        
        # Composite score
        score = (
            w_mtb  * (mtb  / 100.0) +
            w_ssim * (ssim / 100.0) +
            w_clip * (clip / 100.0) +
            w_pdq  * (0.0 if hd >= pdq_ceil else 1.0 - hd / pdq_ceil) +
            w_sift * sift_score
        )
        
        # Determine if duplicate using the same logic as remove_near_duplicates
        trigger_metrics = []
        drop_reason = ""
        algorithm_dup = False
        
        CLIP_STRONG = 90.0
        CLIP_MODERATE = 85.0
        
        # Apply the same tiered SIFT logic
        if sift_matches > 800:
            if mtb >= mtb_floor and score >= 0.70:
                algorithm_dup = True
                drop_reason = f"SIFT VERY HIGH ({sift_matches}) + MTB≥{mtb_floor} + score≥0.70"
            elif score >= 0.75:
                algorithm_dup = True
                drop_reason = f"SIFT VERY HIGH ({sift_matches}) + very high score {score:.2f}"
        elif sift_matches > 500:
            pdq_penalty = hd >= (pdq_ceil - 5)
            base_score_threshold = 0.60 if pdq_penalty else 0.58
            if clip >= CLIP_STRONG and score > 0.55:
                algorithm_dup = True
                drop_reason = f"SIFT HIGH ({sift_matches}) + strong CLIP {clip:.1f}% + score {score:.2f}"
            elif clip >= CLIP_MODERATE and score > base_score_threshold:
                algorithm_dup = True
                drop_reason = f"SIFT HIGH ({sift_matches}) + CLIP {clip:.1f}% + score {score:.2f}"
            elif score > 0.65:
                algorithm_dup = True
                drop_reason = f"SIFT HIGH ({sift_matches}) + very high composite {score:.2f}"
        elif 300 < sift_matches <= 500:
            pdq_penalty = hd >= (pdq_ceil - 5)
            base_score_threshold = 0.63 if pdq_penalty else 0.60
            if clip >= CLIP_STRONG and score > 0.58:
                algorithm_dup = True
                drop_reason = f"SIFT MED-HIGH ({sift_matches}) + strong CLIP {clip:.1f}% + score {score:.2f}"
            elif clip >= CLIP_MODERATE and score > base_score_threshold:
                algorithm_dup = True
                drop_reason = f"SIFT MED-HIGH ({sift_matches}) + CLIP {clip:.1f}% + score {score:.2f}"
            elif score > 0.68:
                algorithm_dup = True
                drop_reason = f"SIFT MED-HIGH ({sift_matches}) + very high composite {score:.2f}"
        elif 150 < sift_matches <= 300:
            if mtb < mtb_floor:
                drop_reason = f"MTB < {mtb_floor}"
            elif hd >= pdq_ceil:
                drop_reason = f"PDQ >= {pdq_ceil}"
            elif clip >= CLIP_STRONG and score > 0.65:
                algorithm_dup = True
                drop_reason = f"SIFT AMBIGUOUS ({sift_matches}) + strong CLIP {clip:.1f}% + score {score:.2f}"
            elif clip >= CLIP_MODERATE and score > 0.68:
                algorithm_dup = True
                drop_reason = f"SIFT AMBIGUOUS ({sift_matches}) + CLIP {clip:.1f}% + score {score:.2f}"
            elif score > 0.75:
                algorithm_dup = True
                drop_reason = f"SIFT AMBIGUOUS ({sift_matches}) + extreme composite {score:.2f}"
            else:
                drop_reason = f"SIFT AMBIGUOUS ({sift_matches})"
        else:
            if score >= 0.80:
                algorithm_dup = True
                drop_reason = f"SIFT low but extreme composite {score:.2f}"
            else:
                drop_reason = f"SIFT ≤ 150 (different angle)"
        
        # Log the comparison
        weight_type = "AERIAL" if is_aerial_pair else "REGULAR"
        logger.info(
            f"Pair {pair['pair_index']} (row {pair['row']}): {Path(img1_path).stem} ↔ {Path(img2_path).stem}"
        )
        logger.info(
            f"  MTB=%.1f  Edge=%.1f  SSIM=%.1f  CLIP=%.1f  PDQ=%d  SIFT=%d  SCORE=%.2f [%s]",
            mtb, edge, ssim, clip, hd, sift_matches, score, weight_type
        )
        logger.info(
            f"  Ground Truth: {'DUPLICATE' if pair['ground_truth'] else 'NOT DUPLICATE'} | "
            f"Algorithm: {'DUPLICATE' if algorithm_dup else 'NOT DUPLICATE'}"
        )
        
        # Store result
        results.append({
            'pair_index': pair['pair_index'],
            'row': pair['row'],
            'img1': pair['img1_name'],
            'img2': pair['img2_name'],
            'ground_truth': pair['ground_truth'],
            'algorithm_dup': algorithm_dup,
            'mtb': mtb,
            'edge': edge,
            'ssim': ssim,
            'clip': clip,
            'pdq_hd': hd,
            'sift_matches': sift_matches,
            'score': score,
            'drop_reason': drop_reason
        })
        
        # Add to experiment logger if enabled
        if _experiment_logger:
            _experiment_logger.add_comparison(
                img1_path, img2_path, mtb, edge, ssim, clip, hd, sift_matches, score,
                dropped=algorithm_dup, drop_reason=drop_reason,
                ground_truth=pair['ground_truth'], pair_index=pair['pair_index']
            )
    
    # Calculate accuracy metrics
    true_positives = sum(1 for r in results if r['ground_truth'] and r['algorithm_dup'])
    true_negatives = sum(1 for r in results if not r['ground_truth'] and not r['algorithm_dup'])
    false_positives = sum(1 for r in results if not r['ground_truth'] and r['algorithm_dup'])
    false_negatives = sum(1 for r in results if r['ground_truth'] and not r['algorithm_dup'])
    
    total = len(results)
    accuracy = (true_positives + true_negatives) / total if total > 0 else 0.0
    precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0.0
    recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0.0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    
    logger.info(f"\n{'='*60}")
    logger.info("EVALUATION RESULTS")
    logger.info(f"{'='*60}")
    logger.info(f"Total pairs compared: {total}")
    logger.info(f"True Positives (TP): {true_positives}")
    logger.info(f"True Negatives (TN): {true_negatives}")
    logger.info(f"False Positives (FP): {false_positives}")
    logger.info(f"False Negatives (FN): {false_negatives}")
    logger.info(f"\nAccuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    logger.info(f"Precision: {precision:.4f} ({precision*100:.2f}%)")
    logger.info(f"Recall: {recall:.4f} ({recall*100:.2f}%)")
    logger.info(f"F1 Score: {f1:.4f} ({f1*100:.2f}%)")
    logger.info(f"{'='*60}")
    
    logger.info(f"Compared {len(results)} image pairs from CSV")
    
    # Generate confusion matrix first (before creating output directory)
    confusion_matrix_path = None
    try:
        import matplotlib
        matplotlib.use('Agg')  # Non-interactive backend
        import matplotlib.pyplot as plt
        import seaborn as sns
        
        # Create confusion matrix
        cm = [[true_negatives, false_positives],
              [false_negatives, true_positives]]
        
        # Create figure
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=['Not Duplicate', 'Duplicate'],
                    yticklabels=['Not Duplicate', 'Duplicate'],
                    cbar_kws={'label': 'Count'})
        plt.title('Confusion Matrix\n(Ground Truth vs Algorithm Prediction)')
        plt.ylabel('Ground Truth')
        plt.xlabel('Algorithm Prediction')
        
        # Save confusion matrix (will move to output dir later)
        confusion_matrix_path = 'temp_confusion_matrix.png'
        plt.savefig(confusion_matrix_path, dpi=150, bbox_inches='tight')
        plt.close()
        
    except ImportError:
        logger.warning("matplotlib/seaborn not available, skipping confusion matrix visualization")
        # Create text-based confusion matrix
        logger.info("\n" + "="*60)
        logger.info("CONFUSION MATRIX (Text Format)")
        logger.info("="*60)
        logger.info(f"{'':20s} | {'Predicted: Not Duplicate':25s} | {'Predicted: Duplicate':25s}")
        logger.info("-" * 75)
        logger.info(f"{'Actual: Not Duplicate':20s} | {str(true_negatives):25s} | {str(false_positives):25s}")
        logger.info(f"{'Actual: Duplicate':20s} | {str(false_negatives):25s} | {str(true_positives):25s}")
        logger.info("="*60)
    
    # Create output directory
    output_dir = Path("labelled-results")
    output_dir.mkdir(exist_ok=True)
    
    # Create subdirectories
    pair_markdowns_dir = output_dir / "pair-reports"
    visualizations_dir = output_dir / "visualizations"
    pair_markdowns_dir.mkdir(exist_ok=True)
    visualizations_dir.mkdir(exist_ok=True)
    
    logger.info(f"\n{'='*60}")
    logger.info("GENERATING OUTPUT FILES")
    logger.info(f"{'='*60}")
    logger.info(f"Output directory: {output_dir.absolute()}")
    
    # Function to create comparison visualization
    def create_comparison_visualization(img_a_path: str, img_b_path: str,
                                       mtb: float, edge: float, ssim: float,
                                       clip: float, pdq_hd: int, sift: int,
                                       score: float, algorithm_dup: bool, ground_truth: bool,
                                       reason: str, output_path: Path) -> None:
        """Create side-by-side comparison visualization"""
        try:
            img_a = _imread_utf8(img_a_path)
            img_b = _imread_utf8(img_b_path)
            
            if img_a is None or img_b is None:
                logger.warning(f"Could not load images for comparison: {img_a_path} or {img_b_path}")
                return
            
            # Resize to same height (800px)
            target_h = 800
            h_a, w_a = img_a.shape[:2]
            h_b, w_b = img_b.shape[:2]
            
            new_w_a = int(w_a * target_h / h_a)
            new_w_b = int(w_b * target_h / h_b)
            
            img_a_resized = cv2.resize(img_a, (new_w_a, target_h))
            img_b_resized = cv2.resize(img_b, (new_w_b, target_h))
            
            # Create canvas with space for text
            gap = 20
            header_h = 150
            footer_h = 250
            total_w = new_w_a + gap + new_w_b
            total_h = target_h + header_h + footer_h
            canvas = np.ones((total_h, total_w, 3), dtype=np.uint8) * 255
            
            # Place images
            canvas[header_h:header_h+target_h, 0:new_w_a] = img_a_resized
            canvas[header_h:header_h+target_h, new_w_a+gap:] = img_b_resized
            
            # Add header
            font = cv2.FONT_HERSHEY_SIMPLEX
            cv2.putText(canvas, f"Image 1: {Path(img_a_path).stem}",
                       (10, 30), font, 0.7, (0, 0, 0), 2)
            cv2.putText(canvas, f"Image 2: {Path(img_b_path).stem}",
                       (new_w_a + gap + 10, 30), font, 0.7, (0, 0, 0), 2)
            
            # Add ground truth and algorithm decision
            gt_color = (0, 128, 0) if ground_truth else (0, 0, 255)
            gt_text = f"Ground Truth: {'DUPLICATE' if ground_truth else 'NOT DUPLICATE'}"
            cv2.putText(canvas, gt_text, (10, 60), font, 0.7, gt_color, 2)
            
            algo_color = (0, 128, 0) if algorithm_dup else (0, 0, 255)
            algo_text = f"Algorithm: {'DUPLICATE' if algorithm_dup else 'NOT DUPLICATE'}"
            cv2.putText(canvas, algo_text, (10, 90), font, 0.7, algo_color, 2)
            
            # Match indicator
            match = (ground_truth == algorithm_dup)
            match_color = (0, 200, 0) if match else (0, 0, 200)
            match_text = f"MATCH: {'YES' if match else 'NO'}"
            cv2.putText(canvas, match_text, (10, 120), font, 0.8, match_color, 2)
            
            # Add metrics in footer
            y_base = header_h + target_h + 30
            metrics_left = [
                f"MTB: {mtb:.1f}%",
                f"SSIM: {ssim:.1f}%",
                f"CLIP: {clip:.1f}%",
            ]
            metrics_right = [
                f"PDQ HD: {pdq_hd}",
                f"SIFT: {sift} matches",
                f"Score: {score:.3f}",
            ]
            
            for i, text in enumerate(metrics_left):
                cv2.putText(canvas, text, (10, y_base + i*30), font, 0.6, (0, 0, 0), 2)
            
            for i, text in enumerate(metrics_right):
                color = (0, 0, 0)
                # Highlight SIFT in color based on value
                if "SIFT" in text:
                    if sift >= 500:
                        color = (0, 0, 255)  # Red = high (same angle)
                    elif sift < 80:
                        color = (0, 128, 0)  # Green = low (different angle)
                    else:
                        color = (0, 165, 255)  # Orange = ambiguous
                cv2.putText(canvas, text, (total_w // 2, y_base + i*30), font, 0.6, color, 2)
            
            # Add reason
            y_base += 100
            reason_lines = [reason[i:i+80] for i in range(0, len(reason), 80)]
            for i, line in enumerate(reason_lines[:2]):  # Max 2 lines
                cv2.putText(canvas, line, (10, y_base + i*25), font, 0.5, (0, 0, 0), 1)
            
            # Save
            cv2.imwrite(str(output_path), canvas)
            
        except Exception as e:
            logger.error(f"Error creating comparison image: {e}")
    
    # Generate individual markdown files and visualizations for each pair
    logger.info(f"Generating {len(results)} pair reports and visualizations...")
    for idx, result in enumerate(results, 1):
        pair_idx = result['pair_index']
        pair_num = idx
        
        # Find the image paths
        pair_data = next((p for p in image_pairs if p['pair_index'] == pair_idx), None)
        if not pair_data:
            continue
        
        img1_path = pair_data['img1']
        img2_path = pair_data['img2']
        
        # Create markdown file for this pair
        md_filename = f"pair_{pair_num:04d}_index_{pair_idx}.md"
        md_path = pair_markdowns_dir / md_filename
        
        match_status = "✓ MATCH" if (result['ground_truth'] == result['algorithm_dup']) else "✗ MISMATCH"
        
        md_content = f"""# Pair Comparison Report

**Pair Index:** {pair_idx}  
**Pair Number:** {pair_num}  
**Date:** {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}

## Images

- **Image 1:** `{result['img1']}`
- **Image 2:** `{result['img2']}`

## Ground Truth vs Algorithm

| | Result |
|---|---|
| **Ground Truth** | {'DUPLICATE' if result['ground_truth'] else 'NOT DUPLICATE'} |
| **Algorithm Decision** | {'DUPLICATE' if result['algorithm_dup'] else 'NOT DUPLICATE'} |
| **Match Status** | {match_status} |

## Metrics

| Metric | Value |
|--------|-------|
| MTB % | {result['mtb']:.2f} |
| Edge % | {result['edge']:.2f} |
| SSIM % | {result['ssim']:.2f} |
| CLIP % | {result['clip']:.2f} |
| PDQ HD | {result['pdq_hd']} |
| SIFT Matches | {result['sift_matches']} |
| Composite Score | {result['score']:.4f} |

## Decision Reason

{result['drop_reason']}

## Visualization

![Comparison](../visualizations/pair_{pair_num:04d}_index_{pair_idx}.jpg)

---
*Generated by siftfix-labelled.py*
"""
        
        with open(md_path, 'w', encoding='utf-8') as f:
            f.write(md_content)
        
        # Create visualization
        viz_filename = f"pair_{pair_num:04d}_index_{pair_idx}.jpg"
        viz_path = visualizations_dir / viz_filename
        
        create_comparison_visualization(
            img1_path, img2_path,
            result['mtb'], result['edge'], result['ssim'],
            result['clip'], result['pdq_hd'], result['sift_matches'],
            result['score'], result['algorithm_dup'], result['ground_truth'],
            result['drop_reason'], viz_path
        )
        
        if (idx % 50 == 0) or (idx == len(results)):
            logger.info(f"  Generated {idx}/{len(results)} pair reports and visualizations...")
    
    logger.info(f"✓ Generated {len(results)} pair reports in: {pair_markdowns_dir}")
    logger.info(f"✓ Generated {len(results)} visualizations in: {visualizations_dir}")
    
    # Move confusion matrix to output directory
    if confusion_matrix_path and Path(confusion_matrix_path).exists():
        confusion_matrix_src = Path(confusion_matrix_path)
        confusion_matrix_dst = output_dir / "confusion_matrix.png"
        import shutil
        shutil.move(str(confusion_matrix_src), str(confusion_matrix_dst))
        confusion_matrix_path = str(confusion_matrix_dst)
        logger.info(f"✓ Confusion matrix saved to: {confusion_matrix_dst}")
    
    # Create summary markdown file
    summary_md_path = output_dir / "summary_report.md"
    logger.info(f"Generating summary report...")
    
    # Calculate statistics
    matches = sum(1 for r in results if r['ground_truth'] == r['algorithm_dup'])
    mismatches = len(results) - matches
    
    summary_content = f"""# Labelled Ground Truth Test - Summary Report

**Date:** {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}  
**Total Pairs Compared:** {total}

## Configuration (SIFT-Focused Approach)

| Parameter | Value |
|-----------|-------|
| USE_CLIP | {USE_CLIP} |
| WEIGHT_SIFT | {WEIGHT_SIFT} |
| WEIGHT_MTB | {WEIGHT_MTB} |
| WEIGHT_CLIP | {WEIGHT_CLIP} |
| WEIGHT_PDQ | {WEIGHT_PDQ} |
| WEIGHT_SSIM | {WEIGHT_SSIM} |
| COMPOSITE_DUP_THRESHOLD | {COMPOSITE_DUP_THRESHOLD} |
| SIFT_HIGH_GATE | {SIFT_HIGH_GATE} |
| SIFT_LOW_GATE | {SIFT_LOW_GATE} |
| MTB_HARD_FLOOR | {MTB_HARD_FLOOR} |
| PDQ_HD_CEIL | {PDQ_HD_CEIL} |

## Evaluation Metrics (vs Ground Truth)

| Metric | Value |
|--------|-------|
| Total Pairs | {total} |
| True Positives (TP) | {true_positives} |
| True Negatives (TN) | {true_negatives} |
| False Positives (FP) | {false_positives} |
| False Negatives (FN) | {false_negatives} |
| **Accuracy** | {accuracy:.4f} ({accuracy*100:.2f}%) |
| **Precision** | {precision:.4f} ({precision*100:.2f}%) |
| **Recall** | {recall:.4f} ({recall*100:.2f}%) |
| **F1 Score** | {f1:.4f} ({f1*100:.2f}%) |
| **Matches** | {matches} ({matches/total*100:.2f}%) |
| **Mismatches** | {mismatches} ({mismatches/total*100:.2f}%) |

## Confusion Matrix

"""
    
    if confusion_matrix_path and Path(confusion_matrix_path).exists():
        summary_content += f"![Confusion Matrix](confusion_matrix.png)\n\n"
    else:
        summary_content += f"""
| | Predicted: Not Duplicate | Predicted: Duplicate |
|---|---|---|
| **Actual: Not Duplicate** | {true_negatives} (TN) | {false_positives} (FP) |
| **Actual: Duplicate** | {false_negatives} (FN) | {true_positives} (TP) |

"""
    
    summary_content += f"""
## Results Overview

- **Total Comparisons:** {total}
- **Correct Predictions:** {matches} ({matches/total*100:.2f}%)
- **Incorrect Predictions:** {mismatches} ({mismatches/total*100:.2f}%)

## Individual Pair Reports

All individual pair reports are available in the `pair-reports/` directory:
- Each pair has its own markdown file with detailed metrics
- Visualizations are in the `visualizations/` directory
- Files are named: `pair_XXXX_index_YYYY.md` and `pair_XXXX_index_YYYY.jpg`

## Files Generated

- `summary_report.md` - This file
- `pair-reports/` - Individual markdown files for each pair ({len(results)} files)
- `visualizations/` - Comparison images for each pair ({len(results)} images)
"""
    
    if confusion_matrix_path:
        summary_content += f"- `{Path(confusion_matrix_path).name}` - Confusion matrix visualization\n"
    
    summary_content += f"""
---
*Generated by siftfix-labelled.py*
"""
    
    with open(summary_md_path, 'w', encoding='utf-8') as f:
        f.write(summary_content)
    
    logger.info(f"✓ Summary report saved to: {summary_md_path}")
    
    logger.info(f"\n{'='*60}")
    logger.info("OUTPUT SUMMARY")
    logger.info(f"{'='*60}")
    logger.info(f"Output directory: {output_dir.absolute()}")
    logger.info(f"  • Summary report: {summary_md_path.name}")
    logger.info(f"  • Pair reports: {len(results)} files in pair-reports/")
    logger.info(f"  • Visualizations: {len(results)} images in visualizations/")
    if confusion_matrix_path:
        logger.info(f"  • Confusion matrix: {Path(confusion_matrix_path).name}")
    logger.info(f"{'='*60}")

    # Write experiment log if requested
    if args.log_experiment and _experiment_logger:
        _experiment_logger.output_count = len(results)
        _experiment_logger.evaluation_metrics = {
            'total': total,
            'tp': true_positives,
            'tn': true_negatives,
            'fp': false_positives,
            'fn': false_negatives,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'confusion_matrix_path': str(confusion_matrix_path) if confusion_matrix_path else None
        }
        terminal_output = _experiment_logger.stop_capture()
        _experiment_logger.write_experiment_log(args.log_experiment, terminal_output, args.log_file)
