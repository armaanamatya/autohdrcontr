#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
siftfix_vlm_confirm.py – Multi-metric deduplication with OpenAI VLM confirmation

This script extends the multimetric deduplication algorithm by adding a VLM (Vision Language Model)
confirmation step using OpenAI's API before dropping any images.

Workflow:
  1. Run the multimetric algorithm (SIFT, CLIP, MTB, PDQ, SSIM, pHash) to find duplicate pairs
  2. When a duplicate pair is identified and the algorithm proposes to drop the first image:
     - Send BOTH images to OpenAI's VLM
     - Ask the VLM to confirm if they are truly duplicates
     - Only drop if the VLM confirms they are duplicates
  3. Output the final deduplicated list

Dependencies:
    pip install opencv-python-headless numpy pillow
    pip install scikit-image pdqhash-lite open_clip_torch torch
    pip install openai python-dotenv
"""

from __future__ import annotations

import logging
import base64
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
from PIL import Image
from imagehash import phash, average_hash, dhash

# Load environment variables from .env file
from dotenv import load_dotenv
load_dotenv()  # Loads OPENAI_API_KEY from .env file in the same directory

# OpenAI client
try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False
    print("WARNING: openai package not installed. Run: pip install openai")

# ─── optional deps ────────────────────────────────────────────────────────────
try:
    import pdqhash
except ImportError:
    pdqhash = None

try:
    from skimage.metrics import structural_similarity as _ssim
except ImportError:
    _ssim = None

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

# ─── tuning knobs (SIFT-FOCUSED) ──────────────────────────────────────────────
MTB_SIZE, EDGE_SIZE, SSIM_SIZE = 640, 640, 320
BLUR_SIZE, CANNY1, CANNY2 = 5, 50, 150
USE_AUTO_CANNY, SIGMA, USE_CLAHE = True, 0.33, True

# safety guardrails
MTB_HARD_FLOOR = 45.0
PDQ_HD_CEIL = 125

# Weights for composite score
WEIGHT_SIFT = 0.35
WEIGHT_MTB = 0.15
WEIGHT_CLIP = 0.30
WEIGHT_PDQ = 0.15
WEIGHT_SSIM = 0.05

COMPOSITE_DUP_THRESHOLD = 0.52

# SIFT gating thresholds
SIFT_HIGH_GATE = 500
SIFT_LOW_GATE = 80

# Aerial photo settings
AERIAL_WEIGHT_SIFT = 0.30
AERIAL_WEIGHT_MTB = 0.15
AERIAL_WEIGHT_CLIP = 0.35
AERIAL_WEIGHT_PDQ = 0.15
AERIAL_WEIGHT_SSIM = 0.05
AERIAL_COMPOSITE_DUP_THRESHOLD = 0.46
AERIAL_SIFT_HIGH_GATE = 250
AERIAL_SIFT_LOW_GATE = 70
AERIAL_MTB_HARD_FLOOR = 40.0
AERIAL_PDQ_HD_CEIL = 120

MAX_WORKERS = 16

# ─── OpenAI VLM Configuration ─────────────────────────────────────────────────
OPENAI_MODEL = "gpt-4o"  # Vision-capable model
OPENAI_MAX_TOKENS = 300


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
    new_w, new_h = int(w * scale), int(h * scale)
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
        resized = resized[start_h:start_h + min_dim, start_w:start_w + min_dim]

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
    if 'DJI' in filename or (make and ('DJI' in make.upper() or (
            'HASSELBLAD' in make.upper() and model and 'X1D' not in model.upper()) or 'AUTEL ROBOTICS' in make.upper())):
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
    padA = np.pad(gA, ((0, H - gA.shape[0]), (0, W - gA.shape[1])), constant_values=0)
    padB = np.pad(gB, ((0, H - gB.shape[0]), (0, W - gB.shape[1])), constant_values=0)
    return 100.0 * float(_ssim(padA, padB, data_range=255))


# ─── PDQ helpers ──────────────────────────────────────────────────────────────
def _pdq_bits(path: str) -> Optional[np.ndarray]:
    if pdqhash is None:
        return None
    try:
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
        import PIL.Image as PImage
        if _clip_model is None:
            with _clip_lock:
                if _clip_model is None:
                    if torch.cuda.is_available():
                        try:
                            _clip_device = "cuda"
                            _clip_model, _clip_pre, _ = open_clip.create_model_and_transforms(
                                "ViT-B-32", pretrained="openai", device=_clip_device)
                            _clip_model.eval()
                            logger.info(f"CLIP model loaded on CUDA successfully")
                        except Exception as cuda_err:
                            logger.warning(f"CLIP CUDA failed ({cuda_err}), falling back to CPU")
                            _clip_device = "cpu"
                            _clip_model, _clip_pre, _ = open_clip.create_model_and_transforms(
                                "ViT-B-32", pretrained="openai", device=_clip_device)
                            _clip_model.eval()
                    else:
                        _clip_device = "cpu"
                        _clip_model, _clip_pre, _ = open_clip.create_model_and_transforms(
                            "ViT-B-32", pretrained="openai", device=_clip_device)
                        _clip_model.eval()

        img = PImage.open(path).convert("RGB")
        t = _clip_pre(img).unsqueeze(0).to(_clip_device)
        with torch.no_grad():
            emb = _clip_model.encode_image(t).cpu().squeeze()

        if emb is None or emb.numel() == 0 or torch.isnan(emb).any():
            return None

        return (emb / (emb.norm() + 1e-8)).numpy()
    except Exception as e:
        logger.error(f"CLIP embedding failed for {path}: {e}")
        if "CUDA" in str(e) or "device" in str(e).lower():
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


# ─── pHash helpers ────────────────────────────────────────────────────────────
def get_phash_similarity(img1_path: str, img2_path: str) -> dict:
    """
    Calculate perceptual hash similarity between two images.
    """
    try:
        img1 = Image.open(img1_path)
        img2 = Image.open(img2_path)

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
        return {'phash': 0.0, 'ahash': 0.0, 'dhash': 0.0, 'average': 0.0}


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
        return 0.0, 0.0, 999, 0.0, 0.0, 0
    if mA["edges"].shape != mB["edges"].shape:
        return 0.0, 0.0, 999, 0.0, 0.0, 0

    mtb = overlap_percent(mA["mtb"], mB["mtb"])
    edge = overlap_percent(mA["edges"], mB["edges"])
    hd = _pdq_hd(mA["pdq"], mB["pdq"])
    ssim = _compute_ssim(mA["gray_ssim"], mB["gray_ssim"])
    clip = 100.0 * _cosine(mA["clip"], mB["clip"])
    sift_matches = _compute_sift_matches(path_a, path_b)
    return mtb, edge, hd, ssim, clip, sift_matches


# ─── OpenAI VLM Confirmation ──────────────────────────────────────────────────
def encode_image_to_base64(image_path: str, max_size: int = 1024) -> str:
    """
    Encode an image to base64 string, resizing if necessary to reduce token usage.
    """
    with Image.open(image_path) as img:
        # Convert to RGB if necessary
        if img.mode in ('RGBA', 'P'):
            img = img.convert('RGB')

        # Resize if larger than max_size
        if max(img.size) > max_size:
            ratio = max_size / max(img.size)
            new_size = (int(img.size[0] * ratio), int(img.size[1] * ratio))
            img = img.resize(new_size, Image.Resampling.LANCZOS)

        # Convert to base64
        buffer = io.BytesIO()
        img.save(buffer, format='JPEG', quality=85)
        return base64.b64encode(buffer.getvalue()).decode('utf-8')


def confirm_duplicate_with_vlm(
    image_path_1: str,
    image_path_2: str,
    metrics: Dict[str, Any],
    api_key: Optional[str] = None
) -> Tuple[bool, str, float]:
    """
    Send both images to OpenAI's VLM to confirm if they are duplicates.

    Args:
        image_path_1: Path to the first image (candidate for dropping)
        image_path_2: Path to the second image (would be kept)
        metrics: Dictionary containing the computed similarity metrics
        api_key: OpenAI API key (uses OPENAI_API_KEY env var if not provided)

    Returns:
        Tuple of (is_duplicate: bool, explanation: str, confidence: float)
    """
    if not OPENAI_AVAILABLE:
        logger.error("OpenAI package not available. Cannot confirm with VLM.")
        return False, "OpenAI not available", 0.0

    api_key = api_key or os.getenv("OPENAI_API_KEY")
    if not api_key:
        logger.error("No OpenAI API key provided. Set OPENAI_API_KEY environment variable.")
        return False, "No API key", 0.0

    try:
        client = OpenAI(api_key=api_key)

        # Encode both images
        img1_base64 = encode_image_to_base64(image_path_1)
        img2_base64 = encode_image_to_base64(image_path_2)

        # Build the prompt with context from metrics
        prompt = f"""You are an expert image deduplication system. Analyze these two images and determine if they are duplicates that should be deduplicated (one should be removed).

CONTEXT FROM ALGORITHMIC ANALYSIS:
- SIFT feature matches: {metrics.get('sift_matches', 'N/A')} (higher = more similar features)
- CLIP semantic similarity: {metrics.get('clip', 'N/A'):.1f}% (higher = more semantically similar)
- pHash similarity: {metrics.get('phash_avg', 'N/A'):.3f} (1.0 = identical, 0.0 = completely different)
- Composite similarity score: {metrics.get('score', 'N/A'):.2f}

DEFINITION OF DUPLICATES:
- Same scene/subject from the same or very similar angle
- Minor differences in exposure, focus, or timing (e.g., HDR brackets, burst shots)
- Slight repositioning that doesn't fundamentally change the composition

NOT DUPLICATES:
- Same location but clearly different angles or perspectives
- Same subject but different compositions or framing
- Different times of day with significant lighting changes
- Different subjects entirely

TASK:
1. Compare Image 1 and Image 2
2. Determine if they are duplicates (one should be removed to avoid redundancy)
3. Provide your confidence level (0.0 to 1.0)

RESPOND IN THIS EXACT FORMAT:
DUPLICATE: [YES/NO]
CONFIDENCE: [0.0-1.0]
EXPLANATION: [Brief explanation of your decision]"""

        response = client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{img1_base64}",
                                "detail": "low"
                            }
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{img2_base64}",
                                "detail": "low"
                            }
                        }
                    ]
                }
            ],
            max_tokens=OPENAI_MAX_TOKENS,
            temperature=0.1  # Low temperature for more consistent results
        )

        # Parse the response
        response_text = response.choices[0].message.content.strip()
        logger.info(f"VLM Response:\n{response_text}")

        # Extract decision
        is_duplicate = "DUPLICATE: YES" in response_text.upper()

        # Extract confidence
        confidence = 0.5  # Default
        for line in response_text.split('\n'):
            if 'CONFIDENCE:' in line.upper():
                try:
                    conf_str = line.split(':')[1].strip()
                    confidence = float(conf_str)
                except (ValueError, IndexError):
                    pass

        # Extract explanation
        explanation = response_text
        for line in response_text.split('\n'):
            if 'EXPLANATION:' in line.upper():
                explanation = line.split(':', 1)[1].strip() if ':' in line else line
                break

        return is_duplicate, explanation, confidence

    except Exception as e:
        logger.error(f"VLM confirmation failed: {e}")
        return False, f"Error: {str(e)}", 0.0


# ─── main deduper with VLM confirmation ───────────────────────────────────────
def remove_near_duplicates_with_vlm_confirm(
    groups: List[List[str]],
    deduplication_flag: int = 0,
    metadata_dict: Dict[str, Dict[str, Any]] = None,
    threshold: float = 0.0,
    full_scan: bool = False,
    openai_api_key: Optional[str] = None,
    vlm_confidence_threshold: float = 0.6
) -> Tuple[List[List[str]], List[Dict[str, Any]]]:
    """
    Remove near-duplicate image groups using multi-metric analysis with VLM confirmation.

    Args:
        groups: List of image groups (each group is a list of image paths)
        deduplication_flag: Set to 1 to enable deduplication
        metadata_dict: Optional metadata dictionary for aerial detection
        threshold: Unused, kept for API compatibility
        full_scan: If True, compare all pairs; if False, only adjacent pairs
        openai_api_key: OpenAI API key for VLM confirmation
        vlm_confidence_threshold: Minimum VLM confidence to confirm drop (default 0.6)

    Returns:
        Tuple of (filtered_groups, vlm_decisions) where vlm_decisions is a list of
        dictionaries containing details about each VLM confirmation call
    """
    vlm_decisions = []

    if deduplication_flag != 1 or len(groups) < 2:
        return groups, vlm_decisions

    mids = [g[len(g) // 2] for g in groups]
    logger.info("[STEP] Pre-computing metrics for %d middles...", len(mids))
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        for fut in as_completed(pool.submit(_metric_worker, p) for p in mids):
            m = fut.result()
            _metric_store[m["path"]] = m

    if metadata_dict is None:
        metadata_dict = {}

    logger.info("[STEP] Multi-metric dedup with VLM confirmation (full_scan=%s)", full_scan)
    keep = [True] * len(groups)
    stats = {"mtb": [], "edge": [], "hd": [], "ssim": [], "clip": [], "sift": [], "score": []}

    # comparison schedule
    idx_pairs = ([(i, j) for i in range(len(groups) - 1)
                 for j in range(i + 1, len(groups))]
                 if full_scan else [(i, i + 1) for i in range(len(groups) - 1)])

    for i, j in idx_pairs:
        if not keep[i] or not keep[j]:
            continue

        if mids[i] == mids[j]:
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

        # Normalize SIFT matches
        sift_score = min(sift_matches / 800.0, 1.0) if sift_matches > 0 else 0.0

        # Composite score
        score = (
            w_mtb * (mtb / 100.0) +
            w_ssim * (ssim / 100.0) +
            w_clip * (clip / 100.0) +
            w_pdq * (0.0 if hd >= pdq_ceil else 1.0 - hd / pdq_ceil) +
            w_sift * sift_score
        )

        # Stats tracking
        for k, v in zip(("mtb", "edge", "hd", "ssim", "clip", "sift", "score"),
                        (mtb, edge, hd, ssim, clip, sift_matches, score)):
            stats[k].append(v)

        logger.info(
            "  Comparing %s <-> %s : MTB=%.1f  SSIM=%.1f  CLIP=%.1f  PDQ=%d  SIFT=%d  SCORE=%.2f",
            Path(mids[i]).stem, Path(mids[j]).stem,
            mtb, ssim, clip, hd, sift_matches, score
        )

        # ═══════════════════════════════════════════════════════════════════════════
        # TIERED SIFT LOGIC (same as original)
        # ═══════════════════════════════════════════════════════════════════════════
        dup = False
        drop_reason = ""

        CLIP_STRONG = 90.0
        CLIP_MODERATE = 85.0

        # TIER 1: SIFT > 800
        if sift_matches > 800:
            if mtb >= mtb_floor and score >= 0.70:
                dup = True
                drop_reason = f"SIFT VERY HIGH ({sift_matches}) + MTB>={mtb_floor} + score>=0.70"
            elif score >= 0.75:
                dup = True
                drop_reason = f"SIFT VERY HIGH ({sift_matches}) + very high score {score:.2f}"

        # TIER 2: SIFT 500-800
        elif sift_matches > 500:
            pdq_penalty = hd >= (pdq_ceil - 5)
            base_score_threshold = 0.60 if pdq_penalty else 0.58

            if clip >= CLIP_STRONG and score > 0.55:
                dup = True
                drop_reason = f"SIFT HIGH ({sift_matches}) + strong CLIP {clip:.1f}% + score {score:.2f}"
            elif clip >= CLIP_MODERATE and score > base_score_threshold:
                dup = True
                drop_reason = f"SIFT HIGH ({sift_matches}) + CLIP {clip:.1f}% + score {score:.2f}"
            elif score > 0.65:
                dup = True
                drop_reason = f"SIFT HIGH ({sift_matches}) + very high composite {score:.2f}"

        # TIER 3: SIFT 300-500
        elif 300 < sift_matches <= 500:
            pdq_penalty = hd >= (pdq_ceil - 5)
            base_score_threshold = 0.63 if pdq_penalty else 0.60

            if clip >= CLIP_STRONG and score > 0.58:
                dup = True
                drop_reason = f"SIFT MED-HIGH ({sift_matches}) + strong CLIP {clip:.1f}% + score {score:.2f}"
            elif clip >= CLIP_MODERATE and score > base_score_threshold:
                dup = True
                drop_reason = f"SIFT MED-HIGH ({sift_matches}) + CLIP {clip:.1f}% + score {score:.2f}"
            elif score > 0.68:
                dup = True
                drop_reason = f"SIFT MED-HIGH ({sift_matches}) + very high composite {score:.2f}"

        # TIER 4: SIFT 150-300
        elif 150 < sift_matches <= 300:
            if mtb >= mtb_floor and hd < pdq_ceil:
                if clip >= CLIP_STRONG and score > 0.65:
                    dup = True
                    drop_reason = f"SIFT AMBIGUOUS ({sift_matches}) + strong CLIP {clip:.1f}% + score {score:.2f}"
                elif clip >= CLIP_MODERATE and score > 0.68:
                    dup = True
                    drop_reason = f"SIFT AMBIGUOUS ({sift_matches}) + CLIP {clip:.1f}% + score {score:.2f}"
                elif score > 0.75:
                    dup = True
                    drop_reason = f"SIFT AMBIGUOUS ({sift_matches}) + extreme composite {score:.2f}"

        # TIER 5: SIFT < 150
        else:
            if score >= 0.80:
                dup = True
                drop_reason = f"SIFT low but extreme composite {score:.2f}"

        # ═══════════════════════════════════════════════════════════════════════════
        # pHASH VALIDATION (same as original)
        # ═══════════════════════════════════════════════════════════════════════════
        hash_scores = get_phash_similarity(mids[i], mids[j])
        phash_avg = hash_scores['average']

        if dup:
            logger.info(f"       -> pHash validation: avg={phash_avg:.3f}")
            if phash_avg > 0.85:
                drop_reason += f" + pHash={phash_avg:.3f} (near-identical)"
            elif phash_avg > 0.75:
                drop_reason += f" + pHash={phash_avg:.3f} (very-similar)"
            elif phash_avg > 0.60:
                if sift_matches > 400:
                    drop_reason += f" + pHash={phash_avg:.3f} (likely-dup)"
                else:
                    dup = False
                    drop_reason = f"pHash borderline ({phash_avg:.3f}) + weak SIFT ({sift_matches})"
            elif phash_avg > 0.50:
                if sift_matches > 600:
                    drop_reason += f" + pHash={phash_avg:.3f} (weak-but-strong-sift)"
                else:
                    dup = False
                    drop_reason = f"pHash weak ({phash_avg:.3f}) - rejecting SIFT candidate"
            else:
                dup = False
                drop_reason = f"pHash low ({phash_avg:.3f}) - images are different"
        else:
            # Check if pHash suggests override
            if phash_avg > 0.85 and score > 0.50:
                dup = True
                drop_reason = f"pHash override ({phash_avg:.3f}) - near-identical despite low SIFT"

        # ═══════════════════════════════════════════════════════════════════════════
        # VLM CONFIRMATION STEP
        # ═══════════════════════════════════════════════════════════════════════════
        if dup:
            logger.info(f"       -> Algorithm proposes DROP. Sending to VLM for confirmation...")

            # Prepare metrics for VLM context
            vlm_metrics = {
                'sift_matches': sift_matches,
                'clip': clip,
                'phash_avg': phash_avg,
                'score': score,
                'mtb': mtb,
                'ssim': ssim,
                'pdq_hd': hd
            }

            # Call VLM for confirmation
            vlm_is_dup, vlm_explanation, vlm_confidence = confirm_duplicate_with_vlm(
                mids[i], mids[j], vlm_metrics, openai_api_key
            )

            # Record VLM decision
            vlm_decision = {
                'image_to_drop': mids[i],
                'image_to_keep': mids[j],
                'algorithm_reason': drop_reason,
                'vlm_is_duplicate': vlm_is_dup,
                'vlm_confidence': vlm_confidence,
                'vlm_explanation': vlm_explanation,
                'metrics': vlm_metrics,
                'final_action': None  # Will be set below
            }

            # Only drop if VLM confirms with sufficient confidence
            if vlm_is_dup and vlm_confidence >= vlm_confidence_threshold:
                logger.info(f"       -> VLM CONFIRMS DUPLICATE (confidence={vlm_confidence:.2f})")
                logger.info(f"       -> DROPPING: {Path(mids[i]).stem}")
                keep[i] = False
                vlm_decision['final_action'] = 'DROPPED'
            else:
                logger.info(f"       -> VLM REJECTED or low confidence (is_dup={vlm_is_dup}, conf={vlm_confidence:.2f})")
                logger.info(f"       -> KEEPING both images")
                vlm_decision['final_action'] = 'KEPT (VLM rejected)'

            vlm_decisions.append(vlm_decision)
        else:
            logger.info(f"       -> Algorithm says KEEP (reason: {drop_reason})")

    final_groups = [g for g, k in zip(groups, keep) if k]
    logger.info("[RESULT] stacks: %d -> %d", len(groups), len(final_groups))
    return final_groups, vlm_decisions


# ─── CLI / Main ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(
        description="Multi-metric deduplication with OpenAI VLM confirmation"
    )
    parser.add_argument("--folder", type=str, default="1/processed",
                        help="Folder containing images to deduplicate")
    parser.add_argument("--full-scan", action="store_true",
                        help="Compare all pairs instead of just adjacent")
    parser.add_argument("--vlm-confidence", type=float, default=0.6,
                        help="Minimum VLM confidence to confirm drop (0.0-1.0)")
    parser.add_argument("--output-json", type=str, default="vlm_dedup_results.json",
                        help="Output file for VLM decision details")
    parser.add_argument("--dry-run", action="store_true",
                        help="Show what would be done without VLM calls")
    args = parser.parse_args()

    # Check for API key
    if not args.dry_run and not os.getenv("OPENAI_API_KEY"):
        logger.error("OPENAI_API_KEY environment variable not set!")
        logger.error("Set it with: export OPENAI_API_KEY='your-key-here'")
        sys.exit(1)

    # Load images from folder
    groups = []
    folder = Path(args.folder)
    if folder.exists():
        folder_images = sorted(folder.glob("*.jpg")) + sorted(folder.glob("*.jpeg")) + sorted(folder.glob("*.png"))
        for img in folder_images:
            groups.append([str(img)])

    if not groups:
        logger.error(f"No images found in {args.folder}")
        sys.exit(1)

    logger.info(f"Found {len(groups)} images in {args.folder}")
    logger.info(f"VLM confidence threshold: {args.vlm_confidence}")

    if args.dry_run:
        logger.info("DRY RUN MODE - No VLM calls will be made")
        # Just run algorithm without VLM
        from siftfix import remove_near_duplicates
        filtered = remove_near_duplicates(groups, deduplication_flag=1, full_scan=args.full_scan)
        logger.info(f"Algorithm would reduce {len(groups)} -> {len(filtered)} images")
    else:
        # Run with VLM confirmation
        filtered, vlm_decisions = remove_near_duplicates_with_vlm_confirm(
            groups,
            deduplication_flag=1,
            full_scan=args.full_scan,
            vlm_confidence_threshold=args.vlm_confidence
        )

        logger.info(f"\n{'='*60}")
        logger.info(f"FINAL RESULTS")
        logger.info(f"{'='*60}")
        logger.info(f"Input images: {len(groups)}")
        logger.info(f"Output images: {len(filtered)}")
        logger.info(f"Removed: {len(groups) - len(filtered)}")
        logger.info(f"VLM calls made: {len(vlm_decisions)}")

        # Save VLM decisions to JSON
        output_data = {
            'timestamp': datetime.now().isoformat(),
            'input_folder': args.folder,
            'input_count': len(groups),
            'output_count': len(filtered),
            'vlm_confidence_threshold': args.vlm_confidence,
            'vlm_decisions': vlm_decisions,
            'kept_images': [g[0] for g in filtered]
        }

        with open(args.output_json, 'w') as f:
            json.dump(output_data, f, indent=2)
        logger.info(f"VLM decisions saved to: {args.output_json}")
