#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
burst_dedup.py - Rotation angle-based deduplication

PHILOSOPHY:
  Stop guessing photographer intent with semantic similarity.
  Measure actual camera rotation between consecutive shots.

RULE:
  - Compare consecutive images (i vs i+1)
  - If rotation angle < 13° → Same shot refinement → DROP earlier image
  - If rotation angle ≥ 13° → Different angle → KEEP both

NO weighted composites. NO threshold soup. Just geometry.

Dependencies:
    pip install opencv-python-headless numpy
"""

from __future__ import annotations

import logging
import os
import sys
import re
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional

import cv2
import numpy as np

# ─── logging ──────────────────────────────────────────────────────────────────
logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")

# ─── configuration ────────────────────────────────────────────────────────────
ANGLE_THRESHOLD = 15.0      # degrees - rotation less than this = refinement
MIN_SIFT_MATCHES = 30       # minimum matches needed for angle estimation
SIFT_RATIO_TEST = 0.75      # Lowe's ratio test threshold

# ─── rotation angle estimation ────────────────────────────────────────────────
def estimate_rotation_angle(path_a: str, path_b: str) -> Optional[float]:
    """
    Estimate rotation angle (in degrees) between two images using SIFT + essential matrix.

    Returns:
        - Rotation angle in degrees if successful
        - None if estimation failed (not enough matches, etc.)
    """
    try:
        # Read images
        img1 = cv2.imread(path_a, cv2.IMREAD_GRAYSCALE)
        img2 = cv2.imread(path_b, cv2.IMREAD_GRAYSCALE)

        if img1 is None or img2 is None:
            logger.warning(f"Failed to load images: {path_a}, {path_b}")
            return None

        # Detect SIFT keypoints and descriptors
        sift = cv2.SIFT_create()
        kp1, des1 = sift.detectAndCompute(img1, None)
        kp2, des2 = sift.detectAndCompute(img2, None)

        if des1 is None or des2 is None or len(des1) < MIN_SIFT_MATCHES or len(des2) < MIN_SIFT_MATCHES:
            logger.debug(f"Not enough keypoints for {Path(path_a).stem} vs {Path(path_b).stem}")
            return None

        # Match features using FLANN
        FLANN_INDEX_KDTREE = 1
        index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
        search_params = dict(checks=50)
        flann = cv2.FlannBasedMatcher(index_params, search_params)

        matches = flann.knnMatch(des1, des2, k=2)

        # Apply Lowe's ratio test
        good_matches = []
        for match_pair in matches:
            if len(match_pair) == 2:
                m, n = match_pair
                if m.distance < SIFT_RATIO_TEST * n.distance:
                    good_matches.append(m)

        if len(good_matches) < MIN_SIFT_MATCHES:
            logger.debug(f"Not enough good matches ({len(good_matches)}) for {Path(path_a).stem} vs {Path(path_b).stem}")
            return None

        # Extract matched keypoint coordinates
        pts1 = np.float32([kp1[m.queryIdx].pt for m in good_matches])
        pts2 = np.float32([kp2[m.trainIdx].pt for m in good_matches])

        # Normalize points (assume principal point at center)
        h1, w1 = img1.shape
        h2, w2 = img2.shape

        # Create camera matrix (simplified - assumes reasonable focal length)
        K = np.array([[max(w1, w2), 0, w1/2],
                      [0, max(h1, h2), h1/2],
                      [0, 0, 1]], dtype=np.float64)

        # Find essential matrix
        E, mask = cv2.findEssentialMat(pts1, pts2, K, method=cv2.RANSAC, prob=0.999, threshold=1.0)

        if E is None or mask is None:
            logger.debug(f"Essential matrix computation failed for {Path(path_a).stem} vs {Path(path_b).stem}")
            return None

        # Filter inliers
        inlier_count = np.sum(mask)
        if inlier_count < MIN_SIFT_MATCHES:
            logger.debug(f"Not enough inliers ({inlier_count}) for {Path(path_a).stem} vs {Path(path_b).stem}")
            return None

        # Recover pose (rotation and translation)
        _, R, t, pose_mask = cv2.recoverPose(E, pts1, pts2, K)

        if R is None:
            logger.debug(f"Pose recovery failed for {Path(path_a).stem} vs {Path(path_b).stem}")
            return None

        # Extract rotation angle from rotation matrix
        # angle = arccos((trace(R) - 1) / 2)
        trace = np.trace(R)
        # Clamp to avoid numerical errors in arccos
        cos_angle = np.clip((trace - 1) / 2, -1.0, 1.0)
        angle_rad = np.arccos(cos_angle)
        angle_deg = np.degrees(angle_rad)

        return angle_deg

    except Exception as e:
        logger.debug(f"Angle estimation failed for {path_a} vs {path_b}: {e}")
        return None

# ─── consecutive comparison ───────────────────────────────────────────────────
def compare_consecutive(mids: List[str]) -> List[bool]:
    """
    Compare consecutive images and decide which to keep.

    Rule:
    - For each pair (i, i+1):
      - If rotation angle < 13°: DROP i (keep i+1 as refinement)
      - If rotation angle ≥ 13°: KEEP both (different angles)
      - If angle cannot be estimated: KEEP both (conservative)

    Returns: Boolean list indicating which images to keep
    """
    if len(mids) <= 1:
        return [True] * len(mids)

    keep = [True] * len(mids)

    logger.info(f"Comparing {len(mids)} images consecutively...")

    for i in range(len(mids) - 1):
        if not keep[i]:
            # Already dropped, skip
            continue

        path_a = mids[i]
        path_b = mids[i + 1]

        # Estimate rotation angle
        angle = estimate_rotation_angle(path_a, path_b)

        logger.info(f"\n{'─'*70}")
        logger.info(f"Pair {i+1}/{len(mids)-1}: {Path(path_a).stem} → {Path(path_b).stem}")

        if angle is None:
            # Cannot estimate - keep both (conservative)
            logger.info(f"  ⚠️  Cannot estimate angle → KEEP both (conservative)")
        elif angle < ANGLE_THRESHOLD:
            # Small rotation = refinement, drop earlier
            logger.info(f"  🔄 Angle: {angle:.2f}° < {ANGLE_THRESHOLD}°")
            logger.info(f"     → REFINEMENT: DROP {Path(path_a).stem}, KEEP {Path(path_b).stem}")
            keep[i] = False
        else:
            # Large rotation = different angle, keep both
            logger.info(f"  ✅ Angle: {angle:.2f}° ≥ {ANGLE_THRESHOLD}°")
            logger.info(f"     → DIFFERENT ANGLE: KEEP both")

    return keep

# ─── main deduplication ───────────────────────────────────────────────────────
def remove_near_duplicates(
    groups: List[List[str]],
    deduplication_flag: int = 0,
    metadata_dict: Dict[str, Dict[str, Any]] = None,
    threshold: float = 0.0,
    full_scan: bool = False
) -> List[List[str]]:
    """
    Remove duplicates based on rotation angle between consecutive images.

    Args:
        groups: List of bracketed groups (each group is a list of image paths)
        deduplication_flag: If not 1, return groups unchanged
        metadata_dict: Not used (kept for API compatibility)
        threshold: Not used (kept for API compatibility)
        full_scan: Not used (kept for API compatibility)

    Returns:
        Filtered groups with refinement duplicates removed
    """
    if deduplication_flag != 1 or len(groups) < 2:
        logger.info("Deduplication disabled or insufficient groups")
        return groups

    logger.info(f"\n{'='*70}")
    logger.info(f"ROTATION ANGLE-BASED DEDUPLICATION")
    logger.info(f"{'='*70}")
    logger.info(f"Starting with {len(groups)} groups")
    logger.info(f"Angle threshold: {ANGLE_THRESHOLD}°")

    # Extract middle images from each group
    mids = [g[len(g)//2] for g in groups]

    # Compare consecutive images
    logger.info(f"\n{'='*70}")
    logger.info(f"COMPARING CONSECUTIVE IMAGES")
    logger.info(f"{'='*70}")
    keep = compare_consecutive(mids)

    # Filter groups
    final_groups = [g for g, k in zip(groups, keep) if k]

    # Summary
    logger.info(f"\n{'='*70}")
    logger.info(f"FINAL RESULT")
    logger.info(f"{'='*70}")
    logger.info(f"Groups: {len(groups)} → {len(final_groups)}")
    logger.info(f"Removed: {len(groups) - len(final_groups)} refinements (angle < {ANGLE_THRESHOLD}°)")

    dropped_names = [Path(mids[i]).stem for i in range(len(mids)) if not keep[i]]
    kept_names = [Path(mids[i]).stem for i in range(len(mids)) if keep[i]]

    if dropped_names:
        logger.info(f"\nDropped images:")
        for name in dropped_names:
            logger.info(f"  ❌ {name}")

    logger.info(f"\nKept images:")
    for name in kept_names:
        logger.info(f"  ✅ {name}")

    return final_groups


# ─── test harness ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Rotation angle-based deduplication")
    parser.add_argument("--test-folder", type=str, default="test_1",
                        help="Test folder to process")
    parser.add_argument("--angle-threshold", type=float, default=ANGLE_THRESHOLD,
                        help="Rotation angle threshold in degrees")
    args = parser.parse_args()

    # Override globals if specified
    ANGLE_THRESHOLD = args.angle_threshold

    logger.info(f"Configuration:")
    logger.info(f"  Angle threshold: {ANGLE_THRESHOLD}°")

    # Load test images
    groups = []
    folder = args.test_folder
    if Path(folder).exists():
        folder_images = sorted(Path(folder).glob("*.jpg"))
        for img in folder_images:
            groups.append([str(img)])
        logger.info(f"Loaded {len(groups)} images from {folder}")
    else:
        logger.error(f"Test folder not found: {folder}")
        sys.exit(1)

    if not groups:
        logger.error("No images found in test folder")
        sys.exit(1)

    # Run deduplication
    filtered = remove_near_duplicates(groups, deduplication_flag=1)
