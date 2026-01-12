#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
histogram_hdr_detection.py – Histogram-based HDR duplicate detection (Option D)

Implements histogram comparison to detect HDR vs non-HDR variations of the same shot.
This is particularly useful for real estate photos where HDR processing is common.

How it works:
- HDR images have flattened histograms (wider dynamic range)
- Non-HDR images have peaked histograms (limited range)
- Same scene with different exposure = high shape correlation but different distribution

This can be used standalone or integrated into existing deduplication pipelines.

------------------------------------------------------------
Dependencies
------------------------------------------------------------
    pip install opencv-python-headless numpy
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Dict, Any, Optional, Tuple

import cv2
import numpy as np

# ─── logging ──────────────────────────────────────────────────────────────────
logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")

# ─── configuration ─────────────────────────────────────────────────────────────
# HDR detection thresholds (tunable)
HDR_CORRELATION_MIN = 0.85      # Minimum correlation for HDR pair
HDR_CORRELATION_MAX = 0.98      # Maximum correlation (above = identical, not HDR)
HDR_BRIGHTNESS_DIFF_MIN = 0.1  # Minimum brightness difference
HDR_CONTRAST_DIFF_MIN = 0.15    # Minimum contrast difference

# Integration thresholds (for use with SIFT)
HDR_SIFT_CONFIRM_THRESHOLD = 400  # SIFT matches needed to confirm HDR pair
HDR_HIGH_CORRELATION_THRESHOLD = 0.95  # Very high correlation threshold
HDR_HIGH_SIFT_THRESHOLD = 500          # High SIFT threshold for strong confirmation
HDR_LOW_CORRELATION_THRESHOLD = 0.80    # Below this = different shots


def analyze_histogram_for_hdr(
    img1_path: str,
    img2_path: str
) -> Dict[str, Any]:
    """
    Analyze histograms of two images to detect HDR variations of the same shot.
    
    HDR signature pattern:
    - High correlation (similar overall distribution shape)
    - But not identical (correlation < 0.98)
    - Noticeable brightness or contrast differences
    
    Args:
        img1_path: Path to first image
        img2_path: Path to second image
        
    Returns:
        Dictionary with histogram analysis results:
        - correlation: Histogram correlation (0-1, higher = more similar)
        - chi_square: Chi-square distance (lower = more similar)
        - intersection: Histogram intersection (0-1, higher = more similar)
        - brightness_diff: Normalized brightness difference (0-1)
        - contrast_diff: Normalized contrast difference (0-1)
        - is_likely_hdr_pair: Boolean indicating HDR pair pattern
        - mean1, mean2: Mean brightness values
        - std1, std2: Standard deviation (contrast) values
    """
    try:
        img1 = cv2.imread(img1_path)
        img2 = cv2.imread(img2_path)
        
        if img1 is None:
            raise ValueError(f"Failed to read image: {img1_path}")
        if img2 is None:
            raise ValueError(f"Failed to read image: {img2_path}")
        
        # Calculate 3D color histograms (BGR channels)
        # Using 256 bins per channel for full resolution
        hist1 = cv2.calcHist(
            [img1],
            [0, 1, 2],  # All 3 channels (B, G, R)
            None,       # No mask
            [256, 256, 256],  # 256 bins per channel
            [0, 256, 0, 256, 0, 256]  # Value ranges
        )
        hist2 = cv2.calcHist(
            [img2],
            [0, 1, 2],
            None,
            [256, 256, 256],
            [0, 256, 0, 256, 0, 256]
        )
        
        # Normalize histograms to [0, 1] for comparison
        hist1_norm = cv2.normalize(hist1, hist1).flatten()
        hist2_norm = cv2.normalize(hist2, hist2).flatten()
        
        # Compare histograms using multiple methods
        correlation = cv2.compareHist(hist1, hist2, cv2.HISTCMP_CORREL)
        chi_square = cv2.compareHist(hist1, hist2, cv2.HISTCMP_CHISQR)
        intersection = cv2.compareHist(hist1, hist2, cv2.HISTCMP_INTERSECT)
        
        # Normalize intersection to [0, 1] range
        intersection_norm = intersection / min(hist1.sum(), hist2.sum())
        
        # Calculate brightness and contrast statistics
        # Convert to grayscale for brightness/contrast analysis
        gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
        gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
        
        mean1, std1 = np.mean(gray1), np.std(gray1)
        mean2, std2 = np.mean(gray2), np.std(gray2)
        
        # Normalize differences to [0, 1] range
        brightness_diff = abs(mean1 - mean2) / 255.0
        contrast_diff = abs(std1 - std2) / 128.0  # std typically 0-128
        
        # HDR signature detection
        # Pattern: High correlation (similar distribution shape) but
        # moderate brightness/contrast differences (different exposure)
        is_likely_hdr_pair = (
            correlation > HDR_CORRELATION_MIN and           # Similar overall distribution
            correlation < HDR_CORRELATION_MAX and           # But not identical
            (brightness_diff > HDR_BRIGHTNESS_DIFF_MIN or   # Noticeable brightness change
             contrast_diff > HDR_CONTRAST_DIFF_MIN)         # Or contrast change
        )
        
        return {
            'correlation': float(correlation),
            'chi_square': float(chi_square),
            'intersection': float(intersection_norm),
            'brightness_diff': float(brightness_diff),
            'contrast_diff': float(contrast_diff),
            'is_likely_hdr_pair': bool(is_likely_hdr_pair),
            'mean1': float(mean1),
            'mean2': float(mean2),
            'std1': float(std1),
            'std2': float(std2)
        }
        
    except Exception as e:
        logger.error(f"Histogram analysis failed for {img1_path} vs {img2_path}: {e}")
        # Return neutral values on error
        return {
            'correlation': 0.0,
            'chi_square': float('inf'),
            'intersection': 0.0,
            'brightness_diff': 1.0,
            'contrast_diff': 1.0,
            'is_likely_hdr_pair': False,
            'mean1': 0.0,
            'mean2': 0.0,
            'std1': 0.0,
            'std2': 0.0
        }


def detect_with_histogram(
    img1_path: str,
    img2_path: str,
    sift_matches: Optional[int] = None
) -> Tuple[Optional[bool], str]:
    """
    Enhanced duplicate detection using histogram analysis.
    
    This function combines histogram analysis with optional SIFT matches
    to make duplicate detection decisions.
    
    Args:
        img1_path: Path to first image
        img2_path: Path to second image
        sift_matches: Optional number of SIFT matches (for integration)
        
    Returns:
        Tuple of (decision, reason):
        - decision: True (duplicate), False (different), None (inconclusive)
        - reason: String explaining the decision
    """
    hist_result = analyze_histogram_for_hdr(img1_path, img2_path)
    
    # If SIFT matches provided, use combined logic
    if sift_matches is not None:
        # HDR duplicate pattern: HDR signature + good SIFT matches
        if hist_result['is_likely_hdr_pair'] and sift_matches > HDR_SIFT_CONFIRM_THRESHOLD:
            return True, f"HDR variation detected (corr={hist_result['correlation']:.3f}, SIFT={sift_matches})"
        
        # Very similar histograms + high SIFT = duplicate
        if hist_result['correlation'] > HDR_HIGH_CORRELATION_THRESHOLD and sift_matches > HDR_HIGH_SIFT_THRESHOLD:
            return True, f"Histogram + SIFT confirm (corr={hist_result['correlation']:.3f}, SIFT={sift_matches})"
        
        # Different histograms = likely different shots
        if hist_result['correlation'] < HDR_LOW_CORRELATION_THRESHOLD:
            return False, f"Different histogram shapes (corr={hist_result['correlation']:.3f})"
    
    # Standalone histogram analysis (no SIFT)
    else:
        # Strong HDR signature
        if hist_result['is_likely_hdr_pair']:
            return True, f"HDR variation detected (corr={hist_result['correlation']:.3f})"
        
        # Very high correlation = likely duplicate
        if hist_result['correlation'] > HDR_HIGH_CORRELATION_THRESHOLD:
            return True, f"Very similar histograms (corr={hist_result['correlation']:.3f})"
        
        # Low correlation = likely different
        if hist_result['correlation'] < HDR_LOW_CORRELATION_THRESHOLD:
            return False, f"Different histogram shapes (corr={hist_result['correlation']:.3f})"
    
    # Inconclusive
    return None, f"Histogram inconclusive (corr={hist_result['correlation']:.3f})"


def get_histogram_metrics(
    img1_path: str,
    img2_path: str
) -> Dict[str, Any]:
    """
    Get histogram metrics for integration into composite scoring systems.
    
    Returns normalized metrics suitable for weighted scoring:
    - histogram_similarity: 0-1 score (1.0 = identical, 0.0 = very different)
    - hdr_confidence: 0-1 score (1.0 = strong HDR pair, 0.0 = not HDR pair)
    
    Args:
        img1_path: Path to first image
        img2_path: Path to second image
        
    Returns:
        Dictionary with normalized metrics for scoring
    """
    hist_result = analyze_histogram_for_hdr(img1_path, img2_path)
    
    # Normalize correlation to similarity score (already 0-1)
    histogram_similarity = hist_result['correlation']
    
    # Calculate HDR confidence score
    # Based on how well it matches the HDR pattern
    hdr_confidence = 0.0
    if hist_result['is_likely_hdr_pair']:
        # Strong HDR pattern
        corr_score = (hist_result['correlation'] - HDR_CORRELATION_MIN) / (HDR_CORRELATION_MAX - HDR_CORRELATION_MIN)
        brightness_score = min(hist_result['brightness_diff'] / 0.3, 1.0)  # Normalize to 0-1
        contrast_score = min(hist_result['contrast_diff'] / 0.3, 1.0)  # Normalize to 0-1
        hdr_confidence = (corr_score + brightness_score + contrast_score) / 3.0
    else:
        # Check if close to HDR pattern
        if (hist_result['correlation'] > HDR_CORRELATION_MIN * 0.9 and
            (hist_result['brightness_diff'] > HDR_BRIGHTNESS_DIFF_MIN * 0.7 or
             hist_result['contrast_diff'] > HDR_CONTRAST_DIFF_MIN * 0.7)):
            hdr_confidence = 0.3  # Weak HDR signal
    
    return {
        'histogram_similarity': float(histogram_similarity),
        'hdr_confidence': float(hdr_confidence),
        'raw_metrics': hist_result
    }


# ─── standalone test/demo mode ────────────────────────────────────────────────
def main():
    """Standalone test mode - compare two images."""
    if len(sys.argv) < 3:
        print("Usage: python histogram_hdr_detection.py <image1> <image2> [sift_matches]")
        print("\nExample:")
        print("  python histogram_hdr_detection.py img1.jpg img2.jpg")
        print("  python histogram_hdr_detection.py img1.jpg img2.jpg 450")
        sys.exit(1)
    
    img1_path = sys.argv[1]
    img2_path = sys.argv[2]
    sift_matches = int(sys.argv[3]) if len(sys.argv) > 3 else None
    
    if not Path(img1_path).exists():
        print(f"Error: Image not found: {img1_path}")
        sys.exit(1)
    if not Path(img2_path).exists():
        print(f"Error: Image not found: {img2_path}")
        sys.exit(1)
    
    print(f"\n{'='*70}")
    print(f"Histogram HDR Detection Analysis")
    print(f"{'='*70}")
    print(f"Image 1: {Path(img1_path).name}")
    print(f"Image 2: {Path(img2_path).name}")
    if sift_matches is not None:
        print(f"SIFT Matches: {sift_matches}")
    print(f"{'='*70}\n")
    
    # Analyze histograms
    hist_result = analyze_histogram_for_hdr(img1_path, img2_path)
    
    print("Histogram Analysis Results:")
    print(f"  Correlation:        {hist_result['correlation']:.4f}")
    print(f"  Chi-square:         {hist_result['chi_square']:.2f}")
    print(f"  Intersection:       {hist_result['intersection']:.4f}")
    print(f"  Brightness Diff:    {hist_result['brightness_diff']:.4f}")
    print(f"  Contrast Diff:      {hist_result['contrast_diff']:.4f}")
    print(f"  Mean 1:             {hist_result['mean1']:.2f}")
    print(f"  Mean 2:             {hist_result['mean2']:.2f}")
    print(f"  Std 1:              {hist_result['std1']:.2f}")
    print(f"  Std 2:              {hist_result['std2']:.2f}")
    print(f"  Likely HDR Pair:    {'YES' if hist_result['is_likely_hdr_pair'] else 'NO'}")
    print()
    
    # Get detection decision
    decision, reason = detect_with_histogram(img1_path, img2_path, sift_matches)
    
    print("Detection Decision:")
    if decision is True:
        print(f"  ✅ DUPLICATE: {reason}")
    elif decision is False:
        print(f"  ❌ DIFFERENT: {reason}")
    else:
        print(f"  ⚠️  INCONCLUSIVE: {reason}")
    print()
    
    # Get normalized metrics for scoring
    metrics = get_histogram_metrics(img1_path, img2_path)
    print("Normalized Metrics (for composite scoring):")
    print(f"  Histogram Similarity: {metrics['histogram_similarity']:.4f}")
    print(f"  HDR Confidence:       {metrics['hdr_confidence']:.4f}")
    print()


if __name__ == "__main__":
    main()
