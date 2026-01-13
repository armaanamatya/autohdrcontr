#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
test_histogram_all.py - Test histogram HDR detection on all test folders

Runs histogram_hdr_detection.py on adjacent image pairs in test_1 through test_5.
"""

import os
import sys
from pathlib import Path
from typing import List, Tuple
import logging

# Import the histogram detection module
from histogram_hdr_detection import (
    analyze_histogram_for_hdr,
    detect_with_histogram,
    get_histogram_metrics
)

# ─── Configuration ─────────────────────────────────────────────────────────────
FULL_SCAN = False  # If True, compare all pairs; if False, compare adjacent pairs only
TEST_FOLDERS = [f"test_{i}" for i in range(1, 6)]
SUPPORTED_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG'}

# ─── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)


def get_images_from_folder(folder_path: Path) -> List[Path]:
    """Get all image files from a folder, sorted by name."""
    if not folder_path.exists():
        logger.warning(f"Folder not found: {folder_path}")
        return []

    images = [
        f for f in folder_path.iterdir()
        if f.is_file() and f.suffix in SUPPORTED_EXTENSIONS
    ]
    return sorted(images)


def get_image_pairs(images: List[Path], full_scan: bool = False) -> List[Tuple[Path, Path]]:
    """
    Generate image pairs for comparison.

    Args:
        images: List of image paths
        full_scan: If True, return all pairs; if False, return adjacent pairs only

    Returns:
        List of (image1, image2) tuples
    """
    if len(images) < 2:
        return []

    pairs = []
    if full_scan:
        # All possible pairs
        for i in range(len(images)):
            for j in range(i + 1, len(images)):
                pairs.append((images[i], images[j]))
    else:
        # Adjacent pairs only
        for i in range(len(images) - 1):
            pairs.append((images[i], images[i + 1]))

    return pairs


def test_folder(folder_path: Path, full_scan: bool = False):
    """Test all image pairs in a folder and display results."""
    print(f"\n{'='*80}")
    print(f"📁 Testing Folder: {folder_path.name}")
    print(f"{'='*80}")

    images = get_images_from_folder(folder_path)

    if len(images) < 2:
        print(f"⚠️  Skipping {folder_path.name}: Found {len(images)} image(s), need at least 2")
        return

    print(f"Found {len(images)} images:")
    for img in images:
        print(f"  • {img.name}")
    print()

    pairs = get_image_pairs(images, full_scan)
    print(f"Comparison mode: {'ALL PAIRS' if full_scan else 'ADJACENT PAIRS'}")
    print(f"Total comparisons: {len(pairs)}\n")

    # Track results
    duplicates = []
    different = []
    inconclusive = []

    for idx, (img1, img2) in enumerate(pairs, 1):
        print(f"\n{'─'*80}")
        print(f"Comparison {idx}/{len(pairs)}")
        print(f"{'─'*80}")
        print(f"Image 1: {img1.name}")
        print(f"Image 2: {img2.name}")
        print()

        # Analyze histograms
        hist_result = analyze_histogram_for_hdr(str(img1), str(img2))

        print("Histogram Metrics:")
        print(f"  Correlation:        {hist_result['correlation']:.4f}")
        print(f"  Chi-square:         {hist_result['chi_square']:.2f}")
        print(f"  Intersection:       {hist_result['intersection']:.4f}")
        print(f"  Brightness Diff:    {hist_result['brightness_diff']:.4f}")
        print(f"  Contrast Diff:      {hist_result['contrast_diff']:.4f}")
        print(f"  Mean (img1/img2):   {hist_result['mean1']:.2f} / {hist_result['mean2']:.2f}")
        print(f"  Std Dev (img1/img2): {hist_result['std1']:.2f} / {hist_result['std2']:.2f}")
        print(f"  HDR Pattern:        {'✅ YES' if hist_result['is_likely_hdr_pair'] else '❌ NO'}")
        print()

        # Get detection decision
        decision, reason = detect_with_histogram(str(img1), str(img2), sift_matches=None)

        # Get normalized metrics
        metrics = get_histogram_metrics(str(img1), str(img2))

        print("Detection Result:")
        if decision is True:
            print(f"  ✅ DUPLICATE: {reason}")
            duplicates.append((img1.name, img2.name, hist_result['correlation']))
        elif decision is False:
            print(f"  ❌ DIFFERENT: {reason}")
            different.append((img1.name, img2.name, hist_result['correlation']))
        else:
            print(f"  ⚠️  INCONCLUSIVE: {reason}")
            inconclusive.append((img1.name, img2.name, hist_result['correlation']))

        print(f"\nNormalized Scores:")
        print(f"  Histogram Similarity: {metrics['histogram_similarity']:.4f}")
        print(f"  HDR Confidence:       {metrics['hdr_confidence']:.4f}")

    # Summary for this folder
    print(f"\n{'='*80}")
    print(f"📊 Summary for {folder_path.name}")
    print(f"{'='*80}")
    print(f"Total Comparisons: {len(pairs)}")
    print(f"  ✅ Duplicates:    {len(duplicates)}")
    print(f"  ❌ Different:     {len(different)}")
    print(f"  ⚠️  Inconclusive: {len(inconclusive)}")

    if duplicates:
        print(f"\nDuplicate Pairs:")
        for img1_name, img2_name, corr in duplicates:
            print(f"  • {img1_name} ↔ {img2_name} (corr={corr:.4f})")

    if different:
        print(f"\nDifferent Pairs:")
        for img1_name, img2_name, corr in different:
            print(f"  • {img1_name} ↔ {img2_name} (corr={corr:.4f})")

    if inconclusive:
        print(f"\nInconclusive Pairs:")
        for img1_name, img2_name, corr in inconclusive:
            print(f"  • {img1_name} ↔ {img2_name} (corr={corr:.4f})")


def main():
    """Main entry point - test all folders."""
    print(f"\n{'#'*80}")
    print(f"# Histogram HDR Detection Test Suite")
    print(f"{'#'*80}")
    print(f"Mode: {'FULL SCAN (all pairs)' if FULL_SCAN else 'ADJACENT PAIRS ONLY'}")
    print(f"Test Folders: {', '.join(TEST_FOLDERS)}")
    print(f"{'#'*80}")

    base_path = Path.cwd()

    # Track overall statistics
    total_comparisons = 0
    total_duplicates = 0
    total_different = 0
    total_inconclusive = 0

    for folder_name in TEST_FOLDERS:
        folder_path = base_path / folder_name

        if not folder_path.exists():
            print(f"\n⚠️  Folder not found: {folder_name}")
            continue

        # Test this folder
        images = get_images_from_folder(folder_path)
        pairs = get_image_pairs(images, FULL_SCAN)

        if not pairs:
            print(f"\n⚠️  Skipping {folder_name}: Not enough images for comparison")
            continue

        test_folder(folder_path, FULL_SCAN)

        # Update overall statistics
        total_comparisons += len(pairs)

    # Overall summary
    print(f"\n\n{'#'*80}")
    print(f"# Overall Test Summary")
    print(f"{'#'*80}")
    print(f"Folders Tested: {len(TEST_FOLDERS)}")
    print(f"Total Comparisons: {total_comparisons}")
    print(f"\n✅ Test suite completed successfully!")
    print(f"{'#'*80}\n")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️  Test interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Test failed: {e}", exc_info=True)
        sys.exit(1)
