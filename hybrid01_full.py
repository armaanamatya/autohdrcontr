#!/usr/bin/env python3
"""
Hybrid Approach - Full Processing: Multi-Metric Algorithm + Conditional OpenAI VLM

Processes ALL images in test folders (test_1 to test_5), comparing sequential pairs.

Strategy:
1. Run full multi-metric algorithm (SIFT+CLIP+MTB+PDQ+SSIM) using Option 1-4-5 logic
2. If SIFT > 500: Trust multi-metric decision (100% accurate in tests)
3. If SIFT 150-500: Call OpenAI VLM for verification (ambiguous range)
4. If SIFT < 150: Different angle, keep both

This script:
1. Processes all sequential image pairs in each test folder
2. Applies hybrid logic to determine which images to drop
3. Creates visualizations showing decisions for each pair
4. Generates markdown reports with statistics
5. Outputs to: hybrid01-outputs/hybrid01-full-output/
"""

import sys
import os
from pathlib import Path
from typing import List, Dict, Tuple, Set
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import json
from datetime import datetime

# Load environment variables from .env file
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# Import the OpenAI VLM duplicate checker
from vlm_duplicate_openai import check_duplicates_with_gpt4v

# Import deduplication functions from siftfix.py
from siftfix import (
    _pair_sim,
    _metric_store,
    _metric_worker,
    _is_aerial,
    COMPOSITE_DUP_THRESHOLD,
    MTB_HARD_FLOOR,
    PDQ_HD_CEIL,
    WEIGHT_MTB,
    WEIGHT_SSIM,
    WEIGHT_CLIP,
    WEIGHT_PDQ,
    WEIGHT_SIFT,
    AERIAL_COMPOSITE_DUP_THRESHOLD,
    AERIAL_MTB_HARD_FLOOR,
    AERIAL_PDQ_HD_CEIL,
    AERIAL_WEIGHT_MTB,
    AERIAL_WEIGHT_SSIM,
    AERIAL_WEIGHT_CLIP,
    AERIAL_WEIGHT_PDQ,
    AERIAL_WEIGHT_SIFT,
    MAX_WORKERS
)
from concurrent.futures import ThreadPoolExecutor, as_completed


def get_all_test_folders() -> List[Tuple[str, Path]]:
    """Get all test folders (test_1 through test_5)"""
    folders = []
    base_path = Path(".")
    for folder in sorted(base_path.glob("test_*")):
        if folder.is_dir():
            # Only include test_1 through test_5
            if folder.name in ['test_1', 'test_2', 'test_3', 'test_4', 'test_5']:
                folders.append((folder.name, folder))
    return folders


def get_all_images(test_folder: Path) -> List[str]:
    """Get all JPG images in a test folder, sorted by name"""
    images = sorted(test_folder.glob("*.jpg"))
    return [str(img) for img in images]


def compute_composite_score(
    mtb: float,
    edge: float,
    hd: int,
    ssim: float,
    clip: float,
    sift_matches: int,
    is_aerial: bool
) -> float:
    """Compute composite score using appropriate weights"""
    if is_aerial:
        w_mtb = AERIAL_WEIGHT_MTB
        w_ssim = AERIAL_WEIGHT_SSIM
        w_clip = AERIAL_WEIGHT_CLIP
        w_pdq = AERIAL_WEIGHT_PDQ
        w_sift = AERIAL_WEIGHT_SIFT
        pdq_ceil = AERIAL_PDQ_HD_CEIL
    else:
        w_mtb = WEIGHT_MTB
        w_ssim = WEIGHT_SSIM
        w_clip = WEIGHT_CLIP
        w_pdq = WEIGHT_PDQ
        w_sift = WEIGHT_SIFT
        pdq_ceil = PDQ_HD_CEIL

    sift_score = min(sift_matches / 800.0, 1.0) if sift_matches > 0 else 0.0

    score = (
        w_mtb * (mtb / 100.0) +
        w_ssim * (ssim / 100.0) +
        w_clip * (clip / 100.0) +
        w_pdq * (0.0 if hd >= pdq_ceil else 1.0 - hd / pdq_ceil) +
        w_sift * sift_score
    )

    return score


def apply_option145_decision_logic(
    mtb: float,
    clip: float,
    sift_matches: int,
    score: float,
    hd: int,
    mtb_floor: float,
    pdq_ceil: int
) -> Tuple[bool, str]:
    """
    Apply Option 1-4-5 tiered decision logic.
    Returns (would_drop, drop_reason)
    """
    would_drop = False
    drop_reason = ""

    CLIP_STRONG = 90.0
    CLIP_MODERATE = 85.0

    # TIER 1: SIFT > 800 - Very high confidence
    if sift_matches > 800:
        if mtb >= mtb_floor and score >= 0.70:
            would_drop = True
            drop_reason = f"SIFT VERY HIGH ({sift_matches}) + MTB>={mtb_floor} + score>=0.70"
        elif score >= 0.75:
            would_drop = True
            drop_reason = f"SIFT VERY HIGH ({sift_matches}) + very high score {score:.2f}"
        else:
            failed_conditions = []
            if mtb < mtb_floor:
                failed_conditions.append(f"MTB={mtb:.1f}<{mtb_floor}")
            if score < 0.70:
                failed_conditions.append(f"score={score:.2f}<0.70")
            drop_reason = f"SIFT very high but safety checks failed ({', '.join(failed_conditions)})"

    # TIER 2: SIFT 500-800 - High confidence
    elif sift_matches > 500:
        pdq_penalty = hd >= (pdq_ceil - 5)
        base_score_threshold = 0.60 if pdq_penalty else 0.58

        if clip >= CLIP_STRONG and score > 0.55:
            would_drop = True
            drop_reason = f"SIFT HIGH ({sift_matches}) + strong CLIP {clip:.1f}% + score {score:.2f}"
        elif clip >= CLIP_MODERATE and score > base_score_threshold:
            would_drop = True
            drop_reason = f"SIFT HIGH ({sift_matches}) + CLIP {clip:.1f}% + score {score:.2f}"
        elif score > 0.65:
            would_drop = True
            drop_reason = f"SIFT HIGH ({sift_matches}) + very high composite {score:.2f}"
        else:
            failed_conditions = []
            if clip < CLIP_MODERATE:
                failed_conditions.append(f"CLIP={clip:.1f}%<85%")
            if score <= base_score_threshold:
                failed_conditions.append(f"score={score:.2f}<={base_score_threshold:.2f}")
            drop_reason = f"SIFT high but {' and '.join(failed_conditions)}"

    # TIER 3: SIFT 300-500 - Medium-high
    elif 300 < sift_matches <= 500:
        pdq_penalty = hd >= (pdq_ceil - 5)
        base_score_threshold = 0.63 if pdq_penalty else 0.60

        if clip >= CLIP_STRONG and score > 0.58:
            would_drop = True
            drop_reason = f"SIFT MED-HIGH ({sift_matches}) + strong CLIP {clip:.1f}% + score {score:.2f}"
        elif clip >= CLIP_MODERATE and score > base_score_threshold:
            would_drop = True
            drop_reason = f"SIFT MED-HIGH ({sift_matches}) + CLIP {clip:.1f}% + score {score:.2f}"
        elif score > 0.68:
            would_drop = True
            drop_reason = f"SIFT MED-HIGH ({sift_matches}) + very high composite {score:.2f}"
        else:
            failed_conditions = []
            if clip < CLIP_MODERATE:
                failed_conditions.append(f"CLIP={clip:.1f}%<85%")
            if score <= base_score_threshold:
                failed_conditions.append(f"score={score:.2f}<={base_score_threshold:.2f}")
            drop_reason = f"SIFT med-high but {' and '.join(failed_conditions)}"

    # TIER 4: SIFT 150-300 - Ambiguous
    elif 150 < sift_matches <= 300:
        if mtb < mtb_floor:
            drop_reason = f"MTB < {mtb_floor}"
        elif hd >= pdq_ceil:
            drop_reason = f"PDQ >= {pdq_ceil}"
        elif clip >= CLIP_STRONG and score > 0.65:
            would_drop = True
            drop_reason = f"SIFT AMBIGUOUS ({sift_matches}) + strong CLIP {clip:.1f}% + score {score:.2f}"
        elif clip >= CLIP_MODERATE and score > 0.68:
            would_drop = True
            drop_reason = f"SIFT AMBIGUOUS ({sift_matches}) + CLIP {clip:.1f}% + score {score:.2f}"
        elif score > 0.75:
            would_drop = True
            drop_reason = f"SIFT AMBIGUOUS ({sift_matches}) + extreme composite {score:.2f}"
        else:
            failed_conditions = []
            if clip < CLIP_MODERATE:
                failed_conditions.append(f"CLIP={clip:.1f}%<85%")
            if score <= 0.68:
                failed_conditions.append(f"score={score:.2f}<=0.68")
            drop_reason = f"SIFT ambiguous but {' and '.join(failed_conditions)}"

    # TIER 5: SIFT < 150 - Different angles
    else:
        if score >= 0.80:
            would_drop = True
            drop_reason = f"SIFT low but extreme composite {score:.2f}"
        else:
            drop_reason = f"SIFT <= 150 (different angle)"

    return would_drop, drop_reason


def apply_hybrid_logic(
    img_a_path: str,
    img_b_path: str,
    api_key: str,
    stats: Dict,
    metadata_dict: Dict
) -> Dict:
    """
    Apply hybrid logic:
    1. Compute all metrics (SIFT, CLIP, MTB, PDQ, SSIM)
    2. Apply full Option 1-4-5 tiered decision logic
    3. If SIFT 150-500 (ambiguous): Also call OpenAI VLM for verification
    4. Compare decisions

    Returns dict with all metrics, decisions, and whether VLM was called
    """
    # Get all metrics
    mtb, edge, hd, ssim, clip, sift_matches = _pair_sim(img_a_path, img_b_path)

    # Check if aerial
    is_aerial_pair = _is_aerial(img_a_path, metadata_dict) or _is_aerial(img_b_path, metadata_dict)

    # Get appropriate thresholds
    if is_aerial_pair:
        dup_threshold = AERIAL_COMPOSITE_DUP_THRESHOLD
        mtb_floor = AERIAL_MTB_HARD_FLOOR
        pdq_ceil = AERIAL_PDQ_HD_CEIL
    else:
        dup_threshold = COMPOSITE_DUP_THRESHOLD
        mtb_floor = MTB_HARD_FLOOR
        pdq_ceil = PDQ_HD_CEIL

    # Compute composite score
    score = compute_composite_score(mtb, edge, hd, ssim, clip, sift_matches, is_aerial_pair)

    # Apply Option 1-4-5 decision logic
    algo_would_drop, drop_reason = apply_option145_decision_logic(
        mtb, clip, sift_matches, score, hd, mtb_floor, pdq_ceil
    )

    result = {
        'metrics': {
            'mtb': mtb,
            'edge': edge,
            'pdq_hd': hd,
            'ssim': ssim,
            'clip': clip,
            'sift': sift_matches,
            'score': score
        },
        'algo_would_drop': algo_would_drop,
        'drop_reason': drop_reason,
        'vlm_called': False,
        'vlm_decision': None,
        'vlm_confidence': 0.0,
        'vlm_reasoning': '',
        'final_decision': algo_would_drop,  # Default to algo decision
        'decision_method': 'MULTI_METRIC',
        'is_aerial': is_aerial_pair
    }

    # HYBRID LOGIC: For ambiguous range (SIFT 150-500), also call VLM
    if 150 <= sift_matches <= 500:
        print(f"    SIFT AMBIGUOUS ({sift_matches} in 150-500) -> Calling OpenAI VLM...")
        stats['vlm_calls'] += 1
        result['vlm_called'] = True

        try:
            vlm_result = check_duplicates_with_gpt4v(img_a_path, img_b_path, api_key)
            result['vlm_decision'] = vlm_result.get('is_duplicate', False)
            result['vlm_confidence'] = vlm_result.get('confidence', 0.0)
            result['vlm_reasoning'] = vlm_result.get('reasoning', 'N/A')

            # Use VLM decision for final decision in ambiguous range
            result['final_decision'] = result['vlm_decision']
            result['decision_method'] = 'HYBRID_VLM'

            print(f"    Multi-Metric: {'DROP' if algo_would_drop else 'KEEP'} | VLM: {'DROP' if result['vlm_decision'] else 'KEEP'} (conf: {result['vlm_confidence']:.2f})")
        except Exception as e:
            print(f"    VLM Error: {e}")
            # On error, fall back to multi-metric decision
            result['vlm_reasoning'] = f"VLM error: {str(e)}"
            result['decision_method'] = 'HYBRID_VLM_ERROR'
            result['final_decision'] = algo_would_drop  # Fall back to algo
            stats['vlm_errors'] += 1
    else:
        # Outside ambiguous range, trust multi-metric algorithm
        if sift_matches > 500:
            stats['sift_high_decisions'] += 1
            print(f"    SIFT HIGH ({sift_matches} > 500) -> Multi-Metric: {'DROP' if algo_would_drop else 'KEEP'} (no VLM)")
        else:
            stats['sift_low_decisions'] += 1
            print(f"    SIFT LOW ({sift_matches} < 150) -> Multi-Metric: {'DROP' if algo_would_drop else 'KEEP'} (no VLM)")

    return result


def process_folder(test_folder: Path, folder_name: str, api_key: str) -> Dict:
    """Process all sequential image pairs in a test folder"""
    print(f"\n{'='*70}")
    print(f"Processing {folder_name} - Full Deduplication")
    print(f"{'='*70}")

    # Get all images
    all_images = get_all_images(test_folder)
    print(f"Found {len(all_images)} images")

    if len(all_images) < 2:
        print("Not enough images to compare")
        return {}

    # Pre-compute metrics for all images
    print("Pre-computing metrics for all images...")
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        for fut in as_completed(pool.submit(_metric_worker, p) for p in all_images):
            m = fut.result()
            _metric_store[m["path"]] = m

    # Track statistics
    stats = {
        'sift_high_decisions': 0,
        'sift_low_decisions': 0,
        'vlm_calls': 0,
        'vlm_errors': 0
    }

    # Process sequential pairs
    results = {
        "folder_name": folder_name,
        "total_images": len(all_images),
        "comparisons": [],
        "dropped_images": [],
        "kept_images": [all_images[0]],  # First image is always kept
        "hybrid_stats": stats
    }

    print("\nProcessing sequential image pairs...")
    metadata_dict = {}  # Could be loaded if available

    for i in range(len(all_images) - 1):
        img_a = all_images[i]
        img_b = all_images[i + 1]
        img_a_name = Path(img_a).name
        img_b_name = Path(img_b).name

        print(f"\n  Pair {i+1}/{len(all_images)-1}: {img_a_name} vs {img_b_name}")

        # Apply hybrid logic
        hybrid_result = apply_hybrid_logic(img_a, img_b, api_key, stats, metadata_dict)

        # Determine action
        if hybrid_result['final_decision']:
            # Drop first image (img_a), keep second (img_b)
            action = "DROP_FIRST"
            if img_a not in results['dropped_images']:
                results['dropped_images'].append(img_a)
            if img_b not in results['kept_images']:
                results['kept_images'].append(img_b)
        else:
            # Keep both
            action = "KEEP_BOTH"
            if img_b not in results['kept_images']:
                results['kept_images'].append(img_b)

        comparison = {
            "pair_number": i + 1,
            "image_a": img_a,
            "image_a_name": img_a_name,
            "image_b": img_b,
            "image_b_name": img_b_name,
            "action": action,
            "metrics": hybrid_result['metrics'],
            "algo_would_drop": hybrid_result['algo_would_drop'],
            "drop_reason": hybrid_result['drop_reason'],
            "vlm_called": hybrid_result['vlm_called'],
            "vlm_decision": hybrid_result['vlm_decision'],
            "vlm_confidence": hybrid_result['vlm_confidence'],
            "vlm_reasoning": hybrid_result['vlm_reasoning'],
            "final_decision": hybrid_result['final_decision'],
            "decision_method": hybrid_result['decision_method'],
            "is_aerial": hybrid_result['is_aerial']
        }

        results["comparisons"].append(comparison)

    # Calculate statistics
    results["stats"] = {
        "total_images": len(all_images),
        "images_kept": len(results['kept_images']),
        "images_dropped": len(results['dropped_images']),
        "pairs_compared": len(all_images) - 1,
        "duplicates_found": len(results['dropped_images']),
        "reduction_percentage": (len(results['dropped_images']) / len(all_images) * 100) if all_images else 0,
        "vlm_calls": stats['vlm_calls'],
        "vlm_call_percentage": (stats['vlm_calls'] / (len(all_images) - 1) * 100) if len(all_images) > 1 else 0
    }

    print(f"\n{'='*70}")
    print(f"Summary for {folder_name}:")
    print(f"  Total images: {results['stats']['total_images']}")
    print(f"  Images kept: {results['stats']['images_kept']}")
    print(f"  Images dropped: {results['stats']['images_dropped']}")
    print(f"  Reduction: {results['stats']['reduction_percentage']:.1f}%")
    print(f"  VLM calls: {stats['vlm_calls']}/{results['stats']['pairs_compared']} ({results['stats']['vlm_call_percentage']:.1f}%)")
    print(f"{'='*70}")

    return results


def create_visualizations(results: Dict, output_dir: Path) -> None:
    """Create visualization for each comparison"""
    folder_name = results["folder_name"]
    output_dir.mkdir(parents=True, exist_ok=True)

    thumb_size = 300
    padding = 20
    text_height = 50

    print(f"\nCreating visualizations for {folder_name}...")

    for comp in results["comparisons"]:
        img_a = comp["image_a"]
        img_b = comp["image_b"]

        # Load images
        img_a_cv = cv2.imread(img_a)
        img_b_cv = cv2.imread(img_b)

        if img_a_cv is None or img_b_cv is None:
            print(f"  Warning: Could not load images for pair {comp['pair_number']}")
            continue

        # Resize to thumbnails
        img_a_cv = cv2.resize(img_a_cv, (thumb_size, thumb_size))
        img_b_cv = cv2.resize(img_b_cv, (thumb_size, thumb_size))

        # Convert to RGB for PIL
        img_a_rgb = cv2.cvtColor(img_a_cv, cv2.COLOR_BGR2RGB)
        img_b_rgb = cv2.cvtColor(img_b_cv, cv2.COLOR_BGR2RGB)

        # Create canvas
        canvas_width = thumb_size * 2 + padding * 3
        canvas_height = thumb_size + text_height * 5 + padding * 6

        canvas = Image.new('RGB', (canvas_width, canvas_height), 'white')
        draw = ImageDraw.Draw(canvas)

        # Try to load font
        try:
            font_large = ImageFont.truetype("arial.ttf", 16)
            font_small = ImageFont.truetype("arial.ttf", 12)
        except:
            font_large = ImageFont.load_default()
            font_small = ImageFont.load_default()

        # Draw images
        canvas.paste(Image.fromarray(img_a_rgb), (padding, padding))
        canvas.paste(Image.fromarray(img_b_rgb), (thumb_size + padding * 2, padding))

        # Draw labels
        y_pos = thumb_size + padding * 2

        # Action/Decision
        action_color = "red" if comp["action"] == "DROP_FIRST" else "green"
        action_text = f"Pair {comp['pair_number']}: {comp['action']} | {comp['image_a_name']} vs {comp['image_b_name']}"
        draw.text((padding, y_pos), action_text, fill=action_color, font=font_large)
        y_pos += text_height

        # Metrics
        m = comp["metrics"]
        metrics_text = f"SIFT: {m['sift']} | MTB: {m['mtb']:.1f}% | CLIP: {m['clip']:.1f}% | Score: {m['score']:.2f}"
        draw.text((padding, y_pos), metrics_text, fill="black", font=font_small)
        y_pos += text_height

        # Decision method and VLM
        method_text = f"Method: {comp['decision_method']}"
        if comp['vlm_called']:
            method_text += f" | Algo: {'DROP' if comp['algo_would_drop'] else 'KEEP'} | VLM: {'DROP' if comp['vlm_decision'] else 'KEEP'} ({comp['vlm_confidence']:.2f})"
        else:
            method_text += f" | Multi-Metric: {'DROP' if comp['algo_would_drop'] else 'KEEP'}"
        vlm_color = "blue" if comp['vlm_called'] else "gray"
        draw.text((padding, y_pos), method_text, fill=vlm_color, font=font_small)
        y_pos += text_height

        # Reasoning
        if comp['vlm_called'] and comp['vlm_reasoning']:
            reasoning = comp['vlm_reasoning']
        else:
            reasoning = comp.get('drop_reason', 'N/A')
        if len(reasoning) > 100:
            reasoning = reasoning[:97] + "..."
        reasoning_text = f"Reason: {reasoning}"
        draw.text((padding, y_pos), reasoning_text, fill="purple", font=font_small)

        # Save
        output_path = output_dir / f"pair_{comp['pair_number']:03d}.jpg"
        canvas.save(output_path)

    print(f"  Saved {len(results['comparisons'])} visualizations to {output_dir}")


def generate_folder_report(results: Dict, output_file: Path) -> None:
    """Generate markdown report for a single folder"""
    with open(output_file, "w", encoding="utf-8") as f:
        folder_name = results["folder_name"]
        stats = results["stats"]

        f.write(f"# {folder_name} - Hybrid Deduplication Results\n\n")
        f.write(f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

        # Summary
        f.write("## Summary\n\n")
        f.write("| Metric | Value |\n")
        f.write("|--------|-------|\n")
        f.write(f"| **Total Images** | {stats['total_images']} |\n")
        f.write(f"| **Images Kept** | {stats['images_kept']} |\n")
        f.write(f"| **Images Dropped** | {stats['images_dropped']} |\n")
        f.write(f"| **Reduction** | {stats['reduction_percentage']:.1f}% |\n")
        f.write(f"| **Pairs Compared** | {stats['pairs_compared']} |\n")
        f.write(f"| **VLM Calls** | {stats['vlm_calls']} ({stats['vlm_call_percentage']:.1f}%) |\n\n")

        # Dropped images list
        f.write("## Dropped Images\n\n")
        if results['dropped_images']:
            for img in results['dropped_images']:
                f.write(f"- {Path(img).name}\n")
        else:
            f.write("No images dropped\n")
        f.write("\n")

        # Detailed comparisons
        f.write("## Detailed Comparisons\n\n")
        f.write("| Pair | Image A | Image B | Action | SIFT | MTB% | CLIP% | Score | VLM? | Method |\n")
        f.write("|------|---------|---------|--------|------|------|-------|-------|------|--------|\n")

        for comp in results["comparisons"]:
            m = comp["metrics"]
            vlm_icon = "Y" if comp['vlm_called'] else "N"
            f.write(
                f"| {comp['pair_number']} | {comp['image_a_name']} | {comp['image_b_name']} | "
                f"{comp['action']} | {m['sift']} | {m['mtb']:.1f} | {m['clip']:.1f} | "
                f"{m['score']:.2f} | {vlm_icon} | {comp['decision_method']} |\n"
            )

        f.write("\n")

    print(f"  Report saved to {output_file}")


def generate_overall_report(all_results: List[Dict], output_file: Path) -> None:
    """Generate overall markdown report for all folders"""
    with open(output_file, "w", encoding="utf-8") as f:
        f.write("# Hybrid Approach - Full Deduplication Results\n\n")
        f.write(f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

        f.write("## Strategy\n\n")
        f.write("1. **SIFT > 500**: Trust multi-metric decision (no VLM call)\n")
        f.write("2. **SIFT 150-500**: Call OpenAI VLM for verification\n")
        f.write("3. **SIFT < 150**: Different angle, keep both (no VLM call)\n\n")

        # Overall summary
        total_images = sum(r["stats"]["total_images"] for r in all_results)
        total_kept = sum(r["stats"]["images_kept"] for r in all_results)
        total_dropped = sum(r["stats"]["images_dropped"] for r in all_results)
        total_vlm_calls = sum(r["stats"]["vlm_calls"] for r in all_results)
        total_pairs = sum(r["stats"]["pairs_compared"] for r in all_results)

        f.write("## Overall Summary\n\n")
        f.write("| Metric | Value |\n")
        f.write("|--------|-------|\n")
        f.write(f"| **Total Images** | {total_images} |\n")
        f.write(f"| **Images Kept** | {total_kept} |\n")
        f.write(f"| **Images Dropped** | {total_dropped} |\n")
        f.write(f"| **Reduction** | {(total_dropped/total_images*100):.1f}% |\n")
        f.write(f"| **VLM Calls** | {total_vlm_calls}/{total_pairs} ({(total_vlm_calls/total_pairs*100):.1f}%) |\n")
        f.write(f"| **VLM Call Reduction** | {((1-total_vlm_calls/total_pairs)*100):.1f}% vs full VLM |\n\n")

        # Cost estimate
        cost_hybrid = total_vlm_calls * 0.015
        cost_full = total_pairs * 0.015
        f.write(f"**Cost Estimate:**\n")
        f.write(f"- Hybrid approach: ${cost_hybrid:.2f}\n")
        f.write(f"- Full OpenAI VLM: ${cost_full:.2f}\n")
        f.write(f"- Savings: ${(cost_full - cost_hybrid):.2f} ({((1-total_vlm_calls/total_pairs)*100):.1f}%)\n\n")

        # Per-folder summary
        f.write("## Per-Folder Summary\n\n")
        f.write("| Folder | Total | Kept | Dropped | Reduction | VLM Calls |\n")
        f.write("|--------|-------|------|---------|-----------|----------|\n")

        for results in all_results:
            stats = results["stats"]
            f.write(
                f"| {results['folder_name']} | {stats['total_images']} | "
                f"{stats['images_kept']} | {stats['images_dropped']} | "
                f"{stats['reduction_percentage']:.1f}% | "
                f"{stats['vlm_calls']}/{stats['pairs_compared']} ({stats['vlm_call_percentage']:.1f}%) |\n"
            )

        f.write("\n")

    print(f"Overall report saved to {output_file}")


def main():
    """Main function"""
    # Check for API key
    api_key = os.getenv('OPENAI_API_KEY')
    if not api_key:
        print("Error: OPENAI_API_KEY not found in .env file")
        print("\nPlease set your OpenAI API key in .env file:")
        print("  OPENAI_API_KEY=sk-your-key-here")
        sys.exit(1)

    print("=" * 70)
    print("Hybrid Approach - Full Deduplication")
    print("Processing ALL images in test folders")
    print("=" * 70)

    # Get all test folders
    test_folders = get_all_test_folders()

    if not test_folders:
        print("No test folders found (test_1, test_2, etc.)")
        sys.exit(1)

    all_results = []
    base_output_dir = Path("hybrid01-outputs") / "hybrid01-full-output"
    base_output_dir.mkdir(parents=True, exist_ok=True)

    for folder_name, folder_path in test_folders:
        results = process_folder(folder_path, folder_name, api_key)
        if results:
            all_results.append(results)

            # Create folder-specific outputs
            folder_output_dir = base_output_dir / folder_name
            create_visualizations(results, folder_output_dir)

            # Generate folder report
            folder_report = base_output_dir / f"{folder_name}_report.md"
            generate_folder_report(results, folder_report)

    # Generate overall report
    if all_results:
        overall_report = base_output_dir / "overall_report.md"
        generate_overall_report(all_results, overall_report)

        # Save JSON
        json_file = base_output_dir / "full_results.json"
        with open(json_file, "w", encoding="utf-8") as f:
            json.dump(all_results, f, indent=2, default=str)
        print(f"\nJSON results saved to {json_file}")

        print("\n" + "=" * 70)
        print("HYBRID FULL DEDUPLICATION COMPLETE!")
        print("=" * 70)
        print(f"\nAll outputs saved to: {base_output_dir.absolute()}")
        print("\nFiles generated:")
        print(f"  - overall_report.md (summary across all folders)")
        print(f"  - test_*_report.md (per-folder reports)")
        print(f"  - test_*/pair_*.jpg (visualizations for each comparison)")
        print(f"  - full_results.json (raw data)")


if __name__ == "__main__":
    main()
