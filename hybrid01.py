#!/usr/bin/env python3
"""
Hybrid Approach: Multi-Metric Algorithm + Conditional OpenAI VLM

Strategy:
1. Run full multi-metric algorithm (SIFT+CLIP+MTB+PDQ+SSIM) using Option 1-4-5 logic
2. If SIFT > 500: Trust multi-metric decision (100% accurate in tests)
3. If SIFT 150-500: Call OpenAI VLM for verification (ambiguous range)
4. If SIFT < 150: Different angle, keep both

Expected Results:
- 50-60% reduction in API calls vs full OpenAI
- 85-95% overall accuracy
- Lower cost while maintaining high accuracy

This script:
1. Computes all metrics (SIFT, CLIP, MTB, PDQ, SSIM) for ground truth pairs
2. Applies full tiered decision logic from Option 1-4-5
3. For ambiguous cases (SIFT 150-500), also calls VLM for verification
4. Compares results to ground truth
5. Creates visualizations and reports in hybrid01-outputs/
"""

import sys
import os
from pathlib import Path
from typing import List, Dict, Tuple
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


def find_ground_truth_duplicates(test_folder: Path) -> Dict[str, str]:
    """
    Find ground truth duplicates in a test folder.
    Returns: Dict mapping duplicate image path -> refined image path
    """
    images = sorted(test_folder.glob("*.jpg"))
    ground_truth = {}

    for i, img_path in enumerate(images):
        if "_duplicate" in img_path.stem:
            # The refined shot is the next image after the duplicate
            if i + 1 < len(images):
                refined_path = images[i + 1]
                ground_truth[str(img_path)] = str(refined_path)
            else:
                print(f"Warning: {img_path.name} is last image, no refined shot found")

    return ground_truth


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
            drop_reason = f"SIFT VERY HIGH ({sift_matches}) + MTB≥{mtb_floor} + score≥0.70"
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
                failed_conditions.append(f"score={score:.2f}≤{base_score_threshold:.2f}")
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
                failed_conditions.append(f"score={score:.2f}≤{base_score_threshold:.2f}")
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
                failed_conditions.append(f"score={score:.2f}≤0.68")
            drop_reason = f"SIFT ambiguous but {' and '.join(failed_conditions)}"

    # TIER 5: SIFT < 150 - Different angles
    else:
        if score >= 0.80:
            would_drop = True
            drop_reason = f"SIFT low but extreme composite {score:.2f}"
        else:
            drop_reason = f"SIFT ≤ 150 (different angle)"

    return would_drop, drop_reason


def apply_hybrid_logic(
    dup_path: str,
    refined_path: str,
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
    mtb, edge, hd, ssim, clip, sift_matches = _pair_sim(dup_path, refined_path)

    # Check if aerial
    is_aerial_pair = _is_aerial(dup_path, metadata_dict) or _is_aerial(refined_path, metadata_dict)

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
        print(f"  SIFT AMBIGUOUS ({sift_matches} in 150-500) -> Calling OpenAI VLM for verification...")
        stats['vlm_calls'] += 1
        result['vlm_called'] = True

        try:
            vlm_result = check_duplicates_with_gpt4v(dup_path, refined_path, api_key)
            result['vlm_decision'] = vlm_result.get('is_duplicate', False)
            result['vlm_confidence'] = vlm_result.get('confidence', 0.0)
            result['vlm_reasoning'] = vlm_result.get('reasoning', 'N/A')

            # Use VLM decision for final decision in ambiguous range
            result['final_decision'] = result['vlm_decision']
            result['decision_method'] = 'HYBRID_VLM'

            print(f"  Multi-Metric: {'DROP' if algo_would_drop else 'KEEP'} | VLM: {'DROP' if result['vlm_decision'] else 'KEEP'} (confidence: {result['vlm_confidence']:.2f})")
        except Exception as e:
            print(f"  VLM Error: {e}")
            # On error, fall back to multi-metric decision
            result['vlm_reasoning'] = f"VLM error: {str(e)}"
            result['decision_method'] = 'HYBRID_VLM_ERROR'
            result['final_decision'] = algo_would_drop  # Fall back to algo
            stats['vlm_errors'] += 1
    else:
        # Outside ambiguous range, trust multi-metric algorithm
        if sift_matches > 500:
            stats['sift_high_decisions'] += 1
            print(f"  SIFT HIGH ({sift_matches} > 500) -> Multi-Metric: {'DROP' if algo_would_drop else 'KEEP'} (no VLM needed)")
        else:
            stats['sift_low_decisions'] += 1
            print(f"  SIFT LOW ({sift_matches} < 150) -> Multi-Metric: {'DROP' if algo_would_drop else 'KEEP'} (no VLM needed)")

    return result


def analyze_folder(test_folder: Path, folder_name: str, api_key: str) -> Dict:
    """Analyze ground truth duplicates using hybrid approach"""
    print(f"\n{'='*70}")
    print(f"Analyzing {folder_name} with Hybrid Approach")
    print(f"{'='*70}")

    # Find ground truth duplicates
    ground_truth = find_ground_truth_duplicates(test_folder)
    print(f"Found {len(ground_truth)} ground truth duplicates")

    if not ground_truth:
        print("No ground truth duplicates found in this folder")
        return {}

    # Get unique set of all images we need to process
    all_images_to_process = set()
    for dup_path, refined_path in ground_truth.items():
        all_images_to_process.add(dup_path)
        all_images_to_process.add(refined_path)

    # Pre-compute metrics only for images we need
    print("Pre-computing metrics for duplicate pairs...")
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        for fut in as_completed(pool.submit(_metric_worker, p) for p in all_images_to_process):
            m = fut.result()
            _metric_store[m["path"]] = m

    # Track statistics
    stats = {
        'sift_high_decisions': 0,
        'sift_low_decisions': 0,
        'vlm_calls': 0,
        'vlm_errors': 0
    }

    # Analyze each duplicate pair with hybrid approach
    results = {
        "folder_name": folder_name,
        "ground_truth_duplicates": ground_truth,
        "comparisons": [],
        "hybrid_stats": stats
    }

    print("\nApplying hybrid logic to duplicate pairs...")
    metadata_dict = {}  # Could be loaded if available

    for idx, (dup_path, refined_path) in enumerate(ground_truth.items()):
        dup_name = Path(dup_path).name
        refined_name = Path(refined_path).name

        print(f"\nPair {idx+1}/{len(ground_truth)}: {dup_name} vs {refined_name}")

        # Apply hybrid logic (includes all metrics + VLM if ambiguous)
        hybrid_result = apply_hybrid_logic(dup_path, refined_path, api_key, stats, metadata_dict)

        # Ground truth says it should be a duplicate
        is_correct = hybrid_result['final_decision']
        status = "[PASS] CORRECT" if is_correct else "[MISS] MISSED"

        comparison = {
            "duplicate": dup_path,
            "duplicate_name": dup_name,
            "refined": refined_path,
            "refined_name": refined_name,
            "should_be_duplicate": True,  # Ground truth
            "is_duplicate": hybrid_result['final_decision'],
            "status": status,
            "metrics": hybrid_result['metrics'],
            "algo_would_drop": hybrid_result['algo_would_drop'],
            "drop_reason": hybrid_result['drop_reason'],
            "vlm_called": hybrid_result['vlm_called'],
            "vlm_decision": hybrid_result['vlm_decision'],
            "vlm_confidence": hybrid_result['vlm_confidence'],
            "vlm_reasoning": hybrid_result['vlm_reasoning'],
            "decision_method": hybrid_result['decision_method'],
            "is_aerial": hybrid_result['is_aerial']
        }

        results["comparisons"].append(comparison)
        print(f"  Result: {status}")

    # Calculate final statistics
    correct_count = sum(1 for c in results["comparisons"] if c.get("is_duplicate", False))
    missed_count = sum(1 for c in results["comparisons"] if not c.get("is_duplicate", False))

    results["stats"] = {
        "ground_truth_count": len(ground_truth),
        "correct": correct_count,
        "missed": missed_count,
        "accuracy": correct_count / len(ground_truth) if ground_truth else 0.0,
        "vlm_call_reduction": 1 - (stats['vlm_calls'] / len(ground_truth)) if ground_truth else 0.0
    }

    print(f"\nSummary:")
    print(f"  Ground truth duplicates: {len(ground_truth)}")
    print(f"  Correctly identified: {correct_count}")
    print(f"  Missed: {missed_count}")
    print(f"  Accuracy: {results['stats']['accuracy']:.1%}")
    print(f"  VLM calls: {stats['vlm_calls']}/{len(ground_truth)} ({stats['vlm_calls']/len(ground_truth)*100:.1f}%)")
    print(f"  VLM call reduction: {results['stats']['vlm_call_reduction']:.1%}")

    return results


def create_visualization(results: Dict, output_dir: Path) -> None:
    """Create visualization showing hybrid approach results"""
    folder_name = results["folder_name"]
    output_dir.mkdir(parents=True, exist_ok=True)

    thumb_size = 300
    padding = 20
    text_height = 60

    # Create visualization for each comparison
    for i, comp in enumerate(results["comparisons"]):
        dup_path = comp["duplicate"]
        refined_path = comp["refined"]

        # Load images
        dup_img = cv2.imread(dup_path)
        refined_img = cv2.imread(refined_path)

        if dup_img is None or refined_img is None:
            print(f"Warning: Could not load images for comparison {i+1}")
            continue

        # Resize to thumbnails
        dup_img = cv2.resize(dup_img, (thumb_size, thumb_size))
        refined_img = cv2.resize(refined_img, (thumb_size, thumb_size))

        # Convert to RGB for PIL
        dup_img = cv2.cvtColor(dup_img, cv2.COLOR_BGR2RGB)
        refined_img = cv2.cvtColor(refined_img, cv2.COLOR_BGR2RGB)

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
        canvas.paste(Image.fromarray(dup_img), (padding, padding))
        canvas.paste(Image.fromarray(refined_img), (thumb_size + padding * 2, padding))

        # Draw labels
        y_pos = thumb_size + padding * 2

        # Status
        status_color = "green" if comp.get("is_duplicate", False) else "red"
        status_text = f"{comp['status']}: {comp['duplicate_name']} -> {comp['refined_name']}"
        draw.text((padding, y_pos), status_text, fill=status_color, font=font_large)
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

        # Reasoning (truncated)
        if comp['vlm_called'] and comp['vlm_reasoning']:
            reasoning = comp['vlm_reasoning']
        else:
            reasoning = comp.get('drop_reason', 'N/A')
        if len(reasoning) > 80:
            reasoning = reasoning[:77] + "..."
        reasoning_text = f"Reason: {reasoning}"
        draw.text((padding, y_pos), reasoning_text, fill="purple", font=font_small)

        # Save
        output_path = output_dir / f"{folder_name}_comp_{i+1:02d}.jpg"
        canvas.save(output_path)

    print(f"\nVisualizations saved to {output_dir}")


def create_summary_visualization(all_results: List[Dict], output_dir: Path) -> None:
    """Create a summary visualization showing all missed duplicates"""
    output_dir.mkdir(parents=True, exist_ok=True)

    thumb_size = 200
    padding = 15
    text_height = 50

    # Collect all missed duplicates
    missed_duplicates = []

    for results in all_results:
        for comp in results["comparisons"]:
            if not comp.get("is_duplicate", False):
                missed_duplicates.append((results["folder_name"], comp))

    # Create missed duplicates visualization
    if missed_duplicates:
        num_cols = 3
        num_rows = (len(missed_duplicates) + num_cols - 1) // num_cols

        canvas_width = num_cols * (thumb_size * 2 + padding * 3)
        canvas_height = num_rows * (thumb_size + text_height * 2 + padding * 3)

        canvas = Image.new('RGB', (canvas_width, canvas_height), 'white')
        draw = ImageDraw.Draw(canvas)

        try:
            font_large = ImageFont.truetype("arial.ttf", 14)
            font_small = ImageFont.truetype("arial.ttf", 10)
        except:
            font_large = ImageFont.load_default()
            font_small = ImageFont.load_default()

        for idx, (folder_name, comp) in enumerate(missed_duplicates):
            row = idx // num_cols
            col = idx % num_cols

            x_start = col * (thumb_size * 2 + padding * 3) + padding
            y_start = row * (thumb_size + text_height * 2 + padding * 3) + padding

            dup_path = comp["duplicate"]
            refined_path = comp["refined"]

            dup_img = cv2.imread(dup_path)
            refined_img = cv2.imread(refined_path)

            if dup_img is None or refined_img is None:
                continue

            dup_img = cv2.resize(dup_img, (thumb_size, thumb_size))
            refined_img = cv2.resize(refined_img, (thumb_size, thumb_size))

            dup_img = cv2.cvtColor(dup_img, cv2.COLOR_BGR2RGB)
            refined_img = cv2.cvtColor(refined_img, cv2.COLOR_BGR2RGB)

            canvas.paste(Image.fromarray(dup_img), (x_start, y_start))
            canvas.paste(Image.fromarray(refined_img), (x_start + thumb_size + padding, y_start))

            y_text = y_start + thumb_size + padding

            m = comp["metrics"]
            text = f"{folder_name}: SIFT={m['sift']}, {comp['decision_method']}"
            draw.text((x_start, y_text), text, fill="red", font=font_large)

            y_text += text_height
            info_text = f"VLM: {'Yes' if comp['vlm_called'] else 'No'}, Score: {m['score']:.2f}"
            draw.text((x_start, y_text), info_text, fill="black", font=font_small)

        output_path = output_dir / "summary_missed_duplicates.jpg"
        canvas.save(output_path)
        print(f"Summary of missed duplicates saved to {output_path}")
    else:
        print("No missed duplicates to visualize!")


def generate_report(all_results: List[Dict], output_file: Path) -> None:
    """Generate markdown report summarizing all results"""
    with open(output_file, "w", encoding="utf-8") as f:
        f.write("# Hybrid Approach Ground Truth Results\n\n")
        f.write(f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

        f.write("## Hybrid Strategy\n\n")
        f.write("**Logic:**\n")
        f.write("1. **SIFT > 500**: Trust SIFT (is duplicate) - No VLM call needed\n")
        f.write("2. **SIFT 150-500**: Call OpenAI VLM for verification (ambiguous range)\n")
        f.write("3. **SIFT < 150**: Different angle, keep both - No VLM call needed\n\n")

        # Overall summary
        total_gt = sum(r["stats"]["ground_truth_count"] for r in all_results)
        total_correct = sum(r["stats"]["correct"] for r in all_results)
        total_missed = sum(r["stats"]["missed"] for r in all_results)
        total_vlm_calls = sum(r["hybrid_stats"]["vlm_calls"] for r in all_results)

        f.write("## Overall Summary\n\n")
        f.write("| Metric | Value |\n")
        f.write("|--------|-------|\n")
        f.write(f"| **Total Ground Truth Duplicates** | {total_gt} |\n")
        f.write(f"| **Correctly Identified** | {total_correct} |\n")
        f.write(f"| **Missed** | {total_missed} |\n")
        f.write(f"| **Accuracy** | {total_correct/total_gt*100:.1f}% ({total_correct}/{total_gt}) |\n")
        f.write(f"| **VLM Calls Made** | {total_vlm_calls}/{total_gt} ({total_vlm_calls/total_gt*100:.1f}%) |\n")
        f.write(f"| **VLM Call Reduction** | {(1 - total_vlm_calls/total_gt)*100:.1f}% |\n\n")

        # Expected cost estimate (assuming $0.015 per VLM call)
        estimated_cost = total_vlm_calls * 0.015
        full_vlm_cost = total_gt * 0.015
        f.write(f"**Cost Estimate:**\n")
        f.write(f"- Hybrid approach: ${estimated_cost:.2f}\n")
        f.write(f"- Full OpenAI VLM: ${full_vlm_cost:.2f}\n")
        f.write(f"- Savings: ${full_vlm_cost - estimated_cost:.2f} ({(1 - total_vlm_calls/total_gt)*100:.1f}%)\n\n")

        # Per-folder details
        for results in all_results:
            folder_name = results["folder_name"]
            stats = results["stats"]
            hybrid_stats = results["hybrid_stats"]

            f.write(f"## {folder_name}\n\n")
            f.write(f"**Ground Truth:** {stats['ground_truth_count']} duplicates\n")
            f.write(f"**Correctly Identified:** {stats['correct']}\n")
            f.write(f"**Missed:** {stats['missed']}\n")
            f.write(f"**Accuracy:** {stats['accuracy']:.1%}\n")
            f.write(f"**VLM Calls:** {hybrid_stats['vlm_calls']}/{stats['ground_truth_count']} ({hybrid_stats['vlm_calls']/stats['ground_truth_count']*100:.1f}%)\n\n")

            # Breakdown by decision method
            decision_methods = {}
            for comp in results["comparisons"]:
                method = comp['decision_method']
                decision_methods[method] = decision_methods.get(method, 0) + 1

            f.write("**Decision Method Breakdown:**\n")
            for method, count in sorted(decision_methods.items()):
                f.write(f"- {method}: {count}\n")
            f.write("\n")

            # Detailed results table
            f.write("### Detailed Results\n\n")
            f.write("| Duplicate | Refined | Status | SIFT | MTB% | CLIP% | Score | VLM? | Algo | VLM | Final | Method |\n")
            f.write("|----------|---------|--------|------|------|-------|-------|------|------|-----|-------|--------|\n")

            for comp in results["comparisons"]:
                m = comp["metrics"]
                status_icon = "[PASS]" if comp.get('is_duplicate', False) else "[MISS]"
                vlm_icon = "✓" if comp['vlm_called'] else "✗"
                algo_decision = "DROP" if comp['algo_would_drop'] else "KEEP"
                vlm_decision = "DROP" if comp['vlm_decision'] else "KEEP" if comp['vlm_called'] else "N/A"
                final_decision = "DROP" if comp['is_duplicate'] else "KEEP"

                f.write(
                    f"| {comp['duplicate_name']} | {comp['refined_name']} | "
                    f"{status_icon} | {m['sift']} | {m['mtb']:.1f} | {m['clip']:.1f} | "
                    f"{m['score']:.2f} | {vlm_icon} | {algo_decision} | {vlm_decision} | "
                    f"{final_decision} | {comp['decision_method']} |\n"
                )

            f.write("\n---\n\n")

    print(f"\nReport saved to {output_file}")


def main():
    """Main function"""
    # Check for API key
    api_key = os.getenv('OPENAI_API_KEY')
    if not api_key:
        print("Error: OPENAI_API_KEY not found")
        print("\nPlease set your OpenAI API key using one of these methods:")
        print("  1. Create a .env file: OPENAI_API_KEY=sk-your-key-here")
        print("  2. Set environment variable: export OPENAI_API_KEY='sk-your-key-here'")
        sys.exit(1)

    print("=" * 70)
    print("Hybrid Approach: SIFT + Conditional OpenAI VLM")
    print("=" * 70)

    # Get all test folders
    test_folders = get_all_test_folders()

    if not test_folders:
        print("No test folders found (test_1, test_2, etc.)")
        sys.exit(1)

    all_results = []
    for folder_name, folder_path in test_folders:
        results = analyze_folder(folder_path, folder_name, api_key)
        if results:
            all_results.append(results)

            # Create folder-specific visualizations
            output_dir = Path("hybrid01-outputs") / folder_name
            create_visualization(results, output_dir)

    # Generate combined report
    if all_results:
        output_dir = Path("hybrid01-outputs")
        output_dir.mkdir(parents=True, exist_ok=True)

        # Generate markdown report
        output_file = output_dir / "hybrid01_report.md"
        generate_report(all_results, output_file)

        # Create summary visualization
        summary_dir = output_dir / "summary"
        create_summary_visualization(all_results, summary_dir)

        # Save JSON for programmatic access
        json_file = output_dir / "hybrid01_results.json"
        with open(json_file, "w", encoding="utf-8") as f:
            json.dump(all_results, f, indent=2, default=str)
        print(f"\nJSON results saved to {json_file}")

        print("\n" + "=" * 70)
        print("HYBRID APPROACH TEST COMPLETE!")
        print("=" * 70)
        print(f"\nResults saved to: {output_dir.absolute()}")
        print("\nFiles generated:")
        print(f"  - hybrid01_report.md (comprehensive report)")
        print(f"  - hybrid01_results.json (raw data)")
        print(f"  - test_*/test_*_comp_*.jpg (individual visualizations)")
        print(f"  - summary/summary_missed_duplicates.jpg (overview)")


if __name__ == "__main__":
    main()
