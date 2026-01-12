#!/usr/bin/env python3
"""
Compare ground truth duplicates with algorithm results and visualize failures.

This script uses Option 1-4-5 BALANCED PRECISION-RECALL tiered SIFT logic (from test_option1_4_5.py):
- Tier 1: SIFT > 800 + MTB≥floor AND score≥0.70 (or score≥0.75 override)
- Tier 2: SIFT 500-800 + (CLIP≥90%+score>0.55 OR CLIP≥85%+score>0.58 OR score>0.65)
- Tier 3: SIFT 300-500 + (CLIP≥90%+score>0.58 OR CLIP≥85%+score>0.60 OR score>0.68)
- Tier 4: SIFT 150-300 + (CLIP≥90%+score>0.65 OR CLIP≥85%+score>0.68 OR score>0.75)
- Tier 5: SIFT < 150 → keep (unless score > 0.80)

This script:
1. Identifies ground truth duplicates (images with _duplicate suffix)
2. Compares each duplicate with the image right next to it
3. Shows metrics and whether algorithm would drop it
4. Creates visualizations with side-by-side comparisons
"""

import sys
from pathlib import Path
from typing import List, Dict, Tuple, Set, Optional
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import json

# Import deduplication functions from siftfix.py
# Note: Using Option 1-4 tiered logic (from test_option1_4.py)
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
    Returns: Dict mapping duplicate image path -> refined image path (the one to keep)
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
    """Get all test folders (test_1, test_2, etc.)"""
    folders = []
    base_path = Path(".")
    for folder in sorted(base_path.glob("test_*")):
        if folder.is_dir():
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


def analyze_folder(test_folder: Path, folder_name: str) -> Dict:
    """Analyze ground truth duplicates and compare with the image right next to them"""
    print(f"\n{'='*60}")
    print(f"Analyzing {folder_name}")
    print(f"{'='*60}")
    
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
    
    # Analyze each duplicate pair
    results = {
        "folder_name": folder_name,
        "ground_truth_duplicates": ground_truth,
        "comparisons": []
    }
    
    print("\nAnalyzing duplicate pairs...")
    metadata_dict = {}  # Could be loaded if available
    
    for dup_path, refined_path in ground_truth.items():
        dup_name = Path(dup_path).name
        refined_name = Path(refined_path).name
        
        # Get metrics for this comparison
        mtb, edge, hd, ssim, clip, sift_matches = _pair_sim(dup_path, refined_path)
        
        # Check if aerial
        is_aerial_pair = _is_aerial(dup_path, metadata_dict) or _is_aerial(refined_path, metadata_dict)
        
        score = compute_composite_score(mtb, edge, hd, ssim, clip, sift_matches, is_aerial_pair)
        
        # Determine if algorithm would drop this based on thresholds
        if is_aerial_pair:
            dup_threshold = AERIAL_COMPOSITE_DUP_THRESHOLD
            mtb_floor = AERIAL_MTB_HARD_FLOOR
            pdq_ceil = AERIAL_PDQ_HD_CEIL
            sift_high = 500  # AERIAL_SIFT_HIGH_GATE
            sift_low = 80   # AERIAL_SIFT_LOW_GATE
        else:
            dup_threshold = COMPOSITE_DUP_THRESHOLD
            mtb_floor = MTB_HARD_FLOOR
            pdq_ceil = PDQ_HD_CEIL
            sift_high = 500  # SIFT_HIGH_GATE
            sift_low = 80   # SIFT_LOW_GATE
        
        # Simulate algorithm decision logic (from test_option1_4_5.py - BALANCED PRECISION-RECALL Tiered SIFT Logic)
        # This matches the logic in test_option1_4_5.py (Option 1-4-5)
        would_drop = False
        drop_reason = ""
        
        # BALANCED APPROACH: CLIP as confidence modifier, not hard gate
        CLIP_STRONG = 90.0   # Strong semantic similarity
        CLIP_MODERATE = 85.0 # Moderate semantic similarity
        
        # TIER 1: SIFT > 800 - Very high confidence, but require BOTH conditions
        if sift_matches > 800:
            # Require BOTH MTB >= floor AND score >= 0.70 (tighter than OR)
            if mtb >= mtb_floor and score >= 0.70:
                would_drop = True
                drop_reason = f"SIFT VERY HIGH ({sift_matches}) + MTB≥{mtb_floor} + score≥0.70"
            elif score >= 0.75:  # Very high score can override MTB
                would_drop = True
                drop_reason = f"SIFT VERY HIGH ({sift_matches}) + very high score {score:.2f}"
            else:
                # Accurate error message showing which condition failed
                failed_conditions = []
                if mtb < mtb_floor:
                    failed_conditions.append(f"MTB={mtb:.1f}<{mtb_floor}")
                if score < 0.70:
                    failed_conditions.append(f"score={score:.2f}<0.70")
                drop_reason = f"SIFT very high but safety checks failed ({', '.join(failed_conditions)})"
        
        # TIER 2: SIFT 500-800 - High confidence with balanced CLIP/score requirements
        elif sift_matches > 500:
            # BALANCED: High CLIP OR high score can trigger (with different thresholds)
            pdq_penalty = hd >= (pdq_ceil - 5)  # Within 5 of ceiling
            base_score_threshold = 0.60 if pdq_penalty else 0.58
            
            if clip >= CLIP_STRONG and score > 0.55:
                would_drop = True
                drop_reason = f"SIFT HIGH ({sift_matches}) + strong CLIP {clip:.1f}% + score {score:.2f}"
            elif clip >= CLIP_MODERATE and score > base_score_threshold:
                would_drop = True
                drop_reason = f"SIFT HIGH ({sift_matches}) + CLIP {clip:.1f}% + score {score:.2f}"
            elif score > 0.65:  # Very high score can override CLIP requirement
                would_drop = True
                drop_reason = f"SIFT HIGH ({sift_matches}) + very high composite {score:.2f}"
            else:
                failed_conditions = []
                if clip < CLIP_MODERATE:
                    failed_conditions.append(f"CLIP={clip:.1f}%<85%")
                if score <= base_score_threshold:
                    failed_conditions.append(f"score={score:.2f}≤{base_score_threshold:.2f}")
                drop_reason = f"SIFT high but {' and '.join(failed_conditions)}"
        
        # TIER 3: SIFT 300-500 - Medium-high with balanced CLIP/score requirements
        elif 300 < sift_matches <= 500:
            # BALANCED: High CLIP OR high score can trigger (catches DSC06067: CLIP 96.2%, score 0.613)
            pdq_penalty = hd >= (pdq_ceil - 5)
            base_score_threshold = 0.63 if pdq_penalty else 0.60  # Lowered from 0.65/0.62
            
            if clip >= CLIP_STRONG and score > 0.58:
                would_drop = True
                drop_reason = f"SIFT MED-HIGH ({sift_matches}) + strong CLIP {clip:.1f}% + score {score:.2f}"
            elif clip >= CLIP_MODERATE and score > base_score_threshold:
                would_drop = True
                drop_reason = f"SIFT MED-HIGH ({sift_matches}) + CLIP {clip:.1f}% + score {score:.2f}"
            elif score > 0.68:  # Very high score can override CLIP requirement
                would_drop = True
                drop_reason = f"SIFT MED-HIGH ({sift_matches}) + very high composite {score:.2f}"
            else:
                failed_conditions = []
                if clip < CLIP_MODERATE:
                    failed_conditions.append(f"CLIP={clip:.1f}%<85%")
                if score <= base_score_threshold:
                    failed_conditions.append(f"score={score:.2f}≤{base_score_threshold:.2f}")
                drop_reason = f"SIFT med-high but {' and '.join(failed_conditions)}"
        
        # TIER 4: SIFT 150-300 - Ambiguous needs very strong confirmation + CLIP
        elif 150 < sift_matches <= 300:
            # Check MTB floor and PDQ ceiling first
            if mtb < mtb_floor:
                drop_reason = f"MTB < {mtb_floor}"
            elif hd >= pdq_ceil:
                drop_reason = f"PDQ >= {pdq_ceil}"
            # BALANCED: High CLIP OR high score can trigger
            elif clip >= CLIP_STRONG and score > 0.65:
                would_drop = True
                drop_reason = f"SIFT AMBIGUOUS ({sift_matches}) + strong CLIP {clip:.1f}% + score {score:.2f}"
            elif clip >= CLIP_MODERATE and score > 0.68:
                would_drop = True
                drop_reason = f"SIFT AMBIGUOUS ({sift_matches}) + CLIP {clip:.1f}% + score {score:.2f}"
            elif score > 0.75:  # Extreme score can override CLIP requirement
                would_drop = True
                drop_reason = f"SIFT AMBIGUOUS ({sift_matches}) + extreme composite {score:.2f}"
            else:
                failed_conditions = []
                if clip < CLIP_MODERATE:
                    failed_conditions.append(f"CLIP={clip:.1f}%<85%")
                if score <= 0.68:
                    failed_conditions.append(f"score={score:.2f}≤0.68")
                drop_reason = f"SIFT ambiguous but {' and '.join(failed_conditions)}"
        
        # TIER 5: SIFT < 150 - Different angles, keep unless extreme score
        else:  # sift_matches <= 150
            if score >= 0.80:
                would_drop = True
                drop_reason = f"SIFT low but extreme composite {score:.2f}"
            else:
                drop_reason = f"SIFT ≤ 150 (different angle)"
        
        status = "✅ WOULD DROP" if would_drop else "❌ WOULD KEEP"
        
        comparison = {
            "duplicate": dup_path,
            "duplicate_name": dup_name,
            "refined": refined_path,
            "refined_name": refined_name,
            "should_drop": True,  # Ground truth says it should be dropped
            "would_drop": would_drop,
            "status": status,
            "drop_reason": drop_reason,
            "metrics": {
                "mtb": mtb,
                "edge": edge,
                "pdq_hd": hd,
                "ssim": ssim,
                "clip": clip,
                "sift": sift_matches,
                "score": score
            },
            "is_aerial": is_aerial_pair,
            "thresholds": {
                "composite_threshold": dup_threshold,
                "mtb_floor": mtb_floor,
                "pdq_ceil": pdq_ceil,
                "sift_high": sift_high,
                "sift_low": sift_low
            }
        }
        
        results["comparisons"].append(comparison)
        print(f"  {status}: {dup_name} -> {refined_name}")
        print(f"    SIFT: {sift_matches}, MTB: {mtb:.1f}%, CLIP: {clip:.1f}%, Score: {score:.3f}")
        print(f"    Reason: {drop_reason}")
    
    # Calculate statistics
    would_drop_count = sum(1 for c in results["comparisons"] if c["would_drop"])
    would_keep_count = sum(1 for c in results["comparisons"] if not c["would_drop"])
    
    results["stats"] = {
        "ground_truth_count": len(ground_truth),
        "would_drop": would_drop_count,
        "would_keep": would_keep_count,
        "accuracy": would_drop_count / len(ground_truth) if ground_truth else 0.0
    }
    
    print(f"\nSummary:")
    print(f"  Ground truth duplicates: {len(ground_truth)}")
    print(f"  Would be dropped: {would_drop_count}")
    print(f"  Would be kept (MISSED): {would_keep_count}")
    print(f"  Accuracy: {results['stats']['accuracy']:.1%}")
    
    return results


def create_summary_visualization(all_results: List[Dict], output_dir: Path) -> None:
    """Create a summary visualization showing all missed duplicates across folders"""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    thumb_size = 200
    padding = 15
    text_height = 50
    
    # Collect all missed duplicates (would be kept but should be dropped)
    missed_duplicates = []
    
    for results in all_results:
        for comp in results["comparisons"]:
            if not comp["would_drop"]:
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
            text = f"{folder_name}: {Path(dup_path).stem}"
            draw.text((x_start, y_text), text, fill="red", font=font_large)
            
            y_text += text_height
            metrics_text = f"SIFT:{m['sift']} MTB:{m['mtb']:.0f}% CLIP:{m['clip']:.0f}% Score:{m['score']:.2f}"
            draw.text((x_start, y_text), metrics_text, fill="black", font=font_small)
        
        output_path = output_dir / "summary_missed_duplicates.jpg"
        canvas.save(output_path)
        print(f"Summary of missed duplicates saved to {output_path}")


def create_visualization(results: Dict, output_dir: Path) -> None:
    """Create visualization showing ground truth duplicates with the image next to them and metrics"""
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
        canvas_height = thumb_size + text_height * 4 + padding * 5
        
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
        status_color = "green" if comp["would_drop"] else "red"
        status_text = f"{comp['status']}: {comp['duplicate_name']} → {comp['refined_name']}"
        draw.text((padding, y_pos), status_text, fill=status_color, font=font_large)
        
        y_pos += text_height
        
        # Metrics
        metrics = comp["metrics"]
        metrics_text = (
            f"SIFT: {metrics['sift']} | "
            f"MTB: {metrics['mtb']:.1f}% | "
            f"CLIP: {metrics['clip']:.1f}% | "
            f"SSIM: {metrics['ssim']:.1f}% | "
            f"PDQ: {metrics['pdq_hd']} | "
            f"Score: {metrics['score']:.3f}"
        )
        draw.text((padding, y_pos), metrics_text, fill="black", font=font_small)
        
        y_pos += text_height
        
        # Decision reason
        reason_text = f"Reason: {comp['drop_reason']}"
        draw.text((padding, y_pos), reason_text, fill="blue", font=font_small)
        
        y_pos += text_height
        
        # Thresholds info
        thresholds = comp["thresholds"]
        threshold_text = (
            f"Thresholds: Score>{thresholds['composite_threshold']:.2f}, "
            f"MTB>={thresholds['mtb_floor']:.0f}, "
            f"PDQ<{thresholds['pdq_ceil']}, "
            f"SIFT>{thresholds['sift_high']} (high) or <{thresholds['sift_low']} (low)"
        )
        draw.text((padding, y_pos), threshold_text, fill="gray", font=font_small)
        
        # Save
        output_path = output_dir / f"{folder_name}_comp_{i+1:02d}.jpg"
        canvas.save(output_path)
    
    print(f"\nVisualizations saved to {output_dir}")


def generate_report(all_results: List[Dict], output_file: Path) -> None:
    """Generate markdown report summarizing all results"""
    with open(output_file, "w", encoding="utf-8") as f:
        f.write("# Ground Truth vs Algorithm Results Comparison\n\n")
        f.write(f"**Generated:** {Path(__file__).stat().st_mtime}\n\n")
        
        # Overall summary
        total_gt = sum(r["stats"]["ground_truth_count"] for r in all_results)
        total_correct = sum(r["stats"]["would_drop"] for r in all_results)
        total_missed = sum(r["stats"]["would_keep"] for r in all_results)
        
        f.write("## Overall Summary\n\n")
        f.write("| Metric | Value |\n")
        f.write("|--------|-------|\n")
        f.write(f"| **Total Ground Truth Duplicates** | {total_gt} |\n")
        f.write(f"| **Would Be Dropped** | {total_correct} |\n")
        f.write(f"| **Would Be Kept (MISSED)** | {total_missed} |\n")
        f.write(f"| **Accuracy** | {total_correct/total_gt*100:.1f}% ({total_correct}/{total_gt}) |\n\n")
        
        # Per-folder details
        for results in all_results:
            folder_name = results["folder_name"]
            stats = results["stats"]
            
            f.write(f"## {folder_name}\n\n")
            f.write(f"**Ground Truth:** {stats['ground_truth_count']} duplicates\n")
            f.write(f"**Would Be Dropped:** {stats['would_drop']}\n")
            f.write(f"**Would Be Kept (MISSED):** {stats['would_keep']}\n")
            f.write(f"**Accuracy:** {stats['accuracy']:.1%}\n\n")
            
            # Ground truth comparisons
            f.write("### Ground Truth Duplicate Pairs\n\n")
            f.write("| Duplicate | Refined | Status | SIFT | MTB% | CLIP% | SSIM% | PDQ | Score | Reason |\n")
            f.write("|----------|---------|--------|------|------|-------|------|-----|-------|--------|\n")
            
            for comp in results["comparisons"]:
                m = comp["metrics"]
                status_icon = "✅" if comp["would_drop"] else "❌"
                reason_short = comp['drop_reason'][:40] + "..." if len(comp['drop_reason']) > 40 else comp['drop_reason']
                f.write(
                    f"| {comp['duplicate_name']} | {comp['refined_name']} | "
                    f"{status_icon} {comp['status']} | {m['sift']} | {m['mtb']:.1f} | "
                    f"{m['clip']:.1f} | {m['ssim']:.1f} | {m['pdq_hd']} | {m['score']:.3f} | {reason_short} |\n"
                )
            
            f.write("\n---\n\n")
    
    print(f"\nReport saved to {output_file}")


def main():
    """Main function"""
    if len(sys.argv) > 1:
        # Analyze specific folder
        folder_path = Path(sys.argv[1])
        if not folder_path.exists():
            print(f"Error: Folder {folder_path} does not exist")
            sys.exit(1)
        
        folder_name = folder_path.name
        results = analyze_folder(folder_path, folder_name)
        
        if results:
            output_dir = Path("groundtruth_comparison_vis")
            create_visualization(results, output_dir)
            
            output_file = Path(f"groundtruth_comparison_{folder_name}.md")
            generate_report([results], output_file)
    else:
        # Analyze all test folders
        test_folders = get_all_test_folders()
        
        if not test_folders:
            print("No test folders found (test_1, test_2, etc.)")
            sys.exit(1)
        
        all_results = []
        for folder_name, folder_path in test_folders:
            results = analyze_folder(folder_path, folder_name)
            if results:
                all_results.append(results)
                
                output_dir = Path("groundtruth_comparison_vis") / folder_name
                create_visualization(results, output_dir)
        
        # Generate combined report
        if all_results:
            output_file = Path("groundtruth_comparison_all.md")
            generate_report(all_results, output_file)
            
            # Create summary visualization
            summary_dir = Path("groundtruth_comparison_vis") / "summary"
            create_summary_visualization(all_results, summary_dir)
            
            # Save JSON for programmatic access
            json_file = Path("groundtruth_comparison_results.json")
            with open(json_file, "w", encoding="utf-8") as f:
                json.dump(all_results, f, indent=2, default=str)
            print(f"\nJSON results saved to {json_file}")


if __name__ == "__main__":
    main()

