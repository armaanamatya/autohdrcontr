#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_siftfix_on_test5.py - Run SIFT-focused deduplication on test_5 folder

Runs siftfix.py on test_5 and generates:
  • Detailed markdown report
  • Side-by-side comparison images
  • Statistics and metrics
  • Decision reasoning for each comparison
"""

import sys
import cv2
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Any

# Import from siftfix
sys.path.insert(0, str(Path(__file__).parent))
import siftfix

def create_comparison_image(img_a_path: str, img_b_path: str,
                           mtb: float, edge: float, ssim: float,
                           clip: float, pdq_hd: int, sift: int,
                           score: float, dropped: bool, reason: str,
                           output_path: Path) -> None:
    """Create side-by-side comparison visualization"""
    try:
        img_a = cv2.imread(img_a_path)
        img_b = cv2.imread(img_b_path)

        if img_a is None or img_b is None:
            print(f"Warning: Could not load images for comparison")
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
        header_h = 120
        footer_h = 200
        total_w = new_w_a + gap + new_w_b
        total_h = target_h + header_h + footer_h
        canvas = np.ones((total_h, total_w, 3), dtype=np.uint8) * 255

        # Place images
        canvas[header_h:header_h+target_h, 0:new_w_a] = img_a_resized
        canvas[header_h:header_h+target_h, new_w_a+gap:] = img_b_resized

        # Add header
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(canvas, f"KEPT: {Path(img_a_path).stem}",
                   (10, 30), font, 0.8, (0, 128, 0), 2)
        cv2.putText(canvas, f"{'DROPPED' if dropped else 'KEPT'}: {Path(img_b_path).stem}",
                   (new_w_a + gap + 10, 30), font, 0.8, (0, 0, 255) if dropped else (0, 128, 0), 2)

        # Add decision
        decision_color = (0, 0, 255) if dropped else (0, 128, 0)
        decision_text = f"DECISION: {'DROP 2nd image' if dropped else 'KEEP both'}"
        cv2.putText(canvas, decision_text,
                   (10, 70), font, 0.9, decision_color, 2)

        # Add reason
        cv2.putText(canvas, f"Reason: {reason}",
                   (10, 100), font, 0.6, (0, 0, 0), 2)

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
            color = (0, 0, 0)
            cv2.putText(canvas, text, (10, y_base + i*30), font, 0.6, color, 2)

        for i, text in enumerate(metrics_right):
            color = (0, 0, 0)
            # Highlight SIFT in color based on value
            if "SIFT" in text:
                if sift >= 400:
                    color = (0, 0, 255)  # Red = high (same angle)
                elif sift < 150:
                    color = (0, 128, 0)  # Green = low (different angle)
                else:
                    color = (0, 165, 255)  # Orange = ambiguous
            cv2.putText(canvas, text, (total_w // 2, y_base + i*30), font, 0.6, color, 2)

        # Add SIFT interpretation
        y_base += 100
        if sift >= 400:
            interp = "SIFT > 400: Same angle (slight adjustment)"
            color = (0, 0, 255)
        elif sift < 150:
            interp = "SIFT < 150: Different angle"
            color = (0, 128, 0)
        else:
            interp = "SIFT 150-400: Ambiguous (use composite score)"
            color = (0, 165, 255)

        cv2.putText(canvas, interp, (10, y_base), font, 0.7, color, 2)

        # Save
        cv2.imwrite(str(output_path), canvas)

    except Exception as e:
        print(f"Error creating comparison image: {e}")


def generate_folder_report(folder_identifier, input_count: int, output_count: int,
                          comparisons: List[Dict[str, Any]],
                          output_dir: Path) -> None:
    """Generate comprehensive markdown report for a folder"""

    report_path = output_dir / f"{folder_identifier}_sift.md"

    # Calculate statistics
    dropped_comparisons = [c for c in comparisons if c['dropped']]
    kept_comparisons = [c for c in comparisons if not c['dropped']]

    # Stats
    if comparisons:
        sift_values = [c['sift_matches'] for c in comparisons]
        mtb_values = [c['mtb'] for c in comparisons]
        clip_values = [c['clip'] for c in comparisons]
        score_values = [c['score'] for c in comparisons]

        avg_sift = np.mean(sift_values)
        avg_mtb = np.mean(mtb_values)
        avg_clip = np.mean(clip_values)
        avg_score = np.mean(score_values)

        if dropped_comparisons:
            avg_sift_dropped = np.mean([c['sift_matches'] for c in dropped_comparisons])
        else:
            avg_sift_dropped = 0

        if kept_comparisons:
            avg_sift_kept = np.mean([c['sift_matches'] for c in kept_comparisons])
        else:
            avg_sift_kept = 0
    else:
        avg_sift = avg_mtb = avg_clip = avg_score = 0
        avg_sift_dropped = avg_sift_kept = 0

    # Build markdown
    md = f"""# {folder_identifier} - SIFT-Focused Deduplication Report

**Generated:** {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}

## Summary

| Metric | Value |
|--------|-------|
| **Input Images** | {input_count} |
| **Output Images** | {output_count} |
| **Duplicates Removed** | {input_count - output_count} |
| **Removal Rate** | {100 * (input_count - output_count) / input_count:.1f}% |
| **Comparisons Made** | {len(comparisons)} |

## SIFT-Focused Configuration

| Parameter | Value | Description |
|-----------|-------|-------------|
| WEIGHT_SIFT | {siftfix.WEIGHT_SIFT} | 🔥 PRIMARY (was 0.15) |
| WEIGHT_MTB | {siftfix.WEIGHT_MTB} | Reduced (was 0.4) |
| WEIGHT_CLIP | {siftfix.WEIGHT_CLIP} | Reduced (was 0.2) |
| WEIGHT_PDQ | {siftfix.WEIGHT_PDQ} | Reduced (was 0.15) |
| WEIGHT_SSIM | {siftfix.WEIGHT_SSIM} | Reduced (was 0.1) |
| COMPOSITE_THRESHOLD | {siftfix.COMPOSITE_DUP_THRESHOLD} | Stricter (was 0.55) |
| SIFT_HIGH_GATE | {siftfix.SIFT_HIGH_GATE} | Auto-drop if exceeded |
| SIFT_LOW_GATE | {siftfix.SIFT_LOW_GATE} | Auto-keep if below |

## Decision Logic

```
SIFT > 400:        Same angle (slight adjustment) → DROP
SIFT 150-400:      Ambiguous → Use composite score (threshold 0.70)
SIFT < 150:        Different angle → KEEP (unless composite > 0.80)
```

## Overall Statistics

| Metric | Mean | Median | Min | Max | Std Dev |
|--------|------|--------|-----|-----|---------|
| **SIFT Matches** | {avg_sift:.1f} | {np.median(sift_values) if comparisons else 0:.1f} | {min(sift_values) if comparisons else 0} | {max(sift_values) if comparisons else 0} | {np.std(sift_values) if comparisons else 0:.1f} |
| MTB % | {avg_mtb:.1f} | {np.median(mtb_values) if comparisons else 0:.1f} | {min(mtb_values) if comparisons else 0:.1f} | {max(mtb_values) if comparisons else 0:.1f} | {np.std(mtb_values) if comparisons else 0:.1f} |
| CLIP % | {avg_clip:.1f} | {np.median(clip_values) if comparisons else 0:.1f} | {min(clip_values) if comparisons else 0:.1f} | {max(clip_values) if comparisons else 0:.1f} | {np.std(clip_values) if comparisons else 0:.1f} |
| Composite Score | {avg_score:.3f} | {np.median(score_values) if comparisons else 0:.3f} | {min(score_values) if comparisons else 0:.3f} | {max(score_values) if comparisons else 0:.3f} | {np.std(score_values) if comparisons else 0:.3f} |

## SIFT Analysis: Dropped vs Kept

| Category | Count | Avg SIFT | Min SIFT | Max SIFT |
|----------|-------|----------|----------|----------|
| **Dropped Pairs** | {len(dropped_comparisons)} | {avg_sift_dropped:.1f} | {min([c['sift_matches'] for c in dropped_comparisons]) if dropped_comparisons else 0} | {max([c['sift_matches'] for c in dropped_comparisons]) if dropped_comparisons else 0} |
| **Kept Pairs** | {len(kept_comparisons)} | {avg_sift_kept:.1f} | {min([c['sift_matches'] for c in kept_comparisons]) if kept_comparisons else 0} | {max([c['sift_matches'] for c in kept_comparisons]) if kept_comparisons else 0} |

## Detailed Comparisons

| # | Image A (Ref) | Image B | SIFT | MTB% | CLIP% | Score | Decision | Reason | Visualization |
|---|---------------|---------|------|------|-------|-------|----------|--------|---------------|
"""

    # Add each comparison
    for idx, comp in enumerate(comparisons, 1):
        decision = "DROP" if comp['dropped'] else "KEEP"
        decision_emoji = "❌" if comp['dropped'] else "✅"

        # Determine SIFT category
        sift = comp['sift_matches']
        if sift >= 400:
            sift_category = "🔴 HIGH"
        elif sift < 150:
            sift_category = "🟢 LOW"
        else:
            sift_category = "🟡 MID"

        viz_link = f"[View](visualizations/{folder_identifier}_comp_{idx:02d}.jpg)"

        md += f"| {idx} | {comp['img_a']} | {comp['img_b']} | {sift_category} {sift} | {comp['mtb']:.1f} | {comp['clip']:.1f} | {comp['score']:.3f} | {decision_emoji} {decision} | {comp['drop_reason']} | {viz_link} |\n"

    md += f"""

## SIFT Distribution Analysis

### High SIFT (>400) - Same Angle Pairs
"""

    high_sift = [c for c in comparisons if c['sift_matches'] >= 400]
    if high_sift:
        md += f"\n{len(high_sift)} comparison(s) with SIFT > 400 (same angle):\n\n"
        for c in high_sift:
            md += f"- **{c['img_a']} ↔ {c['img_b']}**: SIFT={c['sift_matches']}, Score={c['score']:.3f}, {'DROPPED' if c['dropped'] else 'KEPT'}\n"
    else:
        md += "\nNo comparisons with SIFT > 400\n"

    md += f"""
### Low SIFT (<150) - Different Angle Pairs
"""

    low_sift = [c for c in comparisons if c['sift_matches'] < 150]
    if low_sift:
        md += f"\n{len(low_sift)} comparison(s) with SIFT < 150 (different angle):\n\n"
        for c in low_sift:
            md += f"- **{c['img_a']} ↔ {c['img_b']}**: SIFT={c['sift_matches']}, Score={c['score']:.3f}, {'DROPPED' if c['dropped'] else 'KEPT'}\n"
    else:
        md += "\nNo comparisons with SIFT < 150\n"

    md += f"""
### Ambiguous SIFT (150-400) - Composite Score Decision
"""

    mid_sift = [c for c in comparisons if 150 <= c['sift_matches'] < 400]
    if mid_sift:
        md += f"\n{len(mid_sift)} comparison(s) with SIFT in ambiguous range:\n\n"
        for c in mid_sift:
            md += f"- **{c['img_a']} ↔ {c['img_b']}**: SIFT={c['sift_matches']}, Score={c['score']:.3f}, {'DROPPED' if c['dropped'] else 'KEPT'} ({c['drop_reason']})\n"
    else:
        md += "\nNo comparisons with SIFT in ambiguous range\n"

    # Add ground truth analysis for test_5
    md += """

## Known Duplicates in test_5

Based on filenames marked with `_duplicate`:

- `_008_duplicate.jpg` - should be dropped
- `_017_duplicate.jpg` - should be dropped
- `_019_duplicate.jpg` - should be dropped
- `_022_duplicate.jpg` - should be dropped
- `_023_duplicate.jpg` - should be dropped
- `_031_duplicate.jpg` - should be dropped
- `_040_duplicate.jpg` - should be dropped
- `_047_duplicate.jpg` - should be dropped
- `_051_duplicate.jpg` - should be dropped

Total: 9 known duplicates

## Ground Truth Analysis
"""

    # Analyze known duplicates
    known_duplicates = ['_008_', '_017_', '_019_', '_022_', '_023_', '_031_', '_040_', '_047_', '_051_']
    correctly_dropped = 0
    missed = 0

    for dup_marker in known_duplicates:
        matching_comps = [c for c in comparisons if dup_marker in c['img_b']]
        if matching_comps:
            comp = matching_comps[0]
            if comp['dropped']:
                status = "✅ CORRECTLY DROPPED"
                correctly_dropped += 1
            else:
                status = "❌ MISSED (false negative)"
                missed += 1
            md += f"\n- **{comp['img_b']}**: {status}\n"
            md += f"  - SIFT: {comp['sift_matches']}, Score: {comp['score']:.3f}, MTB: {comp['mtb']:.1f}%\n"
            md += f"  - Reason: {comp['drop_reason']}\n"
        else:
            md += f"\n- **{dup_marker}**: ⚠️ Not found in comparisons\n"

    md += f"""

### Ground Truth Results

- **Correctly Dropped**: {correctly_dropped}/9
- **Missed (False Negatives)**: {missed}/9
- **Accuracy**: {100 * correctly_dropped / 9:.1f}%
"""

    md += """

## Validation Checklist

### Questions to Answer:

1. **Are all SIFT > 400 pairs actually same angle?**
   - [ ] Review high SIFT comparisons above
   - [ ] Check visualizations
   - [ ] Confirm they should be dropped

2. **Are all SIFT < 150 pairs actually different angles?**
   - [ ] Review low SIFT comparisons above
   - [ ] Check visualizations
   - [ ] Confirm they should be kept

3. **For ambiguous zone (150-400), did composite score make right call?**
   - [ ] Review mid SIFT comparisons above
   - [ ] Check if score threshold (0.70) is appropriate

4. **Any obvious mistakes?**
   - [ ] False positives: Different angles incorrectly dropped
   - [ ] False negatives: Same angles incorrectly kept

## Next Steps

- [ ] Review all visualizations in `visualizations/` folder
- [ ] Adjust SIFT_HIGH_GATE if needed (currently {siftfix.SIFT_HIGH_GATE})
- [ ] Adjust SIFT_LOW_GATE if needed (currently {siftfix.SIFT_LOW_GATE})
- [ ] Adjust COMPOSITE_THRESHOLD if needed (currently {siftfix.COMPOSITE_DUP_THRESHOLD})
"""

    # Write report
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(md)

    print(f"✓ Report generated: {report_path}")


def main():
    """Run SIFT test on test_5 folder"""

    print("SIFT-Focused Deduplication Testing on test_5")
    print("="*60)
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()
    print("Configuration:")
    print(f"  • SIFT Weight: {siftfix.WEIGHT_SIFT}")
    print(f"  • SIFT High Gate: {siftfix.SIFT_HIGH_GATE} (auto-drop)")
    print(f"  • SIFT Low Gate: {siftfix.SIFT_LOW_GATE} (auto-keep)")
    print(f"  • Composite Threshold: {siftfix.COMPOSITE_DUP_THRESHOLD}")
    print()

    folder_path = Path(r"C:\Users\Armaan\Desktop\autohdrtask1\test_5")

    if not folder_path.exists():
        print(f"✗ Folder not found: {folder_path}")
        return

    print(f"{'='*60}")
    print(f"Processing: test_5")
    print(f"{'='*60}")

    # Get images
    images = sorted(folder_path.glob("*.jpg"))
    if not images:
        print(f"✗ No images found in {folder_path}")
        return

    groups = [[str(img)] for img in images]
    print(f"Found {len(groups)} images")
    print(f"Expected duplicates: 9 (files marked with _duplicate)")
    print()

    # Setup experiment logger
    siftfix._experiment_logger = siftfix.ExperimentLogger()
    siftfix._experiment_logger.input_count = len(groups)

    # Run deduplication
    print("Running SIFT-focused deduplication...")
    filtered = siftfix.remove_near_duplicates(groups, deduplication_flag=1, full_scan=False)

    siftfix._experiment_logger.output_count = len(filtered)

    print(f"Results: {len(groups)} → {len(filtered)} images")
    print(f"Removed: {len(groups) - len(filtered)} duplicates")

    if len(groups) - len(filtered) == 9:
        print("✅ Removed exactly 9 images (matches ground truth count!)")
    else:
        print(f"⚠️  Removed {len(groups) - len(filtered)} images (expected 9)")

    # Create output directories
    output_dir = Path(r"C:\Users\Armaan\Desktop\autohdrtask1\test_5_sift_reports")
    output_dir.mkdir(exist_ok=True)

    viz_dir = output_dir / "visualizations"
    viz_dir.mkdir(exist_ok=True)

    # Generate visualizations
    print("\nGenerating comparison visualizations...")
    comparisons = siftfix._experiment_logger.comparison_results

    for idx, comp in enumerate(comparisons, 1):
        img_a_path = str(folder_path / f"{comp['img_a']}.jpg")
        img_b_path = str(folder_path / f"{comp['img_b']}.jpg")

        output_path = viz_dir / f"test_5_comp_{idx:02d}.jpg"

        create_comparison_image(
            img_a_path, img_b_path,
            comp['mtb'], comp['edge'], comp['ssim'],
            comp['clip'], comp['pdq_hd'], comp['sift_matches'],
            comp['score'], comp['dropped'], comp['drop_reason'],
            output_path
        )

    print(f"✓ Generated {len(comparisons)} visualizations")

    # Generate report
    print("Generating markdown report...")
    generate_folder_report(
        "test_5",
        len(groups),
        len(filtered),
        comparisons,
        output_dir
    )

    print(f"✓ test_5 complete!")
    print("\n" + "="*60)
    print("Test complete!")
    print("="*60)
    print(f"\nReport generated in: {output_dir}")
    print(f"  • test_5_sift.md")
    print(f"\nVisualizations in: {viz_dir}")
    print(f"\nFinished: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


if __name__ == "__main__":
    main()
