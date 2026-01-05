#!/usr/bin/env python3
"""
Validation script to manually check if dropped images were correct.
Creates side-by-side comparisons for human review.
"""

import cv2
import numpy as np
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

def create_comparison_grid(folder, report_md):
    """Create visual comparison grids for validation"""

    # Parse the report to get dropped pairs
    comparisons = []
    with open(report_md, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    # Find the comparison table
    in_table = False
    for line in lines:
        if '| Image A | Image B |' in line:
            in_table = True
            continue
        if in_table and line.startswith('|'):
            parts = [p.strip() for p in line.split('|')[1:-1]]
            if len(parts) >= 11 and parts[0] != 'Image A':
                img_a = parts[0]
                img_b = parts[1]
                dropped = parts[9]
                sift = int(parts[7])
                score = float(parts[8])
                reason = parts[10]

                comparisons.append({
                    'a': img_a,
                    'b': img_b,
                    'dropped': '✅ Yes' in dropped,
                    'sift': sift,
                    'score': score,
                    'reason': reason
                })

    print(f"Found {len(comparisons)} comparisons")

    # Filter to only dropped pairs
    dropped_pairs = [c for c in comparisons if c['dropped']]
    print(f"  {len(dropped_pairs)} were dropped as duplicates")

    # Create output directory
    output_dir = Path('validation_grids')
    output_dir.mkdir(exist_ok=True)

    # Create comparison images
    for i, pair in enumerate(dropped_pairs):
        img_a_path = Path(folder) / 'processed' / f"{pair['a']}.jpg"
        img_b_path = Path(folder) / 'processed' / f"{pair['b']}.jpg"

        if not img_a_path.exists() or not img_b_path.exists():
            print(f"Warning: Missing images for {pair['a']} vs {pair['b']}")
            continue

        # Load images
        img_a = cv2.imread(str(img_a_path))
        img_b = cv2.imread(str(img_b_path))

        # Resize to same height (800px)
        target_h = 800
        h_a, w_a = img_a.shape[:2]
        h_b, w_b = img_b.shape[:2]

        new_w_a = int(w_a * target_h / h_a)
        new_w_b = int(w_b * target_h / h_b)

        img_a_resized = cv2.resize(img_a, (new_w_a, target_h))
        img_b_resized = cv2.resize(img_b, (new_w_b, target_h))

        # Create side-by-side
        gap = 20
        total_w = new_w_a + gap + new_w_b
        canvas = np.ones((target_h + 100, total_w, 3), dtype=np.uint8) * 255

        # Place images
        canvas[50:50+target_h, 0:new_w_a] = img_a_resized
        canvas[50:50+target_h, new_w_a+gap:] = img_b_resized

        # Add text labels
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(canvas, f"KEPT: {pair['a']}", (10, 30), font, 0.7, (0, 128, 0), 2)
        cv2.putText(canvas, f"DROPPED: {pair['b']}", (new_w_a + gap + 10, 30), font, 0.7, (0, 0, 255), 2)
        cv2.putText(canvas, f"SIFT matches: {pair['sift']}", (10, target_h + 80), font, 0.6, (0, 0, 0), 2)
        cv2.putText(canvas, f"Score: {pair['score']:.3f}", (300, target_h + 80), font, 0.6, (0, 0, 0), 2)

        # Add big question
        question = "SAME ANGLE? (Y/N)"
        cv2.putText(canvas, question, (total_w // 2 - 200, target_h + 80), font, 0.8, (255, 0, 0), 2)

        # Save
        output_path = output_dir / f"comparison_{i+1:02d}_{pair['a']}_vs_{pair['b']}.jpg"
        cv2.imwrite(str(output_path), canvas)
        print(f"Created: {output_path.name}")

    print(f"\nValidation grids saved to {output_dir}/")
    print("\nREVIEW INSTRUCTIONS:")
    print("=" * 60)
    print("For each comparison image, ask yourself:")
    print("  1. Are these the SAME ANGLE (slight adjustment)?")
    print("     → YES = Correct to drop")
    print("  2. Are these DIFFERENT ANGLES (same room)?")
    print("     → NO = FALSE POSITIVE! Should have kept!")
    print("=" * 60)

    # Create summary
    summary_path = output_dir / "VALIDATION_CHECKLIST.md"
    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write("# Validation Checklist\n\n")
        f.write("Review each comparison and mark:\n")
        f.write("- ✅ CORRECT: Same angle, correct to drop\n")
        f.write("- ❌ FALSE POSITIVE: Different angle, should have kept\n\n")
        f.write("| # | Image A (kept) | Image B (dropped) | SIFT | Score | Same Angle? | Notes |\n")
        f.write("|---|----------------|-------------------|------|-------|-------------|-------|\n")
        for i, pair in enumerate(dropped_pairs):
            f.write(f"| {i+1} | {pair['a']} | {pair['b']} | {pair['sift']} | {pair['score']:.3f} | ⬜ | |\n")

    print(f"\nFill out: {summary_path}")

if __name__ == "__main__":
    # Adjust these paths
    create_comparison_grid('3', 'folder_3_report_new.md')
