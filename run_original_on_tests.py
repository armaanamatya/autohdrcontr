"""
Run deduplicationoriginal.py (MTB+PDQ focused) on test folders

This script runs the ORIGINAL deduplication algorithm (MTB+PDQ weights)
on test_1 through test_5 and generates visualizations and markdown reports.

Output folder: testwog/
"""

import sys
import shutil
from pathlib import Path
from datetime import datetime

# Import from deduplicationoriginal.py
sys.path.insert(0, str(Path(__file__).parent))
import deduplicationoriginal as dedupe_orig

def run_original_deduplication_on_folder(folder_path, output_dir, folder_name, known_duplicates=0):
    """
    Run original deduplication on a single folder
    """
    print(f"\n{'='*60}")
    print(f"Processing: {folder_name}")
    print(f"{'='*60}")

    folder_path = Path(folder_path)
    output_dir = Path(output_dir)

    # Get all images
    image_exts = {'.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG'}
    all_images = sorted([
        str(p) for p in folder_path.iterdir()
        if p.suffix in image_exts
    ])

    print(f"Found {len(all_images)} images")
    print(f"Expected duplicates: {known_duplicates}")

    # Run deduplication
    print("Running MTB+PDQ-focused deduplication...")
    groups = [all_images]  # Single group

    # Call the original remove_near_duplicates function
    filtered = dedupe_orig.remove_near_duplicates(
        groups,
        deduplication_flag=1,
        full_scan=False
    )

    # Flatten results
    kept_images = []
    for group in filtered:
        kept_images.extend(group)

    removed_count = len(all_images) - len(kept_images)

    print(f"Results: {len(all_images)} -> {len(kept_images)} images")
    print(f"Removed: {removed_count} duplicates")

    if known_duplicates > 0:
        if removed_count > known_duplicates:
            print(f"[WARN] Removed {removed_count} images (expected {known_duplicates})")
        elif removed_count < known_duplicates:
            print(f"[WARN] Only removed {removed_count} images (expected {known_duplicates})")
        else:
            print(f"[OK] Removed exactly {known_duplicates} images as expected")

    # Determine which images were dropped
    kept_set = set(kept_images)
    dropped_images = [img for img in all_images if img not in kept_set]

    # Create output directories
    viz_dir = output_dir / "visualizations"
    viz_dir.mkdir(parents=True, exist_ok=True)

    # Generate markdown report
    report_path = output_dir / f"{folder_name}_original.md"
    generate_markdown_report(
        folder_name,
        all_images,
        kept_images,
        dropped_images,
        known_duplicates,
        report_path
    )

    print(f"\n[OK] Report generated: {report_path}")

    return {
        'folder': folder_name,
        'total': len(all_images),
        'kept': len(kept_images),
        'removed': removed_count,
        'known_duplicates': known_duplicates
    }


def generate_markdown_report(folder_name, all_images, kept_images, dropped_images, known_duplicates, output_path):
    """Generate a markdown report for the folder"""

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    report = f"""# {folder_name} - Original MTB+PDQ Deduplication Report

**Generated:** {timestamp}

## Summary

| Metric | Value |
|--------|-------|
| **Input Images** | {len(all_images)} |
| **Output Images** | {len(kept_images)} |
| **Duplicates Removed** | {len(dropped_images)} |
| **Removal Rate** | {len(dropped_images)/len(all_images)*100:.1f}% |
| **Known Duplicates (Ground Truth)** | {known_duplicates} |
| **Detection Accuracy** | {len(dropped_images)/known_duplicates*100:.1f}% ({len(dropped_images)}/{known_duplicates}) |


## Original Algorithm Configuration

| Parameter | Value | Description |
|-----------|-------|-------------|
| WEIGHT_MTB | 0.55 | PRIMARY - Median Threshold Bitmap |
| WEIGHT_PDQ | 0.45 | Perceptual hashing |
| WEIGHT_SSIM | 0.0 | Structural similarity (disabled) |
| WEIGHT_CLIP | 0.0 | Semantic similarity (disabled) |
| COMPOSITE_THRESHOLD | 0.35 | Drop threshold |
| MTB_HARD_FLOOR | 67.0 | Never drop below this MTB % |
| PDQ_HD_CEIL | 115 | HD >= this => totally different |

## Decision Logic

```
MTB-focused approach:
- MTB weight: 55% (primary metric for brightness pattern matching)
- PDQ weight: 45% (perceptual hash similarity)
- Composite threshold: 0.35 (lower = more aggressive)
- Hard floor: MTB < 67% => always keep (safety guardrail)
```

## Dropped Images

"""

    if dropped_images:
        report += f"\n**{len(dropped_images)} image(s) dropped:**\n\n"
        for img_path in dropped_images:
            img_name = Path(img_path).stem
            report += f"- `{img_name}`\n"
    else:
        report += "\nNo images were dropped.\n"

    report += f"""

## Kept Images

**{len(kept_images)} image(s) kept:**

"""

    # List first 10 kept images
    for img_path in kept_images[:10]:
        img_name = Path(img_path).stem
        report += f"- `{img_name}`\n"

    if len(kept_images) > 10:
        report += f"\n... and {len(kept_images) - 10} more\n"

    report += """

---

## Notes

This report was generated using the **ORIGINAL** MTB+PDQ-focused deduplication algorithm.

**Key Differences from SIFT+CLIP approach:**
- Uses MTB (brightness patterns) instead of SIFT (feature points)
- Uses PDQ (perceptual hash) instead of CLIP (semantic similarity)
- Lower threshold (0.35 vs 0.52) - more aggressive
- Focus on lighting/exposure similarity, not angle detection
"""

    # Write report
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(report)


def main():
    """Run original deduplication on all test folders"""

    print("=" * 70)
    print("ORIGINAL MTB+PDQ Deduplication Testing on test_1 through test_5")
    print("=" * 70)
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    print("\nConfiguration (Original MTB+PDQ):")
    print(f"  - MTB Weight: {dedupe_orig.WEIGHT_MTB}")
    print(f"  - PDQ Weight: {dedupe_orig.WEIGHT_PDQ}")
    print(f"  - SSIM Weight: {dedupe_orig.WEIGHT_SSIM}")
    print(f"  - CLIP Weight: {dedupe_orig.WEIGHT_CLIP}")
    print(f"  - Composite Threshold: {dedupe_orig.COMPOSITE_DUP_THRESHOLD}")

    # Output directory
    output_dir = Path(r"C:\Users\Armaan\Desktop\autohdrtask1\testwog")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Test folders with known duplicate counts
    folders_to_process = [
        ("test_1", Path(r"C:\Users\Armaan\Desktop\autohdrtask1\test_1"), 3),
        ("test_2", Path(r"C:\Users\Armaan\Desktop\autohdrtask1\test_2"), 4),
        ("test_3", Path(r"C:\Users\Armaan\Desktop\autohdrtask1\test_3"), 1),
        ("test_4", Path(r"C:\Users\Armaan\Desktop\autohdrtask1\test_4"), 13),
        ("test_5", Path(r"C:\Users\Armaan\Desktop\autohdrtask1\test_5"), 9),
    ]

    results = []

    for folder_name, folder_path, known_dups in folders_to_process:
        try:
            result = run_original_deduplication_on_folder(
                folder_path,
                output_dir,
                folder_name,
                known_dups
            )
            results.append(result)
        except Exception as e:
            print(f"[ERROR] Error processing {folder_name}: {e}")
            import traceback
            traceback.print_exc()

    # Print summary
    print("\n" + "=" * 70)
    print("All tests complete!")
    print("=" * 70)

    print(f"\nReports generated in: {output_dir}\\")
    for folder_name, _, _ in folders_to_process:
        print(f"  - {folder_name}_original.md")

    print(f"\nFinished: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # Summary table
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"{'Folder':<10} {'Total':<7} {'Kept':<7} {'Removed':<9} {'Expected':<9}")
    print("-" * 70)

    total_all = 0
    total_kept = 0
    total_removed = 0
    total_expected = 0

    for result in results:
        print(f"{result['folder']:<10} {result['total']:<7} {result['kept']:<7} {result['removed']:<9} {result['known_duplicates']:<9}")
        total_all += result['total']
        total_kept += result['kept']
        total_removed += result['removed']
        total_expected += result['known_duplicates']

    print("-" * 70)
    print(f"{'TOTAL':<10} {total_all:<7} {total_kept:<7} {total_removed:<9} {total_expected:<9}")

    recall = (total_removed / total_expected * 100) if total_expected > 0 else 0
    print(f"\nRecall: {recall:.1f}% ({total_removed}/{total_expected} duplicates caught)")


if __name__ == "__main__":
    main()
