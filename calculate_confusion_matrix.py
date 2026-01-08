#!/usr/bin/env python3
"""
Calculate confusion matrices for test_reports_option1-4-5 results
Analyzes all comparisons (both dropped and kept) against ground truth
"""

from pathlib import Path
import re

# Ground truth from groundtruth.md
GROUND_TRUTH = {
    "test_1": [
        ("044_duplicate", "049"),
        ("149_duplicate", "154"),
        ("159_duplicate", "164"),
    ],
    "test_2": [
        ("0074_duplicate", "0079"),
        ("0099_duplicate", "0104_duplicate"),
        ("0104_duplicate", "0109"),
        ("0224_duplicate", "0229"),
    ],
    "test_3": [
        ("004_duplicate", "009"),
    ],
    "test_4": [
        ("DSC06002_duplicate", "DSC06007"),
        ("DSC06022_duplicate", "DSC06027"),
        ("DSC06067_duplicate", "DSC06072"),
        ("DSC06077_duplicate", "DSC06082"),
        ("DSC06087_duplicate", "DSC06092"),
        ("DSC06107_duplicate", "DSC06112"),
        ("DSC06127_duplicate", "DSC06132"),
        ("DSC06157_duplicate", "DSC06162"),
        ("DSC06204_duplicate", "DSC06209"),
        ("DSC06256_duplicate", "DSC06261"),
        ("DSC06311_duplicate", "DSC06316"),
        ("DSC06356_duplicate", "DSC06361"),
        ("DSC06371_duplicate", "DSC06376"),
    ],
    "test_5": [
        ("95-chilton-dr--stoney-creek---lisa-baxter_008_duplicate", "95-chilton-dr--stoney-creek---lisa-baxter_009"),
        ("95-chilton-dr--stoney-creek---lisa-baxter_017_duplicate", "95-chilton-dr--stoney-creek---lisa-baxter_018"),
        ("95-chilton-dr--stoney-creek---lisa-baxter_019_duplicate", "95-chilton-dr--stoney-creek---lisa-baxter_020"),
        ("95-chilton-dr--stoney-creek---lisa-baxter_022_duplicate", "95-chilton-dr--stoney-creek---lisa-baxter_023_duplicate"),
        ("95-chilton-dr--stoney-creek---lisa-baxter_023_duplicate", "95-chilton-dr--stoney-creek---lisa-baxter_024"),
        ("95-chilton-dr--stoney-creek---lisa-baxter_031_duplicate", "95-chilton-dr--stoney-creek---lisa-baxter_032"),
        ("95-chilton-dr--stoney-creek---lisa-baxter_040_duplicate", "95-chilton-dr--stoney-creek---lisa-baxter_041"),
        ("95-chilton-dr--stoney-creek---lisa-baxter_047_duplicate", "95-chilton-dr--stoney-creek---lisa-baxter_048"),
        ("95-chilton-dr--stoney-creek---lisa-baxter_051_duplicate", "95-chilton-dr--stoney-creek---lisa-baxter_052"),
    ],
}

def parse_all_comparisons(report_path: Path):
    """Parse a test report and extract ALL comparisons (dropped and kept)"""
    with open(report_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    # Find all comparison pairs with their decisions
    comparisons = []
    for line in lines:
        if '|' in line and ('[X] DROP' in line or '[OK] KEEP' in line):
            # Split by | and extract columns
            # Format: | # | Image A (Ref) | Image B | SIFT | MTB% | CLIP% | Score | Decision | ...
            parts = [p.strip() for p in line.split('|')]
            if len(parts) >= 9:
                img_a = parts[2].strip() if len(parts) > 2 else ""  # Column 2 is Image A
                img_b = parts[3].strip() if len(parts) > 3 else ""  # Column 3 is Image B
                decision = parts[8].strip() if len(parts) > 8 else ""  # Column 8 is Decision

                # Extract just the filename without path
                img_a = Path(img_a).stem if img_a else ""
                img_b = Path(img_b).stem if img_b else ""

                # Skip header rows
                if img_a and img_b and img_a != "Image A (Ref)" and img_b != "Image B":
                    comparisons.append((img_a, img_b, decision))

    return comparisons

def normalize_name(name: str) -> str:
    """Normalize image name for comparison"""
    # Remove .jpg extension if present
    name = name.replace(".jpg", "")
    # Handle test_5 special case - the ground truth uses full path format
    if "95-chilton-dr" in name:
        # Extract just the number part
        match = re.search(r'_(\d+)(?:_duplicate)?', name)
        if match:
            num_str = match.group(1)
            try:
                num = int(num_str)
                is_dup = "_duplicate" in name
                return f"95-chilton-dr--stoney-creek---lisa-baxter_{num:03d}{'_duplicate' if is_dup else ''}"
            except ValueError:
                pass
    return name

def classify_comparison(img_a: str, img_b: str, decision: str, ground_truth_pairs: list) -> str:
    """Classify a comparison as TP, FP, TN, or FN"""
    # Normalize names
    img_a = normalize_name(img_a)
    img_b = normalize_name(img_b)

    # Check if this pair is in ground truth
    is_gt_duplicate = (img_a, img_b) in ground_truth_pairs

    # Check if it was dropped
    is_dropped = "[X] DROP" in decision

    # Classify
    if is_gt_duplicate and is_dropped:
        return "TP"  # True Positive: Correctly detected duplicate
    elif is_gt_duplicate and not is_dropped:
        return "FN"  # False Negative: Missed duplicate
    elif not is_gt_duplicate and is_dropped:
        return "FP"  # False Positive: Incorrectly flagged as duplicate
    else:  # not is_gt_duplicate and not is_dropped
        return "TN"  # True Negative: Correctly identified as unique

def analyze_test(test_name: str):
    """Analyze a single test and return confusion matrix"""
    report_path = Path(f"test_reports_option1-4-5/{test_name}_sift.md")
    if not report_path.exists():
        print(f"Report not found: {report_path}")
        return None

    all_comparisons = parse_all_comparisons(report_path)
    ground_truth_pairs = GROUND_TRUTH[test_name]

    # Classify all comparisons
    tp_pairs = []
    fp_pairs = []
    tn_pairs = []
    fn_pairs = []

    for img_a, img_b, decision in all_comparisons:
        category = classify_comparison(img_a, img_b, decision, ground_truth_pairs)

        normalized_a = normalize_name(img_a)
        normalized_b = normalize_name(img_b)

        if category == "TP":
            tp_pairs.append((normalized_a, normalized_b))
        elif category == "FP":
            fp_pairs.append((normalized_a, normalized_b))
        elif category == "TN":
            tn_pairs.append((normalized_a, normalized_b))
        elif category == "FN":
            fn_pairs.append((normalized_a, normalized_b))

    return {
        "test_name": test_name,
        "tp": tp_pairs,
        "fp": fp_pairs,
        "tn": tn_pairs,
        "fn": fn_pairs,
        "ground_truth_count": len(ground_truth_pairs),
        "total_comparisons": len(all_comparisons),
    }

def calculate_metrics(tp_count: int, fp_count: int, tn_count: int, fn_count: int) -> dict:
    """Calculate all metrics from confusion matrix"""
    metrics = {}

    # Precision: Of detected duplicates, how many were correct
    if (tp_count + fp_count) > 0:
        metrics['precision'] = tp_count / (tp_count + fp_count)
    else:
        metrics['precision'] = 0.0

    # Recall (Sensitivity): Of actual duplicates, how many were detected
    if (tp_count + fn_count) > 0:
        metrics['recall'] = tp_count / (tp_count + fn_count)
    else:
        metrics['recall'] = 0.0

    # Specificity: Of actual non-duplicates, how many were correctly identified
    if (tn_count + fp_count) > 0:
        metrics['specificity'] = tn_count / (tn_count + fp_count)
    else:
        metrics['specificity'] = 0.0

    # Accuracy: Overall correctness
    total = tp_count + fp_count + tn_count + fn_count
    if total > 0:
        metrics['accuracy'] = (tp_count + tn_count) / total
    else:
        metrics['accuracy'] = 0.0

    # F1-Score: Harmonic mean of precision and recall
    if (metrics['precision'] + metrics['recall']) > 0:
        metrics['f1'] = 2 * (metrics['precision'] * metrics['recall']) / (metrics['precision'] + metrics['recall'])
    else:
        metrics['f1'] = 0.0

    return metrics

def print_confusion_matrix(tp: int, fp: int, tn: int, fn: int, title: str = "Confusion Matrix"):
    """Print a formatted 2x2 confusion matrix"""
    print(f"\n{title}")
    print("=" * 60)
    print(f"                    Predicted Duplicate    Predicted Unique")
    print(f"Actual Duplicate            {tp:3d}                    {fn:3d}")
    print(f"Actual Unique               {fp:3d}                    {tn:3d}")
    print("=" * 60)

def main():
    print("=" * 80)
    print("CONFUSION MATRIX ANALYSIS: test_reports_option1-4-5")
    print("=" * 80)
    print()

    all_results = []
    total_tp = 0
    total_fp = 0
    total_tn = 0
    total_fn = 0
    total_gt = 0
    total_comparisons = 0

    for test_name in ["test_1", "test_2", "test_3", "test_4", "test_5"]:
        result = analyze_test(test_name)
        if result:
            all_results.append(result)

            tp_count = len(result["tp"])
            fp_count = len(result["fp"])
            tn_count = len(result["tn"])
            fn_count = len(result["fn"])

            total_tp += tp_count
            total_fp += fp_count
            total_tn += tn_count
            total_fn += fn_count
            total_gt += result["ground_truth_count"]
            total_comparisons += result["total_comparisons"]

            # Calculate metrics for this test
            metrics = calculate_metrics(tp_count, fp_count, tn_count, fn_count)

            # Print test header
            print(f"\n{'#' * 80}")
            print(f"## {test_name.upper()}")
            print(f"{'#' * 80}")
            print(f"Total Comparisons: {result['total_comparisons']}")
            print(f"Ground Truth Duplicates: {result['ground_truth_count']}")

            # Print confusion matrix
            print_confusion_matrix(tp_count, fp_count, tn_count, fn_count)

            # Print metrics
            print(f"\nMetrics:")
            print(f"  Accuracy:    {metrics['accuracy']:.1%} ({tp_count + tn_count}/{tp_count + fp_count + tn_count + fn_count})")
            print(f"  Precision:   {metrics['precision']:.1%} ({tp_count}/{tp_count + fp_count})")
            print(f"  Recall:      {metrics['recall']:.1%} ({tp_count}/{tp_count + fn_count})")
            print(f"  Specificity: {metrics['specificity']:.1%} ({tn_count}/{tn_count + fp_count})")
            print(f"  F1-Score:    {metrics['f1']:.1%}")

            # Print detailed pairs
            if result["tp"]:
                print(f"\n  [OK] True Positives (Correctly Dropped Duplicates): {len(result['tp'])}")
                for a, b in result["tp"][:5]:  # Show first 5
                    print(f"     - {a} -> {b}")
                if len(result["tp"]) > 5:
                    print(f"     ... and {len(result['tp']) - 5} more")

            if result["fp"]:
                print(f"\n  [X] False Positives (Incorrectly Dropped): {len(result['fp'])}")
                for a, b in result["fp"][:5]:  # Show first 5
                    print(f"     - {a} -> {b}")
                if len(result["fp"]) > 5:
                    print(f"     ... and {len(result['fp']) - 5} more")

            if result["fn"]:
                print(f"\n  [X] False Negatives (Missed Duplicates): {len(result['fn'])}")
                for a, b in result["fn"][:5]:  # Show first 5
                    print(f"     - {a} -> {b}")
                if len(result["fn"]) > 5:
                    print(f"     ... and {len(result['fn']) - 5} more")

            if result["tn"] and len(result["tn"]) <= 10:
                print(f"\n  [OK] True Negatives (Correctly Kept): {len(result['tn'])}")
            else:
                print(f"\n  [OK] True Negatives (Correctly Kept): {len(result['tn'])}")
                # Don't list all TNs as there could be many

    # Overall summary
    print("\n" + "=" * 80)
    print("OVERALL SUMMARY (All Tests Combined)")
    print("=" * 80)
    print(f"Total Comparisons: {total_comparisons}")
    print(f"Total Ground Truth Duplicates: {total_gt}")

    # Print overall confusion matrix
    print_confusion_matrix(total_tp, total_fp, total_tn, total_fn, "Overall Confusion Matrix")

    # Calculate overall metrics
    overall_metrics = calculate_metrics(total_tp, total_fp, total_tn, total_fn)

    print(f"\nOverall Metrics:")
    print(f"  Accuracy:    {overall_metrics['accuracy']:.1%} ({total_tp + total_tn}/{total_tp + total_fp + total_tn + total_fn})")
    print(f"  Precision:   {overall_metrics['precision']:.1%} ({total_tp}/{total_tp + total_fp})")
    print(f"  Recall:      {overall_metrics['recall']:.1%} ({total_tp}/{total_tp + total_fn})")
    print(f"  Specificity: {overall_metrics['specificity']:.1%} ({total_tn}/{total_tn + total_fp})")
    print(f"  F1-Score:    {overall_metrics['f1']:.1%}")

    print("\n" + "=" * 80)
    print("INTERPRETATION")
    print("=" * 80)
    print(f"True Positives (TP):   {total_tp:3d} - Duplicates correctly identified and dropped")
    print(f"False Positives (FP):  {total_fp:3d} - Unique images incorrectly dropped")
    print(f"True Negatives (TN):   {total_tn:3d} - Unique images correctly kept")
    print(f"False Negatives (FN):  {total_fn:3d} - Duplicates incorrectly kept (missed)")
    print()
    print(f"The algorithm achieved {overall_metrics['accuracy']:.1%} accuracy overall.")
    print(f"It correctly identified {overall_metrics['recall']:.1%} of actual duplicates (recall).")
    print(f"Of the images it flagged as duplicates, {overall_metrics['precision']:.1%} were correct (precision).")
    print(f"It correctly identified {overall_metrics['specificity']:.1%} of unique images (specificity).")
    print()

if __name__ == "__main__":
    main()
