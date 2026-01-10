"""
Ensemble Analysis: Combining VLM and Option 1-4-5 for optimal performance.

Goal: Precision > 95% (FDR < 5%), Recall > 80%

This script tests different combination strategies:
1. Intersection (AND): Only drop if BOTH agree
2. Union (OR): Drop if EITHER agrees
3. VLM Validator: Option 1-4-5 proposes, VLM validates
4. Confidence-based: Use VLM confidence scores to filter Option 1-4-5
5. Weighted voting: Combine scores from both approaches
"""

import json
import re
from pathlib import Path
from typing import Dict, List, Set, Tuple
import matplotlib.pyplot as plt
import numpy as np

# Ground truth
GROUND_TRUTH_DROPS = {
    "test_1": [
        "044_duplicate.jpg",
        "149_duplicate.jpg",
        "159_duplicate.jpg",
    ],
    "test_2": [
        "0074_duplicate.jpg",
        "0099_duplicate.jpg",
        "0104_duplicate.jpg",
        "0224_duplicate.jpg",
    ],
    "test_3": [
        "004_duplicate.jpg",
    ],
    "test_4": [
        "DSC06002_duplicate.jpg",
        "DSC06022_duplicate.jpg",
        "DSC06067_duplicate.jpg",
        "DSC06077_duplicate.jpg",
        "DSC06087_duplicate.jpg",
        "DSC06107_duplicate.jpg",
        "DSC06127_duplicate.jpg",
        "DSC06157_duplicate.jpg",
        "DSC06204_duplicate.jpg",
        "DSC06256_duplicate.jpg",
        "DSC06311_duplicate.jpg",
        "DSC06356_duplicate.jpg",
        "DSC06371_duplicate.jpg",
    ],
    "test_5": [
        "95-chilton-dr--stoney-creek---lisa-baxter_008_duplicate.jpg",
        "95-chilton-dr--stoney-creek---lisa-baxter_017_duplicate.jpg",
        "95-chilton-dr--stoney-creek---lisa-baxter_019_duplicate.jpg",
        "95-chilton-dr--stoney-creek---lisa-baxter_022_duplicate.jpg",
        "95-chilton-dr--stoney-creek---lisa-baxter_023_duplicate.jpg",
        "95-chilton-dr--stoney-creek---lisa-baxter_031_duplicate.jpg",
        "95-chilton-dr--stoney-creek---lisa-baxter_040_duplicate.jpg",
        "95-chilton-dr--stoney-creek---lisa-baxter_047_duplicate.jpg",
        "95-chilton-dr--stoney-creek---lisa-baxter_051_duplicate.jpg",
    ]
}


def calculate_metrics(detected: Set[str], ground_truth: Set[str]) -> Dict:
    """Calculate precision, recall, F1, FDR."""
    tp = len(detected & ground_truth)
    fp = len(detected - ground_truth)
    fn = len(ground_truth - detected)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    fdr = fp / (tp + fp) if (tp + fp) > 0 else 0.0

    return {
        "tp": tp, "fp": fp, "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fdr": fdr,
        "detected": list(detected),
        "tp_list": sorted(list(detected & ground_truth)),
        "fp_list": sorted(list(detected - ground_truth)),
        "fn_list": sorted(list(ground_truth - detected))
    }


def load_vlm_results(test_name: str) -> Tuple[Set[str], Dict]:
    """Load VLM results with confidence scores."""
    json_files = [
        f"vlm_openai_{test_name}_results.json",
        f"vlm_openai_{test_name.replace('_', '')}_results.json",
    ]

    for json_file in json_files:
        json_path = Path(json_file)
        if json_path.exists():
            with open(json_path, 'r', encoding='utf-8') as f:
                data = json.load(f)

            dropped = set([item['image'] for item in data.get('images_to_drop', [])])
            return dropped, data

    raise FileNotFoundError(f"VLM results not found for {test_name}")


def load_option1_4_5_results(test_name: str) -> Set[str]:
    """Load Option 1-4-5 results."""
    md_path = Path(f"test_reports_option1-4-5/{test_name}_sift.md")

    if not md_path.exists():
        raise FileNotFoundError(f"Option 1-4-5 report not found: {md_path}")

    with open(md_path, 'r', encoding='utf-8') as f:
        content = f.read()

    dropped = []

    # Extract from "DROPPED" markers
    dropped_pattern = r'-\s+\*\*([^\s]+)\s+[↔←→]\s+([^\s]+)\*\*:.*?DROPPED'
    matches = re.findall(dropped_pattern, content)

    for match in matches:
        img1 = match[0]
        if not img1.endswith('.jpg'):
            img1 += '.jpg'
        dropped.append(img1)

    # Extract from table
    table_pattern = r'\|\s*\d+\s*\|\s*([^\|]+?)\s*\|\s*([^\|]+?)\s*\|[^|]*?\|\s*\[X\]\s*DROP'
    table_matches = re.findall(table_pattern, content)

    for match in table_matches:
        img1 = match[0].strip()
        if not img1.endswith('.jpg'):
            img1 += '.jpg'
        if img1 not in dropped:
            dropped.append(img1)

    return set(dropped)


def get_vlm_confidence_map(vlm_data: Dict) -> Dict[str, float]:
    """Extract VLM confidence scores for each image."""
    confidence_map = {}

    for result in vlm_data.get('all_results', []):
        if result.get('is_duplicate', False):
            img = result.get('image1', '')
            confidence = result.get('confidence', 0) / 100.0  # Convert to 0-1
            confidence_map[img] = confidence

    return confidence_map


def strategy_intersection(vlm_set: Set[str], opt_set: Set[str]) -> Set[str]:
    """Strategy 1: Only drop if BOTH agree (high precision)."""
    return vlm_set & opt_set


def strategy_union(vlm_set: Set[str], opt_set: Set[str]) -> Set[str]:
    """Strategy 2: Drop if EITHER agrees (high recall)."""
    return vlm_set | opt_set


def strategy_vlm_validator(opt_set: Set[str], vlm_set: Set[str], min_confidence: float = 0.0) -> Set[str]:
    """Strategy 3: Option 1-4-5 proposes, VLM validates."""
    # Drop only if Option 1-4-5 detected AND VLM agrees
    return opt_set & vlm_set


def strategy_confidence_filter(opt_set: Set[str], vlm_set: Set[str],
                               vlm_confidence: Dict[str, float],
                               min_confidence: float = 0.8) -> Set[str]:
    """Strategy 4: Use VLM confidence to filter Option 1-4-5 candidates."""
    result = set()

    # If both agree, always include
    both_agree = opt_set & vlm_set
    result.update(both_agree)

    # If only VLM detected, include if high confidence
    vlm_only = vlm_set - opt_set
    for img in vlm_only:
        if vlm_confidence.get(img, 0) >= min_confidence:
            result.add(img)

    # If only Option 1-4-5 detected, skip (conservative)

    return result


def strategy_conservative_union(vlm_set: Set[str], opt_set: Set[str],
                                vlm_confidence: Dict[str, float],
                                min_confidence: float = 0.85) -> Set[str]:
    """Strategy 5: Union but with high confidence threshold."""
    result = set()

    # Always include intersection
    result.update(vlm_set & opt_set)

    # Add VLM-only if very confident
    vlm_only = vlm_set - opt_set
    for img in vlm_only:
        if vlm_confidence.get(img, 0) >= min_confidence:
            result.add(img)

    # Skip Option 1-4-5 only (too risky)

    return result


def main():
    print("=" * 80)
    print("ENSEMBLE ANALYSIS: Combining VLM + Option 1-4-5")
    print("=" * 80)
    print(f"\nGOAL: Precision > 95% (FDR < 5%), Recall > 80%\n")

    test_names = ["test_1", "test_2", "test_3", "test_4", "test_5"]

    # Load all results
    all_data = {}
    for test_name in test_names:
        try:
            vlm_set, vlm_data = load_vlm_results(test_name)
            opt_set = load_option1_4_5_results(test_name)
            gt_set = set(GROUND_TRUTH_DROPS[test_name])
            vlm_conf = get_vlm_confidence_map(vlm_data)

            all_data[test_name] = {
                'vlm': vlm_set,
                'opt': opt_set,
                'gt': gt_set,
                'vlm_confidence': vlm_conf
            }
        except Exception as e:
            print(f"Error loading {test_name}: {e}")

    # Test strategies
    strategies = {
        "VLM Only": lambda d: d['vlm'],
        "Option 1-4-5 Only": lambda d: d['opt'],
        "Intersection (AND)": lambda d: strategy_intersection(d['vlm'], d['opt']),
        "Union (OR)": lambda d: strategy_union(d['vlm'], d['opt']),
        "VLM Validator": lambda d: strategy_vlm_validator(d['opt'], d['vlm']),
        "Confidence Filter (0.8)": lambda d: strategy_confidence_filter(
            d['opt'], d['vlm'], d['vlm_confidence'], min_confidence=0.8
        ),
        "Confidence Filter (0.85)": lambda d: strategy_confidence_filter(
            d['opt'], d['vlm'], d['vlm_confidence'], min_confidence=0.85
        ),
        "Confidence Filter (0.9)": lambda d: strategy_confidence_filter(
            d['opt'], d['vlm'], d['vlm_confidence'], min_confidence=0.9
        ),
        "Conservative Union (0.85)": lambda d: strategy_conservative_union(
            d['vlm'], d['opt'], d['vlm_confidence'], min_confidence=0.85
        ),
        "Conservative Union (0.9)": lambda d: strategy_conservative_union(
            d['vlm'], d['opt'], d['vlm_confidence'], min_confidence=0.9
        ),
    }

    results = {}

    print("\nTesting Ensemble Strategies...")
    print("-" * 80)

    for strategy_name, strategy_func in strategies.items():
        # Aggregate across all tests
        total_tp = total_fp = total_fn = 0
        total_gt = sum(len(d['gt']) for d in all_data.values())

        test_results = {}

        for test_name, data in all_data.items():
            detected = strategy_func(data)
            metrics = calculate_metrics(detected, data['gt'])

            total_tp += metrics['tp']
            total_fp += metrics['fp']
            total_fn += metrics['fn']

            test_results[test_name] = metrics

        # Overall metrics
        total_detected = total_tp + total_fp
        precision = total_tp / total_detected if total_detected > 0 else 0
        recall = total_tp / total_gt if total_gt > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        fdr = total_fp / total_detected if total_detected > 0 else 0

        results[strategy_name] = {
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'fdr': fdr,
            'tp': total_tp,
            'fp': total_fp,
            'fn': total_fn,
            'test_results': test_results
        }

        # Check if meets goal
        meets_goal = precision >= 0.95 and recall >= 0.80
        goal_marker = " *** GOAL MET ***" if meets_goal else ""

        print(f"\n{strategy_name}{goal_marker}")
        print(f"  Precision: {precision*100:.1f}% | Recall: {recall*100:.1f}% | F1: {f1*100:.1f}%")
        print(f"  FDR: {fdr*100:.1f}% | TP={total_tp} FP={total_fp} FN={total_fn}")

    # Find best strategies
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)

    # Best by precision
    best_precision = max(results.items(), key=lambda x: x[1]['precision'])
    print(f"\nBest Precision: {best_precision[0]}")
    print(f"  P={best_precision[1]['precision']*100:.1f}%, R={best_precision[1]['recall']*100:.1f}%, F1={best_precision[1]['f1']*100:.1f}%")

    # Best by recall
    best_recall = max(results.items(), key=lambda x: x[1]['recall'])
    print(f"\nBest Recall: {best_recall[0]}")
    print(f"  P={best_recall[1]['precision']*100:.1f}%, R={best_recall[1]['recall']*100:.1f}%, F1={best_recall[1]['f1']*100:.1f}%")

    # Best by F1
    best_f1 = max(results.items(), key=lambda x: x[1]['f1'])
    print(f"\nBest F1: {best_f1[0]}")
    print(f"  P={best_f1[1]['precision']*100:.1f}%, R={best_f1[1]['recall']*100:.1f}%, F1={best_f1[1]['f1']*100:.1f}%")

    # Check which meet goal
    goal_met = [(name, res) for name, res in results.items()
                if res['precision'] >= 0.95 and res['recall'] >= 0.80]

    if goal_met:
        print(f"\n*** {len(goal_met)} STRATEGIES MEET GOAL (P>95%, R>80%) ***")
        for name, res in goal_met:
            print(f"  - {name}: P={res['precision']*100:.1f}%, R={res['recall']*100:.1f}%")
    else:
        print("\n*** NO STRATEGIES MEET GOAL YET ***")
        print("\nClosest to goal:")
        # Find strategies with P>=90% or R>=70%
        close = [(name, res) for name, res in results.items()
                if res['precision'] >= 0.90 or res['recall'] >= 0.70]
        close.sort(key=lambda x: x[1]['f1'], reverse=True)
        for name, res in close[:3]:
            gap_p = max(0, 95 - res['precision']*100)
            gap_r = max(0, 80 - res['recall']*100)
            print(f"  - {name}: P={res['precision']*100:.1f}% (gap: {gap_p:.1f}%), R={res['recall']*100:.1f}% (gap: {gap_r:.1f}%)")

    # Create visualizations
    print("\n" + "=" * 80)
    print("Creating visualizations...")

    viz_dir = Path("visualizations")
    viz_dir.mkdir(exist_ok=True)

    # Plot 1: Precision vs Recall scatter
    fig, ax = plt.subplots(1, 1, figsize=(12, 8))

    precisions = [res['precision'] * 100 for res in results.values()]
    recalls = [res['recall'] * 100 for res in results.values()]
    names = list(results.keys())

    # Color by F1 score
    f1_scores = [res['f1'] * 100 for res in results.values()]

    scatter = ax.scatter(recalls, precisions, s=200, c=f1_scores, cmap='RdYlGn',
                        alpha=0.7, edgecolors='black', linewidth=1.5)

    # Add goal box
    ax.axhline(y=95, color='green', linestyle='--', linewidth=2, alpha=0.5, label='Goal: P≥95%')
    ax.axvline(x=80, color='blue', linestyle='--', linewidth=2, alpha=0.5, label='Goal: R≥80%')
    ax.fill_between([80, 100], 95, 100, alpha=0.1, color='green', label='Goal Region')

    # Label points
    for i, name in enumerate(names):
        # Abbreviate long names
        short_name = name.replace("Confidence Filter", "CF").replace("Conservative Union", "CU")
        ax.annotate(short_name, (recalls[i], precisions[i]),
                   fontsize=8, ha='center', va='bottom', fontweight='bold')

    ax.set_xlabel('Recall (%)', fontsize=14, fontweight='bold')
    ax.set_ylabel('Precision (%)', fontsize=14, fontweight='bold')
    ax.set_title('Ensemble Strategies: Precision vs Recall\n(Color = F1 Score)',
                fontsize=16, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='lower left', fontsize=10)

    # Add colorbar
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('F1 Score (%)', fontsize=12, fontweight='bold')

    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)

    plt.tight_layout()
    plt.savefig(viz_dir / 'ensemble_precision_vs_recall.png', dpi=300, bbox_inches='tight')
    print(f"  + Saved: {viz_dir / 'ensemble_precision_vs_recall.png'}")
    plt.close()

    # Plot 2: Bar chart comparison
    fig, axes = plt.subplots(2, 1, figsize=(14, 10))

    # Sort by F1
    sorted_results = sorted(results.items(), key=lambda x: x[1]['f1'], reverse=True)
    sorted_names = [name[:30] for name, _ in sorted_results]  # Truncate names
    sorted_precision = [res['precision'] * 100 for _, res in sorted_results]
    sorted_recall = [res['recall'] * 100 for _, res in sorted_results]
    sorted_f1 = [res['f1'] * 100 for _, res in sorted_results]

    x = np.arange(len(sorted_names))
    width = 0.25

    # Precision and Recall
    axes[0].bar(x - width, sorted_precision, width, label='Precision', color='#3498db', alpha=0.8)
    axes[0].bar(x, sorted_recall, width, label='Recall', color='#e74c3c', alpha=0.8)
    axes[0].bar(x + width, sorted_f1, width, label='F1 Score', color='#2ecc71', alpha=0.8)

    axes[0].axhline(y=95, color='green', linestyle='--', linewidth=2, alpha=0.5, label='Goal: P≥95%')
    axes[0].axhline(y=80, color='blue', linestyle='--', linewidth=2, alpha=0.5, label='Goal: R≥80%')

    axes[0].set_ylabel('Percentage (%)', fontweight='bold', fontsize=12)
    axes[0].set_title('Ensemble Strategies Performance Comparison', fontweight='bold', fontsize=14)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(sorted_names, rotation=45, ha='right', fontsize=9)
    axes[0].legend(loc='upper right', fontsize=10)
    axes[0].grid(axis='y', alpha=0.3)
    axes[0].set_ylim(0, 100)

    # FDR
    sorted_fdr = [res['fdr'] * 100 for _, res in sorted_results]
    axes[1].bar(x, sorted_fdr, width=0.6, color='#e67e22', alpha=0.8)
    axes[1].axhline(y=5, color='red', linestyle='--', linewidth=2, alpha=0.5, label='Goal: FDR≤5%')

    axes[1].set_ylabel('FDR (%)', fontweight='bold', fontsize=12)
    axes[1].set_title('False Discovery Rate (FDR)', fontweight='bold', fontsize=14)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(sorted_names, rotation=45, ha='right', fontsize=9)
    axes[1].legend(loc='upper right', fontsize=10)
    axes[1].grid(axis='y', alpha=0.3)
    axes[1].set_ylim(0, max(sorted_fdr) * 1.1)

    plt.tight_layout()
    plt.savefig(viz_dir / 'ensemble_comparison_bars.png', dpi=300, bbox_inches='tight')
    print(f"  + Saved: {viz_dir / 'ensemble_comparison_bars.png'}")
    plt.close()

    # Save detailed report
    report_path = "ENSEMBLE_ANALYSIS_REPORT.md"
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("# Ensemble Analysis: VLM + Option 1-4-5\n\n")
        f.write(f"**Goal**: Precision ≥ 95% (FDR ≤ 5%), Recall ≥ 80%\n\n")
        f.write("---\n\n")

        f.write("## Strategy Results (Sorted by F1)\n\n")
        f.write("| Strategy | Precision | Recall | F1 | FDR | TP | FP | FN | Meets Goal? |\n")
        f.write("|----------|-----------|--------|----|----|----|----|----|--------------|\n")

        for name, res in sorted_results:
            meets = "✓ YES" if res['precision'] >= 0.95 and res['recall'] >= 0.80 else "✗ No"
            f.write(f"| {name} | {res['precision']*100:.1f}% | {res['recall']*100:.1f}% | "
                   f"{res['f1']*100:.1f}% | {res['fdr']*100:.1f}% | {res['tp']} | {res['fp']} | "
                   f"{res['fn']} | {meets} |\n")

        f.write("\n---\n\n")
        f.write("## Recommendations\n\n")

        if goal_met:
            f.write(f"### ✓ SUCCESS: {len(goal_met)} strategies meet the goal!\n\n")
            for name, res in goal_met:
                f.write(f"**{name}**\n")
                f.write(f"- Precision: {res['precision']*100:.1f}%\n")
                f.write(f"- Recall: {res['recall']*100:.1f}%\n")
                f.write(f"- F1: {res['f1']*100:.1f}%\n\n")
        else:
            f.write("### No strategies currently meet the goal (P≥95%, R≥80%)\n\n")
            f.write("#### Next Steps:\n\n")
            f.write("1. **Improve VLM prompting**: Use better instructions, few-shot examples\n")
            f.write("2. **Tune SIFT thresholds**: Adjust Option 1-4-5 for better recall\n")
            f.write("3. **Add more features**: Include histogram comparison, perceptual hash\n")
            f.write("4. **Human-in-the-loop**: Manual review for borderline cases\n")
            f.write("5. **Better ground truth**: Verify current labels are correct\n\n")

            # Show closest strategies
            f.write("#### Closest Strategies:\n\n")
            close = [(name, res) for name, res in results.items()
                    if res['precision'] >= 0.85 or res['recall'] >= 0.70]
            close.sort(key=lambda x: x[1]['f1'], reverse=True)

            for name, res in close[:5]:
                gap_p = max(0, 95 - res['precision']*100)
                gap_r = max(0, 80 - res['recall']*100)
                f.write(f"**{name}**\n")
                f.write(f"- Precision: {res['precision']*100:.1f}% (gap: {gap_p:.1f}%)\n")
                f.write(f"- Recall: {res['recall']*100:.1f}% (gap: {gap_r:.1f}%)\n")
                f.write(f"- F1: {res['f1']*100:.1f}%\n\n")

    print(f"  + Saved: {report_path}")

    print("\n" + "=" * 80)
    print("COMPLETE!")
    print("=" * 80)


if __name__ == "__main__":
    main()
