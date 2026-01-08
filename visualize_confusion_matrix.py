#!/usr/bin/env python3
"""
Visualize confusion matrices for test_reports_option1-4-5 results
Generates heatmaps, bar charts, and summary visualizations
"""

from pathlib import Path
import re
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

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

    comparisons = []
    for line in lines:
        if '|' in line and ('[X] DROP' in line or '[OK] KEEP' in line):
            parts = [p.strip() for p in line.split('|')]
            if len(parts) >= 9:
                img_a = parts[2].strip() if len(parts) > 2 else ""
                img_b = parts[3].strip() if len(parts) > 3 else ""
                decision = parts[8].strip() if len(parts) > 8 else ""

                img_a = Path(img_a).stem if img_a else ""
                img_b = Path(img_b).stem if img_b else ""

                if img_a and img_b and img_a != "Image A (Ref)" and img_b != "Image B":
                    comparisons.append((img_a, img_b, decision))

    return comparisons

def normalize_name(name: str) -> str:
    """Normalize image name for comparison"""
    name = name.replace(".jpg", "")
    if "95-chilton-dr" in name:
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
    img_a = normalize_name(img_a)
    img_b = normalize_name(img_b)
    is_gt_duplicate = (img_a, img_b) in ground_truth_pairs
    is_dropped = "[X] DROP" in decision

    if is_gt_duplicate and is_dropped:
        return "TP"
    elif is_gt_duplicate and not is_dropped:
        return "FN"
    elif not is_gt_duplicate and is_dropped:
        return "FP"
    else:
        return "TN"

def analyze_test(test_name: str):
    """Analyze a single test and return confusion matrix"""
    report_path = Path(f"test_reports_option1-4-5/{test_name}_sift.md")
    if not report_path.exists():
        return None

    all_comparisons = parse_all_comparisons(report_path)
    ground_truth_pairs = GROUND_TRUTH[test_name]

    tp_count = fp_count = tn_count = fn_count = 0

    for img_a, img_b, decision in all_comparisons:
        category = classify_comparison(img_a, img_b, decision, ground_truth_pairs)
        if category == "TP":
            tp_count += 1
        elif category == "FP":
            fp_count += 1
        elif category == "TN":
            tn_count += 1
        elif category == "FN":
            fn_count += 1

    return {
        "test_name": test_name,
        "tp": tp_count,
        "fp": fp_count,
        "tn": tn_count,
        "fn": fn_count,
    }

def calculate_metrics(tp: int, fp: int, tn: int, fn: int) -> dict:
    """Calculate all metrics from confusion matrix"""
    metrics = {}
    metrics['precision'] = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    metrics['recall'] = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    metrics['specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    metrics['accuracy'] = (tp + tn) / (tp + fp + tn + fn) if (tp + fp + tn + fn) > 0 else 0.0
    metrics['f1'] = 2 * (metrics['precision'] * metrics['recall']) / (metrics['precision'] + metrics['recall']) if (metrics['precision'] + metrics['recall']) > 0 else 0.0
    return metrics

def plot_confusion_matrix(tp, fp, tn, fn, title, ax):
    """Plot a single confusion matrix heatmap"""
    cm = np.array([[tp, fn], [fp, tn]])

    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Predicted\nDuplicate', 'Predicted\nUnique'],
                yticklabels=['Actual\nDuplicate', 'Actual\nUnique'],
                cbar=False, ax=ax, square=True,
                annot_kws={'size': 14, 'weight': 'bold'})

    ax.set_title(title, fontsize=12, weight='bold', pad=10)

    # Add labels in cells
    ax.text(0.5, 0.25, f'TP: {tp}', ha='center', va='bottom',
            transform=ax.transAxes, fontsize=10, color='darkgreen', weight='bold')
    ax.text(1.5, 0.25, f'FN: {fn}', ha='center', va='bottom',
            transform=ax.transAxes, fontsize=10, color='darkred', weight='bold')
    ax.text(0.5, 1.25, f'FP: {fp}', ha='center', va='bottom',
            transform=ax.transAxes, fontsize=10, color='darkorange', weight='bold')
    ax.text(1.5, 1.25, f'TN: {tn}', ha='center', va='bottom',
            transform=ax.transAxes, fontsize=10, color='darkgreen', weight='bold')

def create_individual_matrices():
    """Create individual confusion matrix plots for each test"""
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle('Confusion Matrices by Test', fontsize=16, weight='bold', y=0.98)

    test_names = ["test_1", "test_2", "test_3", "test_4", "test_5"]
    all_results = []

    for idx, test_name in enumerate(test_names):
        result = analyze_test(test_name)
        if result:
            all_results.append(result)
            row = idx // 3
            col = idx % 3
            ax = axes[row, col]

            plot_confusion_matrix(
                result['tp'], result['fp'], result['tn'], result['fn'],
                f"{test_name.upper()}\n(GT Dups: {result['tp'] + result['fn']})",
                ax
            )

    # Calculate and plot overall in the last subplot
    total_tp = sum(r['tp'] for r in all_results)
    total_fp = sum(r['fp'] for r in all_results)
    total_tn = sum(r['tn'] for r in all_results)
    total_fn = sum(r['fn'] for r in all_results)

    ax = axes[1, 2]
    plot_confusion_matrix(
        total_tp, total_fp, total_tn, total_fn,
        f"OVERALL\n(All Tests Combined)",
        ax
    )

    plt.tight_layout()
    plt.savefig('confusion_matrices_individual.png', dpi=300, bbox_inches='tight')
    print("Saved: confusion_matrices_individual.png")

    return all_results

def create_metrics_comparison(all_results):
    """Create bar chart comparing metrics across tests"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Performance Metrics Comparison Across Tests', fontsize=16, weight='bold')

    test_names = [r['test_name'].replace('test_', 'Test ') for r in all_results]
    test_names.append('Overall')

    # Calculate metrics for each test
    metrics_data = {
        'precision': [],
        'recall': [],
        'specificity': [],
        'accuracy': []
    }

    for result in all_results:
        metrics = calculate_metrics(result['tp'], result['fp'], result['tn'], result['fn'])
        metrics_data['precision'].append(metrics['precision'] * 100)
        metrics_data['recall'].append(metrics['recall'] * 100)
        metrics_data['specificity'].append(metrics['specificity'] * 100)
        metrics_data['accuracy'].append(metrics['accuracy'] * 100)

    # Add overall
    total_tp = sum(r['tp'] for r in all_results)
    total_fp = sum(r['fp'] for r in all_results)
    total_tn = sum(r['tn'] for r in all_results)
    total_fn = sum(r['fn'] for r in all_results)
    overall_metrics = calculate_metrics(total_tp, total_fp, total_tn, total_fn)

    metrics_data['precision'].append(overall_metrics['precision'] * 100)
    metrics_data['recall'].append(overall_metrics['recall'] * 100)
    metrics_data['specificity'].append(overall_metrics['specificity'] * 100)
    metrics_data['accuracy'].append(overall_metrics['accuracy'] * 100)

    # Plot each metric
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']

    metrics_info = [
        ('precision', 'Precision (%)', 0, 0),
        ('recall', 'Recall (%)', 0, 1),
        ('specificity', 'Specificity (%)', 1, 0),
        ('accuracy', 'Accuracy (%)', 1, 1)
    ]

    for metric, title, row, col in metrics_info:
        ax = axes[row, col]
        bars = ax.bar(range(len(test_names)), metrics_data[metric], color=colors)

        # Highlight overall bar
        bars[-1].set_color('#e74c3c')
        bars[-1].set_alpha(0.8)

        ax.set_ylabel('Percentage (%)', fontsize=11)
        ax.set_title(title, fontsize=12, weight='bold')
        ax.set_xticks(range(len(test_names)))
        ax.set_xticklabels(test_names, rotation=45, ha='right')
        ax.set_ylim(0, 105)
        ax.grid(axis='y', alpha=0.3, linestyle='--')

        # Add value labels on bars
        for i, (bar, val) in enumerate(zip(bars, metrics_data[metric])):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
                   f'{val:.1f}%', ha='center', va='bottom', fontsize=9, weight='bold')

    plt.tight_layout()
    plt.savefig('confusion_matrices_metrics_comparison.png', dpi=300, bbox_inches='tight')
    print("Saved: confusion_matrices_metrics_comparison.png")

def create_summary_dashboard(all_results):
    """Create a comprehensive summary dashboard"""
    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)

    fig.suptitle('Confusion Matrix Analysis Dashboard - Option 1-4-5',
                 fontsize=18, weight='bold', y=0.98)

    # Calculate overall metrics
    total_tp = sum(r['tp'] for r in all_results)
    total_fp = sum(r['fp'] for r in all_results)
    total_tn = sum(r['tn'] for r in all_results)
    total_fn = sum(r['fn'] for r in all_results)
    overall_metrics = calculate_metrics(total_tp, total_fp, total_tn, total_fn)

    # 1. Overall Confusion Matrix (large, top left)
    ax1 = fig.add_subplot(gs[0:2, 0])
    cm = np.array([[total_tp, total_fn], [total_fp, total_tn]])
    sns.heatmap(cm, annot=True, fmt='d', cmap='RdYlGn',
                xticklabels=['Predicted\nDuplicate', 'Predicted\nUnique'],
                yticklabels=['Actual\nDuplicate', 'Actual\nUnique'],
                cbar=False, ax=ax1, square=True,
                annot_kws={'size': 20, 'weight': 'bold'},
                vmin=0, vmax=max(total_tn, 50))
    ax1.set_title('Overall Confusion Matrix\n(All Tests Combined)',
                  fontsize=14, weight='bold', pad=15)

    # 2. Overall Metrics Summary (top middle)
    ax2 = fig.add_subplot(gs[0, 1:])
    ax2.axis('off')

    metrics_text = f"""
    OVERALL PERFORMANCE METRICS

    Accuracy:        {overall_metrics['accuracy']*100:.1f}%    ({total_tp + total_tn}/{total_tp + total_fp + total_tn + total_fn})
    Precision:       {overall_metrics['precision']*100:.1f}%    ({total_tp}/{total_tp + total_fp})
    Recall:          {overall_metrics['recall']*100:.1f}%    ({total_tp}/{total_tp + total_fn})
    Specificity:     {overall_metrics['specificity']*100:.1f}%    ({total_tn}/{total_tn + total_fp})
    F1-Score:        {overall_metrics['f1']*100:.1f}%

    Total Comparisons:        {total_tp + total_fp + total_tn + total_fn}
    Ground Truth Duplicates:  {total_tp + total_fn}
    """

    ax2.text(0.05, 0.95, metrics_text, transform=ax2.transAxes,
             fontsize=12, verticalalignment='top', family='monospace',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))

    # 3. Results breakdown (middle)
    ax3 = fig.add_subplot(gs[1, 1:])
    categories = ['TP\n(Correct\nDrops)', 'FP\n(Wrong\nDrops)',
                  'TN\n(Correct\nKeeps)', 'FN\n(Missed\nDups)']
    values = [total_tp, total_fp, total_tn, total_fn]
    colors_bars = ['#2ecc71', '#e74c3c', '#3498db', '#f39c12']

    bars = ax3.bar(categories, values, color=colors_bars, alpha=0.7, edgecolor='black', linewidth=2)
    ax3.set_ylabel('Count', fontsize=12, weight='bold')
    ax3.set_title('Results Breakdown', fontsize=13, weight='bold')
    ax3.grid(axis='y', alpha=0.3, linestyle='--')

    for bar, val in zip(bars, values):
        ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 3,
                str(val), ha='center', va='bottom', fontsize=14, weight='bold')

    # 4. Per-test F1 scores
    ax4 = fig.add_subplot(gs[2, :])
    test_names = [r['test_name'].replace('test_', 'Test ') for r in all_results]
    f1_scores = []

    for result in all_results:
        metrics = calculate_metrics(result['tp'], result['fp'], result['tn'], result['fn'])
        f1_scores.append(metrics['f1'] * 100)

    bars = ax4.barh(test_names, f1_scores, color='#9b59b6', alpha=0.7, edgecolor='black')
    ax4.set_xlabel('F1-Score (%)', fontsize=12, weight='bold')
    ax4.set_title('F1-Score by Test', fontsize=13, weight='bold')
    ax4.set_xlim(0, 100)
    ax4.grid(axis='x', alpha=0.3, linestyle='--')

    for bar, val in zip(bars, f1_scores):
        ax4.text(bar.get_width() + 2, bar.get_y() + bar.get_height()/2,
                f'{val:.1f}%', va='center', fontsize=11, weight='bold')

    plt.savefig('confusion_matrices_dashboard.png', dpi=300, bbox_inches='tight')
    print("Saved: confusion_matrices_dashboard.png")

def main():
    print("Generating confusion matrix visualizations...")
    print("=" * 60)

    # Create visualizations
    all_results = create_individual_matrices()
    create_metrics_comparison(all_results)
    create_summary_dashboard(all_results)

    print("=" * 60)
    print("All visualizations generated successfully!")
    print("\nGenerated files:")
    print("  1. confusion_matrices_individual.png - Individual matrices for each test")
    print("  2. confusion_matrices_metrics_comparison.png - Metrics comparison across tests")
    print("  3. confusion_matrices_dashboard.png - Comprehensive summary dashboard")

if __name__ == "__main__":
    main()
