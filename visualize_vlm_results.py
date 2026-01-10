"""
Visualize VLM duplicate detection results with confusion matrices.
"""

import json
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import seaborn as sns

def load_results(json_path: str) -> dict:
    """Load results from JSON file."""
    with open(json_path, 'r') as f:
        return json.load(f)

def create_confusion_matrix(metrics: dict) -> np.ndarray:
    """
    Create confusion matrix from metrics.
    
    Note: We only have TP, FP, FN. We don't have TN directly, but we can
    calculate it from total pairs - (TP + FP + FN).
    However, for this visualization, we'll focus on the duplicates detection.
    
    Confusion matrix format:
                    Predicted
                 Duplicate  Not Duplicate
    Actual
    Duplicate      TP         FN
    Not Duplicate  FP         TN
    """
    tp = metrics['true_positives']
    fp = metrics['false_positives']
    fn = metrics['false_negatives']
    
    # Calculate TN: total non-duplicate pairs that were correctly identified as non-duplicates
    # This is approximate since we don't track all non-duplicate pairs explicitly
    # We'll use a simplified view focusing on the duplicate detection
    
    # For visualization, we'll show:
    # - TP: correctly identified duplicates
    # - FP: incorrectly identified as duplicates
    # - FN: missed duplicates
    # - TN: we'll estimate or show as "other pairs"
    
    # Since we're comparing adjacent pairs, TN would be all non-duplicate pairs
    # that were correctly identified as non-duplicates. We'll calculate it
    # from the total pairs analyzed.
    
    # For now, let's create a 2x2 matrix with what we have
    # We'll need to get total pairs from the results
    return np.array([[tp, fn], [fp, 0]])  # We'll update TN later

def plot_confusion_matrix(results: dict, test_name: str, ax):
    """Plot confusion matrix for a test."""
    metrics = results['metrics']
    total_pairs = results['total_pairs']
    ground_truth_drops = results['ground_truth_drops']
    
    tp = metrics['true_positives']
    fp = metrics['false_positives']
    fn = metrics['false_negatives']
    
    # Calculate TN: total pairs - (TP + FP + FN)
    # But we need to account for actual duplicates vs non-duplicates
    # TN = correctly identified non-duplicates
    # Since we have total_pairs and ground_truth_drops, we can estimate:
    # Total non-duplicate pairs = total_pairs - ground_truth_drops
    # TN = (total_pairs - ground_truth_drops) - FP
    tn = (total_pairs - ground_truth_drops) - fp
    
    # Create confusion matrix
    cm = np.array([[tp, fn], [fp, tn]])
    
    # Create heatmap
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=['Duplicate', 'Not Duplicate'],
                yticklabels=['Duplicate', 'Not Duplicate'],
                cbar_kws={'label': 'Count'})
    
    ax.set_title(f'{test_name}\n'
                f'Precision: {metrics["precision"]:.3f} | '
                f'Recall: {metrics["recall"]:.3f} | '
                f'F1: {metrics["f1_score"]:.3f}',
                fontsize=12, fontweight='bold')
    ax.set_xlabel('Predicted', fontsize=10)
    ax.set_ylabel('Actual', fontsize=10)
    
    # Add text annotations for metrics
    info_text = f'TP: {tp} | FP: {fp} | FN: {fn} | TN: {tn}'
    ax.text(0.5, -0.15, info_text, ha='center', transform=ax.transAxes,
            fontsize=9, bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

def plot_detailed_breakdown(results: dict, test_name: str, ax):
    """Plot detailed breakdown of TP, FP, FN images."""
    metrics = results['metrics']
    
    categories = ['True Positives', 'False Positives', 'False Negatives']
    counts = [
        metrics['true_positives'],
        metrics['false_positives'],
        metrics['false_negatives']
    ]
    colors = ['green', 'red', 'orange']
    
    bars = ax.bar(categories, counts, color=colors, alpha=0.7, edgecolor='black')
    
    # Add value labels on bars
    for bar, count in zip(bars, counts):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{count}',
                ha='center', va='bottom', fontweight='bold')
    
    ax.set_title(f'{test_name} - Detection Breakdown', fontsize=12, fontweight='bold')
    ax.set_ylabel('Count', fontsize=10)
    ax.set_ylim(0, max(counts) * 1.2 if max(counts) > 0 else 5)
    ax.grid(axis='y', alpha=0.3)

def plot_image_lists(results: dict, test_name: str, ax):
    """Plot lists of TP, FP, FN images."""
    metrics = results['metrics']
    
    tp_images = metrics.get('tp_images', [])
    fp_images = metrics.get('fp_images', [])
    fn_images = metrics.get('fn_images', [])
    
    # Create text representation
    text_lines = []
    text_lines.append(f"{test_name} - Image Details\n")
    text_lines.append("=" * 50)
    
    if tp_images:
        text_lines.append(f"\n✓ True Positives ({len(tp_images)}):")
        for img in tp_images:
            text_lines.append(f"  • {img}")
    
    if fp_images:
        text_lines.append(f"\n✗ False Positives ({len(fp_images)}):")
        for img in fp_images:
            text_lines.append(f"  • {img}")
    
    if fn_images:
        text_lines.append(f"\n✗ False Negatives ({len(fn_images)}):")
        for img in fn_images:
            text_lines.append(f"  • {img}")
    
    if not tp_images and not fp_images and not fn_images:
        text_lines.append("\nNo detections")
    
    ax.text(0.05, 0.95, '\n'.join(text_lines), transform=ax.transAxes,
            fontsize=9, verticalalignment='top', family='monospace',
            bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.8))
    ax.axis('off')

def main():
    """Create visualizations for test_1 and test_2 results."""
    # Load results
    test1_results = load_results('vlm_openai_test1_results.json')
    test2_results = load_results('vlm_openai_test_2_results.json')
    
    # Create figure with subplots
    fig = plt.figure(figsize=(16, 12))
    gs = fig.add_gridspec(3, 2, hspace=0.3, wspace=0.3)
    
    # Confusion matrices
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    
    # Breakdown charts
    ax3 = fig.add_subplot(gs[1, 0])
    ax4 = fig.add_subplot(gs[1, 1])
    
    # Image lists
    ax5 = fig.add_subplot(gs[2, 0])
    ax6 = fig.add_subplot(gs[2, 1])
    
    # Plot confusion matrices
    plot_confusion_matrix(test1_results, 'Test 1', ax1)
    plot_confusion_matrix(test2_results, 'Test 2', ax2)
    
    # Plot breakdowns
    plot_detailed_breakdown(test1_results, 'Test 1', ax3)
    plot_detailed_breakdown(test2_results, 'Test 2', ax4)
    
    # Plot image lists
    plot_image_lists(test1_results, 'Test 1', ax5)
    plot_image_lists(test2_results, 'Test 2', ax6)
    
    # Overall title
    fig.suptitle('VLM Duplicate Detection Results - OpenAI GPT-4 Vision', 
                 fontsize=16, fontweight='bold', y=0.98)
    
    # Save figure
    output_path = 'vlm_results_visualization.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Visualization saved to: {output_path}")
    
    # Also create a summary comparison
    create_summary_comparison(test1_results, test2_results)
    
    plt.show()

def create_summary_comparison(test1_results: dict, test2_results: dict):
    """Create a summary comparison chart."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    tests = ['Test 1', 'Test 2']
    results = [test1_results, test2_results]
    
    # Metrics comparison
    metrics_data = {
        'Precision': [r['metrics']['precision'] for r in results],
        'Recall': [r['metrics']['recall'] for r in results],
        'F1 Score': [r['metrics']['f1_score'] for r in results]
    }
    
    x = np.arange(len(tests))
    width = 0.25
    multiplier = 0
    
    for metric, values in metrics_data.items():
        offset = width * multiplier
        bars = axes[0].bar(x + offset, values, width, label=metric, alpha=0.8)
        axes[0].bar_label(bars, fmt='%.3f', padding=3)
        multiplier += 1
    
    axes[0].set_ylabel('Score', fontsize=11)
    axes[0].set_title('Metrics Comparison', fontsize=12, fontweight='bold')
    axes[0].set_xticks(x + width, tests)
    axes[0].set_ylim(0, 1.1)
    axes[0].legend(loc='upper left')
    axes[0].grid(axis='y', alpha=0.3)
    
    # Confusion matrix elements comparison
    confusion_data = {
        'TP': [r['metrics']['true_positives'] for r in results],
        'FP': [r['metrics']['false_positives'] for r in results],
        'FN': [r['metrics']['false_negatives'] for r in results]
    }
    
    x = np.arange(len(tests))
    width = 0.25
    multiplier = 0
    
    colors = {'TP': 'green', 'FP': 'red', 'FN': 'orange'}
    for metric, values in confusion_data.items():
        offset = width * multiplier
        bars = axes[1].bar(x + offset, values, width, label=metric, 
                          color=colors[metric], alpha=0.7, edgecolor='black')
        axes[1].bar_label(bars, padding=3)
        multiplier += 1
    
    axes[1].set_ylabel('Count', fontsize=11)
    axes[1].set_title('Confusion Matrix Elements', fontsize=12, fontweight='bold')
    axes[1].set_xticks(x + width, tests)
    axes[1].legend(loc='upper left')
    axes[1].grid(axis='y', alpha=0.3)
    
    fig.suptitle('VLM Results Summary Comparison', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    output_path = 'vlm_results_summary.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Summary comparison saved to: {output_path}")
    
    plt.show()

if __name__ == "__main__":
    main()
