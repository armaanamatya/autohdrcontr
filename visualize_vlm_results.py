"""
Visualize VLM duplicate detection results with confusion matrices.
Updated to handle all 5 test folders.
"""

import json
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import seaborn as sns

# Output directory for results (same as run_vlm_openai_test1.py)
OUTPUT_DIR = Path("openairesults")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def load_results(json_path: str) -> dict:
    """Load results from JSON file."""
    with open(json_path, 'r') as f:
        return json.load(f)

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

def create_test_visualization(test_num: int, results: dict):
    """Create visualization for a single test (similar to Figure_1.png format)."""
    test_name = f'Test {test_num}'
    
    # Create figure with subplots
    fig = plt.figure(figsize=(16, 12))
    gs = fig.add_gridspec(3, 1, hspace=0.3, wspace=0.3)
    
    # Confusion matrix
    ax1 = fig.add_subplot(gs[0, 0])
    
    # Breakdown chart
    ax2 = fig.add_subplot(gs[1, 0])
    
    # Image lists
    ax3 = fig.add_subplot(gs[2, 0])
    
    # Plot confusion matrix
    plot_confusion_matrix(results, test_name, ax1)
    
    # Plot breakdown
    plot_detailed_breakdown(results, test_name, ax2)
    
    # Plot image lists
    plot_image_lists(results, test_name, ax3)
    
    # Overall title
    fig.suptitle(f'VLM Duplicate Detection Results - Improved Prompts - OpenAI GPT-4 Vision - {test_name}', 
                 fontsize=16, fontweight='bold', y=0.98)
    
    # Save figure
    output_path = OUTPUT_DIR / f'vlm_results_test_{test_num}_improvedprompt.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Visualization saved to: {output_path}")
    
    plt.close()

def create_all_tests_comparison(all_results: list):
    """Create comparison visualization for all 5 tests (similar to Figure_2.png format)."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    tests = [f'Test {i}' for i in range(1, 6)]
    
    # Metrics comparison
    metrics_data = {
        'Precision': [r['metrics']['precision'] for r in all_results],
        'Recall': [r['metrics']['recall'] for r in all_results],
        'F1 Score': [r['metrics']['f1_score'] for r in all_results]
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
        'TP': [r['metrics']['true_positives'] for r in all_results],
        'FP': [r['metrics']['false_positives'] for r in all_results],
        'FN': [r['metrics']['false_negatives'] for r in all_results]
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
    
    fig.suptitle('VLM Results Summary Comparison - OpenAI GPT-4o - All Tests', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    output_path = OUTPUT_DIR / 'vlm_results_all_tests_summary_improvedprompt.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Summary comparison saved to: {output_path}")
    
    plt.close()

def create_combined_visualization(all_results: list):
    """Create a combined visualization showing all 5 tests side by side."""
    fig = plt.figure(figsize=(20, 15))
    gs = fig.add_gridspec(3, 5, hspace=0.3, wspace=0.3)
    
    for i, (test_num, results) in enumerate(zip(range(1, 6), all_results)):
        test_name = f'Test {test_num}'
        
        # Confusion matrices (row 0)
        ax1 = fig.add_subplot(gs[0, i])
        plot_confusion_matrix(results, test_name, ax1)
        
        # Breakdown charts (row 1)
        ax2 = fig.add_subplot(gs[1, i])
        plot_detailed_breakdown(results, test_name, ax2)
        
        # Image lists (row 2)
        ax3 = fig.add_subplot(gs[2, i])
        plot_image_lists(results, test_name, ax3)
    
    # Overall title
    fig.suptitle('VLM Duplicate Detection Results - Improved Prompts - OpenAI GPT-4 Vision - All Tests', 
                 fontsize=18, fontweight='bold', y=0.98)
    
    # Save figure
    output_path = OUTPUT_DIR / 'vlm_results_all_tests_combined_improvedprompt.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Combined visualization saved to: {output_path}")
    
    plt.close()

def main():
    """Create visualizations for all test results."""
    # Load all results from openairesults/ directory
    all_results = []
    # Try both naming conventions for each test, with improvedprompt suffix
    test_files = [
        ['vlm_openai_test1_improvedprompt_results.json', 'vlm_openai_test_1_improvedprompt_results.json'],  # test_1
        ['vlm_openai_test_2_improvedprompt_results.json', 'vlm_openai_test2_improvedprompt_results.json'],   # test_2
        ['vlm_openai_test_3_improvedprompt_results.json', 'vlm_openai_test3_improvedprompt_results.json'],   # test_3
        ['vlm_openai_test_4_improvedprompt_results.json', 'vlm_openai_test4_improvedprompt_results.json'], # test_4
        ['vlm_openai_test_5_improvedprompt_results.json', 'vlm_openai_test5_improvedprompt_results.json'],    # test_5
    ]
    
    for file_options in test_files:
        loaded = False
        for result_file in file_options:
            # Try loading from OUTPUT_DIR first, then from current directory (for backwards compatibility)
            for base_path in [OUTPUT_DIR, Path(".")]:
                try:
                    full_path = base_path / result_file
                    results = load_results(str(full_path))
                    all_results.append(results)
                    print(f"Loaded {full_path}")
                    loaded = True
                    break
                except FileNotFoundError:
                    continue
            if loaded:
                break
        
        if not loaded:
            print(f"Warning: Could not find result file for test (tried: {', '.join(file_options)}), skipping...")
    
    if not all_results:
        print("No results files found!")
        return
    
    # Create individual visualizations for tests 3, 4, and 5
    for test_num in [3, 4, 5]:
        if len(all_results) >= test_num:
            create_test_visualization(test_num, all_results[test_num - 1])
    
    # Create summary comparison for all tests
    create_all_tests_comparison(all_results)
    
    # Create combined visualization
    create_combined_visualization(all_results)
    
    # Print summary statistics
    print("\n" + "="*60)
    print("SUMMARY STATISTICS - All Tests")
    print("="*60)
    for i, results in enumerate(all_results, 1):
        metrics = results['metrics']
        print(f"\nTest {i}:")
        print(f"  Precision: {metrics['precision']:.3f}")
        print(f"  Recall: {metrics['recall']:.3f}")
        print(f"  F1 Score: {metrics['f1_score']:.3f}")
        print(f"  TP: {metrics['true_positives']}, FP: {metrics['false_positives']}, FN: {metrics['false_negatives']}")
    
    # Calculate overall averages
    avg_precision = np.mean([r['metrics']['precision'] for r in all_results])
    avg_recall = np.mean([r['metrics']['recall'] for r in all_results])
    avg_f1 = np.mean([r['metrics']['f1_score'] for r in all_results])
    total_tp = sum([r['metrics']['true_positives'] for r in all_results])
    total_fp = sum([r['metrics']['false_positives'] for r in all_results])
    total_fn = sum([r['metrics']['false_negatives'] for r in all_results])
    
    print(f"\nOverall Averages:")
    print(f"  Precision: {avg_precision:.3f}")
    print(f"  Recall: {avg_recall:.3f}")
    print(f"  F1 Score: {avg_f1:.3f}")
    print(f"  Total TP: {total_tp}, Total FP: {total_fp}, Total FN: {total_fn}")

if __name__ == "__main__":
    main()
