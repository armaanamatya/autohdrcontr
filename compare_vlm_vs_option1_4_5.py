"""
Compare VLM (GPT-4 Vision) results against Option 1-4-5 SIFT results.

This script:
1. Loads VLM results from JSON files (test_1 to test_5)
2. Loads Option 1-4-5 results from markdown reports
3. Compares both against ground truth
4. Generates comprehensive metrics and visualizations
5. Shows detailed VLM reasoning
6. Calculates total API costs
"""

import json
import re
from pathlib import Path
from typing import Dict, List, Tuple
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

# Ground truth: images that should be dropped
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


def calculate_metrics(detected_drops: List[str], ground_truth_drops: List[str]) -> Dict:
    """Calculate precision, recall, F1 and confusion matrix."""
    detected_set = set(detected_drops)
    gt_set = set(ground_truth_drops)

    # Calculate confusion matrix
    true_positives = detected_set & gt_set
    false_positives = detected_set - gt_set
    false_negatives = gt_set - detected_set

    tp = len(true_positives)
    fp = len(false_positives)
    fn = len(false_negatives)

    # Calculate metrics
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1_score": f1_score,
        "tp_images": sorted(list(true_positives)),
        "fp_images": sorted(list(false_positives)),
        "fn_images": sorted(list(false_negatives))
    }


def load_vlm_results(test_name: str) -> Tuple[List[str], Dict]:
    """Load VLM results from JSON file."""
    # Handle different naming conventions
    # test_1 -> both "vlm_openai_test1_results.json" and "vlm_openai_test_1_results.json"
    # test_2 -> "vlm_openai_test_2_results.json"
    json_files = [
        f"vlm_openai_{test_name}_results.json",  # e.g., vlm_openai_test_1_results.json
        f"vlm_openai_{test_name.replace('_', '')}_results.json",  # e.g., vlm_openai_test1_results.json
    ]

    for json_file in json_files:
        json_path = Path(json_file)
        if json_path.exists():
            with open(json_path, 'r', encoding='utf-8') as f:
                data = json.load(f)

            # Extract dropped images
            dropped = [item['image'] for item in data.get('images_to_drop', [])]
            return dropped, data

    raise FileNotFoundError(f"Could not find VLM results for {test_name}. Tried: {json_files}")


def load_option1_4_5_results(test_name: str) -> List[str]:
    """Load Option 1-4-5 results from markdown report."""
    md_path = Path(f"test_reports_option1-4-5/{test_name}_sift.md")

    if not md_path.exists():
        raise FileNotFoundError(f"Could not find Option 1-4-5 report: {md_path}")

    with open(md_path, 'r', encoding='utf-8') as f:
        content = f.read()

    # Extract dropped images from markdown
    dropped = []

    # Look for "High SIFT (>400) - Same Angle Pairs" section with DROPPED images
    # Format: "- **image1 ↔ image2**: SIFT=XXX, Score=X.XXX, DROPPED"
    dropped_pattern = r'-\s+\*\*([^\s]+)\s+[↔←→]\s+([^\s]+)\*\*:.*?DROPPED'
    matches = re.findall(dropped_pattern, content)

    for match in matches:
        # The first image in the pair is the one that got dropped
        img1 = match[0]
        # Add .jpg extension if not present
        if not img1.endswith('.jpg'):
            img1 += '.jpg'
        dropped.append(img1)

    # Also check the detailed comparisons table for [X] DROP decisions
    # Format: "| # | Image A (Ref) | Image B | ... | [X] DROP | ..."
    table_pattern = r'\|\s*\d+\s*\|\s*([^\|]+?)\s*\|\s*([^\|]+?)\s*\|[^|]*?\|\s*\[X\]\s*DROP'
    table_matches = re.findall(table_pattern, content)

    for match in table_matches:
        img1 = match[0].strip()
        # Add .jpg extension if not present
        if not img1.endswith('.jpg'):
            img1 += '.jpg'
        if img1 not in dropped:
            dropped.append(img1)

    return dropped


def extract_vlm_reasoning(vlm_data: Dict, test_name: str) -> List[Dict]:
    """Extract detailed VLM reasoning for all comparisons."""
    reasoning_details = []

    for result in vlm_data.get('all_results', []):
        img1 = result.get('image1', 'N/A')
        img2 = result.get('image2', 'N/A')
        is_dup = result.get('is_duplicate', False)
        confidence = result.get('confidence', 0)
        reasoning = result.get('reasoning', 'N/A')

        # Check ground truth
        gt_drops = GROUND_TRUTH_DROPS.get(test_name, [])
        should_drop = img1 in gt_drops

        reasoning_details.append({
            'test': test_name,
            'image1': img1,
            'image2': img2,
            'is_duplicate': is_dup,
            'confidence': confidence,
            'reasoning': reasoning,
            'should_drop_gt': should_drop,
            'correct': (is_dup == should_drop)
        })

    return reasoning_details


def calculate_vlm_cost(vlm_data: Dict, cost_per_comparison: float = 0.025) -> Dict:
    """Calculate VLM API costs."""
    total_pairs = vlm_data.get('total_pairs', 0)
    errors = len(vlm_data.get('errors', []))
    successful = total_pairs - errors

    total_cost = successful * cost_per_comparison

    return {
        'total_pairs': total_pairs,
        'successful': successful,
        'errors': errors,
        'cost_per_comparison': cost_per_comparison,
        'total_cost': total_cost
    }


def create_visualizations(all_results: Dict, output_dir: Path):
    """Create comprehensive comparison visualizations."""
    output_dir.mkdir(exist_ok=True)

    test_names = sorted(all_results.keys())

    # === Figure 1: Metrics Comparison ===
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('VLM vs Option 1-4-5: Metrics Comparison', fontsize=16, fontweight='bold')

    # Prepare data
    vlm_precision = [all_results[t]['vlm']['metrics']['precision'] * 100 for t in test_names]
    opt_precision = [all_results[t]['option1_4_5']['metrics']['precision'] * 100 for t in test_names]

    vlm_recall = [all_results[t]['vlm']['metrics']['recall'] * 100 for t in test_names]
    opt_recall = [all_results[t]['option1_4_5']['metrics']['recall'] * 100 for t in test_names]

    vlm_f1 = [all_results[t]['vlm']['metrics']['f1_score'] * 100 for t in test_names]
    opt_f1 = [all_results[t]['option1_4_5']['metrics']['f1_score'] * 100 for t in test_names]

    x = np.arange(len(test_names))
    width = 0.35

    # Precision
    axes[0, 0].bar(x - width/2, vlm_precision, width, label='VLM (GPT-4V)', color='#3498db', alpha=0.8)
    axes[0, 0].bar(x + width/2, opt_precision, width, label='Option 1-4-5 (SIFT)', color='#e74c3c', alpha=0.8)
    axes[0, 0].set_ylabel('Precision (%)', fontweight='bold')
    axes[0, 0].set_title('Precision Comparison', fontweight='bold')
    axes[0, 0].set_xticks(x)
    axes[0, 0].set_xticklabels(test_names)
    axes[0, 0].legend()
    axes[0, 0].grid(axis='y', alpha=0.3)
    axes[0, 0].set_ylim(0, 100)

    # Add value labels
    for i, (v1, v2) in enumerate(zip(vlm_precision, opt_precision)):
        axes[0, 0].text(i - width/2, v1 + 2, f'{v1:.1f}%', ha='center', va='bottom', fontsize=9)
        axes[0, 0].text(i + width/2, v2 + 2, f'{v2:.1f}%', ha='center', va='bottom', fontsize=9)

    # Recall
    axes[0, 1].bar(x - width/2, vlm_recall, width, label='VLM (GPT-4V)', color='#3498db', alpha=0.8)
    axes[0, 1].bar(x + width/2, opt_recall, width, label='Option 1-4-5 (SIFT)', color='#e74c3c', alpha=0.8)
    axes[0, 1].set_ylabel('Recall (%)', fontweight='bold')
    axes[0, 1].set_title('Recall Comparison', fontweight='bold')
    axes[0, 1].set_xticks(x)
    axes[0, 1].set_xticklabels(test_names)
    axes[0, 1].legend()
    axes[0, 1].grid(axis='y', alpha=0.3)
    axes[0, 1].set_ylim(0, 100)

    # Add value labels
    for i, (v1, v2) in enumerate(zip(vlm_recall, opt_recall)):
        axes[0, 1].text(i - width/2, v1 + 2, f'{v1:.1f}%', ha='center', va='bottom', fontsize=9)
        axes[0, 1].text(i + width/2, v2 + 2, f'{v2:.1f}%', ha='center', va='bottom', fontsize=9)

    # F1 Score
    axes[1, 0].bar(x - width/2, vlm_f1, width, label='VLM (GPT-4V)', color='#3498db', alpha=0.8)
    axes[1, 0].bar(x + width/2, opt_f1, width, label='Option 1-4-5 (SIFT)', color='#e74c3c', alpha=0.8)
    axes[1, 0].set_ylabel('F1 Score (%)', fontweight='bold')
    axes[1, 0].set_title('F1 Score Comparison', fontweight='bold')
    axes[1, 0].set_xticks(x)
    axes[1, 0].set_xticklabels(test_names)
    axes[1, 0].legend()
    axes[1, 0].grid(axis='y', alpha=0.3)
    axes[1, 0].set_ylim(0, 100)

    # Add value labels
    for i, (v1, v2) in enumerate(zip(vlm_f1, opt_f1)):
        axes[1, 0].text(i - width/2, v1 + 2, f'{v1:.1f}%', ha='center', va='bottom', fontsize=9)
        axes[1, 0].text(i + width/2, v2 + 2, f'{v2:.1f}%', ha='center', va='bottom', fontsize=9)

    # Confusion Matrix Totals
    vlm_tp_total = sum(all_results[t]['vlm']['metrics']['tp'] for t in test_names)
    vlm_fp_total = sum(all_results[t]['vlm']['metrics']['fp'] for t in test_names)
    vlm_fn_total = sum(all_results[t]['vlm']['metrics']['fn'] for t in test_names)

    opt_tp_total = sum(all_results[t]['option1_4_5']['metrics']['tp'] for t in test_names)
    opt_fp_total = sum(all_results[t]['option1_4_5']['metrics']['fp'] for t in test_names)
    opt_fn_total = sum(all_results[t]['option1_4_5']['metrics']['fn'] for t in test_names)

    categories = ['True Positives', 'False Positives', 'False Negatives']
    vlm_values = [vlm_tp_total, vlm_fp_total, vlm_fn_total]
    opt_values = [opt_tp_total, opt_fp_total, opt_fn_total]

    x_cm = np.arange(len(categories))
    axes[1, 1].bar(x_cm - width/2, vlm_values, width, label='VLM (GPT-4V)', color='#3498db', alpha=0.8)
    axes[1, 1].bar(x_cm + width/2, opt_values, width, label='Option 1-4-5 (SIFT)', color='#e74c3c', alpha=0.8)
    axes[1, 1].set_ylabel('Count', fontweight='bold')
    axes[1, 1].set_title('Confusion Matrix Totals (All Tests)', fontweight='bold')
    axes[1, 1].set_xticks(x_cm)
    axes[1, 1].set_xticklabels(categories, rotation=15, ha='right')
    axes[1, 1].legend()
    axes[1, 1].grid(axis='y', alpha=0.3)

    # Add value labels
    for i, (v1, v2) in enumerate(zip(vlm_values, opt_values)):
        axes[1, 1].text(i - width/2, v1 + 0.5, str(v1), ha='center', va='bottom', fontsize=10, fontweight='bold')
        axes[1, 1].text(i + width/2, v2 + 0.5, str(v2), ha='center', va='bottom', fontsize=10, fontweight='bold')

    plt.tight_layout()
    plt.savefig(output_dir / 'vlm_vs_option1_4_5_metrics.png', dpi=300, bbox_inches='tight')
    print(f"  + Saved: {output_dir / 'vlm_vs_option1_4_5_metrics.png'}")
    plt.close()

    # === Figure 2: Per-Test Detailed Comparison ===
    fig, axes = plt.subplots(len(test_names), 1, figsize=(14, 4 * len(test_names)))
    if len(test_names) == 1:
        axes = [axes]

    fig.suptitle('Per-Test Confusion Matrix Comparison', fontsize=16, fontweight='bold')

    for idx, test_name in enumerate(test_names):
        ax = axes[idx]

        vlm_metrics = all_results[test_name]['vlm']['metrics']
        opt_metrics = all_results[test_name]['option1_4_5']['metrics']

        categories = ['TP', 'FP', 'FN']
        vlm_vals = [vlm_metrics['tp'], vlm_metrics['fp'], vlm_metrics['fn']]
        opt_vals = [opt_metrics['tp'], opt_metrics['fp'], opt_metrics['fn']]

        x_local = np.arange(len(categories))
        ax.bar(x_local - width/2, vlm_vals, width, label='VLM (GPT-4V)', color='#3498db', alpha=0.8)
        ax.bar(x_local + width/2, opt_vals, width, label='Option 1-4-5 (SIFT)', color='#e74c3c', alpha=0.8)

        ax.set_ylabel('Count', fontweight='bold')
        ax.set_title(f'{test_name}: P={vlm_metrics["precision"]*100:.1f}%/{opt_metrics["precision"]*100:.1f}%, R={vlm_metrics["recall"]*100:.1f}%/{opt_metrics["recall"]*100:.1f}%, F1={vlm_metrics["f1_score"]*100:.1f}%/{opt_metrics["f1_score"]*100:.1f}%',
                     fontweight='bold', fontsize=11)
        ax.set_xticks(x_local)
        ax.set_xticklabels(categories)
        ax.legend()
        ax.grid(axis='y', alpha=0.3)

        # Add value labels
        for i, (v1, v2) in enumerate(zip(vlm_vals, opt_vals)):
            ax.text(i - width/2, v1 + 0.2, str(v1), ha='center', va='bottom', fontsize=9)
            ax.text(i + width/2, v2 + 0.2, str(v2), ha='center', va='bottom', fontsize=9)

    plt.tight_layout()
    plt.savefig(output_dir / 'vlm_vs_option1_4_5_per_test.png', dpi=300, bbox_inches='tight')
    print(f"  + Saved: {output_dir / 'vlm_vs_option1_4_5_per_test.png'}")
    plt.close()

    # === Figure 3: Overall Averages ===
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))

    vlm_avg_precision = np.mean(vlm_precision)
    vlm_avg_recall = np.mean(vlm_recall)
    vlm_avg_f1 = np.mean(vlm_f1)

    opt_avg_precision = np.mean(opt_precision)
    opt_avg_recall = np.mean(opt_recall)
    opt_avg_f1 = np.mean(opt_f1)

    metrics = ['Precision', 'Recall', 'F1 Score']
    vlm_avgs = [vlm_avg_precision, vlm_avg_recall, vlm_avg_f1]
    opt_avgs = [opt_avg_precision, opt_avg_recall, opt_avg_f1]

    x_avg = np.arange(len(metrics))
    ax.bar(x_avg - width/2, vlm_avgs, width, label='VLM (GPT-4V)', color='#3498db', alpha=0.8)
    ax.bar(x_avg + width/2, opt_avgs, width, label='Option 1-4-5 (SIFT)', color='#e74c3c', alpha=0.8)

    ax.set_ylabel('Percentage (%)', fontweight='bold', fontsize=12)
    ax.set_title('Overall Average Performance (All Tests)', fontweight='bold', fontsize=14)
    ax.set_xticks(x_avg)
    ax.set_xticklabels(metrics, fontsize=11)
    ax.legend(fontsize=11)
    ax.grid(axis='y', alpha=0.3)
    ax.set_ylim(0, 100)

    # Add value labels
    for i, (v1, v2) in enumerate(zip(vlm_avgs, opt_avgs)):
        ax.text(i - width/2, v1 + 2, f'{v1:.1f}%', ha='center', va='bottom', fontsize=10, fontweight='bold')
        ax.text(i + width/2, v2 + 2, f'{v2:.1f}%', ha='center', va='bottom', fontsize=10, fontweight='bold')

    plt.tight_layout()
    plt.savefig(output_dir / 'vlm_vs_option1_4_5_averages.png', dpi=300, bbox_inches='tight')
    print(f"  + Saved: {output_dir / 'vlm_vs_option1_4_5_averages.png'}")
    plt.close()


def generate_report(all_results: Dict, all_reasoning: List[Dict], total_cost: float, output_file: str):
    """Generate comprehensive markdown report."""

    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("# VLM vs Option 1-4-5: Comprehensive Comparison\n\n")
        f.write(f"**Date:** {Path(output_file).stat().st_mtime}\n\n")
        f.write("This report compares two duplicate detection approaches:\n")
        f.write("1. **VLM (GPT-4 Vision)**: AI-powered visual similarity detection\n")
        f.write("2. **Option 1-4-5**: Tiered SIFT feature matching with CLIP confirmation\n\n")

        # === Overall Summary ===
        f.write("## Overall Summary\n\n")

        test_names = sorted(all_results.keys())

        # Calculate totals
        vlm_tp_total = sum(all_results[t]['vlm']['metrics']['tp'] for t in test_names)
        vlm_fp_total = sum(all_results[t]['vlm']['metrics']['fp'] for t in test_names)
        vlm_fn_total = sum(all_results[t]['vlm']['metrics']['fn'] for t in test_names)
        vlm_total_gt = sum(len(GROUND_TRUTH_DROPS[t]) for t in test_names)
        vlm_total_detected = vlm_tp_total + vlm_fp_total

        opt_tp_total = sum(all_results[t]['option1_4_5']['metrics']['tp'] for t in test_names)
        opt_fp_total = sum(all_results[t]['option1_4_5']['metrics']['fp'] for t in test_names)
        opt_fn_total = sum(all_results[t]['option1_4_5']['metrics']['fn'] for t in test_names)
        opt_total_detected = opt_tp_total + opt_fp_total

        # Calculate overall metrics
        vlm_precision = vlm_tp_total / vlm_total_detected if vlm_total_detected > 0 else 0
        vlm_recall = vlm_tp_total / vlm_total_gt if vlm_total_gt > 0 else 0
        vlm_f1 = 2 * (vlm_precision * vlm_recall) / (vlm_precision + vlm_recall) if (vlm_precision + vlm_recall) > 0 else 0

        opt_precision = opt_tp_total / opt_total_detected if opt_total_detected > 0 else 0
        opt_recall = opt_tp_total / vlm_total_gt if vlm_total_gt > 0 else 0
        opt_f1 = 2 * (opt_precision * opt_recall) / (opt_precision + opt_recall) if (opt_precision + opt_recall) > 0 else 0

        f.write("### VLM (GPT-4 Vision)\n")
        f.write(f"- **Precision**: {vlm_precision*100:.2f}% ({vlm_tp_total} TP / {vlm_total_detected} detected)\n")
        f.write(f"- **Recall**: {vlm_recall*100:.2f}% ({vlm_tp_total} TP / {vlm_total_gt} ground truth)\n")
        f.write(f"- **F1 Score**: {vlm_f1*100:.2f}%\n")
        f.write(f"- **Confusion Matrix**: TP={vlm_tp_total}, FP={vlm_fp_total}, FN={vlm_fn_total}\n")
        f.write(f"- **Total Cost**: ${total_cost:.2f}\n\n")

        f.write("### Option 1-4-5 (Tiered SIFT)\n")
        f.write(f"- **Precision**: {opt_precision*100:.2f}% ({opt_tp_total} TP / {opt_total_detected} detected)\n")
        f.write(f"- **Recall**: {opt_recall*100:.2f}% ({opt_tp_total} TP / {vlm_total_gt} ground truth)\n")
        f.write(f"- **F1 Score**: {opt_f1*100:.2f}%\n")
        f.write(f"- **Confusion Matrix**: TP={opt_tp_total}, FP={opt_fp_total}, FN={opt_fn_total}\n\n")

        # === Winner Analysis ===
        f.write("### Winner Analysis\n\n")

        if vlm_f1 > opt_f1:
            winner = "VLM (GPT-4 Vision)"
            diff = (vlm_f1 - opt_f1) * 100
        else:
            winner = "Option 1-4-5 (SIFT)"
            diff = (opt_f1 - vlm_f1) * 100

        f.write(f"**Overall Winner (by F1)**: {winner} (+{diff:.2f}% F1)\n\n")

        f.write("**Strengths:**\n")
        if vlm_precision > opt_precision:
            f.write(f"- VLM has **better precision** ({vlm_precision*100:.2f}% vs {opt_precision*100:.2f}%)\n")
        else:
            f.write(f"- Option 1-4-5 has **better precision** ({opt_precision*100:.2f}% vs {vlm_precision*100:.2f}%)\n")

        if vlm_recall > opt_recall:
            f.write(f"- VLM has **better recall** ({vlm_recall*100:.2f}% vs {opt_recall*100:.2f}%)\n")
        else:
            f.write(f"- Option 1-4-5 has **better recall** ({opt_recall*100:.2f}% vs {vlm_recall*100:.2f}%)\n")

        f.write("\n---\n\n")

        # === Per-Test Results ===
        f.write("## Per-Test Results\n\n")

        for test_name in test_names:
            f.write(f"### {test_name}\n\n")

            vlm_metrics = all_results[test_name]['vlm']['metrics']
            opt_metrics = all_results[test_name]['option1_4_5']['metrics']
            gt_drops = GROUND_TRUTH_DROPS[test_name]

            f.write(f"**Ground Truth**: {len(gt_drops)} images should be dropped\n\n")

            # VLM Results
            f.write("#### VLM (GPT-4 Vision)\n")
            f.write(f"- **Precision**: {vlm_metrics['precision']*100:.2f}%\n")
            f.write(f"- **Recall**: {vlm_metrics['recall']*100:.2f}%\n")
            f.write(f"- **F1 Score**: {vlm_metrics['f1_score']*100:.2f}%\n")
            f.write(f"- **Confusion Matrix**: TP={vlm_metrics['tp']}, FP={vlm_metrics['fp']}, FN={vlm_metrics['fn']}\n\n")

            if vlm_metrics['tp_images']:
                f.write(f"**True Positives ({vlm_metrics['tp']}):**\n")
                for img in vlm_metrics['tp_images']:
                    f.write(f"- + `{img}`\n")
                f.write("\n")

            if vlm_metrics['fp_images']:
                f.write(f"**False Positives ({vlm_metrics['fp']}):**\n")
                for img in vlm_metrics['fp_images']:
                    f.write(f"- x `{img}` (incorrectly marked for dropping)\n")
                f.write("\n")

            if vlm_metrics['fn_images']:
                f.write(f"**False Negatives ({vlm_metrics['fn']}):**\n")
                for img in vlm_metrics['fn_images']:
                    f.write(f"- x `{img}` (missed)\n")
                f.write("\n")

            # Option 1-4-5 Results
            f.write("#### Option 1-4-5 (Tiered SIFT)\n")
            f.write(f"- **Precision**: {opt_metrics['precision']*100:.2f}%\n")
            f.write(f"- **Recall**: {opt_metrics['recall']*100:.2f}%\n")
            f.write(f"- **F1 Score**: {opt_metrics['f1_score']*100:.2f}%\n")
            f.write(f"- **Confusion Matrix**: TP={opt_metrics['tp']}, FP={opt_metrics['fp']}, FN={opt_metrics['fn']}\n\n")

            if opt_metrics['tp_images']:
                f.write(f"**True Positives ({opt_metrics['tp']}):**\n")
                for img in opt_metrics['tp_images']:
                    f.write(f"- + `{img}`\n")
                f.write("\n")

            if opt_metrics['fp_images']:
                f.write(f"**False Positives ({opt_metrics['fp']}):**\n")
                for img in opt_metrics['fp_images']:
                    f.write(f"- x `{img}` (incorrectly marked for dropping)\n")
                f.write("\n")

            if opt_metrics['fn_images']:
                f.write(f"**False Negatives ({opt_metrics['fn']}):**\n")
                for img in opt_metrics['fn_images']:
                    f.write(f"- x `{img}` (missed)\n")
                f.write("\n")

            f.write("---\n\n")

        # === VLM Detailed Reasoning ===
        f.write("## VLM Detailed Reasoning\n\n")
        f.write("This section shows the detailed reasoning from GPT-4 Vision for each image comparison.\n\n")

        for test_name in test_names:
            f.write(f"### {test_name}\n\n")

            test_reasoning = [r for r in all_reasoning if r['test'] == test_name]

            for idx, r in enumerate(test_reasoning, 1):
                status_icon = "+" if r['correct'] else "x"
                gt_label = "SHOULD DROP" if r['should_drop_gt'] else "should keep"
                vlm_decision = "DROPPED" if r['is_duplicate'] else "kept"

                f.write(f"#### Comparison {idx}: `{r['image1']}` vs `{r['image2']}`\n\n")
                f.write(f"- **VLM Decision**: {vlm_decision} (confidence: {r['confidence']}%)\n")
                f.write(f"- **Ground Truth**: {gt_label}\n")
                f.write(f"- **Correct**: {status_icon} {'Yes' if r['correct'] else 'No'}\n\n")
                f.write(f"**VLM Reasoning:**\n")
                f.write(f"> {r['reasoning']}\n\n")
                f.write("---\n\n")

        # === Cost Analysis ===
        f.write("## Cost Analysis\n\n")

        total_comparisons = sum(all_results[t]['vlm']['cost']['total_pairs'] for t in test_names)
        total_successful = sum(all_results[t]['vlm']['cost']['successful'] for t in test_names)
        total_errors = sum(all_results[t]['vlm']['cost']['errors'] for t in test_names)

        f.write(f"- **Total Comparisons**: {total_comparisons}\n")
        f.write(f"- **Successful API Calls**: {total_successful}\n")
        f.write(f"- **Errors**: {total_errors}\n")
        f.write(f"- **Cost per Comparison**: $0.025 (estimate)\n")
        f.write(f"- **Total Cost**: ${total_cost:.2f}\n\n")

        f.write("### Per-Test Costs\n\n")
        f.write("| Test | Comparisons | Successful | Errors | Cost |\n")
        f.write("|------|-------------|------------|--------|------|\n")
        for test_name in test_names:
            cost_info = all_results[test_name]['vlm']['cost']
            f.write(f"| {test_name} | {cost_info['total_pairs']} | {cost_info['successful']} | {cost_info['errors']} | ${cost_info['total_cost']:.2f} |\n")

        f.write("\n")

    print(f"\n+ Report saved to: {output_file}")


def main():
    print("=" * 80)
    print("VLM vs Option 1-4-5: Comprehensive Comparison")
    print("=" * 80)
    print()

    test_names = ["test_1", "test_2", "test_3", "test_4", "test_5"]
    all_results = {}
    all_reasoning = []
    total_cost = 0.0

    # Load all results
    print("[1/4] Loading results...")
    for test_name in test_names:
        print(f"  > {test_name}...")

        # Load VLM results
        try:
            vlm_dropped, vlm_data = load_vlm_results(test_name)
            vlm_metrics = calculate_metrics(vlm_dropped, GROUND_TRUTH_DROPS[test_name])
            vlm_cost = calculate_vlm_cost(vlm_data)
            total_cost += vlm_cost['total_cost']

            # Extract reasoning
            reasoning = extract_vlm_reasoning(vlm_data, test_name)
            all_reasoning.extend(reasoning)

        except Exception as e:
            print(f"    x Error loading VLM results: {e}")
            continue

        # Load Option 1-4-5 results
        try:
            opt_dropped = load_option1_4_5_results(test_name)
            opt_metrics = calculate_metrics(opt_dropped, GROUND_TRUTH_DROPS[test_name])
        except Exception as e:
            print(f"    x Error loading Option 1-4-5 results: {e}")
            continue

        all_results[test_name] = {
            'vlm': {
                'dropped': vlm_dropped,
                'metrics': vlm_metrics,
                'cost': vlm_cost
            },
            'option1_4_5': {
                'dropped': opt_dropped,
                'metrics': opt_metrics
            }
        }

        print(f"    + VLM: P={vlm_metrics['precision']*100:.1f}% R={vlm_metrics['recall']*100:.1f}% F1={vlm_metrics['f1_score']*100:.1f}%")
        print(f"    + Opt1-4-5: P={opt_metrics['precision']*100:.1f}% R={opt_metrics['recall']*100:.1f}% F1={opt_metrics['f1_score']*100:.1f}%")

    # Create visualizations
    print("\n[2/4] Creating visualizations...")
    viz_dir = Path("visualizations")
    create_visualizations(all_results, viz_dir)

    # Generate report
    print("\n[3/4] Generating comprehensive report...")
    report_file = "VLM_VS_OPTION1_4_5_COMPARISON.md"
    generate_report(all_results, all_reasoning, total_cost, report_file)

    # Print summary
    print("\n[4/4] Summary")
    print("=" * 80)

    test_names_sorted = sorted(all_results.keys())

    # Calculate overall metrics
    vlm_tp_total = sum(all_results[t]['vlm']['metrics']['tp'] for t in test_names_sorted)
    vlm_fp_total = sum(all_results[t]['vlm']['metrics']['fp'] for t in test_names_sorted)
    vlm_fn_total = sum(all_results[t]['vlm']['metrics']['fn'] for t in test_names_sorted)
    vlm_total_gt = sum(len(GROUND_TRUTH_DROPS[t]) for t in test_names_sorted)
    vlm_total_detected = vlm_tp_total + vlm_fp_total

    opt_tp_total = sum(all_results[t]['option1_4_5']['metrics']['tp'] for t in test_names_sorted)
    opt_fp_total = sum(all_results[t]['option1_4_5']['metrics']['fp'] for t in test_names_sorted)
    opt_fn_total = sum(all_results[t]['option1_4_5']['metrics']['fn'] for t in test_names_sorted)
    opt_total_detected = opt_tp_total + opt_fp_total

    vlm_precision = vlm_tp_total / vlm_total_detected if vlm_total_detected > 0 else 0
    vlm_recall = vlm_tp_total / vlm_total_gt if vlm_total_gt > 0 else 0
    vlm_f1 = 2 * (vlm_precision * vlm_recall) / (vlm_precision + vlm_recall) if (vlm_precision + vlm_recall) > 0 else 0

    opt_precision = opt_tp_total / opt_total_detected if opt_total_detected > 0 else 0
    opt_recall = opt_tp_total / vlm_total_gt if vlm_total_gt > 0 else 0
    opt_f1 = 2 * (opt_precision * opt_recall) / (opt_precision + opt_recall) if (opt_precision + opt_recall) > 0 else 0

    print("\nVLM (GPT-4 Vision):")
    print(f"  Precision: {vlm_precision*100:.2f}%")
    print(f"  Recall:    {vlm_recall*100:.2f}%")
    print(f"  F1 Score:  {vlm_f1*100:.2f}%")
    print(f"  Total Cost: ${total_cost:.2f}")

    print("\nOption 1-4-5 (Tiered SIFT):")
    print(f"  Precision: {opt_precision*100:.2f}%")
    print(f"  Recall:    {opt_recall*100:.2f}%")
    print(f"  F1 Score:  {opt_f1*100:.2f}%")

    print("\n" + "=" * 80)
    print("COMPLETE!")
    print("=" * 80)
    print(f"\nOutputs:")
    print(f"  - Report: {report_file}")
    print(f"  - Visualizations: visualizations/")
    print(f"    • vlm_vs_option1_4_5_metrics.png")
    print(f"    • vlm_vs_option1_4_5_per_test.png")
    print(f"    • vlm_vs_option1_4_5_averages.png")
    print()


if __name__ == "__main__":
    main()
