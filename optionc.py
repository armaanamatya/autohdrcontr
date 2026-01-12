"""
Option C: SIFT + pHash Validation (No VLM)

This script implements Option C from futureoptions.md:
- Uses the tiered SIFT logic from Option 1-4-5
- Adds perceptual hash (pHash) as a confirmation layer
- Goal: Improve precision by filtering out SIFT false positives

Expected improvements:
- Precision: 53% -> 70-75% (pHash filters FPs)
- Recall: 63% -> 60-65% (slight drop acceptable)
- F1: 58% -> 65-70%

How it works:
1. SIFT proposes candidates (existing tiered logic)
2. pHash validates candidates (new confirmation layer)
3. Only drop if BOTH agree OR very high confidence from one

pHash Thresholds:
- > 0.95: Definite duplicate (near-identical)
- > 0.92: Very likely duplicate (with SIFT support)
- > 0.88: Likely duplicate (with strong SIFT)
- < 0.88: Probably different (reject SIFT candidate)
"""

import shutil
from pathlib import Path
import subprocess
import sys
import json

def install_imagehash():
    """Install imagehash library if not already installed."""
    print("[0/5] Checking for imagehash library...")
    try:
        import imagehash
        print("      + imagehash already installed")
    except ImportError:
        print("      Installing imagehash...")
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "imagehash"],
            capture_output=True,
            text=True
        )
        print("      + imagehash installed")


def create_optionc_version():
    """Create modified siftfix.py with SIFT + pHash validation."""
    siftfix_path = Path(r"C:\Users\Armaan\Desktop\autohdrtask1\siftfix.py")
    backup_path = Path(r"C:\Users\Armaan\Desktop\autohdrtask1\siftfix_backup_optionc.py")

    print("[1/5] Backing up siftfix.py...")
    shutil.copy2(siftfix_path, backup_path)
    print(f"      Backup saved to: {backup_path}")

    with open(siftfix_path, 'r', encoding='utf-8') as f:
        content = f.read()

    print("[2/5] Implementing Option C: SIFT + pHash validation...")

    # Add imagehash import at the top
    if "from imagehash import" not in content:
        # Find the import section (after existing imports)
        import_insertion = content.find("import logging")
        if import_insertion != -1:
            # Find end of that line
            newline_pos = content.find("\n", import_insertion)
            content = content[:newline_pos+1] + "from imagehash import phash, average_hash, dhash\nfrom PIL import Image\n" + content[newline_pos+1:]

    # Add pHash helper function before the remove_near_duplicates function
    phash_function = '''
def get_phash_similarity(img1_path: str, img2_path: str) -> dict:
    """
    Calculate perceptual hash similarity between two images.

    Returns dict with:
    - phash: pHash similarity (0-1)
    - ahash: Average hash similarity (0-1)
    - dhash: Difference hash similarity (0-1)
    - average: Average of all three (0-1)
    """
    try:
        img1 = Image.open(img1_path)
        img2 = Image.open(img2_path)

        # Calculate multiple hash types for robustness
        phash1 = phash(img1, hash_size=8)
        phash2 = phash(img2, hash_size=8)
        phash_sim = 1 - (phash1 - phash2) / 64.0

        ahash1 = average_hash(img1, hash_size=8)
        ahash2 = average_hash(img2, hash_size=8)
        ahash_sim = 1 - (ahash1 - ahash2) / 64.0

        dhash1 = dhash(img1, hash_size=8)
        dhash2 = dhash(img2, hash_size=8)
        dhash_sim = 1 - (dhash1 - dhash2) / 64.0

        avg_sim = (phash_sim + ahash_sim + dhash_sim) / 3.0

        return {
            'phash': phash_sim,
            'ahash': ahash_sim,
            'dhash': dhash_sim,
            'average': avg_sim
        }
    except Exception as e:
        logger.warning(f"pHash calculation failed: {e}")
        return {
            'phash': 0.0,
            'ahash': 0.0,
            'dhash': 0.0,
            'average': 0.0
        }


'''

    # Find where to insert the phash function (before remove_near_duplicates)
    remove_func_pos = content.find("def remove_near_duplicates(")
    if remove_func_pos != -1:
        content = content[:remove_func_pos] + phash_function + content[remove_func_pos:]

    # Now modify the decision logic to include pHash validation
    # Find the execute decision section
    execute_decision_marker = "# Execute decision - DROP THE FIRST/EARLIER IMAGE (keep refined shot)"
    execute_pos = content.find(execute_decision_marker)

    if execute_pos != -1:
        # Find the end of the current decision block (before "if dup:")
        if_dup_pos = content.find("if dup:", execute_pos)

        # Insert pHash validation logic before "if dup:"
        phash_validation = '''
        # ═══════════════════════════════════════════════════════════════════════════
        # OPTION C: pHASH VALIDATION LAYER
        # ═══════════════════════════════════════════════════════════════════════════
        # Use pHash to validate SIFT candidates and filter false positives
        # Strategy:
        # 1. If SIFT says DROP, check pHash for confirmation
        # 2. Very high pHash (>0.95) can trigger drop even if SIFT uncertain
        # 3. Low pHash (<0.88) rejects SIFT candidates (prevents FPs)
        # ═══════════════════════════════════════════════════════════════════════════

        if dup:
            # SIFT proposed to drop - validate with pHash
            hash_scores = get_phash_similarity(mids[i], mids[j])
            phash_avg = hash_scores['average']

            logger.info(f"       -> pHash validation: avg={phash_avg:.3f} (p={hash_scores['phash']:.3f}, a={hash_scores['ahash']:.3f}, d={hash_scores['dhash']:.3f})")

            # Validation logic based on SIFT tier and pHash confidence
            # ADJUSTED THRESHOLDS for real-world HDR/exposure variations
            if phash_avg > 0.85:
                # Near-identical - definitely keep the drop decision
                logger.info(f"       -> pHash CONFIRMS (>0.85): Near-identical images")
                drop_reason += f" + pHash={phash_avg:.3f} (near-identical)"

            elif phash_avg > 0.75:
                # Very similar - confirm drop
                logger.info(f"       -> pHash CONFIRMS (>0.75): Very similar images")
                drop_reason += f" + pHash={phash_avg:.3f} (very-similar)"

            elif phash_avg > 0.60:
                # High similarity - confirm if SIFT is strong
                if sift_matches > 400:
                    logger.info(f"       -> pHash CONFIRMS (>0.60 + SIFT>400): Likely duplicate")
                    drop_reason += f" + pHash={phash_avg:.3f} (likely-dup)"
                else:
                    # Moderate SIFT + moderate pHash = borderline, keep to be safe
                    logger.info(f"       -> pHash BORDERLINE (0.60-0.75 + SIFT<400): Too uncertain, KEEPING")
                    dup = False
                    drop_reason = f"pHash borderline ({phash_avg:.3f}) + weak SIFT ({sift_matches}) - keeping to be safe"

            elif phash_avg > 0.50:
                # Moderate similarity - only confirm if SIFT very strong
                if sift_matches > 600:
                    logger.info(f"       -> pHash WEAK but SIFT VERY STRONG (>600): Accepting")
                    drop_reason += f" + pHash={phash_avg:.3f} (weak-but-strong-sift)"
                else:
                    # Reject - too much uncertainty
                    logger.info(f"       -> pHash WEAK (0.50-0.60): REJECTING SIFT candidate (likely FP)")
                    dup = False
                    drop_reason = f"pHash weak ({phash_avg:.3f}) - rejecting SIFT candidate (likely false positive)"

            else:
                # Low similarity - reject SIFT candidate (definitely different images)
                logger.info(f"       -> pHash LOW (<0.50): REJECTING - images are different")
                dup = False
                drop_reason = f"pHash low ({phash_avg:.3f}) - images are different (SIFT false positive)"

        else:
            # SIFT said KEEP - check if pHash suggests otherwise
            hash_scores = get_phash_similarity(mids[i], mids[j])
            phash_avg = hash_scores['average']

            logger.info(f"       -> pHash check (SIFT said keep): avg={phash_avg:.3f}")

            # Very high pHash can override SIFT KEEP decision (catches missed duplicates)
            # ADJUSTED: Lower threshold from 0.95 to 0.85 for real-world HDR variations
            if phash_avg > 0.85 and score > 0.50:
                logger.info(f"       -> pHash VERY HIGH (>0.85) + score>0.50: OVERRIDING SIFT, DROP")
                dup = True
                drop_reason = f"pHash override ({phash_avg:.3f}) - near-identical despite low SIFT"
                trigger_metrics.append(f"PHASH_OVERRIDE({phash_avg:.3f}>0.85)")

        '''

        content = content[:if_dup_pos] + phash_validation + "\n        " + content[if_dup_pos:]

    # Write updated content
    with open(siftfix_path, 'w', encoding='utf-8') as f:
        f.write(content)

    print("      + Added pHash validation imports")
    print("      + Added get_phash_similarity() helper function")
    print("      + Integrated pHash validation into decision logic (ADJUSTED THRESHOLDS):")
    print("        - pHash > 0.85: Confirms drop (near-identical)")
    print("        - pHash > 0.75: Confirms drop (very similar)")
    print("        - pHash > 0.60: Confirms if SIFT > 400")
    print("        - pHash > 0.50: Only if SIFT > 600")
    print("        - pHash < 0.50: Rejects SIFT candidate (prevents FP)")
    print("        - pHash > 0.85 can override SIFT KEEP (catches missed duplicates)")


def run_optionc_tests():
    """Run tests with Option C configuration on test_1 and test_2 only."""
    print("\n[3/5] Running Option C tests on test_1 and test_2...")
    print("      Output folder: test_reports_optionc/")
    print("      This will take a few minutes...\n")

    # Create a temporary test runner script for test_1 and test_2 only
    test_runner_content = '''
"""
Temporary test runner for Option C (test_1 and test_2 only)
"""
import sys
import io
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

import siftfix

def run_test(test_name):
    """Run SIFT deduplication on a test folder."""
    print(f"\\n{'='*70}")
    print(f"Running {test_name}")
    print('='*70)

    input_dir = Path(r"C:\\Users\\Armaan\\Desktop\\autohdrtask1") / test_name
    output_dir = Path(r"C:\\Users\\Armaan\\Desktop\\autohdrtask1\\test_reports_optionc")
    output_dir.mkdir(exist_ok=True)

    if not input_dir.exists():
        print(f"✗ Folder not found: {input_dir}")
        return

    # Get images
    images = sorted(input_dir.glob("*.jpg"))
    if not images:
        print(f"✗ No images found in {input_dir}")
        return

    # Create groups (each image is its own group)
    groups = [[str(img)] for img in images]
    print(f"Found {len(groups)} images")

    # Setup experiment logger
    siftfix._experiment_logger = siftfix.ExperimentLogger()
    siftfix._experiment_logger.start_capture()
    siftfix._experiment_logger.input_count = len(groups)

    # Run deduplication
    print("Running SIFT + pHash deduplication...")
    filtered = siftfix.remove_near_duplicates(
        groups,
        deduplication_flag=1,
        metadata_dict={},
        full_scan=False
    )

    siftfix._experiment_logger.output_count = len(filtered)

    print(f"Results: {len(groups)} → {len(filtered)} images")
    print(f"Removed: {len(groups) - len(filtered)} duplicates")

    # Write experiment log
    terminal_output = siftfix._experiment_logger.stop_capture()
    report_path = output_dir / f"{test_name}_optionc.md"
    siftfix._experiment_logger.write_experiment_log(
        f"{test_name} - Option C (SIFT + pHash)",
        terminal_output,
        str(report_path)
    )

    print(f"+ {test_name} complete - Report: {report_path}")

if __name__ == "__main__":
    # Run only test_1 and test_2
    run_test("test_1")
    run_test("test_2")

    print(f"\\n{'='*70}")
    print("Option C tests complete!")
    print('='*70)
    print(f"\\nResults saved to: test_reports_optionc/")
'''

    temp_runner_path = Path(r"C:\Users\Armaan\Desktop\autohdrtask1\temp_optionc_runner.py")
    with open(temp_runner_path, 'w', encoding='utf-8') as f:
        f.write(test_runner_content)

    # Run the tests
    result = subprocess.run(
        [sys.executable, str(temp_runner_path)],
        capture_output=False,
        text=True
    )

    # Clean up temp runner
    temp_runner_path.unlink()

    return result.returncode == 0


def compare_results():
    """Compare Option C results against VLM and Option 1-4-5."""
    print("\n[4/5] Comparing results: Option C vs VLM vs Option 1-4-5...")

    comparison_script = '''
"""
Compare Option C (SIFT + pHash) against VLM and Option 1-4-5
"""
import json
import re
from pathlib import Path

# Ground truth
GROUND_TRUTH = {
    "test_1": ["044_duplicate.jpg", "149_duplicate.jpg", "159_duplicate.jpg"],
    "test_2": ["0074_duplicate.jpg", "0099_duplicate.jpg", "0104_duplicate.jpg", "0224_duplicate.jpg"]
}

def load_optionc_results(test_name):
    """Load Option C results from markdown."""
    md_path = Path(f"test_reports_optionc/{test_name}_optionc.md")
    if not md_path.exists():
        return set()

    with open(md_path, 'r', encoding='utf-8') as f:
        content = f.read()

    dropped = []

    # Pattern 1: From summary section
    dropped_pattern = r'-\\s+\\*\\*([^\\s]+)\\s+[↔←→-]\\s+([^\\s]+)\\*\\*:.*?DROP'
    matches = re.findall(dropped_pattern, content)
    for match in matches:
        img1 = match[0]
        if not img1.endswith('.jpg'):
            img1 += '.jpg'
        dropped.append(img1)

    # Pattern 2: From table
    table_pattern = r'\\|\\s*\\d+\\s*\\|\\s*([^\\|]+?)\\s*\\|\\s*([^\\|]+?)\\s*\\|[^|]*?\\|\\s*\\[X\\]\\s*DROP'
    table_matches = re.findall(table_pattern, content)
    for match in table_matches:
        img1 = match[0].strip()
        if not img1.endswith('.jpg'):
            img1 += '.jpg'
        if img1 not in dropped:
            dropped.append(img1)

    return set(dropped)

def load_option1_4_5_results(test_name):
    """Load Option 1-4-5 results."""
    md_path = Path(f"test_reports_option1-4-5/{test_name}_sift.md")
    if not md_path.exists():
        return set()

    with open(md_path, 'r', encoding='utf-8') as f:
        content = f.read()

    dropped = []
    dropped_pattern = r'-\\s+\\*\\*([^\\s]+)\\s+[↔←→-]\\s+([^\\s]+)\\*\\*:.*?DROPPED'
    matches = re.findall(dropped_pattern, content)
    for match in matches:
        img1 = match[0]
        if not img1.endswith('.jpg'):
            img1 += '.jpg'
        dropped.append(img1)

    table_pattern = r'\\|\\s*\\d+\\s*\\|\\s*([^\\|]+?)\\s*\\|\\s*([^\\|]+?)\\s*\\|[^|]*?\\|\\s*\\[X\\]\\s*DROP'
    table_matches = re.findall(table_pattern, content)
    for match in table_matches:
        img1 = match[0].strip()
        if not img1.endswith('.jpg'):
            img1 += '.jpg'
        if img1 not in dropped:
            dropped.append(img1)

    return set(dropped)

def load_vlm_results(test_name):
    """Load VLM results."""
    json_files = [
        f"vlm_openai_{test_name}_results.json",
        f"vlm_openai_{test_name.replace('_', '')}_results.json"
    ]

    for json_file in json_files:
        json_path = Path(json_file)
        if json_path.exists():
            with open(json_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            return set([item['image'] for item in data.get('images_to_drop', [])])

    return set()

def calculate_metrics(detected, ground_truth):
    """Calculate precision, recall, F1."""
    tp = len(detected & ground_truth)
    fp = len(detected - ground_truth)
    fn = len(ground_truth - detected)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    fdr = fp / (tp + fp) if (tp + fp) > 0 else 0

    return {
        'tp': tp, 'fp': fp, 'fn': fn,
        'precision': precision, 'recall': recall, 'f1': f1, 'fdr': fdr,
        'tp_list': sorted(list(detected & ground_truth)),
        'fp_list': sorted(list(detected - ground_truth)),
        'fn_list': sorted(list(ground_truth - detected))
    }

# Run comparison
print("="*80)
print("OPTION C vs VLM vs OPTION 1-4-5 COMPARISON")
print("="*80)
print()

all_results = {}

for test_name in ["test_1", "test_2"]:
    print(f"\\n{test_name}:")
    print("-" * 40)

    gt = set(GROUND_TRUTH[test_name])

    optionc = load_optionc_results(test_name)
    option1_4_5 = load_option1_4_5_results(test_name)
    vlm = load_vlm_results(test_name)

    metrics_c = calculate_metrics(optionc, gt)
    metrics_145 = calculate_metrics(option1_4_5, gt)
    metrics_vlm = calculate_metrics(vlm, gt)

    print(f"Ground Truth: {len(gt)} duplicates")
    print()

    print(f"Option C (SIFT+pHash):")
    print(f"  Detected: {len(optionc)}")
    print(f"  Precision: {metrics_c['precision']*100:.1f}%")
    print(f"  Recall: {metrics_c['recall']*100:.1f}%")
    print(f"  F1: {metrics_c['f1']*100:.1f}%")
    print(f"  FDR: {metrics_c['fdr']*100:.1f}%")
    print(f"  TP={metrics_c['tp']}, FP={metrics_c['fp']}, FN={metrics_c['fn']}")

    print(f"\\nOption 1-4-5 (SIFT only):")
    print(f"  Detected: {len(option1_4_5)}")
    print(f"  Precision: {metrics_145['precision']*100:.1f}%")
    print(f"  Recall: {metrics_145['recall']*100:.1f}%")
    print(f"  F1: {metrics_145['f1']*100:.1f}%")
    print(f"  FDR: {metrics_145['fdr']*100:.1f}%")
    print(f"  TP={metrics_145['tp']}, FP={metrics_145['fp']}, FN={metrics_145['fn']}")

    print(f"\\nVLM (GPT-4 Vision):")
    print(f"  Detected: {len(vlm)}")
    print(f"  Precision: {metrics_vlm['precision']*100:.1f}%")
    print(f"  Recall: {metrics_vlm['recall']*100:.1f}%")
    print(f"  F1: {metrics_vlm['f1']*100:.1f}%")
    print(f"  FDR: {metrics_vlm['fdr']*100:.1f}%")
    print(f"  TP={metrics_vlm['tp']}, FP={metrics_vlm['fp']}, FN={metrics_vlm['fn']}")

    print(f"\\nImprovement (Option C vs Option 1-4-5):")
    p_diff = (metrics_c['precision'] - metrics_145['precision']) * 100
    r_diff = (metrics_c['recall'] - metrics_145['recall']) * 100
    f1_diff = (metrics_c['f1'] - metrics_145['f1']) * 100
    print(f"  Precision: {p_diff:+.1f}%")
    print(f"  Recall: {r_diff:+.1f}%")
    print(f"  F1: {f1_diff:+.1f}%")

    if metrics_c['fp_list']:
        print(f"\\nOption C False Positives ({len(metrics_c['fp_list'])}):")
        for img in metrics_c['fp_list']:
            print(f"  - {img}")

    if metrics_c['fn_list']:
        print(f"\\nOption C False Negatives ({len(metrics_c['fn_list'])}):")
        for img in metrics_c['fn_list']:
            print(f"  - {img}")

    all_results[test_name] = {
        'optionc': metrics_c,
        'option1_4_5': metrics_145,
        'vlm': metrics_vlm
    }

# Overall summary
print(f"\\n{'='*80}")
print("OVERALL SUMMARY (test_1 + test_2)")
print("="*80)

total_gt = sum(len(GROUND_TRUTH[t]) for t in ["test_1", "test_2"])

# Aggregate metrics
def aggregate(method):
    total_tp = sum(all_results[t][method]['tp'] for t in ["test_1", "test_2"])
    total_fp = sum(all_results[t][method]['fp'] for t in ["test_1", "test_2"])
    total_fn = sum(all_results[t][method]['fn'] for t in ["test_1", "test_2"])

    total_detected = total_tp + total_fp
    p = total_tp / total_detected if total_detected > 0 else 0
    r = total_tp / total_gt if total_gt > 0 else 0
    f1 = 2 * (p * r) / (p + r) if (p + r) > 0 else 0
    fdr = total_fp / total_detected if total_detected > 0 else 0

    return {
        'precision': p, 'recall': r, 'f1': f1, 'fdr': fdr,
        'tp': total_tp, 'fp': total_fp, 'fn': total_fn
    }

optionc_agg = aggregate('optionc')
option145_agg = aggregate('option1_4_5')
vlm_agg = aggregate('vlm')

print(f"\\nOption C (SIFT+pHash):")
print(f"  Precision: {optionc_agg['precision']*100:.1f}%")
print(f"  Recall: {optionc_agg['recall']*100:.1f}%")
print(f"  F1: {optionc_agg['f1']*100:.1f}%")
print(f"  FDR: {optionc_agg['fdr']*100:.1f}%")
print(f"  TP={optionc_agg['tp']}, FP={optionc_agg['fp']}, FN={optionc_agg['fn']}")

print(f"\\nOption 1-4-5 (SIFT only):")
print(f"  Precision: {option145_agg['precision']*100:.1f}%")
print(f"  Recall: {option145_agg['recall']*100:.1f}%")
print(f"  F1: {option145_agg['f1']*100:.1f}%")
print(f"  FDR: {option145_agg['fdr']*100:.1f}%")
print(f"  TP={option145_agg['tp']}, FP={option145_agg['fp']}, FN={option145_agg['fn']}")

print(f"\\nVLM (GPT-4 Vision):")
print(f"  Precision: {vlm_agg['precision']*100:.1f}%")
print(f"  Recall: {vlm_agg['recall']*100:.1f}%")
print(f"  F1: {vlm_agg['f1']*100:.1f}%")
print(f"  FDR: {vlm_agg['fdr']*100:.1f}%")
print(f"  TP={vlm_agg['tp']}, FP={vlm_agg['fp']}, FN={vlm_agg['fn']}")

print(f"\\n{'='*80}")
print("KEY IMPROVEMENTS")
print("="*80)

p_improvement = (optionc_agg['precision'] - option145_agg['precision']) * 100
r_change = (optionc_agg['recall'] - option145_agg['recall']) * 100
f1_improvement = (optionc_agg['f1'] - option145_agg['f1']) * 100

print(f"\\nOption C vs Option 1-4-5:")
print(f"  Precision: {p_improvement:+.1f}% {'+ BETTER' if p_improvement > 0 else 'x WORSE'}")
print(f"  Recall: {r_change:+.1f}% {'+ BETTER' if r_change > 0 else 'x WORSE (acceptable tradeoff)'}")
print(f"  F1: {f1_improvement:+.1f}% {'+ BETTER' if f1_improvement > 0 else 'x WORSE'}")

print(f"\\npHash filtered {option145_agg['fp'] - optionc_agg['fp']} false positives!")
print(f"Cost: {option145_agg['fn'] - optionc_agg['fn']} additional false negatives")

print(f"\\n{'='*80}")
'''

    compare_runner_path = Path(r"C:\Users\Armaan\Desktop\autohdrtask1\temp_compare_optionc.py")
    with open(compare_runner_path, 'w', encoding='utf-8') as f:
        f.write(comparison_script)

    # Run comparison
    result = subprocess.run(
        [sys.executable, str(compare_runner_path)],
        capture_output=False,
        text=True
    )

    # Clean up
    compare_runner_path.unlink()

    return result.returncode == 0


def restore_original():
    """Restore original siftfix.py."""
    print("\n[5/5] Restoring original siftfix.py...")
    siftfix_path = Path(r"C:\Users\Armaan\Desktop\autohdrtask1\siftfix.py")
    backup_path = Path(r"C:\Users\Armaan\Desktop\autohdrtask1\siftfix_backup_optionc.py")

    shutil.copy2(backup_path, siftfix_path)
    print(f"      Restored from: {backup_path}")


def main():
    print("=" * 80)
    print("OPTION C: SIFT + pHash Validation")
    print("=" * 80)
    print("\nGoal: Improve precision by filtering SIFT false positives with pHash")
    print("\nExpected improvements:")
    print("  Precision: 53% -> 70-75% (pHash filters FPs)")
    print("  Recall: 63% -> 60-65% (slight drop acceptable)")
    print("  F1: 58% -> 65-70%")
    print("\nTesting on: test_1 and test_2 only (quick validation)")
    print()

    try:
        # Install imagehash if needed
        install_imagehash()

        # Create modified version with pHash
        create_optionc_version()

        # Run tests on test_1 and test_2
        success = run_optionc_tests()

        if not success:
            print("\n[ERROR] Tests failed. Check output above.")
            restore_original()
            return

        # Compare results
        compare_results()

        # Restore original
        restore_original()

        print("\n" + "=" * 80)
        print("OPTION C COMPLETE!")
        print("=" * 80)
        print("\nResults saved to: C:\\Users\\Armaan\\Desktop\\autohdrtask1\\test_reports_optionc\\")
        print("\nNext steps:")
        print("1. Review the comparison output above")
        print("2. If results look good, run on all 5 tests")
        print("3. Check detailed reports in test_reports_optionc/")
        print("4. Compare precision improvement from pHash validation")

    except Exception as e:
        print(f"\n[ERROR] {e}")
        import traceback
        traceback.print_exc()
        try:
            restore_original()
        except:
            pass
        raise


if __name__ == "__main__":
    main()
