"""
Option 1-4-3: Precision-Optimized Tiered SIFT Logic

This script implements improved precision through:
1. Raised SIFT_HIGH_GATE: 300 → 500 (more conservative)
2. Tiered decision logic with CLIP confirmation for precision (v3):
   - SIFT > 800: Require BOTH MTB≥floor AND score≥0.70 (or score≥0.75)
   - SIFT 500-800: Require CLIP≥90% AND score>0.58 (or score>0.65)
   - SIFT 300-500: Require CLIP≥90% AND score>0.62 (or score>0.68)
   - SIFT 150-300: Require CLIP≥90% AND score>0.68 (or score>0.75)
   - SIFT < 150: Keep unless composite > 0.80 (different angles)
3. Better PDQ filtering: Tier 2-3 require higher score if PDQ close to ceiling

Expected Results:
- Precision: 48.1% → 60-65% (significant reduction in false positives)
- Recall: 86.7% → ≥85% (minimal degradation, override mechanisms preserve high-confidence matches)

This script:
1. Backs up current siftfix.py
2. Creates modified version with tiered logic
3. Runs tests on test_1 through test_5
4. Outputs to test_reports_option1-4-4/
5. Restores original siftfix.py
"""

import shutil
from pathlib import Path
import subprocess
import sys

def create_tiered_logic_version():
    """Create modified siftfix.py with tiered SIFT logic"""
    siftfix_path = Path(r"C:\Users\Armaan\Desktop\autohdrtask1\siftfix.py")
    backup_path = Path(r"C:\Users\Armaan\Desktop\autohdrtask1\siftfix_backup_option1_4.py")

    # Backup original
    print("[1/4] Backing up siftfix.py...")
    shutil.copy2(siftfix_path, backup_path)
    print(f"      Backup saved to: {backup_path}")

    # Read current content
    with open(siftfix_path, 'r', encoding='utf-8') as f:
        content = f.read()

    print("[2/4] Implementing tiered SIFT logic...")

    # Update SIFT_HIGH_GATE threshold (handle both original and already-modified versions)
    if 'SIFT_HIGH_GATE = 300' in content:
        content = content.replace(
            'SIFT_HIGH_GATE = 300   # Lowered from 400 (slight angles = fewer matches)',
            'SIFT_HIGH_GATE = 500   # OPTION 1-4: Raised for better precision'
        )
    elif 'SIFT_HIGH_GATE = 500' not in content:
        # If neither 300 nor 500 exists, we need to replace whatever is there
        import re
        content = re.sub(
            r'SIFT_HIGH_GATE = \d+.*',
            'SIFT_HIGH_GATE = 500   # OPTION 1-4: Raised for better precision',
            content
        )

    # Replace the SIFT-focused decision logic (lines 587-633 approximately)
    # Find the section between the markers (handle both original and already-modified versions)
    old_logic_start_original = '        # ═══════════════════════════════════════════════════════════════════════════\n        # SIFT-FOCUSED DECISION LOGIC\n        # ═══════════════════════════════════════════════════════════════════════════'

    old_logic_start_modified = '        # ═══════════════════════════════════════════════════════════════════════════\n        # OPTION 1-4: TIERED SIFT DECISION LOGIC\n        # ═══════════════════════════════════════════════════════════════════════════'

    old_logic_end = '        # Execute decision - DROP THE FIRST/EARLIER IMAGE (keep refined shot)'

    new_tiered_logic = '''        # ═══════════════════════════════════════════════════════════════════════════
        # OPTION 1-4-3: TIERED SIFT DECISION LOGIC (PRECISION-OPTIMIZED)
        # ═══════════════════════════════════════════════════════════════════════════
        # Changes for precision improvement:
        # 1. Tier 1: Require BOTH MTB >= floor AND score >= 0.70 (not OR)
        # 2. Tier 2: Require CLIP >= 90% OR higher score threshold (0.58)
        # 3. Tier 3: Require CLIP >= 90% OR higher score threshold (0.62)
        # 4. Tier 4: Require CLIP >= 90% for ambiguous cases
        # 5. Better PDQ filtering for Tier 2-3
        # ═══════════════════════════════════════════════════════════════════════════
        trigger_metrics = []
        drop_reason = ""
        dup = False

        # CLIP floor for semantic similarity confirmation (reduces false positives)
        CLIP_CONFIRMATION_FLOOR = 90.0  # Require high semantic similarity for ambiguous cases

        # TIER 1: SIFT > 800 - Very high confidence, but require BOTH conditions
        if sift_matches > 800:
            logger.info("       → TIER 1: SIFT VERY HIGH (%d > 800) - checking safety conditions", sift_matches)
            trigger_metrics.append(f"SIFT_VERY_HIGH({sift_matches}>800)")
            # Require BOTH MTB >= floor AND score >= 0.70 (tighter than OR)
            if mtb >= mtb_floor and score >= 0.70:
                dup = True
                drop_reason = f"SIFT VERY HIGH ({sift_matches}) + MTB≥{mtb_floor} + score≥0.70"
            elif score >= 0.75:  # Very high score can override MTB
                dup = True
                drop_reason = f"SIFT VERY HIGH ({sift_matches}) + very high score {score:.2f}"
            else:
                logger.info("       → BUT safety checks failed (MTB=%.1f, score=%.2f), keeping", mtb, score)
                drop_reason = f"SIFT very high but safety checks failed"

        # TIER 2: SIFT 500-800 - High confidence with composite + CLIP confirmation
        elif sift_matches > 500:
            logger.info("       → TIER 2: SIFT HIGH (%d > 500) - checking composite + CLIP", sift_matches)
            # Require CLIP >= 90% OR score >= 0.58 (raised from 0.55)
            # Also check PDQ - if close to ceiling, require higher score
            pdq_penalty = hd >= (pdq_ceil - 5)  # Within 5 of ceiling
            score_threshold = 0.60 if pdq_penalty else 0.58
            
            if clip >= CLIP_CONFIRMATION_FLOOR and score > score_threshold:
                logger.info("       → CLIP %.1f%% ≥ 90%% + score %.2f > %.2f, DROP", clip, score, score_threshold)
                trigger_metrics.append(f"SIFT_HIGH({sift_matches}>500)+CLIP({clip:.1f}≥90)+SCORE({score:.2f}>{score_threshold})")
                dup = True
                drop_reason = f"SIFT HIGH ({sift_matches}) + CLIP {clip:.1f}% + composite {score:.2f}"
            elif score > 0.65:  # Very high score can override CLIP requirement
                logger.info("       → Score %.2f > 0.65 (very high), DROP", score)
                trigger_metrics.append(f"SIFT_HIGH({sift_matches}>500)+SCORE({score:.2f}>0.65)")
                dup = True
                drop_reason = f"SIFT HIGH ({sift_matches}) + very high composite {score:.2f}"
            else:
                logger.info("       → CLIP %.1f%% < 90%% and score %.2f ≤ %.2f, KEEP", clip, score, score_threshold)
                drop_reason = f"SIFT high but CLIP {clip:.1f}% < 90% or score {score:.2f} ≤ {score_threshold}"

        # TIER 3: SIFT 300-500 - Medium-high needs strong confirmation + CLIP
        elif 300 < sift_matches <= 500:
            logger.info("       → TIER 3: SIFT MED-HIGH (%d in 300-500) - checking composite + CLIP", sift_matches)
            # Require CLIP >= 90% OR score >= 0.62 (raised from 0.60)
            pdq_penalty = hd >= (pdq_ceil - 5)
            score_threshold = 0.65 if pdq_penalty else 0.62
            
            if clip >= CLIP_CONFIRMATION_FLOOR and score > score_threshold:
                logger.info("       → CLIP %.1f%% ≥ 90%% + score %.2f > %.2f, DROP", clip, score, score_threshold)
                trigger_metrics.append(f"SIFT_MED_HIGH({sift_matches}>300)+CLIP({clip:.1f}≥90)+SCORE({score:.2f}>{score_threshold})")
                dup = True
                drop_reason = f"SIFT MED-HIGH ({sift_matches}) + CLIP {clip:.1f}% + composite {score:.2f}"
            elif score > 0.68:  # Very high score can override CLIP requirement
                logger.info("       → Score %.2f > 0.68 (very high), DROP", score)
                trigger_metrics.append(f"SIFT_MED_HIGH({sift_matches}>300)+SCORE({score:.2f}>0.68)")
                dup = True
                drop_reason = f"SIFT MED-HIGH ({sift_matches}) + very high composite {score:.2f}"
            else:
                logger.info("       → CLIP %.1f%% < 90%% and score %.2f ≤ %.2f, KEEP", clip, score, score_threshold)
                drop_reason = f"SIFT med-high but CLIP {clip:.1f}% < 90% or score {score:.2f} ≤ {score_threshold}"

        # TIER 4: SIFT 150-300 - Ambiguous needs very strong confirmation + CLIP
        elif 150 < sift_matches <= 300:
            logger.info("       → TIER 4: SIFT AMBIGUOUS (%d in 150-300) - checking very strong composite + CLIP", sift_matches)
            # Check MTB floor and PDQ ceiling first
            if mtb < mtb_floor:
                trigger_metrics.append(f"MTB_FLOOR_FAIL({mtb:.1f}<{mtb_floor})")
                drop_reason = f"MTB < {mtb_floor}"
            elif hd >= pdq_ceil:
                trigger_metrics.append(f"PDQ_HD({hd:.0f}≥{pdq_ceil})")
                drop_reason = f"PDQ >= {pdq_ceil}"
            # Require CLIP >= 90% AND score > 0.68 (raised from 0.65)
            elif clip >= CLIP_CONFIRMATION_FLOOR and score > 0.68:
                logger.info("       → CLIP %.1f%% ≥ 90%% + score %.2f > 0.68, DROP", clip, score)
                trigger_metrics.append(f"SIFT_AMBIGUOUS({sift_matches})+CLIP({clip:.1f}≥90)+SCORE({score:.2f}>0.68)")
                dup = True
                drop_reason = f"SIFT AMBIGUOUS ({sift_matches}) + CLIP {clip:.1f}% + composite {score:.2f}"
            elif score > 0.75:  # Extreme score can override CLIP requirement
                logger.info("       → Score %.2f > 0.75 (extreme), DROP", score)
                trigger_metrics.append(f"SIFT_AMBIGUOUS({sift_matches})+SCORE({score:.2f}>0.75)")
                dup = True
                drop_reason = f"SIFT AMBIGUOUS ({sift_matches}) + extreme composite {score:.2f}"
            else:
                logger.info("       → CLIP %.1f%% < 90%% or score %.2f ≤ 0.68, KEEP", clip, score)
                drop_reason = f"SIFT ambiguous but CLIP {clip:.1f}% < 90% or score {score:.2f} ≤ 0.68"

        # TIER 5: SIFT < 150 - Different angles, keep unless extreme score
        else:  # sift_matches <= 150
            logger.info("       → TIER 5: SIFT LOW (%d ≤ 150) - different angle, likely keep", sift_matches)
            if score >= 0.80:
                logger.info("       → BUT COMPOSITE SCORE VERY HIGH (%.2f ≥ 0.80), drop anyway", score)
                trigger_metrics.append(f"SCORE_EXTREME({score:.2f}≥0.80)")
                dup = True
                drop_reason = f"SIFT low but extreme composite {score:.2f}"
            else:
                drop_reason = f"SIFT ≤ 150 (different angle)"

        # Execute decision - DROP THE FIRST/EARLIER IMAGE (keep refined shot)'''

    # Find the positions - try original marker first, then modified
    start_idx = content.find(old_logic_start_original)
    if start_idx == -1:
        start_idx = content.find(old_logic_start_modified)

    end_idx = content.find(old_logic_end, start_idx) if start_idx != -1 else -1

    if start_idx == -1 or end_idx == -1:
        raise ValueError("Could not find SIFT decision logic section to replace!")

    # Replace the logic
    content = content[:start_idx] + new_tiered_logic + '\n        ' + content[end_idx:]

    # Write updated content
    with open(siftfix_path, 'w', encoding='utf-8') as f:
        f.write(content)

    print("      ✓ Raised SIFT_HIGH_GATE: 300 → 500")
    print("      ✓ Implemented 5-tier decision logic (PRECISION-OPTIMIZED v3):")
    print("        - Tier 1: SIFT > 800 + MTB≥floor AND score≥0.70 (or score≥0.75)")
    print("        - Tier 2: SIFT 500-800 + CLIP≥90% AND score>0.58 (or score>0.65)")
    print("        - Tier 3: SIFT 300-500 + CLIP≥90% AND score>0.62 (or score>0.68)")
    print("        - Tier 4: SIFT 150-300 + CLIP≥90% AND score>0.68 (or score>0.75)")
    print("        - Tier 5: SIFT < 150 → keep (unless score > 0.80)")
    print("      ✓ Added CLIP confirmation (≥90%) to reduce false positives")
    print("      ✓ Added PDQ penalty for Tier 2-3 (within 5 of ceiling)")


def run_tests_option1_4():
    """Run tests with Option 1-4 configuration"""
    print("\n[3/4] Running tests with Option 1-4-3 configuration...")
    print("      Output folder: test_reports_option1-4-4/")
    print("      This will take several minutes...\n")

    # Update run_sift_on_tests.py to use option1-4-4 output folder
    run_script_path = Path(r"C:\Users\Armaan\Desktop\autohdrtask1\run_sift_on_tests.py")

    with open(run_script_path, 'r', encoding='utf-8') as f:
        run_content = f.read()

    # Find and update output directory
    import re
    replacement_path = r'C:\Users\Armaan\Desktop\autohdrtask1\test_reports_option1-4-4'
    # Escape backslashes for regex replacement
    escaped_path = replacement_path.replace('\\', '\\\\')
    run_content_updated = re.sub(
        r'output_dir = Path\(r"[^"]+"\)',
        f'output_dir = Path(r"{escaped_path}")',
        run_content
    )

    with open(run_script_path, 'w', encoding='utf-8') as f:
        f.write(run_content_updated)

    # Run the tests
    result = subprocess.run(
        [sys.executable, str(run_script_path)],
        capture_output=False,
        text=True
    )

    # Restore original output directory
    with open(run_script_path, 'w', encoding='utf-8') as f:
        f.write(run_content)

    return result.returncode == 0


def restore_original():
    """Restore original siftfix.py"""
    print("\n[4/4] Restoring original siftfix.py...")
    siftfix_path = Path(r"C:\Users\Armaan\Desktop\autohdrtask1\siftfix.py")
    backup_path = Path(r"C:\Users\Armaan\Desktop\autohdrtask1\siftfix_backup_option1_4.py")

    shutil.copy2(backup_path, siftfix_path)
    print(f"      Restored from: {backup_path}")


def main():
    print("=" * 70)
    print("OPTION 1-4-3: Precision-Optimized Tiered SIFT Logic")
    print("=" * 70)
    print("\nGoal: Improve precision (48.1% → 60-65%) while maintaining recall (86.7% → ≥85%)")
    print("\nKey features:")
    print("  - CLIP≥90% confirmation required for ambiguous cases")
    print("  - Stricter Tier 1 (AND logic instead of OR)")
    print("  - Better PDQ filtering")
    print("  - Override mechanisms preserve recall")
    print()

    try:
        # Create modified version with tiered logic
        create_tiered_logic_version()

        # Run tests
        success = run_tests_option1_4()

        # Restore original
        restore_original()

        if success:
            print("\n" + "=" * 70)
            print("OPTION 1-4-3 COMPLETE!")
            print("=" * 70)
            print("\nResults saved to: C:\\Users\\Armaan\\Desktop\\autohdrtask1\\test_reports_option1-4-4\\")
            print("\nNext steps:")
            print("1. Review the markdown reports in test_reports_option1-4-4/")
            print("2. Check visualizations in test_reports_option1-4-4/visualizations/")
            print("3. Run: python compare_groundtruth_results.py test_1 (through test_5)")
            print("4. Compare precision & recall against ground truth")
            print("5. Expected improvements:")
            print("   - Precision: 48.1% → 60-65%")
            print("   - Recall: 86.7% → ≥85%")
            print("\nKey improvements:")
            print("   - CLIP≥90% requirement reduces false positives")
            print("   - Stricter Tier 1 (AND logic) prevents high-SIFT false positives")
            print("   - Override mechanisms preserve recall for high-confidence matches")
        else:
            print("\n[ERROR] Tests failed. Check output above.")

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
