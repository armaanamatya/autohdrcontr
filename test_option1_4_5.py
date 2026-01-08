"""
Option 1-4-5: Balanced Precision-Recall Tiered SIFT Logic

This script implements improvements based on FINAL_GROUNDTRUTH_ANALYSIS.md:
1. Lowered CLIP threshold: 90% → 85% (catches more legitimate duplicates)
2. Lowered Tier 3 score threshold: 0.62 → 0.60 (catches cases like DSC06067)
3. Fixed error messages to accurately reflect which condition failed
4. Better override logic to preserve recall

Key changes from Option 1-4-4:
- CLIP_CONFIRMATION_FLOOR: 90.0 → 85.0
- Tier 3 score threshold: 0.62 → 0.60 (base), 0.65 → 0.63 (with PDQ penalty)
- Improved error messages showing actual failed condition
- Better override thresholds to catch edge cases

Expected Results:
- Precision: ~52-55% → ~55-60% (maintain or slightly improve)
- Recall: ~50-53% → ~70-80% (significant improvement)
- F1-Score: ~51-54% → ~62-68% (balanced improvement)

This script:
1. Backs up current siftfix.py
2. Creates modified version with improved tiered logic
3. Runs tests on test_1 through test_5
4. Outputs to test_reports_option1-4-5/
5. Restores original siftfix.py
"""

import shutil
from pathlib import Path
import subprocess
import sys

def create_tiered_logic_version():
    """Create modified siftfix.py with improved tiered SIFT logic"""
    siftfix_path = Path(r"C:\Users\Armaan\Desktop\autohdrtask1\siftfix.py")
    backup_path = Path(r"C:\Users\Armaan\Desktop\autohdrtask1\siftfix_backup_option1_4.py")

    # Backup original
    print("[1/4] Backing up siftfix.py...")
    shutil.copy2(siftfix_path, backup_path)
    print(f"      Backup saved to: {backup_path}")

    # Read current content
    with open(siftfix_path, 'r', encoding='utf-8') as f:
        content = f.read()

    print("[2/4] Implementing improved tiered SIFT logic (Option 1-4-5)...")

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

    # Replace the SIFT-focused decision logic
    # Find the section between the markers (handle both original and already-modified versions)
    old_logic_start_original = '        # ═══════════════════════════════════════════════════════════════════════════\n        # SIFT-FOCUSED DECISION LOGIC\n        # ═══════════════════════════════════════════════════════════════════════════'

    old_logic_start_modified = '        # ═══════════════════════════════════════════════════════════════════════════\n        # OPTION 1-4: TIERED SIFT DECISION LOGIC\n        # ═══════════════════════════════════════════════════════════════════════════'

    old_logic_end = '        # Execute decision - DROP THE FIRST/EARLIER IMAGE (keep refined shot)'

    new_tiered_logic = '''        # ═══════════════════════════════════════════════════════════════════════════
        # OPTION 1-4-5: BALANCED PRECISION-RECALL TIERED SIFT LOGIC
        # ═══════════════════════════════════════════════════════════════════════════
        # Improvements based on FINAL_GROUNDTRUTH_ANALYSIS.md:
        # 1. BALANCED APPROACH: CLIP as confidence modifier, not hard gate
        #    - High CLIP (≥90%) allows lower score threshold (flexible combinations)
        #    - Moderate CLIP (≥85%) requires good score (balanced evidence)
        #    - Very high score can override CLIP requirement (preserves recall)
        #    - This balances precision (requires strong evidence) with recall (flexible combinations)
        # 2. Tier 3 score threshold lowered: 0.62 → 0.60 (catches cases like DSC06067)
        # 3. Fixed error messages to show actual failed condition
        # 4. Better override logic to preserve recall
        # ═══════════════════════════════════════════════════════════════════════════
        trigger_metrics = []
        drop_reason = ""
        dup = False

        # BALANCED APPROACH: Use CLIP as confidence modifier, not hard gate
        # High CLIP allows lower score threshold, high score allows lower CLIP threshold
        # This balances precision (requires strong evidence) with recall (flexible combinations)
        CLIP_STRONG = 90.0   # Strong semantic similarity
        CLIP_MODERATE = 85.0 # Moderate semantic similarity
        CLIP_WEAK = 80.0     # Weak but acceptable semantic similarity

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
                # Accurate error message showing which condition failed
                failed_conditions = []
                if mtb < mtb_floor:
                    failed_conditions.append(f"MTB={mtb:.1f}<{mtb_floor}")
                if score < 0.70:
                    failed_conditions.append(f"score={score:.2f}<0.70")
                logger.info("       → BUT safety checks failed (%s), keeping", ", ".join(failed_conditions))
                drop_reason = f"SIFT very high but safety checks failed ({', '.join(failed_conditions)})"

        # TIER 2: SIFT 500-800 - High confidence with balanced CLIP/score requirements
        elif sift_matches > 500:
            logger.info("       → TIER 2: SIFT HIGH (%d > 500) - checking balanced CLIP/score", sift_matches)
            # BALANCED: High CLIP OR high score can trigger (with different thresholds)
            # Also check PDQ - if close to ceiling, require higher score
            pdq_penalty = hd >= (pdq_ceil - 5)  # Within 5 of ceiling
            base_score_threshold = 0.60 if pdq_penalty else 0.58
            
            # Option 1: Strong CLIP (≥90%) + moderate score (>0.55)
            # Option 2: Moderate CLIP (≥85%) + good score (>0.58)
            # Option 3: Very high score (>0.65) regardless of CLIP
            if clip >= CLIP_STRONG and score > 0.55:
                logger.info("       → CLIP %.1f%% ≥ 90%% + score %.2f > 0.55, DROP", clip, score)
                trigger_metrics.append(f"SIFT_HIGH({sift_matches}>500)+CLIP({clip:.1f}≥90)+SCORE({score:.2f}>0.55)")
                dup = True
                drop_reason = f"SIFT HIGH ({sift_matches}) + strong CLIP {clip:.1f}% + score {score:.2f}"
            elif clip >= CLIP_MODERATE and score > base_score_threshold:
                logger.info("       → CLIP %.1f%% ≥ 85%% + score %.2f > %.2f, DROP", clip, score, base_score_threshold)
                trigger_metrics.append(f"SIFT_HIGH({sift_matches}>500)+CLIP({clip:.1f}≥85)+SCORE({score:.2f}>{base_score_threshold})")
                dup = True
                drop_reason = f"SIFT HIGH ({sift_matches}) + CLIP {clip:.1f}% + score {score:.2f}"
            elif score > 0.65:  # Very high score can override CLIP requirement
                logger.info("       → Score %.2f > 0.65 (very high), DROP", score)
                trigger_metrics.append(f"SIFT_HIGH({sift_matches}>500)+SCORE({score:.2f}>0.65)")
                dup = True
                drop_reason = f"SIFT HIGH ({sift_matches}) + very high composite {score:.2f}"
            else:
                # Accurate error message showing which condition failed
                failed_conditions = []
                if clip < CLIP_MODERATE:
                    failed_conditions.append(f"CLIP={clip:.1f}%<85%")
                if score <= base_score_threshold:
                    failed_conditions.append(f"score={score:.2f}≤{base_score_threshold:.2f}")
                logger.info("       → Conditions not met (%s), KEEP", ", ".join(failed_conditions))
                drop_reason = f"SIFT high but {' and '.join(failed_conditions)}"

        # TIER 3: SIFT 300-500 - Medium-high with balanced CLIP/score requirements
        elif 300 < sift_matches <= 500:
            logger.info("       → TIER 3: SIFT MED-HIGH (%d in 300-500) - checking balanced CLIP/score", sift_matches)
            # BALANCED: High CLIP OR high score can trigger (catches DSC06067: CLIP 96.2%, score 0.613)
            pdq_penalty = hd >= (pdq_ceil - 5)
            base_score_threshold = 0.63 if pdq_penalty else 0.60  # Lowered from 0.65/0.62
            
            # Option 1: Strong CLIP (≥90%) + moderate score (>0.58)
            # Option 2: Moderate CLIP (≥85%) + good score (>0.60)
            # Option 3: Very high score (>0.68) regardless of CLIP
            if clip >= CLIP_STRONG and score > 0.58:
                logger.info("       → CLIP %.1f%% ≥ 90%% + score %.2f > 0.58, DROP", clip, score)
                trigger_metrics.append(f"SIFT_MED_HIGH({sift_matches}>300)+CLIP({clip:.1f}≥90)+SCORE({score:.2f}>0.58)")
                dup = True
                drop_reason = f"SIFT MED-HIGH ({sift_matches}) + strong CLIP {clip:.1f}% + score {score:.2f}"
            elif clip >= CLIP_MODERATE and score > base_score_threshold:
                logger.info("       → CLIP %.1f%% ≥ 85%% + score %.2f > %.2f, DROP", clip, score, base_score_threshold)
                trigger_metrics.append(f"SIFT_MED_HIGH({sift_matches}>300)+CLIP({clip:.1f}≥85)+SCORE({score:.2f}>{base_score_threshold})")
                dup = True
                drop_reason = f"SIFT MED-HIGH ({sift_matches}) + CLIP {clip:.1f}% + score {score:.2f}"
            elif score > 0.68:  # Very high score can override CLIP requirement
                logger.info("       → Score %.2f > 0.68 (very high), DROP", score)
                trigger_metrics.append(f"SIFT_MED_HIGH({sift_matches}>300)+SCORE({score:.2f}>0.68)")
                dup = True
                drop_reason = f"SIFT MED-HIGH ({sift_matches}) + very high composite {score:.2f}"
            else:
                # Accurate error message showing which condition failed
                failed_conditions = []
                if clip < CLIP_MODERATE:
                    failed_conditions.append(f"CLIP={clip:.1f}%<85%")
                if score <= base_score_threshold:
                    failed_conditions.append(f"score={score:.2f}≤{base_score_threshold:.2f}")
                logger.info("       → Conditions not met (%s), KEEP", ", ".join(failed_conditions))
                drop_reason = f"SIFT med-high but {' and '.join(failed_conditions)}"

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
            # BALANCED: High CLIP OR high score can trigger
            elif clip >= CLIP_STRONG and score > 0.65:
                logger.info("       → CLIP %.1f%% ≥ 90%% + score %.2f > 0.65, DROP", clip, score)
                trigger_metrics.append(f"SIFT_AMBIGUOUS({sift_matches})+CLIP({clip:.1f}≥90)+SCORE({score:.2f}>0.65)")
                dup = True
                drop_reason = f"SIFT AMBIGUOUS ({sift_matches}) + strong CLIP {clip:.1f}% + score {score:.2f}"
            elif clip >= CLIP_MODERATE and score > 0.68:
                logger.info("       → CLIP %.1f%% ≥ 85%% + score %.2f > 0.68, DROP", clip, score)
                trigger_metrics.append(f"SIFT_AMBIGUOUS({sift_matches})+CLIP({clip:.1f}≥85)+SCORE({score:.2f}>0.68)")
                dup = True
                drop_reason = f"SIFT AMBIGUOUS ({sift_matches}) + CLIP {clip:.1f}% + score {score:.2f}"
            elif score > 0.75:  # Extreme score can override CLIP requirement
                logger.info("       → Score %.2f > 0.75 (extreme), DROP", score)
                trigger_metrics.append(f"SIFT_AMBIGUOUS({sift_matches})+SCORE({score:.2f}>0.75)")
                dup = True
                drop_reason = f"SIFT AMBIGUOUS ({sift_matches}) + extreme composite {score:.2f}"
            else:
                # Accurate error message showing which condition failed
                failed_conditions = []
                if clip < CLIP_MODERATE:
                    failed_conditions.append(f"CLIP={clip:.1f}%<85%")
                if score <= 0.68:
                    failed_conditions.append(f"score={score:.2f}≤0.68")
                logger.info("       → Conditions not met (%s), KEEP", ", ".join(failed_conditions))
                drop_reason = f"SIFT ambiguous but {' and '.join(failed_conditions)}"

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
    print("      ✓ Implemented 5-tier decision logic (BALANCED PRECISION-RECALL v5):")
    print("        - Tier 1: SIFT > 800 + MTB≥floor AND score≥0.70 (or score≥0.75)")
    print("        - Tier 2: SIFT 500-800 + (CLIP≥90%+score>0.55 OR CLIP≥85%+score>0.58 OR score>0.65)")
    print("        - Tier 3: SIFT 300-500 + (CLIP≥90%+score>0.58 OR CLIP≥85%+score>0.60 OR score>0.68)")
    print("        - Tier 4: SIFT 150-300 + (CLIP≥90%+score>0.65 OR CLIP≥85%+score>0.68 OR score>0.75)")
    print("        - Tier 5: SIFT < 150 → keep (unless score > 0.80)")
    print("      ✓ BALANCED CLIP/SCORE: High CLIP allows lower score, high score allows lower CLIP")
    print("      ✓ Lowered Tier 3 score threshold (0.60 instead of 0.62) to catch edge cases")
    print("      ✓ Fixed error messages to show actual failed conditions")
    print("      ✓ Added PDQ penalty for Tier 2-3 (within 5 of ceiling)")


def run_tests_option1_4_5():
    """Run tests with Option 1-4-5 configuration"""
    print("\n[3/4] Running tests with Option 1-4-5 configuration...")
    print("      Output folder: test_reports_option1-4-5/")
    print("      This will take several minutes...\n")

    # Update run_sift_on_tests.py to use option1-4-5 output folder
    run_script_path = Path(r"C:\Users\Armaan\Desktop\autohdrtask1\run_sift_on_tests.py")

    with open(run_script_path, 'r', encoding='utf-8') as f:
        run_content = f.read()

    # Find and update output directory
    import re
    replacement_path = r'C:\Users\Armaan\Desktop\autohdrtask1\test_reports_option1-4-5'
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
    print("OPTION 1-4-5: Balanced Precision-Recall Tiered SIFT Logic")
    print("=" * 70)
    print("\nGoal: Improve recall (50-53% → 70-80%) while maintaining precision (52-55% → 55-60%)")
    print("\nKey improvements from Option 1-4-4:")
    print("  - BALANCED APPROACH: CLIP as confidence modifier, not hard gate")
    print("    → High CLIP (≥90%) allows lower score threshold (flexible combinations)")
    print("    → Moderate CLIP (≥85%) requires good score (balanced evidence)")
    print("    → Very high score can override CLIP (preserves recall)")
    print("    → This balances precision (strong evidence) with recall (flexible combinations)")
    print("  - Tier 3 score threshold lowered: 0.62 → 0.60 (catches cases like DSC06067)")
    print("  - Fixed error messages to show actual failed conditions")
    print("  - Better override logic to preserve recall")
    print()

    try:
        # Create modified version with improved tiered logic
        create_tiered_logic_version()

        # Run tests
        success = run_tests_option1_4_5()

        # Restore original
        restore_original()

        if success:
            print("\n" + "=" * 70)
            print("OPTION 1-4-5 COMPLETE!")
            print("=" * 70)
            print("\nResults saved to: C:\\Users\\Armaan\\Desktop\\autohdrtask1\\test_reports_option1-4-5\\")
            print("\nNext steps:")
            print("1. Review the markdown reports in test_reports_option1-4-5/")
            print("2. Check visualizations in test_reports_option1-4-5/visualizations/")
            print("3. Run: python compare_groundtruth_results.py test_1 (through test_5)")
            print("4. Compare precision & recall against ground truth")
            print("5. Expected improvements:")
            print("   - Precision: ~52-55% → ~55-60% (maintain or slightly improve)")
            print("   - Recall: ~50-53% → ~70-80% (significant improvement)")
            print("   - F1-Score: ~51-54% → ~62-68% (balanced improvement)")
            print("\nKey improvements:")
            print("   - BALANCED CLIP/SCORE: High CLIP allows lower score, high score allows lower CLIP")
            print("   - Lowered Tier 3 threshold (0.60) catches edge cases like DSC06067")
            print("   - Better error messages help diagnose issues")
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

