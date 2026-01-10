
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
    print(f"\n{'='*70}")
    print(f"Running {test_name}")
    print('='*70)

    input_dir = Path(r"C:\Users\Armaan\Desktop\autohdrtask1") / test_name
    output_dir = Path(r"C:\Users\Armaan\Desktop\autohdrtask1\test_reports_optionc")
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

    print(f"\n{'='*70}")
    print("Option C tests complete!")
    print('='*70)
    print(f"\nResults saved to: test_reports_optionc/")
