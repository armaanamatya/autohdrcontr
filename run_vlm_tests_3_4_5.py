"""
Run VLM duplicate detection on test_3, test_4, and test_5.
"""

import subprocess
import sys
from pathlib import Path

def run_test(test_folder: str) -> bool:
    """Run VLM detection on a test folder."""
    print(f"\n{'='*60}")
    print(f"Running VLM detection on {test_folder}")
    print(f"{'='*60}\n")
    
    try:
        result = subprocess.run(
            [sys.executable, "run_vlm_openai_test1.py", test_folder],
            check=True,
            capture_output=False
        )
        print(f"\n✓ Completed {test_folder}")
        return True
    except subprocess.CalledProcessError as e:
        print(f"\n✗ Error running {test_folder}: {e}")
        return False
    except KeyboardInterrupt:
        print(f"\n⚠ Interrupted during {test_folder}")
        return False

if __name__ == "__main__":
    tests = ["test_3", "test_4", "test_5"]
    
    print("Starting VLM duplicate detection on test_3, test_4, and test_5")
    print("This will process all adjacent image pairs sequentially")
    print("\nEstimated costs:")
    print("  - test_3: ~$0.16 - $0.24 (8 pairs)")
    print("  - test_4: ~$1.60 - $2.40 (80 pairs)")
    print("  - test_5: ~$1.16 - $1.74 (58 pairs)")
    print("  - Total: ~$2.92 - $4.38")
    print("\nPress Ctrl+C to cancel at any time\n")
    
    results = {}
    for test in tests:
        success = run_test(test)
        results[test] = success
        
        if not success:
            print(f"\nStopping after {test} due to error.")
            break
    
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    for test, success in results.items():
        status = "✓ Completed" if success else "✗ Failed"
        print(f"  {test}: {status}")
    
    print("\nAll results saved to:")
    for test in tests:
        if results.get(test):
            print(f"  - vlm_openai_{test}_results.json")
