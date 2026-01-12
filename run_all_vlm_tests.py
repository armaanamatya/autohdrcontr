"""
Run VLM duplicate detection on all 5 test folders with improved prompts,
then visualize the results.

Usage:
    python run_all_vlm_tests.py
"""

import subprocess
import sys
from pathlib import Path

# Output directory for all results
OUTPUT_DIR = Path("openairesults")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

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

def estimate_costs():
    """Estimate costs for all tests."""
    costs = {}
    total_pairs = 0
    
    test_folders = ["test_1", "test_2", "test_3", "test_4", "test_5"]
    
    for test_folder in test_folders:
        folder = Path(test_folder)
        if not folder.exists():
            continue
            
        image_extensions = {'.jpg', '.jpeg', '.png', '.webp', '.gif'}
        images = [f for f in folder.iterdir() 
                 if f.is_file() and f.suffix.lower() in image_extensions]
        num_pairs = len(images) - 1
        total_pairs += num_pairs
        
        cost_low = num_pairs * 0.02
        cost_high = num_pairs * 0.03
        costs[test_folder] = {
            'pairs': num_pairs,
            'cost_low': cost_low,
            'cost_high': cost_high
        }
    
    return costs, total_pairs

if __name__ == "__main__":
    test_folders = ["test_1", "test_2", "test_3", "test_4", "test_5"]
    
    print("="*60)
    print("VLM Duplicate Detection - All Tests")
    print("Using Improved Prompts (Option A)")
    print("="*60)
    
    # Estimate costs
    costs, total_pairs = estimate_costs()
    
    print("\nEstimated costs:")
    total_cost_low = 0
    total_cost_high = 0
    for test_folder in test_folders:
        if test_folder in costs:
            cost_info = costs[test_folder]
            total_cost_low += cost_info['cost_low']
            total_cost_high += cost_info['cost_high']
            print(f"  - {test_folder}: ~${cost_info['cost_low']:.2f} - ${cost_info['cost_high']:.2f} ({cost_info['pairs']} pairs)")
    
    print(f"\n  Total: ~${total_cost_low:.2f} - ${total_cost_high:.2f} ({total_pairs} pairs)")
    print("\nThis will process all adjacent image pairs sequentially")
    print("Press Ctrl+C to cancel at any time\n")
    
    # Run all tests
    results = {}
    for test_folder in test_folders:
        folder = Path(test_folder)
        if not folder.exists():
            print(f"\n⚠ Warning: {test_folder} does not exist, skipping...")
            results[test_folder] = False
            continue
            
        success = run_test(test_folder)
        results[test_folder] = success
        
        if not success:
            print(f"\nStopping after {test_folder} due to error.")
            break
    
    # Summary
    print(f"\n{'='*60}")
    print("TEST EXECUTION SUMMARY")
    print(f"{'='*60}")
    for test_folder, success in results.items():
        status = "✓ Completed" if success else "✗ Failed/Skipped"
        print(f"  {test_folder}: {status}")
    
    # Check which result files were created
    print(f"\nResult files created in {OUTPUT_DIR}/:")
    result_files = []
    for test_folder in test_folders:
        # Try both naming conventions with improvedprompt
        file1 = OUTPUT_DIR / f"vlm_openai_{test_folder}_improvedprompt_results.json"
        file2 = OUTPUT_DIR / f"vlm_openai_{test_folder.replace('_', '')}_improvedprompt_results.json"
        
        if file1.exists():
            result_files.append(str(file1))
            print(f"  ✓ {file1.name}")
        elif file2.exists():
            result_files.append(str(file2))
            print(f"  ✓ {file2.name}")
        else:
            print(f"  ✗ {test_folder} (not found)")
    
    if result_files:
        print(f"\n{'='*60}")
        print("RUNNING VISUALIZATION")
        print(f"{'='*60}\n")
        
        try:
            subprocess.run(
                [sys.executable, "visualize_vlm_results.py"],
                check=True
            )
            print("\n✓ Visualization completed!")
        except subprocess.CalledProcessError as e:
            print(f"\n✗ Error during visualization: {e}")
        except FileNotFoundError:
            print("\n✗ visualize_vlm_results.py not found!")
    else:
        print("\n⚠ No result files found. Visualization skipped.")
