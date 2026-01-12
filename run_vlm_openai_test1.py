"""
Run VLM duplicate detection using OpenAI GPT-4 Vision on test folders.
Compares adjacent images sequentially and marks which would be dropped.

Usage:
    python run_vlm_openai_test1.py [test_folder]
    
Example:
    python run_vlm_openai_test1.py test_1
    python run_vlm_openai_test1.py test_2
"""

import os
import json
from pathlib import Path
from dotenv import load_dotenv
from vlm_duplicate_openai import check_duplicates_with_gpt4v

# Load environment variables from .env file
load_dotenv()

# Output directory for results
OUTPUT_DIR = Path("openairesults")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Ground truth: images that should be dropped (first image in duplicate pairs)
GROUND_TRUTH_DROPS = {
    "test_1": [
        "044_duplicate.jpg",  # Should be dropped (next is 049.jpg)
        "149_duplicate.jpg",  # Should be dropped (next is 154.jpg)
        "159_duplicate.jpg",  # Should be dropped (next is 164.jpg)
    ],
    "test_2": [
        "0074_duplicate.jpg",  # Should be dropped (next is 0079.jpg)
        "0099_duplicate.jpg",  # Should be dropped (next is 0104_duplicate.jpg)
        "0104_duplicate.jpg",  # Should be dropped (next is 0109.jpg)
        "0224_duplicate.jpg",  # Should be dropped (next is 0229.jpg)
    ],
    "test_3": [
        "004_duplicate.jpg",  # Should be dropped (next is 009.jpg)
    ],
    "test_4": [
        "DSC06002_duplicate.jpg",  # Should be dropped (next is DSC06007.jpg)
        "DSC06022_duplicate.jpg",  # Should be dropped (next is DSC06027.jpg)
        "DSC06067_duplicate.jpg",  # Should be dropped (next is DSC06072.jpg)
        "DSC06077_duplicate.jpg",  # Should be dropped (next is DSC06082.jpg)
        "DSC06087_duplicate.jpg",  # Should be dropped (next is DSC06092.jpg)
        "DSC06107_duplicate.jpg",  # Should be dropped (next is DSC06112.jpg)
        "DSC06127_duplicate.jpg",  # Should be dropped (next is DSC06132.jpg)
        "DSC06157_duplicate.jpg",  # Should be dropped (next is DSC06162.jpg)
        "DSC06204_duplicate.jpg",  # Should be dropped (next is DSC06209.jpg)
        "DSC06256_duplicate.jpg",  # Should be dropped (next is DSC06261.jpg)
        "DSC06311_duplicate.jpg",  # Should be dropped (next is DSC06316.jpg)
        "DSC06356_duplicate.jpg",  # Should be dropped (next is DSC06361.jpg)
        "DSC06371_duplicate.jpg",  # Should be dropped (next is DSC06376.jpg)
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

def should_drop_image1(img1_name: str, ground_truth_drops: list) -> bool:
    """Check if image1 should be dropped according to ground truth."""
    return img1_name in ground_truth_drops

def calculate_metrics(detected_drops: list, ground_truth_drops: list) -> dict:
    """
    Calculate precision, recall, and other metrics.
    
    Args:
        detected_drops: List of image names that would be dropped
        ground_truth_drops: List of image names that should be dropped
        
    Returns:
        dict with metrics
    """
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
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "precision": precision,
        "recall": recall,
        "f1_score": f1_score,
        "tp_images": sorted(list(true_positives)),
        "fp_images": sorted(list(false_positives)),
        "fn_images": sorted(list(false_negatives))
    }

def run_vlm_on_adjacent_pairs(folder_path: str, output_file: str) -> dict:
    """
    Run VLM duplicate detection on adjacent image pairs sequentially.
    Compares image[i] with image[i+1] and marks image[i] for dropping if duplicate.
    
    Args:
        folder_path: Path to folder containing images
        output_file: Path to save results JSON
        
    Returns:
        dict with results summary and metrics
    """
    folder = Path(folder_path)
    folder_name = folder.name
    
    # Get ground truth for this folder
    if folder_name not in GROUND_TRUTH_DROPS:
        raise ValueError(f"No ground truth drops defined for {folder_name}")
    
    ground_truth_drops = GROUND_TRUTH_DROPS[folder_name]
    
    # Get all image files
    image_extensions = {'.jpg', '.jpeg', '.png', '.webp', '.gif'}
    images = sorted([
        f for f in folder.iterdir() 
        if f.is_file() and f.suffix.lower() in image_extensions
    ])
    
    print(f"Found {len(images)} images in {folder_path}")
    print(f"Ground truth images to drop: {len(ground_truth_drops)}")
    print(f"Total adjacent pairs to analyze: {len(images) - 1}")
    print()
    
    # Generate adjacent pairs (i, i+1)
    pairs = [(images[i], images[i+1]) for i in range(len(images) - 1)]
    
    results = {
        "folder": str(folder_path),
        "total_images": len(images),
        "total_pairs": len(pairs),
        "ground_truth_drops": len(ground_truth_drops),
        "images_to_drop": [],
        "images_to_keep": [],
        "errors": [],
        "all_results": []
    }
    
    detected_drops = []
    duplicates_found = 0
    
    for i, (img1, img2) in enumerate(pairs):
        print(f"\n[{i+1}/{len(pairs)}] Comparing: {img1.name} vs {img2.name}")
        
        try:
            result = check_duplicates_with_gpt4v(str(img1), str(img2))
            result['image1'] = img1.name
            result['image2'] = img2.name
            results['all_results'].append(result)
            
            is_dup = result.get('is_duplicate', False)
            confidence = result.get('confidence', 0)
            reasoning = result.get('reasoning', 'N/A')
            should_drop = should_drop_image1(img1.name, ground_truth_drops)
            
            status = "✓ SHOULD DROP" if should_drop else ""
            print(f"  -> Duplicate: {is_dup} (confidence: {confidence}) {status}")
            print(f"  -> Reasoning: {reasoning[:100]}..." if len(reasoning) > 100 else f"  -> Reasoning: {reasoning}")
            
            if is_dup:
                duplicates_found += 1
                detected_drops.append(img1.name)
                print(f"  -> Would DROP: {img1.name}")
                results['images_to_drop'].append({
                    'image': img1.name,
                    'next_image': img2.name,
                    'confidence': confidence,
                    'reasoning': reasoning,
                    'is_ground_truth': should_drop
                })
            else:
                results['images_to_keep'].append({
                    'image': img1.name,
                    'next_image': img2.name,
                    'confidence': confidence,
                    'is_ground_truth': not should_drop
                })
                
        except Exception as e:
            print(f"  -> ERROR: {e}")
            results['errors'].append({
                'image1': img1.name,
                'image2': img2.name,
                'error': str(e)
            })
    
    # Calculate metrics
    metrics = calculate_metrics(detected_drops, ground_truth_drops)
    results['metrics'] = metrics
    
    # Summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    print(f"Total images: {len(images)}")
    print(f"Total adjacent pairs analyzed: {len(pairs)}")
    print(f"Images that would be dropped: {duplicates_found}")
    print(f"Ground truth images to drop: {len(ground_truth_drops)}")
    print(f"Errors: {len(results['errors'])}")
    
    print("\n" + "="*60)
    print("METRICS")
    print("="*60)
    print(f"True Positives (TP): {metrics['true_positives']}")
    print(f"False Positives (FP): {metrics['false_positives']}")
    print(f"False Negatives (FN): {metrics['false_negatives']}")
    print(f"\nPrecision: {metrics['precision']:.4f} ({metrics['precision']*100:.2f}%)")
    print(f"Recall: {metrics['recall']:.4f} ({metrics['recall']*100:.2f}%)")
    print(f"F1 Score: {metrics['f1_score']:.4f}")
    
    if metrics['tp_images']:
        print("\nTrue Positives (correctly identified for dropping):")
        for img in metrics['tp_images']:
            print(f"  ✓ {img}")
    
    if metrics['fp_images']:
        print("\nFalse Positives (incorrectly marked for dropping):")
        for img in metrics['fp_images']:
            print(f"  ✗ {img}")
    
    if metrics['fn_images']:
        print("\nFalse Negatives (missed images that should be dropped):")
        for img in metrics['fn_images']:
            print(f"  ✗ {img}")
    
    # Save results
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to: {output_file}")
    
    return results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Run VLM duplicate detection on test folder')
    parser.add_argument('folder', nargs='?', default='test_1', help='Test folder to analyze (default: test_1)')
    args = parser.parse_args()
    
    # Check for API key
    api_key = os.getenv('OPENAI_API_KEY')
    if not api_key:
        print("ERROR: OPENAI_API_KEY environment variable not set!")
        print("Make sure it's in your .env file or set as environment variable")
        exit(1)
    
    # Run on specified folder - adjacent pairs only
    folder_path = args.folder
    output_file = OUTPUT_DIR / f"vlm_openai_{folder_path}_improvedprompt_results.json"
    
    # Calculate cost estimate (adjacent pairs only)
    folder = Path(folder_path)
    if not folder.exists():
        print(f"ERROR: Folder '{folder_path}' does not exist!")
        exit(1)
    
    image_extensions = {'.jpg', '.jpeg', '.png', '.webp', '.gif'}
    images = [f for f in folder.iterdir() if f.is_file() and f.suffix.lower() in image_extensions]
    num_pairs = len(images) - 1  # Adjacent pairs only
    cost_low = num_pairs * 0.02
    cost_high = num_pairs * 0.03
    
    print(f"This will analyze ADJACENT image pairs in {folder_path} (sequential comparison).")
    print(f"Total adjacent pairs: {num_pairs}")
    print(f"Estimated cost: ${cost_low:.2f} - ${cost_high:.2f}")
    print()
    
    run_vlm_on_adjacent_pairs(folder_path, output_file)
