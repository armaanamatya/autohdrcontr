"""
VLM Pairwise Duplicate Detection - Option 3

This approach compares each image to its immediate neighbors (sorted alphabetically)
to detect duplicates. This is more precise than canvas approach because:
1. Each comparison is focused on just 2 images
2. The VLM can give more detailed analysis per pair
3. Better at catching duplicates that might be missed in crowded canvases
"""

import base64
import os
import json
from pathlib import Path
from typing import Optional
from PIL import Image
from io import BytesIO
from dotenv import load_dotenv
from openai import OpenAI
from collections import defaultdict

load_dotenv()


def encode_image_to_base64(image_path: str, max_size: int = 1024) -> str:
    """Encode image file to base64 string with optional resizing."""
    img = Image.open(image_path)
    
    # Resize if too large
    if max(img.size) > max_size:
        ratio = max_size / max(img.size)
        new_size = (int(img.size[0] * ratio), int(img.size[1] * ratio))
        img = img.resize(new_size, Image.Resampling.LANCZOS)
    
    # Convert to RGB if necessary
    if img.mode in ('RGBA', 'P'):
        img = img.convert('RGB')
    
    buffer = BytesIO()
    img.save(buffer, format='JPEG', quality=85)
    buffer.seek(0)
    return base64.b64encode(buffer.read()).decode('utf-8')


def create_comparison_image(
    image_path_1: str,
    image_path_2: str,
    canvas_width: int = 1200
) -> str:
    """
    Create a side-by-side comparison image of two photos.
    
    Args:
        image_path_1: Path to first image
        image_path_2: Path to second image
        canvas_width: Total width of the canvas
        
    Returns:
        Base64 encoded comparison image
    """
    from PIL import ImageDraw, ImageFont
    
    img1 = Image.open(image_path_1)
    img2 = Image.open(image_path_2)
    
    # Calculate dimensions
    single_width = canvas_width // 2 - 10
    single_height = int(single_width * 0.75)
    
    # Resize images
    img1.thumbnail((single_width, single_height), Image.Resampling.LANCZOS)
    img2.thumbnail((single_width, single_height), Image.Resampling.LANCZOS)
    
    # Create canvas
    label_height = 40
    canvas_height = single_height + label_height + 20
    canvas = Image.new('RGB', (canvas_width, canvas_height), color=(30, 30, 30))
    draw = ImageDraw.Draw(canvas)
    
    # Try to load a font
    try:
        font = ImageFont.truetype("arial.ttf", 28)
        small_font = ImageFont.truetype("arial.ttf", 14)
    except OSError:
        font = ImageFont.load_default()
        small_font = font
    
    # Paste images
    x1 = 5
    x2 = canvas_width // 2 + 5
    y = 40
    
    canvas.paste(img1, (x1, y))
    canvas.paste(img2, (x2, y))
    
    # Draw labels
    draw.rectangle([x1, 5, x1 + 40, 35], fill=(220, 50, 50))
    draw.text((x1 + 10, 8), "A", fill=(255, 255, 255), font=font)
    
    draw.rectangle([x2, 5, x2 + 40, 35], fill=(50, 50, 220))
    draw.text((x2 + 10, 8), "B", fill=(255, 255, 255), font=font)
    
    # Draw filenames at bottom
    name1 = Path(image_path_1).name
    name2 = Path(image_path_2).name
    draw.text((x1, canvas_height - label_height + 5), f"A: {name1[:40]}", fill=(200, 200, 200), font=small_font)
    draw.text((x2, canvas_height - label_height + 5), f"B: {name2[:40]}", fill=(200, 200, 200), font=small_font)
    
    # Convert to base64
    buffer = BytesIO()
    canvas.save(buffer, format='JPEG', quality=85)
    buffer.seek(0)
    
    return base64.b64encode(buffer.read()).decode('utf-8')


def compare_image_pair(
    image_path_1: str,
    image_path_2: str,
    client: OpenAI,
    save_comparison: Optional[str] = None
) -> dict:
    """
    Compare two images and determine if they are duplicates.
    
    Args:
        image_path_1: Path to first image
        image_path_2: Path to second image
        client: OpenAI client
        save_comparison: Optional path to save comparison image
        
    Returns:
        Dict with comparison result
    """
    # Create side-by-side comparison
    comparison_base64 = create_comparison_image(image_path_1, image_path_2)
    
    # Save comparison if requested
    if save_comparison:
        with open(save_comparison, "wb") as f:
            f.write(base64.b64decode(comparison_base64))
    
    prompt = """You are comparing two real estate photographs labeled A and B.

## YOUR TASK
Determine if these two images are DUPLICATES that should be deduplicated.

## WHAT MAKES THEM DUPLICATES:
- Same camera position and angle (even if brightness differs)
- Same exact scene composition
- Only difference is exposure/brightness/post-processing
- Images that are essentially the same shot

## WHAT MAKES THEM DIFFERENT (NOT duplicates):
- Camera has moved to a different position
- Different angle on the same room
- Different parts of the room visible
- Different rooms entirely

## IMPORTANT NOTES:
- HDR exposure brackets ARE duplicates (same shot, different exposures)
- Slight brightness/contrast differences = DUPLICATES
- If they look like the same photo with minor edits = DUPLICATES
- If camera moved even slightly to show new content = NOT duplicates

## OUTPUT FORMAT (JSON only):
{
    "is_duplicate": true/false,
    "confidence": "high"/"medium"/"low",
    "reason": "Brief explanation"
}

Analyze the two images and respond with JSON only."""

    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{comparison_base64}",
                            "detail": "high"
                        }
                    }
                ]
            }
        ],
        max_tokens=300,
        temperature=0.1
    )
    
    result_text = response.choices[0].message.content
    
    # Parse JSON from response
    try:
        if "```json" in result_text:
            result_text = result_text.split("```json")[1].split("```")[0].strip()
        elif "```" in result_text:
            result_text = result_text.split("```")[1].split("```")[0].strip()
        
        return json.loads(result_text)
    except json.JSONDecodeError:
        return {"error": "Failed to parse response", "raw": result_text}


def process_folder_pairwise(
    folder_path: str,
    api_key: Optional[str] = None,
    save_comparisons: bool = False,
    compare_distance: int = 1
) -> dict:
    """
    Process a folder by comparing each image to its neighbors.
    
    Args:
        folder_path: Path to folder containing images
        api_key: OpenAI API key
        save_comparisons: If True, save comparison images
        compare_distance: How many neighbors to compare (1 = immediate neighbor only)
        
    Returns:
        Dict with duplicate findings
    """
    client = OpenAI(api_key=api_key or os.getenv('OPENAI_API_KEY'))
    
    # Get list of images (in directory order, not sorted)
    folder = Path(folder_path)
    image_extensions = {'.jpg', '.jpeg', '.png', '.webp'}
    images = [
        f for f in folder.iterdir() 
        if f.suffix.lower() in image_extensions
    ]
    
    print(f"Found {len(images)} images in {folder_path}")
    
    if len(images) < 2:
        return {"error": "Need at least 2 images to compare"}
    
    # Create output directory for comparisons
    if save_comparisons:
        output_dir = folder.parent / f"pairwise_{folder.name}"
        output_dir.mkdir(exist_ok=True)
    
    all_comparisons = []
    duplicate_pairs = []
    
    # Compare each image to its neighbors
    total_comparisons = sum(min(compare_distance, len(images) - i - 1) for i in range(len(images)))
    comparison_idx = 0
    
    for i in range(len(images)):
        for j in range(1, compare_distance + 1):
            if i + j >= len(images):
                break
                
            comparison_idx += 1
            img1 = images[i]
            img2 = images[i + j]
            
            print(f"\nComparison {comparison_idx}/{total_comparisons}")
            print(f"  Comparing: {img1.name} vs {img2.name}")
            
            save_path = None
            if save_comparisons:
                save_path = str(output_dir / f"compare_{comparison_idx:03d}_{img1.stem}_vs_{img2.stem}.jpg")
            
            result = compare_image_pair(
                str(img1),
                str(img2),
                client,
                save_path
            )
            
            result['image_a'] = img1.name
            result['image_b'] = img2.name
            result['index_a'] = i
            result['index_b'] = i + j
            
            all_comparisons.append(result)
            
            is_dup = result.get('is_duplicate', False)
            confidence = result.get('confidence', 'low')
            
            if is_dup:
                duplicate_pairs.append((img1.name, img2.name))
                print(f"  ✓ DUPLICATE ({confidence}): {result.get('reason', 'N/A')}")
            else:
                print(f"  ✗ Not duplicate: {result.get('reason', 'N/A')[:50]}")
    
    # Chain duplicate relationships using Union-Find
    duplicate_chains = chain_duplicates(duplicate_pairs)
    
    # Determine images to remove (first image from each duplicate pair)
    images_to_remove = determine_images_to_remove(duplicate_chains, duplicate_pairs)
    
    return {
        "folder": str(folder_path),
        "total_images": len(images),
        "total_comparisons": total_comparisons,
        "compare_distance": compare_distance,
        "comparisons": all_comparisons,
        "duplicate_pairs": duplicate_pairs,
        "duplicate_chains": duplicate_chains,
        "images_to_remove": images_to_remove,
        "images_to_keep": [
            img.name for img in images if img.name not in images_to_remove
        ]
    }


def chain_duplicates(pairs: list[tuple[str, str]]) -> list[list[str]]:
    """Chain duplicate pairs using Union-Find."""
    if not pairs:
        return []
    
    parent = {}
    
    def find(x):
        if x not in parent:
            parent[x] = x
        if parent[x] != x:
            parent[x] = find(parent[x])
        return parent[x]
    
    def union(x, y):
        px, py = find(x), find(y)
        if px != py:
            parent[px] = py
    
    for a, b in pairs:
        union(a, b)
    
    groups = defaultdict(list)
    for img in parent:
        groups[find(img)].append(img)
    
    return [sorted(group) for group in groups.values() if len(group) >= 2]


def determine_images_to_remove(
    duplicate_chains: list[list[str]],
    duplicate_pairs: list[tuple[str, str]]
) -> list[str]:
    """
    Given chains of duplicate images, determine which to remove.
    Removes the FIRST image (Image A) from each duplicate pair found.
    Since we compare adjacent images and A comes before B alphabetically,
    we remove the first one in each pair.
    """
    to_remove = set()
    
    # For each duplicate pair found, remove the first image (Image A)
    for img_a, img_b in duplicate_pairs:
        # img_a is always the first (earlier) image in the comparison
        to_remove.add(img_a)
    
    return list(to_remove)


def evaluate_against_groundtruth(
    result: dict,
    groundtruth_duplicates: list[str]
) -> dict:
    """Evaluate results against ground truth."""
    predicted_remove = set(result.get('images_to_remove', []))
    actual_duplicates = set(groundtruth_duplicates)
    duplicate_chains = result.get('duplicate_chains', [])
    
    # Strict evaluation
    tp_strict = len(predicted_remove & actual_duplicates)
    fp_strict = len(predicted_remove - actual_duplicates)
    fn_strict = len(actual_duplicates - predicted_remove)
    
    precision_strict = tp_strict / (tp_strict + fp_strict) if (tp_strict + fp_strict) > 0 else 0
    recall_strict = tp_strict / (tp_strict + fn_strict) if (tp_strict + fn_strict) > 0 else 0
    f1_strict = 2 * precision_strict * recall_strict / (precision_strict + recall_strict) if (precision_strict + recall_strict) > 0 else 0
    
    # Pair-based evaluation
    pairs_found = 0
    for gt_dup in actual_duplicates:
        for chain in duplicate_chains:
            if gt_dup in chain:
                pairs_found += 1
                break
    
    pair_recall = pairs_found / len(actual_duplicates) if actual_duplicates else 0
    
    return {
        "true_positives": tp_strict,
        "false_positives": fp_strict,
        "false_negatives": fn_strict,
        "precision": precision_strict,
        "recall": recall_strict,
        "f1_score": f1_strict,
        "pairs_found": pairs_found,
        "pair_recall": pair_recall,
        "predicted_duplicates": list(predicted_remove),
        "actual_duplicates": list(actual_duplicates),
        "correctly_found": list(predicted_remove & actual_duplicates),
        "missed": list(actual_duplicates - predicted_remove),
        "false_alarms": list(predicted_remove - actual_duplicates)
    }


def run_on_test_folders(
    base_path: str = ".",
    test_folders: list[str] = None,
    api_key: Optional[str] = None,
    save_comparisons: bool = False,
    compare_distance: int = 1
) -> dict:
    """Run pairwise deduplication on test folders."""
    if test_folders is None:
        test_folders = ["test_1", "test_2", "test_3", "test_4", "test_5"]
    
    base = Path(base_path)
    all_results = {}
    
    for folder_name in test_folders:
        folder_path = base / folder_name
        if not folder_path.exists():
            print(f"Skipping {folder_name} - not found")
            continue
        
        print(f"\n{'='*60}")
        print(f"Processing {folder_name}")
        print('='*60)
        
        result = process_folder_pairwise(
            folder_path=str(folder_path),
            api_key=api_key,
            save_comparisons=save_comparisons,
            compare_distance=compare_distance
        )
        
        # Find ground truth
        groundtruth = [
            f.name for f in folder_path.iterdir()
            if "_duplicate" in f.name.lower()
        ]
        
        # Evaluate
        metrics = evaluate_against_groundtruth(result, groundtruth)
        result['groundtruth'] = groundtruth
        result['metrics'] = metrics
        
        all_results[folder_name] = result
        
        print(f"\n{folder_name} Results:")
        print(f"  Ground truth duplicates: {len(groundtruth)}")
        print(f"  Duplicate pairs found: {len(result['duplicate_pairs'])}")
        print(f"  Predicted to remove: {result['images_to_remove']}")
        print(f"  Precision: {metrics['precision']:.2%}")
        print(f"  Recall: {metrics['recall']:.2%}")
        print(f"  F1 Score: {metrics['f1_score']:.2%}")
    
    return all_results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Pairwise VLM duplicate detection (Option 3)'
    )
    parser.add_argument(
        '--folder', 
        help='Single folder to process'
    )
    parser.add_argument(
        '--test-all',
        action='store_true',
        help='Run on all test folders (test_1 through test_5)'
    )
    parser.add_argument(
        '--compare-distance',
        type=int,
        default=1,
        help='How many neighbors to compare each image to (default: 1)'
    )
    parser.add_argument(
        '--save-comparisons',
        action='store_true',
        help='Save comparison images for debugging'
    )
    parser.add_argument(
        '--output',
        help='Save results to JSON file'
    )
    parser.add_argument(
        '--api-key',
        help='OpenAI API key (or set OPENAI_API_KEY env var)'
    )
    
    args = parser.parse_args()
    
    api_key = args.api_key or os.getenv('OPENAI_API_KEY')
    if not api_key:
        print("Error: OpenAI API key required. Set OPENAI_API_KEY or use --api-key")
        exit(1)
    
    if args.test_all:
        results = run_on_test_folders(
            api_key=api_key,
            save_comparisons=args.save_comparisons,
            compare_distance=args.compare_distance
        )
    elif args.folder:
        results = process_folder_pairwise(
            folder_path=args.folder,
            api_key=api_key,
            save_comparisons=args.save_comparisons,
            compare_distance=args.compare_distance
        )
    else:
        print("Please specify --folder or --test-all")
        exit(1)
    
    if args.output:
        with open(args.output, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        print(f"\nResults saved to {args.output}")
    
    # Print summary
    if args.test_all:
        print("\n" + "="*60)
        print("SUMMARY")
        print("="*60)
        
        total_tp = sum(r['metrics']['true_positives'] for r in results.values())
        total_fp = sum(r['metrics']['false_positives'] for r in results.values())
        total_fn = sum(r['metrics']['false_negatives'] for r in results.values())
        
        total_precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
        total_recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
        total_f1 = 2 * total_precision * total_recall / (total_precision + total_recall) if (total_precision + total_recall) > 0 else 0
        
        print(f"Total True Positives: {total_tp}")
        print(f"Total False Positives: {total_fp}")
        print(f"Total False Negatives: {total_fn}")
        print(f"Overall Precision: {total_precision:.2%}")
        print(f"Overall Recall: {total_recall:.2%}")
        print(f"Overall F1: {total_f1:.2%}")
    
    print("\nDone!")
