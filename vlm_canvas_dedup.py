"""
VLM Canvas-Based Duplicate Detection using Overlapping Windows.

This implements the supervisor's approach:
1. Create canvases with 5 images at a time, overlapping by 1
2. Ask VLM which indices are duplicates within each canvas
3. Chain duplicate relationships across canvases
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

load_dotenv()


def encode_image_to_base64(image_path: str) -> str:
    """Encode image file to base64 string."""
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')


def create_canvas_with_labels(
    image_paths: list[str],
    canvas_width: int = 6000,
    max_images_per_row: int = 1,
    label_height: int = 50,
    image_format: str = 'PNG',
    jpeg_quality: int = 98
) -> str:
    """
    Create a canvas image with multiple labeled images arranged in a grid.

    Args:
        image_paths: List of paths to images
        canvas_width: Total width of the canvas (default 6000 for maximum resolution)
        max_images_per_row: Maximum images per row (default 1 for full-width images)
        label_height: Height reserved for label at bottom of each image
        image_format: Output format - 'PNG' (lossless) or 'JPEG' (default PNG)
        jpeg_quality: JPEG quality if using JPEG format (default 98)

    Returns:
        Base64 encoded canvas image
    """
    from PIL import ImageDraw, ImageFont
    
    images = []
    for path in image_paths:
        img = Image.open(path)
        images.append(img)
    
    n_images = len(images)
    cols = min(n_images, max_images_per_row)
    rows = (n_images + cols - 1) // cols
    
    cell_width = canvas_width // cols
    # Calculate cell height maintaining aspect ratio (assuming 4:3 images)
    cell_height = int(cell_width * 0.75) + label_height
    
    # Create canvas with dark background
    canvas = Image.new('RGB', (canvas_width, rows * cell_height), color=(30, 30, 30))
    draw = ImageDraw.Draw(canvas)
    
    # Try to load a font, fall back to default
    try:
        font = ImageFont.truetype("arial.ttf", 24)
        small_font = ImageFont.truetype("arial.ttf", 16)
    except OSError:
        font = ImageFont.load_default()
        small_font = font
    
    for idx, img in enumerate(images):
        row = idx // cols
        col = idx % cols
        
        # Calculate position
        x = col * cell_width
        y = row * cell_height
        
        # Resize image to fit cell (maintaining aspect ratio)
        img_width = cell_width - 10
        img_height = cell_height - label_height - 10
        img.thumbnail((img_width, img_height), Image.Resampling.LANCZOS)
        
        # Center image in cell
        img_x = x + (cell_width - img.width) // 2
        img_y = y + 5
        
        canvas.paste(img, (img_x, img_y))
        
        # Draw label box
        label_y = y + cell_height - label_height
        draw.rectangle([x + 5, img_y, x + 35, img_y + 30], fill=(220, 50, 50))
        draw.text((x + 12, img_y + 3), str(idx + 1), fill=(255, 255, 255), font=font)
        
        # Draw frame label at bottom
        frame_label = f"Frame: {idx}"
        draw.text((x + 5, label_y + 5), frame_label, fill=(200, 200, 100), font=small_font)
    
    # Convert to base64
    buffer = BytesIO()
    if image_format.upper() == 'PNG':
        canvas.save(buffer, format='PNG', optimize=False)
    else:
        canvas.save(buffer, format='JPEG', quality=jpeg_quality, subsampling=0)
    buffer.seek(0)

    return base64.b64encode(buffer.read()).decode('utf-8')


def analyze_canvas_for_duplicates(
    canvas_base64: str,
    n_images: int,
    client: OpenAI,
    image_format: str = 'PNG'
) -> dict:
    """
    Send canvas to VLM and get duplicate indices.

    Args:
        canvas_base64: Base64 encoded canvas image
        n_images: Number of images in the canvas
        client: OpenAI client
        image_format: Format of the canvas image ('PNG' or 'JPEG')

    Returns:
        Dict with duplicate groups
    """
    prompt = f"""You are analyzing a canvas of {n_images} real estate photographs, labeled 1 through {n_images}.

## YOUR TASK
Find DUPLICATE IMAGES that are essentially the same shot and should be deduplicated.

## WHAT IS A DUPLICATE (mark as duplicate):
- Same exact camera position and angle, with brightness/exposure differences (HDR brackets)
- Same scene with only minor post-processing differences
- Images that are so similar that keeping both adds no value to a real estate listing
- Same composition where you'd only want to keep the better one

## WHAT IS NOT A DUPLICATE (keep both):
- Same room but from a noticeably different angle (even 15-20 degrees difference)
- Same room but showing different parts of it
- Different rooms entirely
- Shots where the camera has clearly moved to a new position

## GUIDELINES:
- If two images show the same scene from nearly the same position, they are duplicates
- Brightness/exposure differences alone mean they ARE duplicates
- Slight crop or framing differences are still duplicates if core composition is identical
- When in doubt about very similar shots, lean towards marking as duplicates

## OUTPUT FORMAT (JSON):
{{
    "duplicate_groups": [
        {{
            "indices": [1, 2],
            "reason": "Same composition with only exposure/brightness difference",
            "confidence": "high"
        }}
    ],
    "unique_images": [3],
    "analysis": "Brief analysis"
}}

If no duplicates found:
{{
    "duplicate_groups": [],
    "unique_images": [1, 2, 3],
    "analysis": "All images show distinct compositions"
}}

Analyze the canvas and identify any duplicate pairs or groups."""

    # Determine MIME type based on format
    mime_type = 'image/png' if image_format.upper() == 'PNG' else 'image/jpeg'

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
                            "url": f"data:{mime_type};base64,{canvas_base64}",
                            "detail": "high"
                        }
                    }
                ]
            }
        ],
        max_tokens=1000,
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


def process_folder_with_canvas(
    folder_path: str,
    window_size: int = 3,
    overlap: int = 1,
    api_key: Optional[str] = None,
    save_canvases: bool = False,
    output_dir: Optional[str] = None,
    canvas_width: int = 6000,
    max_images_per_row: int = 1,
    image_format: str = 'PNG',
    jpeg_quality: int = 98
) -> dict:
    """
    Process a folder of images using the overlapping canvas method.

    Args:
        folder_path: Path to folder containing images
        window_size: Number of images per canvas (default 3 for max resolution)
        overlap: Number of overlapping images between canvases (default 1)
        api_key: OpenAI API key
        save_canvases: If True, save canvas images for debugging
        output_dir: Directory to save canvases (if None, uses 'canvas_improved')
        canvas_width: Canvas width in pixels (default 6000 for max resolution)
        max_images_per_row: Maximum images per row (default 1 for full-width)
        image_format: Output format - 'PNG' or 'JPEG' (default PNG)
        jpeg_quality: JPEG quality if using JPEG (default 98)

    Returns:
        Dict with duplicate findings and chained relationships
    """
    client = OpenAI(api_key=api_key or os.getenv('OPENAI_API_KEY'))
    
    # Get sorted list of images
    folder = Path(folder_path)
    image_extensions = {'.jpg', '.jpeg', '.png', '.webp'}
    images = sorted([
        f for f in folder.iterdir() 
        if f.suffix.lower() in image_extensions
    ])
    
    print(f"Found {len(images)} images in {folder_path}")
    
    if len(images) == 0:
        return {"error": "No images found"}
    
    # Create overlapping windows
    windows = []
    step = window_size - overlap
    for i in range(0, len(images), step):
        window = images[i:i + window_size]
        if len(window) >= 2:  # Need at least 2 images to compare
            windows.append(window)
    
    print(f"Created {len(windows)} overlapping canvases")
    
    all_canvas_results = []
    
    # Process each window
    for window_idx, window in enumerate(windows):
        print(f"\nProcessing Canvas {window_idx + 1}/{len(windows)}")
        print(f"  Images: {[img.name for img in window]}")
        
        # Create canvas
        image_paths = [str(img) for img in window]
        canvas_base64 = create_canvas_with_labels(
            image_paths,
            canvas_width=canvas_width,
            max_images_per_row=max_images_per_row,
            image_format=image_format,
            jpeg_quality=jpeg_quality
        )
        
        # Optionally save canvas for debugging
        if save_canvases:
            # Create output directory for canvases
            if output_dir:
                canvas_output_dir = Path(output_dir)
            else:
                canvas_output_dir = folder.parent / "canvas_improved" / folder.name
            canvas_output_dir.mkdir(parents=True, exist_ok=True)

            # Use correct file extension based on format
            file_ext = 'png' if image_format.upper() == 'PNG' else 'jpg'
            canvas_path = canvas_output_dir / f"canvas_{window_idx + 1:02d}.{file_ext}"
            with open(canvas_path, "wb") as f:
                f.write(base64.b64decode(canvas_base64))
            print(f"  Saved canvas to {canvas_path}")
        
        # Analyze with VLM
        result = analyze_canvas_for_duplicates(
            canvas_base64=canvas_base64,
            n_images=len(window),
            client=client,
            image_format=image_format
        )
        
        # Map local indices back to actual image paths
        result['window_idx'] = window_idx
        result['image_mapping'] = {
            i + 1: str(window[i]) for i in range(len(window))
        }
        result['image_names'] = {
            i + 1: window[i].name for i in range(len(window))
        }
        
        all_canvas_results.append(result)
        
        # Print findings
        if 'duplicate_groups' in result:
            for group in result['duplicate_groups']:
                indices = group['indices']
                names = [window[i - 1].name for i in indices]
                print(f"  Found duplicates: {names} - {group.get('reason', '')}")
    
    # Chain duplicate relationships across windows
    duplicate_chains = chain_duplicate_relationships(all_canvas_results, images)
    
    # Determine final duplicates to remove
    images_to_remove = determine_images_to_remove(duplicate_chains)
    
    return {
        "folder": str(folder_path),
        "total_images": len(images),
        "total_canvases": len(windows),
        "window_size": window_size,
        "overlap": overlap,
        "canvas_results": all_canvas_results,
        "duplicate_chains": duplicate_chains,
        "images_to_remove": images_to_remove,
        "images_to_keep": [
            img.name for img in images if img.name not in images_to_remove
        ]
    }


def chain_duplicate_relationships(
    canvas_results: list[dict],
    all_images: list[Path]
) -> list[list[str]]:
    """
    Chain duplicate relationships found across overlapping canvases.
    
    Uses Union-Find to merge duplicate groups that share common images
    through the overlapping windows.
    """
    # Build a mapping from image name to all images it's duplicate with
    from collections import defaultdict
    
    duplicate_pairs = []
    
    for result in canvas_results:
        if 'duplicate_groups' not in result:
            continue
            
        image_names = result.get('image_names', {})
        
        for group in result['duplicate_groups']:
            indices = group.get('indices', [])
            if len(indices) >= 2:
                # Add all pairs within this group
                names = [image_names.get(i) for i in indices if image_names.get(i)]
                for i in range(len(names)):
                    for j in range(i + 1, len(names)):
                        duplicate_pairs.append((names[i], names[j]))
    
    if not duplicate_pairs:
        return []
    
    # Union-Find to build connected components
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
    
    for a, b in duplicate_pairs:
        union(a, b)
    
    # Build groups
    groups = defaultdict(list)
    for img in parent:
        groups[find(img)].append(img)
    
    # Return as list of lists
    return [sorted(group) for group in groups.values() if len(group) >= 2]


def determine_images_to_remove(duplicate_chains: list[list[str]]) -> list[str]:
    """
    Given chains of duplicate images, determine which to remove.
    Removes the first image (alphabetically) from each chain.
    """
    to_remove = []
    for chain in duplicate_chains:
        if len(chain) >= 2:
            # Remove the first one alphabetically, keep the rest
            sorted_chain = sorted(chain)
            to_remove.append(sorted_chain[0])
    
    return to_remove


def evaluate_against_groundtruth(
    result: dict,
    groundtruth_duplicates: list[str]
) -> dict:
    """
    Evaluate the canvas method results against ground truth.
    
    Uses TWO evaluation methods:
    1. Strict: Did we remove exactly the files marked '_duplicate'?
    2. Pair-based: Did we find the correct duplicate PAIRS (regardless of which we removed)?
    
    Args:
        result: Result from process_folder_with_canvas
        groundtruth_duplicates: List of filenames that are ground truth duplicates
        
    Returns:
        Metrics dict with precision, recall, F1
    """
    predicted_remove = set(result.get('images_to_remove', []))
    actual_duplicates = set(groundtruth_duplicates)
    duplicate_chains = result.get('duplicate_chains', [])
    
    # Strict evaluation: exactly matching the '_duplicate' files
    tp_strict = len(predicted_remove & actual_duplicates)
    fp_strict = len(predicted_remove - actual_duplicates)
    fn_strict = len(actual_duplicates - predicted_remove)
    
    precision_strict = tp_strict / (tp_strict + fp_strict) if (tp_strict + fp_strict) > 0 else 0
    recall_strict = tp_strict / (tp_strict + fn_strict) if (tp_strict + fn_strict) > 0 else 0
    f1_strict = 2 * precision_strict * recall_strict / (precision_strict + recall_strict) if (precision_strict + recall_strict) > 0 else 0
    
    # Pair-based evaluation: check if we found a chain containing the duplicate
    pairs_found = 0
    pairs_missed = 0
    
    for gt_dup in actual_duplicates:
        found_in_chain = False
        for chain in duplicate_chains:
            if gt_dup in chain:
                found_in_chain = True
                break
        if found_in_chain:
            pairs_found += 1
        else:
            pairs_missed += 1
    
    # Count false positive chains (chains that don't contain any ground truth duplicate)
    false_chains = 0
    for chain in duplicate_chains:
        has_gt = any(img in actual_duplicates for img in chain)
        if not has_gt:
            false_chains += 1
    
    total_chains = len(duplicate_chains)
    pair_precision = pairs_found / total_chains if total_chains > 0 else 0
    pair_recall = pairs_found / len(actual_duplicates) if len(actual_duplicates) > 0 else 0
    pair_f1 = 2 * pair_precision * pair_recall / (pair_precision + pair_recall) if (pair_precision + pair_recall) > 0 else 0
    
    return {
        # Strict metrics (matching exact files)
        "true_positives": tp_strict,
        "false_positives": fp_strict,
        "false_negatives": fn_strict,
        "precision": precision_strict,
        "recall": recall_strict,
        "f1_score": f1_strict,
        # Pair-based metrics (did we find the pair?)
        "pairs_found": pairs_found,
        "pairs_missed": pairs_missed,
        "false_chains": false_chains,
        "total_chains": total_chains,
        "pair_precision": pair_precision,
        "pair_recall": pair_recall,
        "pair_f1": pair_f1,
        # Details
        "predicted_duplicates": list(predicted_remove),
        "actual_duplicates": list(actual_duplicates),
        "correctly_found": list(predicted_remove & actual_duplicates),
        "missed": list(actual_duplicates - predicted_remove),
        "false_alarms": list(predicted_remove - actual_duplicates),
        "duplicate_chains": duplicate_chains
    }


def run_on_test_folders(
    base_path: str = ".",
    test_folders: list[str] = None,
    api_key: Optional[str] = None,
    save_canvases: bool = False,
    canvas_width: int = 6000,
    max_images_per_row: int = 1,
    image_format: str = 'PNG',
    jpeg_quality: int = 98
) -> dict:
    """
    Run canvas-based deduplication on test folders and evaluate.
    """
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
        
        # Run canvas-based deduplication
        result = process_folder_with_canvas(
            folder_path=str(folder_path),
            window_size=3,
            overlap=1,
            api_key=api_key,
            save_canvases=save_canvases,
            canvas_width=canvas_width,
            max_images_per_row=max_images_per_row,
            image_format=image_format,
            jpeg_quality=jpeg_quality
        )
        
        # Find ground truth duplicates (files with "_duplicate" in name)
        groundtruth = [
            f.name for f in folder_path.iterdir()
            if "_duplicate" in f.name.lower()
        ]
        
        # Evaluate
        metrics = evaluate_against_groundtruth(result, groundtruth)
        result['groundtruth'] = groundtruth
        result['metrics'] = metrics
        
        all_results[folder_name] = result
        
        # Print summary
        print(f"\n{folder_name} Results:")
        print(f"  Ground truth duplicates: {groundtruth}")
        print(f"  Predicted to remove: {result['images_to_remove']}")
        print(f"  Precision: {metrics['precision']:.2%}")
        print(f"  Recall: {metrics['recall']:.2%}")
        print(f"  F1 Score: {metrics['f1_score']:.2%}")
    
    return all_results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Canvas-based VLM duplicate detection with overlapping windows'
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
        '--window-size',
        type=int,
        default=3,
        help='Number of images per canvas (default: 3 for max resolution)'
    )
    parser.add_argument(
        '--overlap',
        type=int,
        default=1,
        help='Overlap between canvases (default: 1)'
    )
    parser.add_argument(
        '--save-canvases',
        action='store_true',
        help='Save canvas images for debugging'
    )
    parser.add_argument(
        '--canvas-width',
        type=int,
        default=6000,
        help='Canvas width in pixels (default: 6000 for max resolution)'
    )
    parser.add_argument(
        '--max-images-per-row',
        type=int,
        default=1,
        help='Maximum images per row in canvas (default: 1 for full-width)'
    )
    parser.add_argument(
        '--image-format',
        choices=['PNG', 'JPEG'],
        default='PNG',
        help='Canvas image format: PNG (lossless) or JPEG (default: PNG)'
    )
    parser.add_argument(
        '--jpeg-quality',
        type=int,
        default=98,
        help='JPEG quality if using JPEG format (1-100, default: 98)'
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
            save_canvases=args.save_canvases,
            canvas_width=args.canvas_width,
            max_images_per_row=args.max_images_per_row,
            image_format=args.image_format,
            jpeg_quality=args.jpeg_quality
        )
    elif args.folder:
        results = process_folder_with_canvas(
            folder_path=args.folder,
            window_size=args.window_size,
            overlap=args.overlap,
            api_key=api_key,
            save_canvases=args.save_canvases,
            canvas_width=args.canvas_width,
            max_images_per_row=args.max_images_per_row,
            image_format=args.image_format,
            jpeg_quality=args.jpeg_quality
        )
    else:
        print("Please specify --folder or --test-all")
        exit(1)
    
    if args.output:
        with open(args.output, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        print(f"\nResults saved to {args.output}")
    
    print("\nDone!")
