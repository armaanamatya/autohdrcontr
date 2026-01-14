"""
Generate canvas visualizations and markdown reports for the canvas-based
duplicate detection approach. This is a dry-run demo that creates canvases
without calling the VLM API.

Outputs everything to the canvastest folder.
"""

import base64
import os
import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from io import BytesIO
from datetime import datetime


def create_canvas_with_labels(
    image_paths: list[str],
    canvas_width: int = 1600,
    max_images_per_row: int = 3,
    label_height: int = 50,
    title: str = ""
) -> Image.Image:
    """
    Create a canvas image with multiple labeled images arranged in a grid.
    Returns PIL Image object (not base64).
    """
    images = []
    for path in image_paths:
        img = Image.open(path)
        images.append(img)
    
    n_images = len(images)
    cols = min(n_images, max_images_per_row)
    rows = (n_images + cols - 1) // cols
    
    cell_width = canvas_width // cols
    cell_height = int(cell_width * 0.75) + label_height
    
    title_height = 50 if title else 0
    canvas_height = rows * cell_height + title_height
    
    # Create canvas with dark background
    canvas = Image.new('RGB', (canvas_width, canvas_height), color=(30, 30, 30))
    draw = ImageDraw.Draw(canvas)
    
    # Try to load fonts
    try:
        title_font = ImageFont.truetype("arial.ttf", 28)
        font = ImageFont.truetype("arial.ttf", 24)
        small_font = ImageFont.truetype("arial.ttf", 14)
    except OSError:
        title_font = ImageFont.load_default()
        font = title_font
        small_font = font
    
    # Draw title
    if title:
        draw.text((20, 10), title, fill=(255, 255, 255), font=title_font)
    
    for idx, img in enumerate(images):
        row = idx // cols
        col = idx % cols
        
        x = col * cell_width
        y = row * cell_height + title_height
        
        # Resize image to fit cell
        img_width = cell_width - 20
        img_height = cell_height - label_height - 10
        img_copy = img.copy()
        img_copy.thumbnail((img_width, img_height), Image.Resampling.LANCZOS)
        
        # Center image in cell
        img_x = x + (cell_width - img_copy.width) // 2
        img_y = y + 5
        
        canvas.paste(img_copy, (img_x, img_y))
        
        # Draw red label box with index
        draw.rectangle([x + 10, img_y + 5, x + 45, img_y + 40], fill=(220, 50, 50))
        draw.text((x + 18, img_y + 8), str(idx + 1), fill=(255, 255, 255), font=font)
        
        # Draw frame label and filename at bottom
        label_y = y + cell_height - label_height
        frame_label = f"Frame: {idx}"
        filename = Path(image_paths[idx]).name
        if len(filename) > 20:
            filename = filename[:17] + "..."
        
        draw.text((x + 10, label_y + 5), frame_label, fill=(200, 200, 100), font=small_font)
        draw.text((x + 10, label_y + 22), filename, fill=(180, 180, 180), font=small_font)
    
    return canvas


def create_overlap_visualization(
    images: list[Path],
    window_size: int,
    overlap: int,
    output_path: Path
) -> Image.Image:
    """Create a visualization showing how overlapping windows work."""
    # Create a simple diagram
    width = 1200
    height = 400
    
    canvas = Image.new('RGB', (width, height), color=(40, 40, 45))
    draw = ImageDraw.Draw(canvas)
    
    try:
        font = ImageFont.truetype("arial.ttf", 16)
        title_font = ImageFont.truetype("arial.ttf", 24)
    except OSError:
        font = ImageFont.load_default()
        title_font = font
    
    # Title
    draw.text((20, 15), "Overlapping Window Strategy", fill=(255, 255, 255), font=title_font)
    
    # Draw image sequence
    n_images = min(len(images), 15)  # Show first 15 images
    box_width = 60
    box_height = 40
    start_x = 50
    start_y = 70
    
    # Draw all image boxes
    for i in range(n_images):
        x = start_x + i * (box_width + 5)
        draw.rectangle([x, start_y, x + box_width, start_y + box_height], 
                       outline=(100, 100, 100), width=2)
        draw.text((x + 15, start_y + 10), f"I{i+1}", fill=(200, 200, 200), font=font)
    
    # Draw windows with different colors
    colors = [
        (66, 135, 245, 100),   # Blue
        (245, 166, 66, 100),   # Orange  
        (66, 245, 135, 100),   # Green
        (245, 66, 182, 100),   # Pink
    ]
    
    step = window_size - overlap
    window_y = start_y + 60
    
    for w_idx in range(min(4, (n_images - overlap) // step)):
        start_img = w_idx * step
        end_img = min(start_img + window_size, n_images)
        
        color = colors[w_idx % len(colors)]
        
        x1 = start_x + start_img * (box_width + 5) - 3
        x2 = start_x + (end_img - 1) * (box_width + 5) + box_width + 3
        y1 = window_y + w_idx * 50
        y2 = y1 + 35
        
        # Draw window bracket
        draw.rectangle([x1, y1, x2, y2], outline=color[:3], width=3)
        draw.text((x1 + 5, y1 + 8), f"Canvas {w_idx + 1}", fill=color[:3], font=font)
        
        # Highlight overlap region
        if w_idx > 0:
            overlap_x = start_x + start_img * (box_width + 5)
            draw.rectangle([overlap_x - 2, start_y - 5, overlap_x + box_width + 2, start_y + box_height + 5],
                          outline=(255, 200, 50), width=2)
    
    # Legend
    legend_y = 320
    draw.text((50, legend_y), "Legend:", fill=(255, 255, 255), font=font)
    draw.rectangle([50, legend_y + 25, 80, legend_y + 40], outline=(255, 200, 50), width=2)
    draw.text((90, legend_y + 25), "= Overlap (image appears in both canvases)", fill=(200, 200, 200), font=font)
    
    canvas.save(output_path)
    return canvas


def generate_demo_for_folder(
    folder_path: Path,
    output_dir: Path,
    window_size: int = 5,
    overlap: int = 1
) -> dict:
    """Generate demo canvases and info for a single folder."""
    
    image_extensions = {'.jpg', '.jpeg', '.png', '.webp'}
    images = sorted([
        f for f in folder_path.iterdir() 
        if f.suffix.lower() in image_extensions and not f.name.startswith('_')
    ])
    
    if len(images) == 0:
        return {"error": "No images found"}
    
    folder_name = folder_path.name
    folder_output = output_dir / folder_name
    folder_output.mkdir(exist_ok=True)
    
    # Create overlapping windows
    windows = []
    step = window_size - overlap
    for i in range(0, len(images), step):
        window = images[i:i + window_size]
        if len(window) >= 2:
            windows.append((i, window))
    
    # Find ground truth duplicates
    groundtruth = [f.name for f in images if "_duplicate" in f.name.lower()]
    
    canvas_info = []
    
    # Generate canvases
    for canvas_idx, (start_idx, window) in enumerate(windows):
        title = f"Canvas {canvas_idx + 1}/{len(windows)} | Images {start_idx + 1}-{start_idx + len(window)}"
        
        canvas = create_canvas_with_labels(
            image_paths=[str(img) for img in window],
            title=title
        )
        
        canvas_path = folder_output / f"canvas_{canvas_idx + 1:02d}.jpg"
        canvas.save(canvas_path, quality=90)
        
        # Check for duplicates in this window
        window_duplicates = [img.name for img in window if "_duplicate" in img.name.lower()]
        
        canvas_info.append({
            "canvas_number": canvas_idx + 1,
            "image_range": f"{start_idx + 1}-{start_idx + len(window)}",
            "images": [img.name for img in window],
            "contains_groundtruth_duplicates": window_duplicates,
            "canvas_file": canvas_path.name
        })
    
    # Create overlap visualization
    overlap_viz_path = folder_output / "overlap_strategy.png"
    create_overlap_visualization(images, window_size, overlap, overlap_viz_path)
    
    return {
        "folder": folder_name,
        "total_images": len(images),
        "total_canvases": len(windows),
        "window_size": window_size,
        "overlap": overlap,
        "groundtruth_duplicates": groundtruth,
        "canvases": canvas_info
    }


def generate_markdown_report(
    all_results: dict,
    output_dir: Path
) -> str:
    """Generate a comprehensive markdown report."""
    
    report = f"""# Canvas-Based VLM Duplicate Detection Demo

Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

## Overview

This demo shows how the **canvas-based overlapping window approach** works for finding duplicate images using a Vision Language Model (VLM).

### The Approach

1. **Create Canvases**: Take 5 images at a time and arrange them on a labeled canvas
2. **Overlap Windows**: Reuse the last image as the first in the next canvas
3. **Ask VLM**: "Which indices correspond to duplicate angles?"
4. **Chain Results**: Connect duplicate relationships across canvas boundaries

---

## How Overlapping Works

```
Images:   [1] [2] [3] [4] [5] [6] [7] [8] [9] [10] ...

Canvas 1: [1] [2] [3] [4] [5]
                          ↓ overlap
Canvas 2:             [5] [6] [7] [8] [9]
                                      ↓ overlap  
Canvas 3:                         [9] [10] ...
```

The overlap allows us to **chain** duplicate relationships:
- If Canvas 1 says "4 and 5 are duplicates"
- And Canvas 2 says "1 and 2 are duplicates" (where 1 = image 5)
- Then images 4, 5, and 6 are all part of the same duplicate chain

---

## Test Folders Summary

| Folder | Images | Canvases | Ground Truth Duplicates |
|--------|--------|----------|------------------------|
"""
    
    for folder_name, result in all_results.items():
        if "error" in result:
            continue
        gt_dupes = ", ".join(result['groundtruth_duplicates']) or "None"
        report += f"| {folder_name} | {result['total_images']} | {result['total_canvases']} | {gt_dupes} |\n"
    
    report += "\n---\n\n"
    
    # Detailed sections for each folder
    for folder_name, result in all_results.items():
        if "error" in result:
            continue
            
        report += f"""## {folder_name}

**Total Images:** {result['total_images']}  
**Canvases Created:** {result['total_canvases']}  
**Window Size:** {result['window_size']} (overlap: {result['overlap']})  
**Ground Truth Duplicates:** {', '.join(result['groundtruth_duplicates']) or 'None'}

### Overlap Strategy Visualization

![Overlap Strategy]({folder_name}/overlap_strategy.png)

### Canvas Breakdown

"""
        for canvas in result['canvases']:
            has_dupes = "⚠️ Contains duplicates" if canvas['contains_groundtruth_duplicates'] else ""
            report += f"""#### Canvas {canvas['canvas_number']}
- **Images:** {', '.join(canvas['images'])}
- **Range:** Images {canvas['image_range']}
{f"- **Ground Truth Duplicates in Window:** {', '.join(canvas['contains_groundtruth_duplicates'])}" if canvas['contains_groundtruth_duplicates'] else ""}

![Canvas {canvas['canvas_number']}]({folder_name}/{canvas['canvas_file']})

"""
        
        report += "---\n\n"
    
    report += """## What the VLM Would Do

For each canvas, the VLM (GPT-4 Vision) would:

1. Analyze all labeled images simultaneously
2. Compare angles, compositions, and exposure
3. Return JSON identifying duplicate indices:

```json
{
    "duplicate_groups": [
        {
            "indices": [1, 2],
            "reason": "Same room, same angle, only exposure differs",
            "keep_index": 1
        }
    ],
    "unique_images": [3, 4, 5],
    "analysis": "Images 1 and 2 are HDR pairs of the same kitchen shot"
}
```

## Running the Full Pipeline

To actually call the VLM and get real duplicate detection:

```powershell
python vlm_canvas_dedup.py --test-all --output results.json
```

This will:
- Create canvases for all test folders
- Send each canvas to GPT-4 Vision
- Chain duplicate relationships across windows
- Evaluate against ground truth (files with `_duplicate` in name)
- Output precision/recall/F1 metrics
"""
    
    # Save report
    report_path = output_dir / "CANVAS_DEMO_REPORT.md"
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report)
    
    return report


def main():
    """Generate demo visualizations for all test folders."""
    
    base_path = Path(".")
    output_dir = Path("canvastest")
    output_dir.mkdir(exist_ok=True)
    
    test_folders = ["test_1", "test_2", "test_3", "test_4", "test_5"]
    
    all_results = {}
    
    for folder_name in test_folders:
        folder_path = base_path / folder_name
        if not folder_path.exists():
            print(f"Skipping {folder_name} - not found")
            continue
        
        print(f"\nGenerating canvases for {folder_name}...")
        
        result = generate_demo_for_folder(
            folder_path=folder_path,
            output_dir=output_dir,
            window_size=5,
            overlap=1
        )
        
        all_results[folder_name] = result
        print(f"  Created {result['total_canvases']} canvases")
        print(f"  Ground truth duplicates: {result['groundtruth_duplicates']}")
    
    # Generate markdown report
    print("\nGenerating markdown report...")
    generate_markdown_report(all_results, output_dir)
    
    # Save JSON results
    json_path = output_dir / "canvas_demo_data.json"
    with open(json_path, 'w') as f:
        json.dump(all_results, f, indent=2, default=str)
    
    print(f"\n✅ Done! Output saved to {output_dir}/")
    print(f"   - CANVAS_DEMO_REPORT.md (main report)")
    print(f"   - canvas_demo_data.json (structured data)")
    print(f"   - test_X/ folders with canvas images")


if __name__ == "__main__":
    main()
