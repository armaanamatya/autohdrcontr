# Canvas-Based VLM Duplicate Detection

## Your Supervisor's Method Explained

Your supervisor described a **canvas-based approach** for finding duplicate images using a Vision Language Model (VLM). Here's how it works:

---

## The Core Idea

Instead of comparing images **pairwise** (one vs one), this method:
1. Creates a **visual canvas** with multiple labeled images
2. Sends it to the VLM with labels (1, 2, 3, 4, 5)
3. Asks: "Which indices correspond to duplicate angles?"

This gives the VLM **context** - it can see multiple images at once and make holistic comparisons.

---

## Overlapping Sliding Window

### How It Works

```
Images: [A, B, C, D, E, F, G, H, I, J, K, L, ...]

Canvas 1: [A, B, C, D, E] → labeled 1,2,3,4,5
Canvas 2: [E, F, G, H, I] → labeled 1,2,3,4,5 (E is now "1")
Canvas 3: [I, J, K, L, M] → labeled 1,2,3,4,5 (I is now "1")
```

### Why Overlap?

The **overlap** (reusing the last image as the first in the next canvas) allows **chaining** duplicate relationships:

Example:
- Canvas 1 says: "Images 4 and 5 are duplicates" (D and E)
- Canvas 2 says: "Images 1 and 2 are duplicates" (E and F)
- Since E appears in both, we can **chain**: D ↔ E ↔ F are all duplicates

This creates a connected graph that spans across canvas boundaries.

### Visual Example (from your screenshot)

```
Pass 1: Clustering | INTERIOR | Canvas 1/10
┌─────────┬─────────┬─────────┐
│   [1]   │   [2]   │   [3]   │
│Bathroom │Bathroom │Bathroom │
│ View A  │ View B  │  → Bed  │
├─────────┼─────────┼─────────┤
│   [4]   │   [5]   │         │
│Bedroom  │Bedroom  │         │
│ View A  │ View B  │         │
└─────────┴─────────┴─────────┘

VLM Response:
- Indices 1, 2 are duplicates (same bathroom, slight angle shift)
- Indices 4, 5 are duplicates (same bedroom, slight angle shift)
- Index 3 is unique (different room transition)
```

---

## Definition of "Duplicate" in This Context

**DUPLICATE (remove one):**
- Same room, same camera position, same angle
- Only differs in: exposure, HDR processing, brightness, slight camera shake
- Essentially the same shot taken multiple times

**NOT DUPLICATE (keep both):**
- Same room but from different corners/angles
- Shows different walls or different parts of the room
- Substantially different composition

---

## Advantages Over Pairwise Comparison

| Aspect | Pairwise (Current) | Canvas-Based (Supervisor's) |
|--------|-------------------|----------------------------|
| **Context** | Sees 2 images | Sees 5+ images at once |
| **API Calls** | N pairs = N calls | N images / 5 = ~N/5 calls |
| **Cost** | Higher | Lower |
| **Chaining** | Manual logic needed | Automatic via overlap |
| **Room Clustering** | Separate step | Can be integrated |

---

## How to Run

### Single Folder
```bash
python vlm_canvas_dedup.py --folder test_1 --save-canvases
```

### All Test Folders
```bash
python vlm_canvas_dedup.py --test-all --output canvas_results.json
```

### Options
- `--window-size 5` : Number of images per canvas (default: 5)
- `--overlap 1` : Overlap between canvases (default: 1)
- `--save-canvases` : Save canvas images for debugging
- `--output FILE` : Save results to JSON

---

## Expected Output

The script will:
1. Create canvases with 5 images each
2. Send each canvas to GPT-4 Vision
3. Get duplicate indices for each canvas
4. Chain duplicates across overlapping windows
5. Compare against ground truth (files with `_duplicate` in name)
6. Output precision, recall, and F1 score

Example output:
```
Processing Canvas 1/7
  Images: ['004.jpg', '009.jpg', '014.jpg', '019.jpg', '024.jpg']
  Found duplicates: ['044_duplicate.jpg', '049.jpg'] - Same kitchen, exposure differs

test_1 Results:
  Ground truth duplicates: ['044_duplicate.jpg', '149_duplicate.jpg', '159_duplicate.jpg']
  Predicted to remove: ['044_duplicate.jpg', '149_duplicate.jpg']
  Precision: 100.00%
  Recall: 66.67%
  F1 Score: 80.00%
```

---

## Key Implementation Details

### Canvas Creation
- Images arranged in a grid (3 per row by default)
- Each image labeled with a red box showing index (1, 2, 3...)
- Frame numbers shown below each image
- Dark background for contrast

### Chaining Algorithm
Uses **Union-Find** data structure to merge duplicate groups:
1. Collect all duplicate pairs from all canvases
2. Use union-find to create connected components
3. Each connected component = one group of duplicates
4. Keep first image (alphabetically), remove rest

### Prompt Engineering
The VLM prompt emphasizes:
- Same angle = duplicate (even with exposure differences)
- Different angle = NOT duplicate (even in same room)
- Output as structured JSON for parsing
