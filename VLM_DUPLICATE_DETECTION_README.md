# VLM-Based Duplicate Detection

Two approaches for detecting duplicate images using Vision Language Models (VLMs):
1. **OpenAI GPT-4o Vision** - Cloud-based, requires API key
2. **Qwen 2.5-VL** - Local model, runs on your PC

## Option 1: OpenAI GPT-4o Vision

### Setup

```bash
pip install openai
```

### Usage

Set your API key:
```bash
# Windows
set OPENAI_API_KEY=your-api-key-here

# Linux/Mac
export OPENAI_API_KEY=your-api-key-here
```

Or pass it directly:
```bash
python vlm_duplicate_openai.py image1.jpg image2.jpg --api-key your-api-key-here
```

### Examples

Compare two images:
```bash
python vlm_duplicate_openai.py photo1.jpg photo2.jpg
```

Save result to JSON:
```bash
python vlm_duplicate_openai.py photo1.jpg photo2.jpg --output result.json
```

### Pros & Cons

**Pros:**
- Fast (cloud-based)
- No GPU required
- No model download needed
- High quality results

**Cons:**
- Requires API key and internet connection
- Costs money per API call (~$0.01-0.02 per comparison)
- Privacy concerns (images sent to OpenAI)

---

## Option 2: Qwen 2.5-VL (Local)

### Setup

**IMPORTANT: Activate your virtual environment first!**

```bash
# Windows
venv\Scripts\activate

# Linux/Mac
source venv/bin/activate
```

Then install dependencies:
```bash
# Upgrade pip first
python -m pip install --upgrade pip

# For GPU support with CUDA 12.x (NVIDIA only)
# Use cu121 build - compatible with CUDA 12.1-12.9
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# Install transformers and VLM utilities
pip install transformers
pip install qwen-vl-utils
pip install accelerate
```

**For older CUDA versions (11.8):**
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

### Model Variants

Choose based on your hardware:

| Model | Size | VRAM Required | Speed | Quality |
|-------|------|---------------|-------|---------|
| Qwen/Qwen2-VL-2B-Instruct | 2B params | ~6-8 GB | Fast | Good |
| Qwen/Qwen2.5-VL-3B-Instruct | 3B params | ~6-8 GB | Fast | Better |
| Qwen/Qwen2-VL-7B-Instruct | 7B params | ~14-16 GB | Medium | High |
| Qwen/Qwen2-VL-72B-Instruct | 72B params | ~80 GB | Slow | Best |

**Recommended:**
- **Qwen2.5-VL-3B-Instruct** for good balance of speed, quality, and VRAM usage (recommended for testing)
- **Qwen2-VL-7B-Instruct** for best local quality with reasonable hardware

### Usage

Basic usage (will auto-download model on first run):
```bash
python vlm_duplicate_qwen.py image1.jpg image2.jpg
```

Use 2B model (faster, lower VRAM):
```bash
python vlm_duplicate_qwen.py image1.jpg image2.jpg --model Qwen/Qwen2-VL-2B-Instruct
```

Run on CPU (very slow, but works without GPU):
```bash
python vlm_duplicate_qwen.py image1.jpg image2.jpg --cpu
```

Save result to JSON:
```bash
python vlm_duplicate_qwen.py image1.jpg image2.jpg --output result.json
```

### Pros & Cons

**Pros:**
- No API costs
- Complete privacy (runs locally)
- No internet needed after model download
- Can process unlimited images

**Cons:**
- Requires powerful GPU (or very slow on CPU)
- Large model download (4-40 GB depending on variant)
- First run is slow (model loading)
- Requires significant VRAM

---

## Batch Processing

Both scripts can be imported and used programmatically:

### OpenAI Batch Processing

```python
from vlm_duplicate_openai import batch_check_duplicates

image_pairs = [
    ("photo1.jpg", "photo2.jpg"),
    ("photo3.jpg", "photo4.jpg"),
    ("photo5.jpg", "photo6.jpg"),
]

results = batch_check_duplicates(image_pairs, api_key="your-key")

for result in results:
    print(f"{result['image1']} vs {result['image2']}: {result['is_duplicate']}")
```

### Qwen Batch Processing

```python
from vlm_duplicate_qwen import batch_check_duplicates

image_pairs = [
    ("photo1.jpg", "photo2.jpg"),
    ("photo3.jpg", "photo4.jpg"),
    ("photo5.jpg", "photo6.jpg"),
]

# Model is loaded once and reused for all pairs
results = batch_check_duplicates(image_pairs, model_name="Qwen/Qwen2-VL-7B-Instruct")

for result in results:
    print(f"{result['image1']} vs {result['image2']}: {result['is_duplicate']}")
```

---

## Output Format

Both scripts return results in the same JSON format:

```json
{
  "is_duplicate": true,
  "confidence": 0.95,
  "reasoning": "Both images show the same mountain landscape with identical composition and framing. The main difference is that one appears to have higher dynamic range with more detail in shadows and highlights.",
  "differences_noted": "Second image has better shadow detail and highlight preservation, suggesting HDR processing"
}
```

---

## Integration with Existing Deduplication

You can integrate these VLM approaches into your existing pipeline:

### Example Integration

```python
import cv2
from vlm_duplicate_qwen import check_duplicates_with_qwen, load_qwen_model

# Load model once
model, processor = load_qwen_model("Qwen/Qwen2-VL-7B-Instruct", "cuda")

def vlm_duplicate_filter(image_list):
    """Filter duplicates using VLM."""
    to_keep = []
    to_remove = []

    for i in range(len(image_list)):
        for j in range(i + 1, len(image_list)):
            result = check_duplicates_with_qwen(
                image_list[i],
                image_list[j],
                model=model,
                processor=processor
            )

            if result['is_duplicate'] and result.get('confidence', 0) > 0.7:
                to_remove.append(image_list[j])
                print(f"Duplicate found: {image_list[j]} (duplicate of {image_list[i]})")

    return [img for img in image_list if img not in to_remove]

# Use in your pipeline
filtered_images = vlm_duplicate_filter(your_image_list)
```

---

## Performance Comparison

| Method | Speed (per pair) | Cost | Accuracy | GPU Required |
|--------|-----------------|------|----------|--------------|
| **OpenAI GPT-4o** | ~2-3 seconds | $0.01-0.02 | Very High | No |
| **Qwen 2B (GPU)** | ~1-2 seconds | Free | Good | Yes (8GB VRAM) |
| **Qwen 7B (GPU)** | ~3-5 seconds | Free | High | Yes (16GB VRAM) |
| **Qwen 7B (CPU)** | ~60-120 seconds | Free | High | No |

---

## Recommendations

**For quick testing / small batches:**
- Use OpenAI GPT-4o (fast, easy setup)

**For large-scale processing with GPU:**
- Use Qwen 2.5-VL 7B model (good balance)

**For privacy-sensitive data:**
- Use Qwen 2.5-VL (runs completely offline)

**For limited hardware:**
- Use Qwen 2.5-VL 2B model or OpenAI API

---

## Troubleshooting

### OpenAI Script

**"API key required" error:**
```bash
# Set environment variable
export OPENAI_API_KEY=sk-...
```

**Rate limit errors:**
- Add delays between API calls
- Upgrade your OpenAI plan

### Qwen Script

**Out of memory errors:**
- Use smaller model (2B instead of 7B)
- Use `--cpu` flag (slower but uses RAM instead of VRAM)
- Close other GPU applications

**Model download fails:**
- Check internet connection
- Ensure enough disk space (models are 4-40 GB)
- Try using a mirror or VPN if blocked

**Slow on CPU:**
- This is expected - CPU inference is 30-50x slower
- Consider using OpenAI API instead
- Or get access to a GPU

---

## Ground Truth Testing & Evaluation

### Overview

Test VLM performance on HDR/SDR duplicate detection using existing ground truth datasets across 5 test folders (test_1 through test_5) containing 30 duplicate pairs total.

### Test Dataset Summary

Based on `test_burst_all.py` ground truth:
- **test_1**: 3 duplicate pairs
- **test_2**: 4 duplicate pairs (including chain: 0099→0104→0109)
- **test_3**: 1 duplicate pair
- **test_4**: 13 duplicate pairs
- **test_5**: 9 duplicate pairs
- **Total**: 30 ground truth duplicate pairs

### Testing Strategy

#### Phase 1: Single Pair Validation

Verify VLM works correctly before full evaluation:

```bash
# Test on a non-duplicate pair (should return false)
python vlm_duplicate_qwen.py test_1/004.jpg test_1/039.jpg --model Qwen/Qwen2.5-VL-3B-Instruct

# Test on a known duplicate pair (should return true)
python vlm_duplicate_qwen.py test_1/044_duplicate.jpg test_1/049.jpg --model Qwen/Qwen2.5-VL-3B-Instruct
```

#### Phase 2: Full Ground Truth Evaluation

Create and run `test_vlm_dedup.py` to:
1. Load all ground truth pairs from all 5 test folders
2. Run VLM on each duplicate pair (positive cases)
3. Run VLM on sample non-duplicate pairs (negative cases)
4. Calculate precision, recall, and F1 score
5. Generate detailed comparison report with VLM reasoning

```bash
# Run full evaluation
python test_vlm_dedup.py --model Qwen/Qwen2.5-VL-3B-Instruct
```

### Evaluation Metrics

Track the same metrics as SIFT-based system for direct comparison:

- **True Positives (TP)**: Ground truth duplicates correctly identified
- **False Positives (FP)**: Non-duplicates incorrectly marked as duplicates
- **False Negatives (FN)**: Ground truth duplicates missed
- **Precision**: TP / (TP + FP) - How many detected duplicates are correct
- **Recall**: TP / (TP + FN) - How many actual duplicates are detected
- **F1 Score**: Harmonic mean of precision and recall

### Success Criteria

- **Recall ≥ 90%**: VLM correctly identifies at least 90% of ground truth duplicates
- **Precision ≥ 90%**: VLM has at most 10% false positive rate
- **Interpretability**: VLM provides clear reasoning for each decision

### Comparison with SIFT System

Based on existing test reports, SIFT system achieves:
- Variable precision: 50-100% (depending on test folder)
- Variable recall: 33-100% (depending on test folder)
- Requires manual tuning of thresholds

**VLM Goals:**
- Match or exceed SIFT performance on all test folders
- Eliminate need for manual threshold tuning
- Provide interpretable explanations for decisions

### Expected Advantages of VLM

1. **Semantic understanding**: Identifies duplicates despite exposure/color differences (HDR vs SDR)
2. **No manual tuning**: No angle thresholds, match counts, or other hyperparameters
3. **Interpretable**: Provides reasoning for each decision
4. **Robust to transformations**: Handles crops, rotations, exposure changes
5. **Scene comprehension**: Understands image content, not just feature matching

### Considerations

**Pros:**
- Higher semantic understanding than SIFT
- Handles HDR/SDR exposure differences better
- No hyperparameter tuning needed
- Interpretable reasoning

**Cons:**
- Slower than SIFT (~2-3s per pair vs ~100ms)
- Requires GPU and significant VRAM
- Non-deterministic (temperature=0.1 for consistency)
- Higher resource usage

### Test Script Structure

The `test_vlm_dedup.py` script should:

```python
from vlm_duplicate_qwen import load_qwen_model, check_duplicates_with_qwen
from pathlib import Path

# Ground truth from all test folders
GROUND_TRUTH = {
    "test_1": {"044_duplicate": "049", ...},
    "test_2": {"0074_duplicate": "0079", ...},
    # ... etc
}

# Load model once at startup
model, processor = load_qwen_model("Qwen/Qwen2.5-VL-3B-Instruct", "cuda")

# Test each ground truth pair
for test_folder, duplicates in GROUND_TRUTH.items():
    for dup_img, orig_img in duplicates.items():
        result = check_duplicates_with_qwen(
            f"{test_folder}/{dup_img}.jpg",
            f"{test_folder}/{orig_img}.jpg",
            model=model,
            processor=processor
        )
        # Track TP/FP/FN and generate report
```

### Next Steps After Testing

**If VLM performs well (≥90% precision & recall):**
1. Integrate VLM into main pipeline as deduplication option
2. Add confidence threshold tuning
3. Optimize batch processing for speed
4. Consider hybrid SIFT+VLM approach for edge cases

**If VLM underperforms:**
1. Analyze failure cases and patterns
2. Try 7B model for better accuracy
3. Refine prompt engineering
4. Adjust confidence thresholds
5. Consider VLM as validation step after SIFT

---

## Next Steps

1. **Set up environment**: Activate venv and install packages (see Setup section)
2. **Verify installation**: Check CUDA and PyTorch work correctly
3. **Test single pairs**: Validate VLM on known duplicate and non-duplicate pairs
4. **Run full evaluation**: Execute `test_vlm_dedup.py` on all ground truth data
5. **Analyze results**: Compare VLM performance against SIFT baseline
6. **Choose approach**: Select VLM, SIFT, or hybrid based on results
7. **Integrate**: Add chosen method into main deduplication pipeline

Both VLM methods provide sophisticated scene understanding that goes beyond traditional computer vision, potentially catching edge cases that SIFT might miss while eliminating manual threshold tuning.
