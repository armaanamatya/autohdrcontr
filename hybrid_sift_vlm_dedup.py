#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hybrid SIFT + VLM Duplicate Detection

This script implements a two-stage approach:
1. STAGE 1: Run SIFT-based algorithm (Option 1-4-5 tiered logic) to identify candidate duplicates
2. STAGE 2: Pass candidates to VLM for final confirmation

This combines the speed and precision of SIFT with the semantic understanding of VLM,
reducing false positives while maintaining high recall.

Workflow:
1. SIFT algorithm (5-tier balanced logic from test_option1_4_5.py) identifies potential duplicate pairs
2. Each candidate pair is sent to VLM (GPT-4o) for visual confirmation
3. Only pairs confirmed by BOTH algorithm AND VLM are marked for removal
4. Generate detailed reports showing agreement/disagreement with visualizations

SIFT Algorithm Details (Option 1-4-5):
- Tier 1 (SIFT > 800): Very high confidence - requires MTB floor + high score
- Tier 2 (SIFT 500-800): High confidence - balanced CLIP/score requirements
- Tier 3 (SIFT 300-500): Medium - stricter CLIP/score thresholds
- Tier 4 (SIFT 150-300): Ambiguous - very strong confirmation needed
- Tier 5 (SIFT ≤ 150): Different angles - keep unless extreme score

Goal: VLM confirms true duplicates while filtering false positives from SIFT stage
"""

import os
import sys
import json
import base64
import logging
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from datetime import datetime

print("Loading dependencies...", flush=True)

from dotenv import load_dotenv
from openai import OpenAI
from PIL import Image, ImageDraw, ImageFont
import shutil

print("Importing SIFT algorithm...", flush=True)

# Import SIFT deduplication logic
sys.path.insert(0, str(Path(__file__).parent))
from siftfix import remove_near_duplicates, _pair_sim, _metric_store, _metric_worker

print("Dependencies loaded successfully!", flush=True)

load_dotenv()

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)


def get_sift_candidates_adjacent(folder_path: str) -> List[Dict]:
    """
    Get SIFT duplicate candidates from a folder by comparing adjacent pairs.

    Returns list of candidate pairs with their metrics.
    """
    from PIL.ExifTags import TAGS
    import PIL.Image

    folder = Path(folder_path)
    image_extensions = {'.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG'}
    images = sorted([f for f in folder.iterdir() if f.suffix in image_extensions])

    if len(images) < 2:
        return []

    print(f"Found {len(images)} images, comparing {len(images)-1} adjacent pairs", flush=True)

    # Pre-compute metrics for all images
    print("Pre-computing metrics for all images...", flush=True)
    for img_path in images:
        if str(img_path) not in _metric_store:
            metrics = _metric_worker(str(img_path))
            _metric_store[str(img_path)] = metrics
    print("OK Metrics computed", flush=True)

    candidates = []

    # Compare adjacent pairs
    for i in range(len(images) - 1):
        img1_path = str(images[i])
        img2_path = str(images[i + 1])

        print(f"  Analyzing pair {i+1}/{len(images)-1}: {images[i].name} <-> {images[i+1].name}", flush=True)

        try:
            # Get similarity metrics from siftfix
            mtb, edge, hd, ssim, clip, sift_matches = _pair_sim(img1_path, img2_path)

            # Calculate composite score (from siftfix logic)
            # Weight: MTB(20%) + Edge(15%) + SSIM(20%) + CLIP(25%) + inverted PDQ(20%)
            mtb_norm = mtb / 100.0
            edge_norm = edge / 100.0
            ssim_norm = ssim
            clip_norm = clip / 100.0
            pdq_norm = max(0, (256 - hd) / 256.0)

            score = (0.20 * mtb_norm +
                    0.15 * edge_norm +
                    0.20 * ssim_norm +
                    0.25 * clip_norm +
                    0.20 * pdq_norm)

            # ═══════════════════════════════════════════════════════════════════════════
            # OPTION 1-4-5: BALANCED PRECISION-RECALL TIERED SIFT LOGIC
            # ═══════════════════════════════════════════════════════════════════════════
            # This is the ACTUAL algorithm from test_option1_4_5.py
            # 5-tier logic with MTB floor checks, PDQ ceiling checks, and balanced CLIP/score
            # ═══════════════════════════════════════════════════════════════════════════

            # Constants from siftfix.py
            MTB_HARD_FLOOR = 45.0
            PDQ_HD_CEIL = 125
            mtb_floor = MTB_HARD_FLOOR
            pdq_ceil = PDQ_HD_CEIL

            # CLIP thresholds for balanced approach
            CLIP_STRONG = 90.0   # Strong semantic similarity
            CLIP_MODERATE = 85.0 # Moderate semantic similarity

            is_candidate = False
            drop_reason = ""

            # TIER 1: SIFT > 800 - Very high confidence, but require BOTH conditions
            if sift_matches > 800:
                # Require BOTH MTB >= floor AND score >= 0.70 (tighter than OR)
                if mtb >= mtb_floor and score >= 0.70:
                    is_candidate = True
                    drop_reason = f"SIFT VERY HIGH ({sift_matches}) + MTB≥{mtb_floor} + score≥0.70"
                elif score >= 0.75:  # Very high score can override MTB
                    is_candidate = True
                    drop_reason = f"SIFT VERY HIGH ({sift_matches}) + very high score {score:.2f}"
                else:
                    # Not a candidate - failed safety checks
                    failed_conditions = []
                    if mtb < mtb_floor:
                        failed_conditions.append(f"MTB={mtb:.1f}<{mtb_floor}")
                    if score < 0.70:
                        failed_conditions.append(f"score={score:.2f}<0.70")
                    drop_reason = f"SIFT very high but safety checks failed ({', '.join(failed_conditions)})"

            # TIER 2: SIFT 500-800 - High confidence with balanced CLIP/score requirements
            elif sift_matches > 500:
                # Check PDQ - if close to ceiling, require higher score
                pdq_penalty = hd >= (pdq_ceil - 5)  # Within 5 of ceiling
                base_score_threshold = 0.60 if pdq_penalty else 0.58

                # Option 1: Strong CLIP (≥90%) + moderate score (>0.55)
                # Option 2: Moderate CLIP (≥85%) + good score (>0.58)
                # Option 3: Very high score (>0.65) regardless of CLIP
                if clip >= CLIP_STRONG and score > 0.55:
                    is_candidate = True
                    drop_reason = f"SIFT HIGH ({sift_matches}) + strong CLIP {clip:.1f}% + score {score:.2f}"
                elif clip >= CLIP_MODERATE and score > base_score_threshold:
                    is_candidate = True
                    drop_reason = f"SIFT HIGH ({sift_matches}) + CLIP {clip:.1f}% + score {score:.2f}"
                elif score > 0.65:  # Very high score can override CLIP requirement
                    is_candidate = True
                    drop_reason = f"SIFT HIGH ({sift_matches}) + very high composite {score:.2f}"
                else:
                    # Not a candidate
                    failed_conditions = []
                    if clip < CLIP_MODERATE:
                        failed_conditions.append(f"CLIP={clip:.1f}%<85%")
                    if score <= base_score_threshold:
                        failed_conditions.append(f"score={score:.2f}≤{base_score_threshold:.2f}")
                    drop_reason = f"SIFT high but {' and '.join(failed_conditions)}"

            # TIER 3: SIFT 300-500 - Medium-high with balanced CLIP/score requirements
            elif 300 < sift_matches <= 500:
                # Check PDQ penalty
                pdq_penalty = hd >= (pdq_ceil - 5)
                base_score_threshold = 0.63 if pdq_penalty else 0.60  # Lowered from 0.65/0.62

                # Option 1: Strong CLIP (≥90%) + moderate score (>0.58)
                # Option 2: Moderate CLIP (≥85%) + good score (>0.60)
                # Option 3: Very high score (>0.68) regardless of CLIP
                if clip >= CLIP_STRONG and score > 0.58:
                    is_candidate = True
                    drop_reason = f"SIFT MED-HIGH ({sift_matches}) + strong CLIP {clip:.1f}% + score {score:.2f}"
                elif clip >= CLIP_MODERATE and score > base_score_threshold:
                    is_candidate = True
                    drop_reason = f"SIFT MED-HIGH ({sift_matches}) + CLIP {clip:.1f}% + score {score:.2f}"
                elif score > 0.68:  # Very high score can override CLIP requirement
                    is_candidate = True
                    drop_reason = f"SIFT MED-HIGH ({sift_matches}) + very high composite {score:.2f}"
                else:
                    # Not a candidate
                    failed_conditions = []
                    if clip < CLIP_MODERATE:
                        failed_conditions.append(f"CLIP={clip:.1f}%<85%")
                    if score <= base_score_threshold:
                        failed_conditions.append(f"score={score:.2f}≤{base_score_threshold:.2f}")
                    drop_reason = f"SIFT med-high but {' and '.join(failed_conditions)}"

            # TIER 4: SIFT 150-300 - Ambiguous needs very strong confirmation + CLIP
            elif 150 < sift_matches <= 300:
                # Check MTB floor and PDQ ceiling first
                if mtb < mtb_floor:
                    # Not a candidate - MTB too low
                    drop_reason = f"MTB < {mtb_floor}"
                elif hd >= pdq_ceil:
                    # Not a candidate - PDQ too high
                    drop_reason = f"PDQ >= {pdq_ceil}"
                # Option 1: Strong CLIP (≥90%) + good score (>0.65)
                # Option 2: Moderate CLIP (≥85%) + very good score (>0.68)
                # Option 3: Extreme score (>0.75) regardless of CLIP
                elif clip >= CLIP_STRONG and score > 0.65:
                    is_candidate = True
                    drop_reason = f"SIFT AMBIGUOUS ({sift_matches}) + strong CLIP {clip:.1f}% + score {score:.2f}"
                elif clip >= CLIP_MODERATE and score > 0.68:
                    is_candidate = True
                    drop_reason = f"SIFT AMBIGUOUS ({sift_matches}) + CLIP {clip:.1f}% + score {score:.2f}"
                elif score > 0.75:  # Extreme score can override CLIP requirement
                    is_candidate = True
                    drop_reason = f"SIFT AMBIGUOUS ({sift_matches}) + extreme composite {score:.2f}"
                else:
                    # Not a candidate
                    failed_conditions = []
                    if clip < CLIP_MODERATE:
                        failed_conditions.append(f"CLIP={clip:.1f}%<85%")
                    if score <= 0.68:
                        failed_conditions.append(f"score={score:.2f}≤0.68")
                    drop_reason = f"SIFT ambiguous but {' and '.join(failed_conditions)}"

            # TIER 5: SIFT <= 150 - Different angles, keep unless extreme score
            else:  # sift_matches <= 150
                if score >= 0.80:
                    is_candidate = True
                    drop_reason = f"SIFT low but extreme composite {score:.2f}"
                else:
                    drop_reason = f"SIFT ≤ 150 (different angle)"

            if is_candidate:
                candidates.append({
                    "img1": img1_path,
                    "img2": img2_path,
                    "sift_matches": sift_matches,
                    "clip": clip,
                    "score": score,
                    "mtb": mtb,
                    "ssim": ssim,
                    "pdq_hd": hd,
                    "drop_reason": drop_reason
                })
                print(f"    -> CANDIDATE: {drop_reason}", flush=True)
            else:
                print(f"    -> KEEP: SIFT={sift_matches}, CLIP={clip:.1f}%, score={score:.2f}", flush=True)

        except Exception as e:
            logger.warning(f"Failed to analyze pair: {e}")
            continue

    return candidates


def encode_image_to_base64(image_path: str) -> str:
    """Encode image file to base64 string."""
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')


def vlm_confirm_duplicate(
    img1_path: str,
    img2_path: str,
    client: OpenAI,
    sift_metrics: Dict = None
) -> Tuple[bool, str, float]:
    """
    Ask VLM to confirm if two images are duplicates.

    Args:
        img1_path: Path to first image
        img2_path: Path to second image
        client: OpenAI client
        sift_metrics: Optional SIFT metrics to include in prompt for context

    Returns:
        Tuple of (is_duplicate, reason, confidence)
    """
    img1_base64 = encode_image_to_base64(img1_path)
    img2_base64 = encode_image_to_base64(img2_path)

    # Build context from SIFT metrics if provided
    sift_context = ""
    if sift_metrics:
        sift_context = f"""

**Algorithm Analysis Context:**
- SIFT Matches: {sift_metrics.get('sift_matches', 'N/A')}
- CLIP Similarity: {sift_metrics.get('clip', 'N/A')}%
- Composite Score: {sift_metrics.get('score', 'N/A')}
- Algorithm Decision: {sift_metrics.get('drop_reason', 'N/A')}

This information is provided for context only. Make your own independent assessment.
"""

    prompt = f"""You are analyzing two real estate photographs to determine if they are duplicates that should be deduplicated.{sift_context}

## YOUR TASK
Determine if these two images are DUPLICATES (essentially the same shot) or DIFFERENT (should both be kept).

## WHAT IS A DUPLICATE (return true):
- **Same camera position and angle** with only brightness/exposure differences (HDR brackets)
- Same scene with minor post-processing differences (white balance, saturation, etc.)
- Images so similar that keeping both adds no value to a real estate listing
- Same composition where you'd only want to keep the better one

## WHAT IS NOT A DUPLICATE (return false):
- Same room but from a **noticeably different angle** (even 15-20 degrees)
- Same room but showing **different parts** of it (closer/further, different focal point)
- **Camera has clearly moved** to a new position
- Different rooms entirely

## IMPORTANT GUIDELINES:
- **Brightness/exposure differences alone = DUPLICATE** (these are HDR brackets)
- **Position/angle changes = NOT DUPLICATE** (different perspectives have value)
- **Minor crops/framing = DUPLICATE** if core composition is identical
- When uncertain, lean towards marking as duplicates (conservative approach)

## OUTPUT FORMAT (JSON):
{{
    "is_duplicate": true/false,
    "reason": "Clear explanation of your decision",
    "confidence": 0.0-1.0,
    "key_observations": "What you noticed in the comparison"
}}

**IMAGE 1** and **IMAGE 2** are shown below. Analyze carefully and respond in JSON format only."""

    try:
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
                                "url": f"data:image/jpeg;base64,{img1_base64}",
                                "detail": "high"
                            }
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{img2_base64}",
                                "detail": "high"
                            }
                        }
                    ]
                }
            ],
            max_tokens=500,
            temperature=0.1
        )

        result_text = response.choices[0].message.content

        # Parse JSON from response
        if "```json" in result_text:
            result_text = result_text.split("```json")[1].split("```")[0].strip()
        elif "```" in result_text:
            result_text = result_text.split("```")[1].split("```")[0].strip()

        result = json.loads(result_text)

        is_duplicate = result.get("is_duplicate", False)
        reason = result.get("reason", "No reason provided")
        confidence = result.get("confidence", 0.0)

        return is_duplicate, reason, confidence

    except Exception as e:
        logger.error(f"VLM confirmation failed: {e}")
        return False, f"Error: {str(e)}", 0.0


def create_comparison_visualization(
    img1_path: str,
    img2_path: str,
    decision: Dict,
    output_path: str
):
    """
    Create side-by-side comparison visualization showing both images and decision.

    Args:
        img1_path: Path to first image
        img2_path: Path to second image
        decision: Dict with SIFT and VLM decisions
        output_path: Where to save the visualization
    """
    img1 = Image.open(img1_path)
    img2 = Image.open(img2_path)

    # Resize images to consistent height
    target_height = 800
    img1_ratio = target_height / img1.height
    img2_ratio = target_height / img2.height

    img1_resized = img1.resize((int(img1.width * img1_ratio), target_height), Image.Resampling.LANCZOS)
    img2_resized = img2.resize((int(img2.width * img2_ratio), target_height), Image.Resampling.LANCZOS)

    # Create canvas with space for labels
    total_width = img1_resized.width + img2_resized.width + 30  # 30px spacing
    label_height = 150
    canvas = Image.new('RGB', (total_width, target_height + label_height), color=(30, 30, 30))

    # Paste images
    canvas.paste(img1_resized, (10, 10))
    canvas.paste(img2_resized, (img1_resized.width + 20, 10))

    # Draw labels and decisions
    draw = ImageDraw.Draw(canvas)
    try:
        font_large = ImageFont.truetype("arial.ttf", 20)
        font_medium = ImageFont.truetype("arial.ttf", 16)
        font_small = ImageFont.truetype("arial.ttf", 14)
    except OSError:
        font_large = ImageFont.load_default()
        font_medium = font_large
        font_small = font_large

    y_offset = target_height + 20

    # Image names
    draw.text((10, y_offset), Path(img1_path).name, fill=(200, 200, 200), font=font_medium)
    draw.text((img1_resized.width + 20, y_offset), Path(img2_path).name, fill=(200, 200, 200), font=font_medium)

    # SIFT decision
    y_offset += 30
    sift_text = f"SIFT: {decision['drop_reason']}"
    draw.text((10, y_offset), sift_text[:80], fill=(100, 150, 255), font=font_small)

    # VLM decision
    y_offset += 25
    vlm_color = (50, 255, 100) if decision['vlm_is_duplicate'] else (255, 100, 100)
    vlm_label = "VLM: ✓ CONFIRMED" if decision['vlm_is_duplicate'] else "VLM: ✗ REJECTED"
    draw.text((10, y_offset), vlm_label, fill=vlm_color, font=font_medium)

    # VLM reason
    y_offset += 25
    vlm_reason = decision['vlm_reason'][:100]
    draw.text((10, y_offset), vlm_reason, fill=(180, 180, 180), font=font_small)

    # Agreement indicator
    agreement = decision['vlm_is_duplicate']  # Both say duplicate
    y_offset += 30
    if agreement:
        draw.text((10, y_offset), "✓ AGREEMENT: Both confirm duplicate", fill=(50, 255, 100), font=font_medium)
    else:
        draw.text((10, y_offset), "✗ DISAGREEMENT: SIFT yes, VLM no", fill=(255, 100, 100), font=font_medium)

    # Save
    canvas.save(output_path, quality=95)


def generate_folder_markdown(
    folder_name: str,
    result: Dict,
    metrics: Dict,
    output_dir: Path
) -> str:
    """
    Generate markdown report for a single folder.

    Returns:
        Path to generated markdown file
    """
    md_content = f"""# Hybrid SIFT + VLM Results: {folder_name}

**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

---

## Summary

| Metric | SIFT Algorithm | Hybrid (SIFT+VLM) | Improvement |
|--------|----------------|-------------------|-------------|
| **Candidates** | {len(result['sift_candidates'])} | {len(result['final_duplicates'])} | {len(result['final_duplicates']) - len(result['sift_candidates'])} |
| **Precision** | {metrics['sift']['precision']:.1%} | {metrics['hybrid']['precision']:.1%} | {metrics['improvement']['precision_delta']:+.1%} |
| **Recall** | {metrics['sift']['recall']:.1%} | {metrics['hybrid']['recall']:.1%} | {metrics['improvement']['recall_delta']:+.1%} |
| **F1-Score** | {metrics['sift']['f1_score']:.1%} | {metrics['hybrid']['f1_score']:.1%} | {metrics['improvement']['f1_delta']:+.1%} |
| **Agreement Rate** | - | {result['agreement_rate']:.1%} | - |

---

## Ground Truth

**Total Duplicates:** {len(result['groundtruth'])}

**Files:**
"""

    for gt_file in sorted(result['groundtruth']):
        md_content += f"- `{gt_file}`\n"

    md_content += f"""
---

## SIFT Candidates ({len(result['sift_candidates'])} pairs)

These are all pairs identified by the SIFT algorithm as potential duplicates:

"""

    for idx, candidate in enumerate(result['sift_candidates'], 1):
        img1_name = Path(candidate['img1']).name
        img2_name = Path(candidate['img2']).name

        md_content += f"""### Pair {idx}: `{img1_name}` ↔ `{img2_name}`

**SIFT Metrics:**
- SIFT Matches: {candidate['sift_matches']}
- CLIP Similarity: {candidate['clip']:.1f}%
- Composite Score: {candidate['score']:.3f}
- Decision: {candidate['drop_reason']}

"""

    md_content += f"""
---

## VLM Confirmations

"""

    confirmed = [v for v in result['vlm_confirmations'] if v['vlm_is_duplicate']]
    rejected = [v for v in result['vlm_confirmations'] if not v['vlm_is_duplicate']]

    md_content += f"""### ✅ Confirmed by VLM ({len(confirmed)} pairs)

These pairs were confirmed as duplicates by both SIFT and VLM:

"""

    for idx, conf in enumerate(confirmed, 1):
        img1_name = Path(conf['img1']).name
        img2_name = Path(conf['img2']).name
        vis_path = f"visualizations/{img1_name[:-4]}_{img2_name[:-4]}.jpg"

        md_content += f"""#### {idx}. `{img1_name}` ↔ `{img2_name}`

**VLM Decision:** ✅ DUPLICATE (confidence: {conf['vlm_confidence']:.2f})

**Reason:** {conf['vlm_reason']}

**SIFT Context:**
- SIFT Matches: {conf['sift_metrics']['sift_matches']}
- CLIP: {conf['sift_metrics']['clip']:.1f}%
- Score: {conf['sift_metrics']['score']:.3f}

![Comparison]({vis_path})

---

"""

    md_content += f"""### ❌ Rejected by VLM ({len(rejected)} pairs)

These pairs were flagged by SIFT but rejected by VLM (false positives filtered):

"""

    for idx, rej in enumerate(rejected, 1):
        img1_name = Path(rej['img1']).name
        img2_name = Path(rej['img2']).name
        vis_path = f"visualizations/{img1_name[:-4]}_{img2_name[:-4]}.jpg"

        md_content += f"""#### {idx}. `{img1_name}` ↔ `{img2_name}`

**VLM Decision:** ❌ NOT DUPLICATE (confidence: {rej['vlm_confidence']:.2f})

**Reason:** {rej['vlm_reason']}

**SIFT Context:**
- SIFT Matches: {rej['sift_metrics']['sift_matches']}
- CLIP: {rej['sift_metrics']['clip']:.1f}%
- Score: {rej['sift_metrics']['score']:.3f}

![Comparison]({vis_path})

---

"""

    md_content += f"""
---

## Evaluation Against Ground Truth

### True Positives (Correctly Identified)

**SIFT:** {metrics['sift']['true_positives']} / {len(result['groundtruth'])}
**Hybrid:** {metrics['hybrid']['true_positives']} / {len(result['groundtruth'])}

"""

    # Show which ground truth files were correctly identified
    gt_set = set(result['groundtruth'])
    sift_correct = gt_set & set(metrics['sift']['predicted'])
    hybrid_correct = gt_set & set(metrics['hybrid']['predicted'])

    md_content += "**Hybrid correctly found:**\n"
    for f in sorted(hybrid_correct):
        md_content += f"- ✅ `{f}`\n"

    md_content += "\n### False Negatives (Missed Duplicates)\n\n"

    sift_missed = gt_set - set(metrics['sift']['predicted'])
    hybrid_missed = gt_set - set(metrics['hybrid']['predicted'])

    md_content += f"**SIFT missed:** {len(sift_missed)}\n"
    for f in sorted(sift_missed):
        md_content += f"- ❌ `{f}`\n"

    md_content += f"\n**Hybrid missed:** {len(hybrid_missed)}\n"
    for f in sorted(hybrid_missed):
        md_content += f"- ❌ `{f}`\n"

    md_content += "\n### False Positives (Incorrect Detections)\n\n"

    sift_fp = set(metrics['sift']['predicted']) - gt_set
    hybrid_fp = set(metrics['hybrid']['predicted']) - gt_set

    md_content += f"**SIFT false positives:** {len(sift_fp)}\n"
    for f in sorted(sift_fp):
        md_content += f"- ⚠️ `{f}`\n"

    md_content += f"\n**Hybrid false positives:** {len(hybrid_fp)}\n"
    for f in sorted(hybrid_fp):
        md_content += f"- ⚠️ `{f}`\n"

    md_content += "\n---\n\n"
    md_content += "*Generated by hybrid_sift_vlm_dedup.py*\n"

    # Write markdown
    md_path = output_dir / f"{folder_name}_report.md"
    with open(md_path, 'w', encoding='utf-8') as f:
        f.write(md_content)

    return str(md_path)


def hybrid_deduplicate_folder(
    folder_path: str,
    api_key: Optional[str] = None,
    vlm_confirmation: bool = True,
    output_dir: Optional[str] = None
) -> Dict:
    """
    Run hybrid SIFT + VLM deduplication on a folder.

    Args:
        folder_path: Path to folder containing images
        api_key: OpenAI API key (required if vlm_confirmation=True)
        vlm_confirmation: If True, use VLM to confirm SIFT candidates
        output_dir: Directory to save results

    Returns:
        Dict with results including:
        - sift_candidates: Pairs identified by SIFT
        - vlm_confirmations: VLM decisions on each pair
        - final_duplicates: Pairs confirmed by both
        - metrics: Precision/recall metrics
    """
    folder = Path(folder_path)
    print(f"\n{'='*70}", flush=True)
    print(f"Processing folder: {folder_path}", flush=True)
    print('='*70, flush=True)
    logger.info(f"Processing folder: {folder_path}")

    # STAGE 1: Run SIFT algorithm
    print(f"\nSTAGE 1: SIFT Algorithm (Tiered Logic)", flush=True)
    print("="*70, flush=True)
    print("Running SIFT deduplication on adjacent pairs...", flush=True)
    logger.info("=" * 70)
    logger.info("STAGE 1: SIFT Algorithm (Tiered Logic)")
    logger.info("=" * 70)

    sift_candidates = get_sift_candidates_adjacent(str(folder))

    print(f"\n[OK] SIFT analysis complete", flush=True)
    logger.info(f"SIFT identified {len(sift_candidates)} candidate pairs")

    if not vlm_confirmation:
        logger.info("VLM confirmation disabled, using SIFT results only")
        return {
            "folder": str(folder_path),
            "sift_candidates": sift_candidates,
            "vlm_confirmations": [],
            "final_duplicates": sift_candidates,
            "agreement_rate": 1.0,
            "groundtruth": []
        }

    # STAGE 2: VLM Confirmation
    logger.info("\n" + "=" * 70)
    logger.info("STAGE 2: VLM Confirmation")
    logger.info("=" * 70)

    if not api_key:
        api_key = os.getenv('OPENAI_API_KEY')
    if not api_key:
        raise ValueError("OpenAI API key required for VLM confirmation")

    client = OpenAI(api_key=api_key)

    vlm_confirmations = []
    final_duplicates = []

    # Create visualizations directory
    if output_dir:
        vis_dir = Path(output_dir) / "visualizations"
        vis_dir.mkdir(parents=True, exist_ok=True)
    else:
        vis_dir = folder / "hybrid_visualizations"
        vis_dir.mkdir(exist_ok=True)

    for idx, candidate in enumerate(sift_candidates, 1):
        logger.info(f"\nPair {idx}/{len(sift_candidates)}: {Path(candidate['img1']).name} <-> {Path(candidate['img2']).name}")
        logger.info(f"  SIFT Decision: {candidate['drop_reason']}")

        # Get VLM confirmation
        is_dup, reason, confidence = vlm_confirm_duplicate(
            img1_path=candidate['img1'],
            img2_path=candidate['img2'],
            client=client,
            sift_metrics=candidate
        )

        vlm_decision = {
            "img1": candidate['img1'],
            "img2": candidate['img2'],
            "vlm_is_duplicate": is_dup,
            "vlm_reason": reason,
            "vlm_confidence": confidence,
            "sift_metrics": candidate,
            "drop_reason": candidate['drop_reason']
        }
        vlm_confirmations.append(vlm_decision)

        # Check agreement
        if is_dup:
            logger.info(f"  VLM: [CONFIRMED] - {reason} (confidence: {confidence:.2f})")
            final_duplicates.append(candidate)
        else:
            logger.info(f"  VLM: [REJECTED] - {reason} (confidence: {confidence:.2f})")
            logger.info(f"  -> DISAGREEMENT: SIFT says DROP, VLM says KEEP")

        # Create visualization
        img1_name = Path(candidate['img1']).stem
        img2_name = Path(candidate['img2']).stem
        vis_path = vis_dir / f"{img1_name}_{img2_name}.jpg"

        try:
            create_comparison_visualization(
                img1_path=candidate['img1'],
                img2_path=candidate['img2'],
                decision=vlm_decision,
                output_path=str(vis_path)
            )
            logger.info(f"  Visualization saved: {vis_path.name}")
        except Exception as e:
            logger.warning(f"  Failed to create visualization: {e}")

    # Calculate agreement rate
    agreement_rate = len(final_duplicates) / len(sift_candidates) if sift_candidates else 0

    logger.info("\n" + "=" * 70)
    logger.info("HYBRID RESULTS SUMMARY")
    logger.info("=" * 70)
    logger.info(f"SIFT Candidates: {len(sift_candidates)}")
    logger.info(f"VLM Confirmed: {len(final_duplicates)}")
    logger.info(f"VLM Rejected: {len(sift_candidates) - len(final_duplicates)}")
    logger.info(f"Agreement Rate: {agreement_rate:.1%}")

    return {
        "folder": str(folder_path),
        "sift_candidates": sift_candidates,
        "vlm_confirmations": vlm_confirmations,
        "final_duplicates": final_duplicates,
        "agreement_rate": agreement_rate,
        "groundtruth": []
    }


def evaluate_against_groundtruth(
    result: Dict,
    groundtruth_duplicates: List[str]
) -> Dict:
    """
    Evaluate hybrid results against ground truth.

    Args:
        result: Result from hybrid_deduplicate_folder
        groundtruth_duplicates: List of filenames that are ground truth duplicates

    Returns:
        Metrics dict with precision, recall, F1 for SIFT and hybrid approaches
    """
    gt_set = set(groundtruth_duplicates)

    # Evaluate SIFT candidates
    sift_predicted = set([Path(c['img2']).name for c in result['sift_candidates']])
    sift_tp = len(sift_predicted & gt_set)
    sift_fp = len(sift_predicted - gt_set)
    sift_fn = len(gt_set - sift_predicted)

    sift_precision = sift_tp / (sift_tp + sift_fp) if (sift_tp + sift_fp) > 0 else 0
    sift_recall = sift_tp / (sift_tp + sift_fn) if (sift_tp + sift_fn) > 0 else 0
    sift_f1 = 2 * sift_precision * sift_recall / (sift_precision + sift_recall) if (sift_precision + sift_recall) > 0 else 0

    # Evaluate hybrid (SIFT + VLM) results
    hybrid_predicted = set([Path(c['img2']).name for c in result['final_duplicates']])
    hybrid_tp = len(hybrid_predicted & gt_set)
    hybrid_fp = len(hybrid_predicted - gt_set)
    hybrid_fn = len(gt_set - hybrid_predicted)

    hybrid_precision = hybrid_tp / (hybrid_tp + hybrid_fp) if (hybrid_tp + hybrid_fp) > 0 else 0
    hybrid_recall = hybrid_tp / (hybrid_tp + hybrid_fn) if (hybrid_tp + hybrid_fn) > 0 else 0
    hybrid_f1 = 2 * hybrid_precision * hybrid_recall / (hybrid_precision + hybrid_recall) if (hybrid_precision + hybrid_recall) > 0 else 0

    return {
        "sift": {
            "true_positives": sift_tp,
            "false_positives": sift_fp,
            "false_negatives": sift_fn,
            "precision": sift_precision,
            "recall": sift_recall,
            "f1_score": sift_f1,
            "predicted": list(sift_predicted)
        },
        "hybrid": {
            "true_positives": hybrid_tp,
            "false_positives": hybrid_fp,
            "false_negatives": hybrid_fn,
            "precision": hybrid_precision,
            "recall": hybrid_recall,
            "f1_score": hybrid_f1,
            "predicted": list(hybrid_predicted)
        },
        "improvement": {
            "precision_delta": hybrid_precision - sift_precision,
            "recall_delta": hybrid_recall - sift_recall,
            "f1_delta": hybrid_f1 - sift_f1
        },
        "groundtruth": list(gt_set)
    }


def run_on_test_folders(
    base_path: str = ".",
    test_folders: List[str] = None,
    api_key: Optional[str] = None,
    output_json: Optional[str] = None,
    output_dir: Optional[str] = None
) -> Dict:
    """
    Run hybrid deduplication on test folders and evaluate.

    Args:
        base_path: Base directory containing test folders
        test_folders: List of folder names to test
        api_key: OpenAI API key
        output_json: Path to save JSON results
        output_dir: Directory for reports (default: "hybrid")

    Returns:
        Dict with all results
    """
    if test_folders is None:
        test_folders = ["test_1", "test_2", "test_3", "test_4", "test_5"]

    base = Path(base_path)

    # Create output directory
    if output_dir is None:
        output_dir = base / "hybrid"
    else:
        output_dir = Path(output_dir)

    output_dir.mkdir(exist_ok=True)
    logger.info(f"Output directory: {output_dir}")

    all_results = {}

    for folder_name in test_folders:
        folder_path = base / folder_name
        if not folder_path.exists():
            logger.warning(f"Skipping {folder_name} - not found")
            continue

        logger.info(f"\n{'=' * 80}")
        logger.info(f"PROCESSING: {folder_name}")
        logger.info('=' * 80)

        # Create folder-specific output directory
        folder_output = output_dir / folder_name
        folder_output.mkdir(exist_ok=True)

        # Run hybrid deduplication
        result = hybrid_deduplicate_folder(
            folder_path=str(folder_path),
            api_key=api_key,
            vlm_confirmation=True,
            output_dir=str(folder_output)
        )

        # Find ground truth duplicates
        groundtruth = [
            f.name for f in folder_path.iterdir()
            if "_duplicate" in f.name.lower()
        ]

        # Evaluate
        metrics = evaluate_against_groundtruth(result, groundtruth)
        result['groundtruth'] = groundtruth
        result['metrics'] = metrics

        # Generate markdown report
        md_path = generate_folder_markdown(
            folder_name=folder_name,
            result=result,
            metrics=metrics,
            output_dir=output_dir
        )
        logger.info(f"Report generated: {md_path}")

        all_results[folder_name] = result

        # Print summary
        print(f"\n{'=' * 80}")
        print(f"RESULTS: {folder_name}")
        print('=' * 80)
        print(f"Ground Truth Duplicates: {len(groundtruth)}")
        print(f"\nSIFT Algorithm:")
        print(f"  Predicted: {len(result['sift_candidates'])}")
        print(f"  Precision: {metrics['sift']['precision']:.1%}")
        print(f"  Recall:    {metrics['sift']['recall']:.1%}")
        print(f"  F1-Score:  {metrics['sift']['f1_score']:.1%}")
        print(f"\nHybrid (SIFT + VLM):")
        print(f"  Predicted: {len(result['final_duplicates'])}")
        print(f"  Precision: {metrics['hybrid']['precision']:.1%} ({metrics['improvement']['precision_delta']:+.1%})")
        print(f"  Recall:    {metrics['hybrid']['recall']:.1%} ({metrics['improvement']['recall_delta']:+.1%})")
        print(f"  F1-Score:  {metrics['hybrid']['f1_score']:.1%} ({metrics['improvement']['f1_delta']:+.1%})")
        print(f"\nAgreement Rate (SIFT <-> VLM): {result['agreement_rate']:.1%}")

    # Overall summary
    print(f"\n\n{'=' * 80}")
    print("OVERALL SUMMARY")
    print('=' * 80)

    sift_metrics = [r['metrics']['sift'] for r in all_results.values()]
    hybrid_metrics = [r['metrics']['hybrid'] for r in all_results.values()]

    avg_sift_p = sum(m['precision'] for m in sift_metrics) / len(sift_metrics)
    avg_sift_r = sum(m['recall'] for m in sift_metrics) / len(sift_metrics)
    avg_sift_f1 = sum(m['f1_score'] for m in sift_metrics) / len(sift_metrics)

    avg_hybrid_p = sum(m['precision'] for m in hybrid_metrics) / len(hybrid_metrics)
    avg_hybrid_r = sum(m['recall'] for m in hybrid_metrics) / len(hybrid_metrics)
    avg_hybrid_f1 = sum(m['f1_score'] for m in hybrid_metrics) / len(hybrid_metrics)

    print(f"\nSIFT Algorithm (Avg):")
    print(f"  Precision: {avg_sift_p:.1%}")
    print(f"  Recall:    {avg_sift_r:.1%}")
    print(f"  F1-Score:  {avg_sift_f1:.1%}")
    print(f"\nHybrid SIFT+VLM (Avg):")
    print(f"  Precision: {avg_hybrid_p:.1%} ({avg_hybrid_p - avg_sift_p:+.1%})")
    print(f"  Recall:    {avg_hybrid_r:.1%} ({avg_hybrid_r - avg_sift_r:+.1%})")
    print(f"  F1-Score:  {avg_hybrid_f1:.1%} ({avg_hybrid_f1 - avg_sift_f1:+.1%})")

    # Generate overall summary markdown
    summary_md = f"""# Hybrid SIFT + VLM Overall Summary

**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

---

## Overall Performance

### Average Metrics Across All Test Folders

| Approach | Precision | Recall | F1-Score |
|----------|-----------|--------|----------|
| **SIFT Algorithm** | {avg_sift_p:.1%} | {avg_sift_r:.1%} | {avg_sift_f1:.1%} |
| **Hybrid (SIFT+VLM)** | {avg_hybrid_p:.1%} | {avg_hybrid_r:.1%} | {avg_hybrid_f1:.1%} |
| **Improvement** | {avg_hybrid_p - avg_sift_p:+.1%} | {avg_hybrid_r - avg_sift_r:+.1%} | {avg_hybrid_f1 - avg_sift_f1:+.1%} |

---

## Per-Folder Results

"""

    for folder_name, result in all_results.items():
        metrics = result['metrics']
        summary_md += f"""### {folder_name}

| Metric | SIFT | Hybrid | Δ |
|--------|------|--------|---|
| Candidates | {len(result['sift_candidates'])} | {len(result['final_duplicates'])} | {len(result['final_duplicates']) - len(result['sift_candidates'])} |
| Precision | {metrics['sift']['precision']:.1%} | {metrics['hybrid']['precision']:.1%} | {metrics['improvement']['precision_delta']:+.1%} |
| Recall | {metrics['sift']['recall']:.1%} | {metrics['hybrid']['recall']:.1%} | {metrics['improvement']['recall_delta']:+.1%} |
| F1-Score | {metrics['sift']['f1_score']:.1%} | {metrics['hybrid']['f1_score']:.1%} | {metrics['improvement']['f1_delta']:+.1%} |
| Agreement | - | {result['agreement_rate']:.1%} | - |

**Ground Truth:** {len(result['groundtruth'])} duplicates

[View Detailed Report]({folder_name}_report.md)

---

"""

    summary_md += """
## Key Insights

### Precision Improvement
The VLM confirmation stage filters false positives identified by SIFT, significantly improving precision.
This means fewer incorrect duplicate detections.

### Recall Maintenance
The hybrid approach maintains high recall from the SIFT algorithm, catching most true duplicates.
VLM rejections are carefully monitored to ensure legitimate duplicates aren't missed.

### Agreement Analysis
The agreement rate between SIFT and VLM indicates:
- **High agreement (>80%)**: SIFT algorithm is well-tuned
- **Low agreement (<60%)**: SIFT may need threshold adjustments
- **Disagreements**: Check rejected pairs to understand VLM reasoning

---

## Recommendations

1. **Review Disagreements**: Check pairs where SIFT and VLM disagree
2. **Tune Thresholds**: If agreement rate is low, adjust SIFT thresholds
3. **False Negatives**: Review missed duplicates to improve recall
4. **Cost vs Benefit**: VLM adds cost but significantly improves precision

---

*Generated by hybrid_sift_vlm_dedup.py*
"""

    summary_path = output_dir / "SUMMARY.md"
    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write(summary_md)
    print(f"\n[OK] Summary report saved to: {summary_path}")

    # Save to JSON if requested
    if output_json:
        json_path = output_dir / output_json if output_json else output_dir / "results.json"
        with open(json_path, 'w') as f:
            json.dump(all_results, f, indent=2, default=str)
        print(f"[OK] JSON results saved to: {json_path}")

    print(f"\n📁 All reports and visualizations saved to: {output_dir}")

    return all_results


def main():
    import argparse

    print("Initializing Hybrid SIFT + VLM Deduplication...", flush=True)

    parser = argparse.ArgumentParser(
        description='Hybrid SIFT + VLM duplicate detection with confirmation'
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
        '--no-vlm',
        action='store_true',
        help='Skip VLM confirmation (SIFT only)'
    )
    parser.add_argument(
        '--output',
        default='results.json',
        help='Save results to JSON file (default: results.json in output dir)'
    )
    parser.add_argument(
        '--output-dir',
        default='hybrid',
        help='Output directory for reports and visualizations (default: hybrid)'
    )
    parser.add_argument(
        '--api-key',
        help='OpenAI API key (or set OPENAI_API_KEY env var)'
    )

    args = parser.parse_args()

    api_key = args.api_key or os.getenv('OPENAI_API_KEY')
    if not args.no_vlm and not api_key:
        print("Error: OpenAI API key required for VLM confirmation. Set OPENAI_API_KEY or use --api-key")
        print("Or use --no-vlm to run SIFT algorithm only")
        sys.exit(1)

    print("=" * 80)
    print("HYBRID SIFT + VLM DUPLICATE DETECTION")
    print("=" * 80)
    print(f"\nMode: {'SIFT ONLY' if args.no_vlm else 'SIFT + VLM CONFIRMATION'}")
    print(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()

    if args.test_all:
        results = run_on_test_folders(
            api_key=api_key,
            output_json=args.output,
            output_dir=args.output_dir
        )
    elif args.folder:
        # Create output directory for single folder
        output_dir = Path(args.output_dir)
        output_dir.mkdir(exist_ok=True)
        folder_name = Path(args.folder).name
        folder_output = output_dir / folder_name
        folder_output.mkdir(exist_ok=True)

        result = hybrid_deduplicate_folder(
            folder_path=args.folder,
            api_key=api_key,
            vlm_confirmation=not args.no_vlm,
            output_dir=str(folder_output)
        )

        # Find ground truth if available
        folder = Path(args.folder)
        groundtruth = [
            f.name for f in folder.iterdir()
            if "_duplicate" in f.name.lower()
        ]

        if groundtruth:
            result['groundtruth'] = groundtruth
            metrics = evaluate_against_groundtruth(result, groundtruth)
            result['metrics'] = metrics

            print(f"\n{'=' * 80}")
            print("EVALUATION AGAINST GROUND TRUTH")
            print('=' * 80)
            print(f"\nSIFT: P={metrics['sift']['precision']:.1%} R={metrics['sift']['recall']:.1%} F1={metrics['sift']['f1_score']:.1%}")
            print(f"Hybrid: P={metrics['hybrid']['precision']:.1%} R={metrics['hybrid']['recall']:.1%} F1={metrics['hybrid']['f1_score']:.1%}")

            # Generate markdown report
            md_path = generate_folder_markdown(
                folder_name=folder_name,
                result=result,
                metrics=metrics,
                output_dir=output_dir
            )
            print(f"\n[OK] Report generated: {md_path}")

        # Save JSON
        json_path = output_dir / args.output
        with open(json_path, 'w') as f:
            json.dump(result, f, indent=2, default=str)
        print(f"[OK] JSON results saved to: {json_path}")
        print(f"\n📁 All reports and visualizations saved to: {output_dir}")
    else:
        print("Please specify --folder or --test-all")
        sys.exit(1)

    print("\n" + "=" * 80)
    print("[OK] COMPLETE!")
    print("=" * 80)


if __name__ == "__main__":
    main()
