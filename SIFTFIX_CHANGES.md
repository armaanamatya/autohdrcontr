# SIFTFIX Changes - SIFT-Focused Deduplication

**Date:** 2026-01-05
**File:** `siftfix.py`

## Overview

Redesigned the deduplication algorithm to use **SIFT feature matching as the PRIMARY discriminator** to distinguish between same-angle shots (slight adjustments/repositioning) and different-angle shots of the same room.

CLIP and MTB scores were similar for both cases, leading to incorrect drops of valuable different-angle shots.

## Key Insight

**SIFT matches reveal the angle difference:**
- Same angle (slight adjustment): **400-800+ matches**
- Different angle (same room): **50-200 matches**

Even when CLIP/MTB scores are nearly identical, SIFT clearly separates these cases.

## Weight Changes

### Before (Old Weights)
```python
WEIGHT_MTB  = 0.4   # PRIMARY
WEIGHT_CLIP = 0.2
WEIGHT_SIFT = 0.15  # Minor role
WEIGHT_PDQ  = 0.15
WEIGHT_SSIM = 0.1
COMPOSITE_THRESHOLD = 0.55
```

### After (SIFT-Focused)
```python
WEIGHT_SIFT = 0.5   # 🔥 PRIMARY (3.3x increase)
WEIGHT_MTB  = 0.2   # Reduced 50%
WEIGHT_CLIP = 0.15  # Reduced 25%
WEIGHT_PDQ  = 0.1   # Reduced
WEIGHT_SSIM = 0.05  # Reduced
COMPOSITE_THRESHOLD = 0.70  # Stricter (was 0.55)
```

**Rationale:**
- **SIFT**: Now PRIMARY - best angle discriminator
- **MTB**: Still important for exposure differences, but downweighted
- **CLIP**: Downweighted - same room = high CLIP regardless of angle (not angle-aware)
- **PDQ/SSIM**: Reduced to supporting roles

## Three-Tier Decision Logic

### Tier 1: SIFT HIGH GATE (≥400 matches)
```
SIFT ≥ 400: Definitely same angle → DROP
```
- Indicates slight adjustment/repositioning of camera
- **Safety check:** Only drop if `MTB ≥ 58%` OR `score ≥ 0.80`
- Prevents false positives when MTB is suspiciously low

### Tier 2: SIFT LOW GATE (<150 matches)
```
SIFT < 150: Likely different angle → KEEP
```
- Indicates significantly different viewpoint
- **Exception:** Still drop if composite score ≥ 0.80 (extreme similarity)
- Prioritizes keeping different angles

### Tier 3: SIFT AMBIGUOUS ZONE (150-400 matches)
```
150 ≤ SIFT < 400: Use composite score with strict threshold (0.70)
```
- Ambiguous cases where SIFT alone can't decide
- Falls back to weighted composite score
- Stricter threshold (0.70 vs old 0.55) prevents over-dropping

## Safety Mechanisms

### 1. MTB Hard Floor
- Even with high SIFT matches, won't drop if MTB < 58%
- Prevents drops when exposure is very different

### 2. Composite Score Override
- Low SIFT (<150) can still drop if score ≥ 0.80
- Catches edge cases where SIFT fails but other metrics agree

### 3. PDQ Ceiling
- PDQ Hamming Distance ≥ 140 prevents drop
- Hard limit on perceptual hash differences

## Aerial Photo Adjustments

Separate tuning for aerial/drone photos:
```python
AERIAL_WEIGHT_SIFT = 0.4   # Slightly lower (perspective changes more complex)
AERIAL_SIFT_HIGH_GATE = 350  # Lower threshold
AERIAL_SIFT_LOW_GATE = 100   # Lower threshold
```

**Reason:** Aerial photos have different SIFT behavior due to:
- Altitude changes
- Perspective distortion
- Less geometric structure than interior shots

## Implementation Details

### SIFT Normalization
```python
sift_score = min(sift_matches / 800.0, 1.0)
```
- Caps at 800 matches = 1.0 for weighting
- Provides 0-1 scale for composite score

## Testing & Validation

Run comprehensive tests with:
```bash
python run_sift_tests.py
```

Generates:
- Detailed markdown reports per folder
- Side-by-side comparison visualizations
- SIFT distribution analysis
- Validation checklists