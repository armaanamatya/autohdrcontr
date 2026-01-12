# Precision Improvement Strategy

## Current Performance
- **Precision: 48.1%** (26/54)
- **Recall: 86.7%** (26/30)
- **False Positives: 28**

## False Positive Analysis

### By Test Folder:
- **test_4**: 17 FP (biggest problem - aerial photos)
- **test_2**: 4 FP
- **test_5**: 4 FP
- **test_1**: 2 FP
- **test_3**: 1 FP

### Root Causes:
1. **Tier 1 (SIFT > 800)**: Uses OR logic (MTB >= floor OR score >= 0.70) - too lenient
2. **Tier 2 (SIFT 500-800)**: Score threshold 0.55 is too low
3. **Tier 3 (SIFT 300-500)**: Score threshold 0.60 may be too low
4. **Missing CLIP confirmation**: High CLIP (>95%) should be required for ambiguous cases
5. **PDQ not used aggressively enough**: Should filter more false positives

## Proposed Improvements

### Strategy 1: Require CLIP Confirmation
- For Tier 2-4, require CLIP >= 90% in addition to score threshold
- This catches semantic similarity (same scene) vs just feature matches

### Strategy 2: Tighten Tier 1 Logic
- Change from OR to AND: Require BOTH MTB >= floor AND score >= 0.70
- Prevents false positives from very high SIFT with low other metrics

### Strategy 3: Raise Score Thresholds
- Tier 2: 0.55 → 0.58
- Tier 3: 0.60 → 0.62
- Tier 4: 0.65 → 0.68

### Strategy 4: Add CLIP Floor for Ambiguous Cases
- Tier 3-4: Require CLIP >= 90% OR score >= higher threshold
- Ensures semantic similarity for borderline cases

### Strategy 5: Better PDQ Filtering
- For Tier 2-3, if PDQ >= 120 (close to ceiling), require higher score
- PDQ differences indicate different images even with high SIFT

## Implementation Priority
1. **High Impact**: Require CLIP >= 90% for Tier 2-4
2. **High Impact**: Tighten Tier 1 to require BOTH conditions
3. **Medium Impact**: Raise Tier 2 threshold to 0.58
4. **Medium Impact**: Add PDQ check for Tier 2-3
5. **Low Impact**: Raise Tier 3-4 thresholds slightly

