# Analysis: test_reports_option1-4-5 vs Ground Truth

## Overall Results

| Metric | Value |
|--------|-------|
| **Total Ground Truth** | 30 duplicates |
| **Total Dropped** | 36 pairs |
| **True Positives (TP)** | 19 |
| **False Positives (FP)** | 17 |
| **False Negatives (FN)** | 11 |
| **Precision** | **52.8%** (19/36) |
| **Recall** | **63.3%** (19/30) |
| **F1-Score** | **57.6%** |

## Per-Test Breakdown

### test_1
- **TP:** 2 (044_duplicate->049, 149_duplicate->154)
- **FP:** 2 (004->009, 019->024)
- **FN:** 1 (159_duplicate->164 - SIFT 186, CLIP 98.4%, score 0.491, kept because score 0.49 ≤ 0.68)
- **Precision:** 50.0% (2/4)
- **Recall:** 66.7% (2/3)
- **F1-Score:** 57.1%

### test_2
- **TP:** 2 (0099_duplicate->0104_duplicate, 0104_duplicate->0109)
- **FP:** 1 (0054->0059)
- **FN:** 2 (0074_duplicate->0079 - SIFT 383, CLIP 96.9%, score 0.552, kept because score 0.55 ≤ 0.63; 0224_duplicate->0229 - SIFT 253, CLIP 91.9%, score 0.479, kept because score 0.48 ≤ 0.68)
- **Precision:** 66.7% (2/3)
- **Recall:** 50.0% (2/4)
- **F1-Score:** 57.1%

### test_3
- **TP:** 0
- **FP:** 0
- **FN:** 1 (004_duplicate->009 - SIFT 332, CLIP 97.2%, score 0.531, kept because score 0.53 ≤ 0.63)
- **Precision:** N/A (0/0)
- **Recall:** 0.0% (0/1)
- **F1-Score:** 0.0%

### test_4
- **TP:** 12 (DSC06002, DSC06022, DSC06067, DSC06077, DSC06087, DSC06107, DSC06127, DSC06157, DSC06204, DSC06256, DSC06311, DSC06356)
- **FP:** 12 (mostly aerial photo false positives)
- **FN:** 1 (DSC06371_duplicate->DSC06376 - SIFT 58, CLIP 95.8%, score 0.423, kept because SIFT ≤ 150)
- **Precision:** 50.0% (12/24)
- **Recall:** 92.3% (12/13)
- **F1-Score:** 64.9%

### test_5
- **TP:** 3 (019_duplicate->020, 031_duplicate->032, 047_duplicate->048)
- **FP:** 2 (030->031_duplicate, 038->039)
- **FN:** 6 (008_duplicate->009, 017_duplicate->018, 022_duplicate->023_duplicate, 023_duplicate->024, 040_duplicate->041, 051_duplicate->052)
- **Precision:** 60.0% (3/5)
- **Recall:** 33.3% (3/9)
- **F1-Score:** 42.9%

## Comparison to Previous Versions

| Version | Precision | Recall | F1-Score | Notes |
|---------|-----------|--------|----------|-------|
| **Option 1-4-3** | 48.1% | **86.7%** | **61.9%** | High recall, lower precision |
| **Option 1-4-4** | ~52-55% | ~50-53% | ~51-54% | Balanced but low recall |
| **Option 1-4-5** | **52.8%** | **63.3%** | **57.6%** | Better balance than 1-4-4 |

## Key Findings

### ✅ Improvements Over Option 1-4-4
- **Recall improved:** 50-53% → 63.3% (+10-13 percentage points)
- **F1-Score improved:** 51-54% → 57.6% (+3-6 percentage points)
- **Precision maintained:** ~52-55% → 52.8% (similar)

### ✅ Improvements Over Option 1-4-3
- **Precision improved:** 48.1% → 52.8% (+4.7 percentage points)
- **Better balance:** More balanced precision/recall trade-off

### ❌ Still Issues
- **Recall lower than 1-4-3:** 63.3% vs 86.7% (-23.4 percentage points)
- **F1-Score lower than 1-4-3:** 57.6% vs 61.9% (-4.3 percentage points)
- **test_5 still struggling:** Only 33.3% recall (3/9)

## Specific Issues Identified

### False Negatives (Missed Duplicates)
1. **test_1:** 159_duplicate->164 - SIFT 186, CLIP 98.4%, score 0.491
   - Issue: Score 0.49 ≤ 0.68 threshold for Tier 4
   - Should have been caught by CLIP 98.4% ≥ 90% + score > 0.65, but score is too low

2. **test_2:** 
   - 0074_duplicate->0079 - SIFT 383, CLIP 96.9%, score 0.552
     - Issue: Score 0.55 ≤ 0.63 threshold for Tier 3
     - Should have been caught by CLIP 96.9% ≥ 90% + score > 0.58, but score is too low
   - 0224_duplicate->0229 - SIFT 253, CLIP 91.9%, score 0.479
     - Issue: Score 0.48 ≤ 0.68 threshold for Tier 4

3. **test_3:** 004_duplicate->009 - SIFT 332, CLIP 97.2%, score 0.531
   - Issue: Score 0.53 ≤ 0.63 threshold for Tier 3
   - Should have been caught by CLIP 97.2% ≥ 90% + score > 0.58, but score is too low

4. **test_4:** DSC06371_duplicate->DSC06376 - SIFT 58, CLIP 95.8%, score 0.423
   - Issue: SIFT ≤ 150 (Tier 5), score 0.42 < 0.80
   - This is a legitimate different angle case

5. **test_5:** 6 missed duplicates
   - Most have SIFT in 300-400 range but scores below thresholds
   - Many have CLIP 85-95% but scores just below thresholds

### False Positives
- **test_1:** 2 FP (004->009, 019->024) - both have high SIFT (797, 503) and high CLIP (91.8%, 94.9%)
- **test_2:** 1 FP (0054->0059) - very high SIFT (1895)
- **test_4:** 12 FP - mostly aerial photos with very high SIFT matches
- **test_5:** 2 FP (030->031_duplicate, 038->039)

## Recommendations

1. **Lower Tier 3-4 score thresholds further** - Many missed duplicates have scores just below thresholds (0.48-0.55)
2. **Improve Tier 4 logic** - Many missed duplicates are in Tier 4 (SIFT 150-300) with good CLIP but low scores
3. **Better handling of test_5** - Many duplicates in test_5 have SIFT 300-400 but scores 0.52-0.56, just below 0.60 threshold
4. **Consider CLIP boost for Tier 3-4** - If CLIP ≥ 95%, allow even lower score thresholds

## Conclusion

Option 1-4-5 achieves a **better balance** than Option 1-4-4:
- ✅ Better recall (63.3% vs 50-53%)
- ✅ Better F1-Score (57.6% vs 51-54%)
- ✅ Maintained precision (52.8% vs 52-55%)

However, it's still **worse than Option 1-4-3** in terms of:
- ❌ Recall (63.3% vs 86.7%)
- ❌ F1-Score (57.6% vs 61.9%)

The balanced approach is working, but **needs further tuning** to catch more true duplicates without adding too many false positives.

