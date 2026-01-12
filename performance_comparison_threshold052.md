# Performance Analysis - Threshold 0.52 (Balanced)

**Generated:** 2026-01-06
**Configuration:** SIFT+CLIP focused, threshold 0.52

## Executive Summary

| Metric | Value |
|--------|-------|
| **Recall** | 90.0% (27/30) |
| **Precision** | 36.0% (27/75) |
| **F1 Score** | 51.4% |
| **Total Dropped** | 75 images |
| **False Positives** | 48 images |
| **Missed Duplicates** | 3 images |

---

## Detailed Results by Folder

| Folder | GT Dups | Caught | Missed | Total Dropped | False Positives | Recall | Precision |
|--------|---------|--------|--------|---------------|-----------------|--------|-----------|
| **test_1** | 3 | 2 | 1 | 6 | 4 | 66.7% | 33.3% |
| **test_2** | 4 | 3 | 1 | 12 | 9 | 75.0% | 25.0% |
| **test_3** | 1 | 1 | 0 | 3 | 2 | 100% | 33.3% |
| **test_4** | 13 | 12 | 1 | 40 | 28 | 92.3% | 30.0% |
| **test_5** | 9 | 9 | 0 | 14 | 5 | 100% | 64.3% |
| **TOTAL** | **30** | **27** | **3** | **75** | **48** | **90.0%** | **36.0%** |

---

## Missed Duplicates Analysis

### 1. test_1: 159_duplicate (MISSED)
- **Comparison #32:** 159_duplicate → 164
- **Metrics:** SIFT=186, MTB=65.3%, CLIP=98.4%
- **Score:** 0.491 (just below 0.52 threshold!)
- **Reason:** Low SIFT matches, high CLIP similarity wasn't enough

### 2. test_2: 0224_duplicate (MISSED)
- **Comparison #44:** 0219 → 0224_duplicate
- **Metrics:** SIFT=26, MTB=48.9%, CLIP=73.4%
- **Score:** 0.313 (far below threshold)
- **Reason:** Very different angle/scene, low on all metrics

### 3. test_4: DSC06371_duplicate (MISSED)
- **Comparison #88:** DSC06366 → DSC06371_duplicate
- **Metrics:** SIFT=47, MTB=52.5%, CLIP=94.3%
- **Score:** 0.391 (below threshold)
- **Reason:** Low SIFT, score didn't reach 0.52

---

## False Positive Hotspots

### test_4: MAJOR ISSUE (28 false positives!)
- **Dropped 40/92 images (43.5%)** - WAY too aggressive
- **Problem:** This folder has aerial/drone photos with high natural similarity
- **Many sequential shots** of same area from slightly different positions
- **Algorithm conflates "same location" with "duplicate"**

### Other folders:
- test_1: 4 false positives (acceptable)
- test_2: 9 false positives (moderate issue)
- test_3: 2 false positives (acceptable)
- test_5: 5 false positives (acceptable)

---

## Comparison: OLD vs NEW Approaches

### OLD Approach (MTB+PDQ focused, threshold 0.70)
| Metric | Value |
|--------|-------|
| Recall | 50% (15/30) |
| Precision | ~51.7% (15/29) |
| F1 Score | ~50.8% |
| **Problem:** Missed HALF of all duplicates |

### NEW Aggressive (SIFT+CLIP, threshold 0.48)
| Metric | Value |
|--------|-------|
| Recall | **100%** (30/30) ✅ |
| Precision | 35.3% (30/85) |
| F1 Score | 52.2% |
| **Problem:** Too many false positives (55) |

### NEW Balanced (SIFT+CLIP, threshold 0.52) ← CURRENT
| Metric | Value |
|--------|-------|
| Recall | **90%** (27/30) ✅ |
| Precision | 36.0% (27/75) |
| F1 Score | 51.4% |
| **Problem:** Still too many false positives (48), especially in test_4 |

---

## Verdict: KEEP SIFT+CLIP or Revert to MTB+PDQ?

### ✅ KEEP SIFT+CLIP - Here's Why:

1. **Massive Recall Improvement**
   - OLD: 50% recall (missed HALF of duplicates)
   - NEW: 90% recall (catches almost everything)
   - **+40 percentage point improvement!**

2. **Better Understanding of "Same Angle"**
   - SIFT excels at detecting same-angle retakes
   - MTB/PDQ too sensitive to lighting/exposure changes
   - CLIP provides semantic similarity backup

3. **Precision is Fixable**
   - False positives can be reduced with threshold tuning
   - Missing true duplicates (low recall) is MUCH worse
   - Better to drop borderline cases than miss real duplicates

4. **Boss's Requirement: Same-Angle Retakes**
   - SIFT directly measures feature point matches (angle detection)
   - MTB/PDQ measure brightness patterns (not angle-specific)
   - SIFT+CLIP is fundamentally better aligned with the task

### ❌ DON'T Revert to MTB+PDQ:
- Would go back to 50% recall (unacceptable)
- MTB/PDQ can't distinguish "same angle" from "different angle of same room"
- Already proven inferior in testing

---

## Recommended Next Steps

### Option 1: Raise Threshold to 0.54 (Quick Fix)
```python
COMPOSITE_DUP_THRESHOLD = 0.54  # Up from 0.52
AERIAL_COMPOSITE_DUP_THRESHOLD = 0.48  # Up from 0.46
```
**Expected:**
- Recall: 85-88% (might lose 1-2 more duplicates)
- Precision: 45-50% (significant false positive reduction)
- **Best for:** Quick improvement with minimal changes

### Option 2: Tiered Threshold System (Advanced)
```python
# High SIFT = definitely same angle, be aggressive
if sift_matches >= 300:
    threshold = 0.50
# Mid SIFT = ambiguous, be cautious
elif sift_matches >= 80:
    threshold = 0.58
# Low SIFT = different angle, be very conservative
else:
    threshold = 0.70
```
**Expected:**
- Recall: 88-92% (maintain high catch rate)
- Precision: 55-65% (smart filtering)
- **Best for:** Optimal performance tuning

### Option 3: Aerial Photo Special Handling (test_4 Fix)
```python
# Detect aerial photos (test_4 has drone shots)
if is_aerial and clip > 90 and sift < 200:
    # Same location, different position - KEEP
    threshold = 0.70  # Much more conservative
```
**Expected:**
- Reduces test_4 false positives dramatically
- Maintains high recall elsewhere
- **Best for:** Fixing test_4 specifically

---

## Conclusion

**KEEP the SIFT+CLIP approach** - it's fundamentally superior to MTB+PDQ for detecting same-angle retakes.

**Current status:** 90% recall is excellent! Precision needs work, but that's easier to fix than low recall.

**Recommendation:** Try Option 1 (threshold 0.54) as immediate fix, then consider Option 2 (tiered thresholds) for optimal performance.

**Target metrics:**
- Recall: 85-90% (catch most duplicates)
- Precision: 55-65% (minimize false positives)
- F1 Score: 67-75% (balanced performance)

