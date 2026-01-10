# Algorithm Performance Analysis vs Ground Truth

**Generated:** 2026-01-06

This document compares the SIFT-focused deduplication algorithm's performance against the ground truth labeled duplicates.

---

## Overall Performance Summary

| Metric | Value |
|--------|-------|
| **Total Ground Truth Duplicates** | 30 |
| **Total Dropped by Algorithm** | 29 |
| **Correctly Identified (True Positives)** | 15 |
| **Missed Duplicates (False Negatives)** | 15 |
| **Incorrect Drops (False Positives)** | 14 |
| **Precision** | 51.7% (15/29) |
| **Recall** | 50.0% (15/30) |
| **F1 Score** | 50.8% |

---

## Detailed Results by Test Folder

### test_1 (33 images → 30 output)

**Ground Truth:** 3 duplicates
- `044_duplicate.jpg`
- `149_duplicate.jpg`
- `159_duplicate.jpg`

**Algorithm Dropped:** 3 images
- ✅ `044_duplicate` - CORRECT
- ✅ `149_duplicate` - CORRECT
- ❌ `019` - FALSE POSITIVE (not a duplicate)

**Missing:**
- ❌ `159_duplicate` - FALSE NEGATIVE (should have been dropped)

**Score:** 2/3 correct (66.7%)

---

### test_2 (107 images → 106 output)

**Ground Truth:** 4 duplicates
- `0074_duplicate.jpg`
- `0099_duplicate.jpg`
- `0104_duplicate.jpg`
- `0224_duplicate.jpg`

**Algorithm Dropped:** 1 image
- ❌ `0309` - FALSE POSITIVE (not a duplicate)

**Missing:**
- ❌ `0074_duplicate` - FALSE NEGATIVE
- ❌ `0099_duplicate` - FALSE NEGATIVE
- ❌ `0104_duplicate` - FALSE NEGATIVE
- ❌ `0224_duplicate` - FALSE NEGATIVE

**Score:** 0/4 correct (0%)

---

### test_3 (54 images → 54 output)

**Ground Truth:** 1 duplicate
- `004_duplicate.jpg`

**Algorithm Dropped:** 0 images

**Missing:**
- ❌ `004_duplicate` - FALSE NEGATIVE (should have been dropped)

**Score:** 0/1 correct (0%)

---

### test_4 (92 images → 72 output)

**Ground Truth:** 13 duplicates
- `DSC06002_duplicate.jpg`
- `DSC06022_duplicate.jpg`
- `DSC06067_duplicate.jpg`
- `DSC06077_duplicate.jpg`
- `DSC06087_duplicate.jpg`
- `DSC06107_duplicate.jpg`
- `DSC06127_duplicate.jpg`
- `DSC06157_duplicate.jpg`
- `DSC06204_duplicate.jpg`
- `DSC06256_duplicate.jpg`
- `DSC06311_duplicate.jpg`
- `DSC06356_duplicate.jpg`
- `DSC06371_duplicate.jpg`

**Algorithm Dropped:** 20 images
- ✅ `DSC06002_duplicate` - CORRECT
- ✅ `DSC06022_duplicate` - CORRECT
- ✅ `DSC06077_duplicate` - CORRECT
- ✅ `DSC06087_duplicate` - CORRECT
- ✅ `DSC06107_duplicate` - CORRECT
- ✅ `DSC06127_duplicate` - CORRECT
- ✅ `DSC06157_duplicate` - CORRECT
- ✅ `DSC06204_duplicate` - CORRECT
- ✅ `DSC06256_duplicate` - CORRECT
- ✅ `DSC06311_duplicate` - CORRECT
- ❌ `DJI_20251125160056_0648_D` - FALSE POSITIVE
- ❌ `DJI_20251125160116_0651_D` - FALSE POSITIVE
- ❌ `DJI_20251125160144_0654_D` - FALSE POSITIVE
- ❌ `DJI_20251125164843_0676_D` - FALSE POSITIVE
- ❌ `DJI_20251125164906_0679_D` - FALSE POSITIVE
- ❌ `DSC06127` - FALSE POSITIVE
- ❌ `DSC06256` - FALSE POSITIVE
- ❌ `DSC06336` - FALSE POSITIVE
- ❌ `DSC06351` - FALSE POSITIVE
- ❌ `DSC06391` - FALSE POSITIVE

**Missing:**
- ❌ `DSC06067_duplicate` - FALSE NEGATIVE
- ❌ `DSC06356_duplicate` - FALSE NEGATIVE
- ❌ `DSC06371_duplicate` - FALSE NEGATIVE

**Score:** 10/13 correct (76.9%)

---

### test_5 (59 images → 54 output)

**Ground Truth:** 9 duplicates
- `95-chilton-dr--stoney-creek---lisa-baxter_008_duplicate.jpg`
- `95-chilton-dr--stoney-creek---lisa-baxter_017_duplicate.jpg`
- `95-chilton-dr--stoney-creek---lisa-baxter_019_duplicate.jpg`
- `95-chilton-dr--stoney-creek---lisa-baxter_022_duplicate.jpg`
- `95-chilton-dr--stoney-creek---lisa-baxter_023_duplicate.jpg`
- `95-chilton-dr--stoney-creek---lisa-baxter_031_duplicate.jpg`
- `95-chilton-dr--stoney-creek---lisa-baxter_040_duplicate.jpg`
- `95-chilton-dr--stoney-creek---lisa-baxter_047_duplicate.jpg`
- `95-chilton-dr--stoney-creek---lisa-baxter_051_duplicate.jpg`

**Algorithm Dropped:** 5 images
- ✅ `95-chilton-dr--stoney-creek---lisa-baxter_019_duplicate` - CORRECT
- ✅ `95-chilton-dr--stoney-creek---lisa-baxter_031_duplicate` - CORRECT
- ✅ `95-chilton-dr--stoney-creek---lisa-baxter_047_duplicate` - CORRECT
- ❌ `95-chilton-dr--stoney-creek---lisa-baxter_030` - FALSE POSITIVE
- ❌ `95-chilton-dr--stoney-creek---lisa-baxter_038` - FALSE POSITIVE

**Missing:**
- ❌ `95-chilton-dr--stoney-creek---lisa-baxter_008_duplicate` - FALSE NEGATIVE
- ❌ `95-chilton-dr--stoney-creek---lisa-baxter_017_duplicate` - FALSE NEGATIVE
- ❌ `95-chilton-dr--stoney-creek---lisa-baxter_022_duplicate` - FALSE NEGATIVE
- ❌ `95-chilton-dr--stoney-creek---lisa-baxter_023_duplicate` - FALSE NEGATIVE
- ❌ `95-chilton-dr--stoney-creek---lisa-baxter_040_duplicate` - FALSE NEGATIVE
- ❌ `95-chilton-dr--stoney-creek---lisa-baxter_051_duplicate` - FALSE NEGATIVE

**Score:** 3/9 correct (33.3%)

---

## Key Issues Identified

### 1. **Low Recall (50%)** - Missing Half of Duplicates
The algorithm is missing 15 out of 30 ground truth duplicates. Main causes:

- **COMPOSITE_DUP_THRESHOLD too high (0.70)**: Many duplicates score below this threshold
- **MTB_HARD_FLOOR too restrictive (58.0)**: Blocks duplicates with lower MTB scores
- **SIFT gating issues**: Some duplicates have SIFT scores in ambiguous zone (150-400) but composite scores < 0.70

### 2. **Low Precision (51.7%)** - Too Many False Positives
The algorithm is incorrectly dropping 14 non-duplicate images. Main causes:

- **Aggressive duplicate detection in test_4**: Dropped 10 extra images (DJI aerial shots and non-duplicates)
- **Sequential comparison issues**: May be comparing unrelated images that happen to be similar

### 3. **Inconsistent Performance Across Folders**

| Folder | Accuracy |
|--------|----------|
| test_4 | 76.9% (best) |
| test_1 | 66.7% |
| test_5 | 33.3% |
| test_2 | 0% (worst) |
| test_3 | 0% (worst) |

---

## Recommendations

### Immediate Fixes

1. **Lower COMPOSITE_DUP_THRESHOLD** from 0.70 to 0.50-0.55
   - Many true duplicates score in the 0.43-0.55 range

2. **Lower MTB_HARD_FLOOR** from 58.0 to 50.0
   - Several true duplicates have MTB scores in the 42-57 range

3. **Adjust SIFT gating**:
   - Review SIFT_HIGH_GATE (currently 400) - may need lowering
   - For ambiguous zone (150-400), use lower composite threshold

### Further Investigation Needed

1. **Review visualizations** for false positives to understand why non-duplicates were dropped
2. **Analyze missed duplicates** to identify common patterns:
   - What are their SIFT scores?
   - What are their composite scores?
   - Why did they fail the thresholds?

3. **Consider CLIP weight**: Currently 0.15, but many same-room different-angle shots have high CLIP scores
   - May need to reduce CLIP weight further or adjust scoring logic

---

## Next Steps

1. Adjust thresholds as recommended above
2. Re-run algorithm on all test folders
3. Compare new results to ground truth
4. Iterate until precision and recall both > 90%
5. Test on additional real-world datasets
