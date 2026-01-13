# Hybrid01 Ground Truth Comparison - Complete Statistics Report

**Generated:** 2025-01-27  
**Data Source:** `hybrid01-outputs/hybrid01-full-output/full_results.json`  
**Total Image Pairs Analyzed:** 340

---

## Executive Summary

The Hybrid01 approach combines a multi-metric algorithm (Option 1-4-5) with conditional OpenAI VLM verification for ambiguous cases (SIFT matches between 150-500). This report provides comprehensive statistics comparing the hybrid method's performance against ground truth duplicate labels.

### Key Highlights

- **Overall Accuracy:** 84.7%
- **Precision:** 54.5% (30 TP, 25 FP)
- **Recall:** 52.6% (30 TP, 27 FN)
- **F1 Score:** 53.6%
- **Specificity:** 91.2% (258 TN, 25 FP)
- **VLM Usage:** 36.8% of pairs (125/340)
- **VLM Errors:** 0

---

## Overall Performance Metrics

### Confusion Matrix

| | Predicted Duplicate | Predicted Not Duplicate | Total |
|--|-------------------|------------------------|-------|
| **Actual Duplicate** | **TP: 30** | **FN: 27** | **57** |
| **Actual Not Duplicate** | **FP: 25** | **TN: 258** | **283** |
| **Total** | **55** | **285** | **340** |

### Performance Metrics

| Metric | Value | Interpretation |
|--------|-------|----------------|
| **Precision** | 54.5% | Of 55 predicted duplicates, 30 were correct |
| **Recall** | 52.6% | Found 30 of 57 actual duplicates |
| **F1 Score** | 53.6% | Harmonic mean of precision and recall |
| **Accuracy** | 84.7% | Overall correct predictions (288/340) |
| **Specificity** | 91.2% | Correctly identified 258 of 283 non-duplicates |

### Error Analysis

- **False Positives (FP):** 25 - Algorithm marked as duplicate when not
- **False Negatives (FN):** 27 - Missed actual duplicates
- **Error Rate:** 15.3% (52/340)

---

## VLM Usage Statistics

### Overall VLM Statistics

| Metric | Value |
|--------|-------|
| **Total VLM Calls** | 125 |
| **VLM Call Percentage** | 36.8% (125/340) |
| **VLM Errors** | 0 |
| **VLM Success Rate** | 100% |

### VLM Impact Analysis

| Impact Type | Count | Description |
|-------------|-------|-------------|
| **Algo-Only Correct** | 88 | Cases where algo was correct, VLM confirmed |
| **VLM Corrected** | 10 | Cases where VLM fixed algo mistakes |
| **VLM Mistakes** | 17 | Cases where VLM overrode correct algo decision |

### Decision Method Breakdown

| Decision Method | Count | Percentage | Description |
|----------------|-------|------------|-------------|
| **MULTI_METRIC** | 215 | 63.2% | Algorithm-only decisions (SIFT > 500 or < 150) |
| **HYBRID_VLM** | 125 | 36.8% | VLM-assisted decisions (SIFT 150-500) |

---

## Per-Folder Performance Breakdown

### test_1

**Summary:**
- **Total Pairs:** 32
- **Ground Truth Duplicates:** 6 (3 pairs)
- **VLM Calls:** 8 (25.0%)
- **VLM Errors:** 0

**Confusion Matrix:**
- **TP:** 3 | **FP:** 4 | **FN:** 3 | **TN:** 22

**Metrics:**
| Metric | Value |
|--------|-------|
| Precision | 42.9% |
| Recall | 50.0% |
| F1 Score | 46.2% |
| Accuracy | 78.1% |
| Specificity | 84.6% |

**VLM Impact:**
- Algo-only correct: 4
- VLM corrected: 1
- VLM mistakes: 2

---

### test_2

**Summary:**
- **Total Pairs:** 106
- **Ground Truth Duplicates:** 7 (4 pairs, one chain)
- **VLM Calls:** 25 (23.6%)
- **VLM Errors:** 0

**Confusion Matrix:**
- **TP:** 3 | **FP:** 4 | **FN:** 4 | **TN:** 95

**Metrics:**
| Metric | Value |
|--------|-------|
| Precision | 42.9% |
| Recall | 42.9% |
| F1 Score | 42.9% |
| Accuracy | 92.5% |
| Specificity | 96.0% |

**VLM Impact:**
- Algo-only correct: 20
- VLM corrected: 1
- VLM mistakes: 3

---

### test_3

**Summary:**
- **Total Pairs:** 53
- **Ground Truth Duplicates:** 1 (1 pair)
- **VLM Calls:** 19 (35.8%)
- **VLM Errors:** 0

**Confusion Matrix:**
- **TP:** 1 | **FP:** 2 | **FN:** 0 | **TN:** 50

**Metrics:**
| Metric | Value |
|--------|-------|
| Precision | 33.3% |
| Recall | 100.0% |
| F1 Score | 50.0% |
| Accuracy | 96.2% |
| Specificity | 96.2% |

**VLM Impact:**
- Algo-only correct: 16
- VLM corrected: 1
- VLM mistakes: 2

**Note:** Perfect recall (found the only duplicate), but 2 false positives.

---

### test_4

**Summary:**
- **Total Pairs:** 91
- **Ground Truth Duplicates:** 26 (13 pairs)
- **VLM Calls:** 41 (45.1%)
- **VLM Errors:** 0

**Confusion Matrix:**
- **TP:** 15 | **FP:** 10 | **FN:** 11 | **TN:** 55

**Metrics:**
| Metric | Value |
|--------|-------|
| Precision | 60.0% |
| Recall | 57.7% |
| F1 Score | 58.8% |
| Accuracy | 76.9% |
| Specificity | 84.6% |

**VLM Impact:**
- Algo-only correct: 30
- VLM corrected: 1
- VLM mistakes: 4

**Note:** Highest number of ground truth duplicates, highest VLM usage.

---

### test_5

**Summary:**
- **Total Pairs:** 58
- **Ground Truth Duplicates:** 17 (13 pairs, some chains)
- **VLM Calls:** 32 (55.2%)
- **VLM Errors:** 0

**Confusion Matrix:**
- **TP:** 8 | **FP:** 5 | **FN:** 9 | **TN:** 36

**Metrics:**
| Metric | Value |
|--------|-------|
| Precision | 61.5% |
| Recall | 47.1% |
| F1 Score | 53.3% |
| Accuracy | 75.9% |
| Specificity | 87.8% |

**VLM Impact:**
- Algo-only correct: 18
- VLM corrected: 6
- VLM mistakes: 6

**Note:** Highest VLM call percentage, most VLM corrections and mistakes.

---

## Summary Table - Per Folder

| Folder | Precision | Recall | F1 Score | Accuracy | Specificity | VLM Calls | VLM % | TP | FP | FN | TN |
|--------|-----------|--------|----------|----------|-------------|-----------|-------|----|----|----|----|
| **test_1** | 42.9% | 50.0% | 46.2% | 78.1% | 84.6% | 8 | 25.0% | 3 | 4 | 3 | 22 |
| **test_2** | 42.9% | 42.9% | 42.9% | 92.5% | 96.0% | 25 | 23.6% | 3 | 4 | 4 | 95 |
| **test_3** | 33.3% | 100.0% | 50.0% | 96.2% | 96.2% | 19 | 35.8% | 1 | 2 | 0 | 50 |
| **test_4** | 60.0% | 57.7% | 58.8% | 76.9% | 84.6% | 41 | 45.1% | 15 | 10 | 11 | 55 |
| **test_5** | 61.5% | 47.1% | 53.3% | 75.9% | 87.8% | 32 | 55.2% | 8 | 5 | 9 | 36 |
| **OVERALL** | **54.5%** | **52.6%** | **53.6%** | **84.7%** | **91.2%** | **125** | **36.8%** | **30** | **25** | **27** | **258** |

---

## Performance Analysis

### Strengths

1. **High Specificity (91.2%):** Excellent at identifying non-duplicates
2. **Good Overall Accuracy (84.7%):** Correct on majority of pairs
3. **Efficient VLM Usage (36.8%):** Only calls VLM when needed (ambiguous SIFT range)
4. **Zero VLM Errors:** All VLM calls succeeded
5. **Cost-Effective:** 63.2% of decisions made without VLM calls

### Areas for Improvement

1. **Recall (52.6%):** Missing 27 of 57 actual duplicates
2. **Precision (54.5%):** 25 false positives out of 55 predictions
3. **FN Rate:** 47.4% of actual duplicates missed
4. **FP Rate:** 8.8% of non-duplicates incorrectly flagged

### Per-Folder Insights

- **Best Recall:** test_3 (100.0%) - Found the only duplicate
- **Best Precision:** test_5 (61.5%) - Lowest false positive rate
- **Best F1:** test_4 (58.8%) - Best balance
- **Best Accuracy:** test_3 (96.2%) - Highest overall correctness
- **Most VLM Usage:** test_5 (55.2%) - Most ambiguous cases
- **Least VLM Usage:** test_2 (23.6%) - Most clear-cut cases

---

## VLM Impact Analysis

### Overall VLM Contribution

- **Total VLM Calls:** 125
- **VLM Corrected Mistakes:** 10 (8.0% of VLM calls)
- **VLM Made Mistakes:** 17 (13.6% of VLM calls)
- **VLM Confirmed Correct:** 88 (70.4% of VLM calls)
- **Net VLM Impact:** -7 (VLM made more mistakes than corrections)

### VLM Effectiveness by Folder

| Folder | VLM Calls | Corrected | Mistakes | Net Impact | Effectiveness |
|--------|-----------|-----------|----------|------------|---------------|
| test_1 | 8 | 1 | 2 | -1 | 12.5% |
| test_2 | 25 | 1 | 3 | -2 | 4.0% |
| test_3 | 19 | 1 | 2 | -1 | 5.3% |
| test_4 | 41 | 1 | 4 | -3 | 2.4% |
| test_5 | 32 | 6 | 6 | 0 | 18.8% |
| **Overall** | **125** | **10** | **17** | **-7** | **8.0%** |

**Note:** VLM effectiveness = (Corrected - Mistakes) / VLM Calls

---

## Decision Method Performance

### MULTI_METRIC (Algorithm-Only) Decisions

- **Count:** 215 (63.2%)
- **Breakdown:**
  - SIFT > 500: High confidence decisions
  - SIFT < 150: Low matches, different angles

### HYBRID_VLM (VLM-Assisted) Decisions

- **Count:** 125 (36.8%)
- **Breakdown:**
  - SIFT 150-500: Ambiguous range requiring VLM verification

---

## Ground Truth Distribution

| Folder | Ground Truth Duplicates | Total Pairs | Duplicate Rate |
|--------|------------------------|-------------|----------------|
| test_1 | 6 (3 pairs) | 32 | 18.8% |
| test_2 | 7 (4 pairs, 1 chain) | 106 | 6.6% |
| test_3 | 1 (1 pair) | 53 | 1.9% |
| test_4 | 26 (13 pairs) | 91 | 28.6% |
| test_5 | 17 (13 pairs, chains) | 58 | 29.3% |
| **Total** | **57** | **340** | **16.8%** |

---

## Recommendations

1. **Improve Recall:** Focus on reducing false negatives (27 missed duplicates)
   - Consider lowering thresholds for ambiguous SIFT range
   - Review missed duplicate patterns

2. **Improve Precision:** Reduce false positives (25 incorrect duplicates)
   - Review false positive cases for common patterns
   - Consider additional validation steps

3. **Optimize VLM Usage:** 
   - VLM net impact is negative (-7), suggesting algorithm may be better in some cases
   - Consider refining VLM decision criteria
   - Review VLM mistakes to improve prompts

4. **Folder-Specific Tuning:**
   - test_4 and test_5 have highest duplicate rates - may need different thresholds
   - test_3 has perfect recall but 2 FPs - may be over-sensitive

---

## Conclusion

The Hybrid01 approach achieves **84.7% overall accuracy** with **36.8% VLM usage**, demonstrating a cost-effective hybrid strategy. While precision and recall are balanced around 52-55%, the high specificity (91.2%) shows strong performance in identifying non-duplicates. The zero VLM error rate indicates reliable API integration.

**Key Trade-offs:**
- ✅ Cost-effective (63% decisions without VLM)
- ✅ High specificity (91.2%)
- ⚠️ Moderate recall (52.6%)
- ⚠️ Moderate precision (54.5%)
- ⚠️ VLM net impact slightly negative

---

*Report generated from: `hybrid01-outputs/hybrid01-full-output/full_results.json`*
