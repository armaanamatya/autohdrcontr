# VLM vs Option 1-4-5: Comprehensive Comparison

**Date:** 1767948629.5043495

This report compares two duplicate detection approaches:
1. **VLM (GPT-4 Vision)**: AI-powered visual similarity detection
2. **Option 1-4-5**: Tiered SIFT feature matching with CLIP confirmation

## Overall Summary

### VLM (GPT-4 Vision)
- **Precision**: 68.18% (15 TP / 22 detected)
- **Recall**: 50.00% (15 TP / 30 ground truth)
- **F1 Score**: 57.69%
- **Confusion Matrix**: TP=15, FP=7, FN=15
- **Total Cost**: $8.48

### Option 1-4-5 (Tiered SIFT)
- **Precision**: 52.78% (19 TP / 36 detected)
- **Recall**: 63.33% (19 TP / 30 ground truth)
- **F1 Score**: 57.58%
- **Confusion Matrix**: TP=19, FP=17, FN=11

### Winner Analysis

**Overall Winner (by F1)**: VLM (GPT-4 Vision) (+0.12% F1)

**Strengths:**
- VLM has **better precision** (68.18% vs 52.78%)
- Option 1-4-5 has **better recall** (63.33% vs 50.00%)

---

## Per-Test Results

### test_1

**Ground Truth**: 3 images should be dropped

#### VLM (GPT-4 Vision)
- **Precision**: 66.67%
- **Recall**: 66.67%
- **F1 Score**: 66.67%
- **Confusion Matrix**: TP=2, FP=1, FN=1

**True Positives (2):**
- + `044_duplicate.jpg`
- + `149_duplicate.jpg`

**False Positives (1):**
- x `079.jpg` (incorrectly marked for dropping)

**False Negatives (1):**
- x `159_duplicate.jpg` (missed)

#### Option 1-4-5 (Tiered SIFT)
- **Precision**: 50.00%
- **Recall**: 66.67%
- **F1 Score**: 57.14%
- **Confusion Matrix**: TP=2, FP=2, FN=1

**True Positives (2):**
- + `044_duplicate.jpg`
- + `149_duplicate.jpg`

**False Positives (2):**
- x `004.jpg` (incorrectly marked for dropping)
- x `019.jpg` (incorrectly marked for dropping)

**False Negatives (1):**
- x `159_duplicate.jpg` (missed)

---

### test_2

**Ground Truth**: 4 images should be dropped

#### VLM (GPT-4 Vision)
- **Precision**: 0.00%
- **Recall**: 0.00%
- **F1 Score**: 0.00%
- **Confusion Matrix**: TP=0, FP=2, FN=4

**False Positives (2):**
- x `0054.jpg` (incorrectly marked for dropping)
- x `0169.jpg` (incorrectly marked for dropping)

**False Negatives (4):**
- x `0074_duplicate.jpg` (missed)
- x `0099_duplicate.jpg` (missed)
- x `0104_duplicate.jpg` (missed)
- x `0224_duplicate.jpg` (missed)

#### Option 1-4-5 (Tiered SIFT)
- **Precision**: 66.67%
- **Recall**: 50.00%
- **F1 Score**: 57.14%
- **Confusion Matrix**: TP=2, FP=1, FN=2

**True Positives (2):**
- + `0099_duplicate.jpg`
- + `0104_duplicate.jpg`

**False Positives (1):**
- x `0054.jpg` (incorrectly marked for dropping)

**False Negatives (2):**
- x `0074_duplicate.jpg` (missed)
- x `0224_duplicate.jpg` (missed)

---

### test_3

**Ground Truth**: 1 images should be dropped

#### VLM (GPT-4 Vision)
- **Precision**: 100.00%
- **Recall**: 100.00%
- **F1 Score**: 100.00%
- **Confusion Matrix**: TP=1, FP=0, FN=0

**True Positives (1):**
- + `004_duplicate.jpg`

#### Option 1-4-5 (Tiered SIFT)
- **Precision**: 0.00%
- **Recall**: 0.00%
- **F1 Score**: 0.00%
- **Confusion Matrix**: TP=0, FP=0, FN=1

**False Negatives (1):**
- x `004_duplicate.jpg` (missed)

---

### test_4

**Ground Truth**: 13 images should be dropped

#### VLM (GPT-4 Vision)
- **Precision**: 72.73%
- **Recall**: 61.54%
- **F1 Score**: 66.67%
- **Confusion Matrix**: TP=8, FP=3, FN=5

**True Positives (8):**
- + `DSC06002_duplicate.jpg`
- + `DSC06067_duplicate.jpg`
- + `DSC06087_duplicate.jpg`
- + `DSC06107_duplicate.jpg`
- + `DSC06127_duplicate.jpg`
- + `DSC06157_duplicate.jpg`
- + `DSC06204_duplicate.jpg`
- + `DSC06311_duplicate.jpg`

**False Positives (3):**
- x `DSC06127.jpg` (incorrectly marked for dropping)
- x `DSC06256.jpg` (incorrectly marked for dropping)
- x `DSC06351.jpg` (incorrectly marked for dropping)

**False Negatives (5):**
- x `DSC06022_duplicate.jpg` (missed)
- x `DSC06077_duplicate.jpg` (missed)
- x `DSC06256_duplicate.jpg` (missed)
- x `DSC06356_duplicate.jpg` (missed)
- x `DSC06371_duplicate.jpg` (missed)

#### Option 1-4-5 (Tiered SIFT)
- **Precision**: 50.00%
- **Recall**: 92.31%
- **F1 Score**: 64.86%
- **Confusion Matrix**: TP=12, FP=12, FN=1

**True Positives (12):**
- + `DSC06002_duplicate.jpg`
- + `DSC06022_duplicate.jpg`
- + `DSC06067_duplicate.jpg`
- + `DSC06077_duplicate.jpg`
- + `DSC06087_duplicate.jpg`
- + `DSC06107_duplicate.jpg`
- + `DSC06127_duplicate.jpg`
- + `DSC06157_duplicate.jpg`
- + `DSC06204_duplicate.jpg`
- + `DSC06256_duplicate.jpg`
- + `DSC06311_duplicate.jpg`
- + `DSC06356_duplicate.jpg`

**False Positives (12):**
- x `DJI_20251125160056_0648_D.jpg` (incorrectly marked for dropping)
- x `DJI_20251125164843_0676_D.jpg` (incorrectly marked for dropping)
- x `DJI_20251125164906_0679_D.jpg` (incorrectly marked for dropping)
- x `DSC06127.jpg` (incorrectly marked for dropping)
- x `DSC06137.jpg` (incorrectly marked for dropping)
- x `DSC06142.jpg` (incorrectly marked for dropping)
- x `DSC06199.jpg` (incorrectly marked for dropping)
- x `DSC06256.jpg` (incorrectly marked for dropping)
- x `DSC06291.jpg` (incorrectly marked for dropping)
- x `DSC06336.jpg` (incorrectly marked for dropping)
- x `DSC06351.jpg` (incorrectly marked for dropping)
- x `DSC06376.jpg` (incorrectly marked for dropping)

**False Negatives (1):**
- x `DSC06371_duplicate.jpg` (missed)

---

### test_5

**Ground Truth**: 9 images should be dropped

#### VLM (GPT-4 Vision)
- **Precision**: 80.00%
- **Recall**: 44.44%
- **F1 Score**: 57.14%
- **Confusion Matrix**: TP=4, FP=1, FN=5

**True Positives (4):**
- + `95-chilton-dr--stoney-creek---lisa-baxter_008_duplicate.jpg`
- + `95-chilton-dr--stoney-creek---lisa-baxter_022_duplicate.jpg`
- + `95-chilton-dr--stoney-creek---lisa-baxter_023_duplicate.jpg`
- + `95-chilton-dr--stoney-creek---lisa-baxter_031_duplicate.jpg`

**False Positives (1):**
- x `95-chilton-dr--stoney-creek---lisa-baxter_025.jpg` (incorrectly marked for dropping)

**False Negatives (5):**
- x `95-chilton-dr--stoney-creek---lisa-baxter_017_duplicate.jpg` (missed)
- x `95-chilton-dr--stoney-creek---lisa-baxter_019_duplicate.jpg` (missed)
- x `95-chilton-dr--stoney-creek---lisa-baxter_040_duplicate.jpg` (missed)
- x `95-chilton-dr--stoney-creek---lisa-baxter_047_duplicate.jpg` (missed)
- x `95-chilton-dr--stoney-creek---lisa-baxter_051_duplicate.jpg` (missed)

#### Option 1-4-5 (Tiered SIFT)
- **Precision**: 60.00%
- **Recall**: 33.33%
- **F1 Score**: 42.86%
- **Confusion Matrix**: TP=3, FP=2, FN=6

**True Positives (3):**
- + `95-chilton-dr--stoney-creek---lisa-baxter_019_duplicate.jpg`
- + `95-chilton-dr--stoney-creek---lisa-baxter_031_duplicate.jpg`
- + `95-chilton-dr--stoney-creek---lisa-baxter_047_duplicate.jpg`

**False Positives (2):**
- x `95-chilton-dr--stoney-creek---lisa-baxter_030.jpg` (incorrectly marked for dropping)
- x `95-chilton-dr--stoney-creek---lisa-baxter_038.jpg` (incorrectly marked for dropping)

**False Negatives (6):**
- x `95-chilton-dr--stoney-creek---lisa-baxter_008_duplicate.jpg` (missed)
- x `95-chilton-dr--stoney-creek---lisa-baxter_017_duplicate.jpg` (missed)
- x `95-chilton-dr--stoney-creek---lisa-baxter_022_duplicate.jpg` (missed)
- x `95-chilton-dr--stoney-creek---lisa-baxter_023_duplicate.jpg` (missed)
- x `95-chilton-dr--stoney-creek---lisa-baxter_040_duplicate.jpg` (missed)
- x `95-chilton-dr--stoney-creek---lisa-baxter_051_duplicate.jpg` (missed)

---

## VLM Detailed Reasoning

This section shows the detailed reasoning from GPT-4 Vision for each image comparison.

### test_1

#### Comparison 1: `004.jpg` vs `009.jpg`

- **VLM Decision**: kept (confidence: 0.95%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different perspectives and compositions of the same house. The first image captures a wider view including the surrounding area, while the second image focuses on the patio area. The framing and angles are different.

---

#### Comparison 2: `009.jpg` vs `014.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different parts of the same building. The first image shows a patio area with a table and chairs, while the second image shows a driveway and garage. The perspectives and compositions are different.

---

#### Comparison 3: `014.jpg` vs `019.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show entirely different scenes. One is an exterior shot of a house, and the other is an interior shot of a living room. They do not share the same subject, framing, or perspective.

---

#### Comparison 4: `019.jpg` vs `024.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show the same room but from different angles. The first image is taken from a corner showing the fireplace, while the second image is taken from a different corner showing more of the sofa and less of the fireplace. The perspective and framing are not identical.

---

#### Comparison 5: `024.jpg` vs `029.jpg`

- **VLM Decision**: kept (confidence: 0.95%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different compositions and perspectives of the same room. The first image captures a wider view including the sofa and chairs, while the second image focuses on the fireplace and TV area. The framing and angles are different, indicating they are not duplicates.

---

#### Comparison 6: `029.jpg` vs `034.jpg`

- **VLM Decision**: kept (confidence: 0.95%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different parts of a room. The first image focuses on a TV and an orange chair, while the second image shows a different seating area and part of the kitchen. The perspectives and compositions are different.

---

#### Comparison 7: `034.jpg` vs `039.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different scenes within the same house. The first image focuses on a living room area with a fireplace, while the second image shows a dining area with a table and chairs. The perspectives and compositions are different.

---

#### Comparison 8: `039.jpg` vs `044_duplicate.jpg`

- **VLM Decision**: kept (confidence: 0.95%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different parts of the same room but from different angles and perspectives. The first image focuses on the dining area and kitchen, while the second image shows the dining area and living room. The compositions and subjects are not identical.

---

#### Comparison 9: `044_duplicate.jpg` vs `049.jpg`

- **VLM Decision**: DROPPED (confidence: 0.95%)
- **Ground Truth**: SHOULD DROP
- **Correct**: + Yes

**VLM Reasoning:**
> The images show the exact same scene with identical composition, subject, framing, and perspective. The only noticeable differences are in exposure and brightness, which are consistent with one being an HDR version and the other an SDR version.

---

#### Comparison 10: `049.jpg` vs `054.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different scenes and rooms. The first image is of a living room and dining area, while the second image is of a kitchen. The subjects, framing, and perspectives are different.

---

#### Comparison 11: `054.jpg` vs `059.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show the same kitchen but from different angles and perspectives. The first image includes a hallway and a mirror, while the second focuses solely on the kitchen area. The framing and composition differ significantly.

---

#### Comparison 12: `059.jpg` vs `064.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show the same kitchen but from different angles and perspectives. The first image is taken from a position facing the sink and countertop, while the second image is taken from a position facing the opposite direction, showing more of the entrance area. The subject and framing are not identical.

---

#### Comparison 13: `064.jpg` vs `069.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different scenes and perspectives. The first image focuses on a kitchen area, while the second image shows a living room and dining area. The framing and subjects are different.

---

#### Comparison 14: `069.jpg` vs `074.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different parts of the same room. The first image focuses on the living and dining area, while the second image focuses on the kitchen. The perspectives and subjects are different.

---

#### Comparison 15: `074.jpg` vs `079.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different perspectives of the same kitchen. The first image focuses on the sink area, while the second image focuses on the stove and refrigerator. The framing and angles are different, indicating they are not duplicates.

---

#### Comparison 16: `079.jpg` vs `084.jpg`

- **VLM Decision**: DROPPED (confidence: 0.95%)
- **Ground Truth**: should keep
- **Correct**: x No

**VLM Reasoning:**
> The images show the exact same kitchen scene with identical composition, subject, framing, and perspective. The only noticeable differences are in exposure and brightness, suggesting one might be an HDR version.

---

#### Comparison 17: `084.jpg` vs `089.jpg`

- **VLM Decision**: kept (confidence: 0.95%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different scenes and perspectives. The first image focuses on a kitchen area with a refrigerator and a 'Chef Wanted' sign, while the second image shows a view from the kitchen into a dining and living area. The framing and subjects are different.

---

#### Comparison 18: `089.jpg` vs `094.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different scenes. One is a kitchen and dining area, and the other is a laundry room. The subjects, framing, and perspectives are different.

---

#### Comparison 19: `094.jpg` vs `099.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show entirely different scenes. One is a laundry room with appliances, and the other is an empty room with a window. The subjects, framing, and perspectives are not identical.

---

#### Comparison 20: `099.jpg` vs `104.jpg`

- **VLM Decision**: kept (confidence: 0.95%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different perspectives of the same room. The first image focuses on a window and a corner of the room, while the second image shows a different wall with doors and a lamp. The framing and composition are not identical.

---

#### Comparison 21: `104.jpg` vs `109.jpg`

- **VLM Decision**: kept (confidence: 0.95%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different perspectives of the same room. The first image focuses on the corner with the door, while the second image focuses on the window. The framing and angles are different.

---

#### Comparison 22: `109.jpg` vs `114.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different scenes: one is a living room and the other is a bathroom. They have different subjects, compositions, and perspectives.

---

#### Comparison 23: `114.jpg` vs `119.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different scenes with different perspectives and elements. The first image shows a bathroom with a shower, while the second image shows a bathroom with a view into an adjacent room.

---

#### Comparison 24: `119.jpg` vs `124.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different parts of a bathroom. The first image shows a sink and mirror, while the second image shows a shower. The scenes, subjects, and perspectives are different.

---

#### Comparison 25: `124.jpg` vs `129.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different scenes. The first image is of a bathroom with a shower, while the second image is of a closet with shelves. The subjects, framing, and perspectives are different.

---

#### Comparison 26: `129.jpg` vs `134.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different scenes. One is of a closet with wire shelving, and the other is of a room with windows and a plant. The subjects, framing, and perspectives are different.

---

#### Comparison 27: `134.jpg` vs `139.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different perspectives of the same room. The first image focuses on the corner with windows, while the second image shows the opposite wall with doors. The subject, framing, and perspective are not identical.

---

#### Comparison 28: `139.jpg` vs `144.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different scenes: one is a bedroom and the other is a bathroom. They have different subjects, compositions, and perspectives.

---

#### Comparison 29: `144.jpg` vs `149_duplicate.jpg`

- **VLM Decision**: kept (confidence: 0.95%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different parts of a bathroom. The first image focuses on the sink area with a towel rack and toilet visible, while the second image shows a different angle with a view of the door and hallway. The perspectives and compositions are different.

---

#### Comparison 30: `149_duplicate.jpg` vs `154.jpg`

- **VLM Decision**: DROPPED (confidence: 0.95%)
- **Ground Truth**: SHOULD DROP
- **Correct**: + Yes

**VLM Reasoning:**
> The images show the exact same scene with identical subject, framing, and perspective. The only noticeable differences are in the exposure and brightness, suggesting one might be an HDR version.

---

#### Comparison 31: `154.jpg` vs `159_duplicate.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different scenes within a bathroom. The first image is of a sink area with a mirror, while the second image is of a shower area. They have different subjects and compositions.

---

#### Comparison 32: `159_duplicate.jpg` vs `164.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: SHOULD DROP
- **Correct**: x No

**VLM Reasoning:**
> The images show the same bathroom scene but from slightly different angles and perspectives. The first image is more zoomed in and taken from a lower angle, while the second image is more zoomed out and taken from a higher angle. These differences in framing and perspective indicate they are not duplicates.

---

### test_2

#### Comparison 1: `0004.jpg` vs `0009.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different scenes with distinct compositions and perspectives. The first image features a roundabout and a neighborhood view, while the second image focuses on a pond and two houses. The framing and subjects are different.

---

#### Comparison 2: `0009.jpg` vs `0014.jpg`

- **VLM Decision**: kept (confidence: 0.95%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show the same house and surroundings but from different perspectives and angles. The first image is an aerial view, while the second is a ground-level view. The framing and composition are different.

---

#### Comparison 3: `0014.jpg` vs `0019.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show the same house but from different angles and perspectives. The first image is taken from a higher and more distant viewpoint, showing more of the surrounding area, while the second image is closer and more focused on the house itself. These differences in framing and perspective indicate they are not duplicates.

---

#### Comparison 4: `0019.jpg` vs `0024.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different perspectives of the same house. The first image is a front view, while the second is an aerial view from above. The framing and angles are different.

---

#### Comparison 5: `0024.jpg` vs `0029.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different scenes with distinct subjects and compositions. The first image is of a residential house and its surroundings, while the second image depicts a recreational area with tennis courts and a pool. The perspectives and subjects are entirely different.

---

#### Comparison 6: `0029.jpg` vs `0034.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show the same location but from different angles and perspectives. The first image is taken from a more elevated angle, while the second image is closer to the ground. The framing and composition are different.

---

#### Comparison 7: `0034.jpg` vs `0039.jpg`

- **VLM Decision**: kept (confidence: 0.95%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different perspectives and compositions of the same location. The first image is a wider aerial view capturing more of the surrounding area, while the second image focuses more closely on the tennis courts and playground. The framing and angles are different, indicating they are not duplicates.

---

#### Comparison 8: `0039.jpg` vs `0044.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different compositions and perspectives. The first image focuses on tennis courts and a playground, while the second image includes a wider view with a pool and surrounding buildings.

---

#### Comparison 9: `0044.jpg` vs `0049.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show the same location but from different angles and perspectives. The framing and composition are not identical.

---

#### Comparison 10: `0049.jpg` vs `0054.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show completely different scenes. The first image is an aerial view of a pool and tennis courts, while the second image is a ground-level view of a house. The subjects, perspectives, and compositions are entirely different.

---

#### Comparison 11: `0054.jpg` vs `0059.jpg`

- **VLM Decision**: DROPPED (confidence: 0.95%)
- **Ground Truth**: should keep
- **Correct**: x No

**VLM Reasoning:**
> The images show the exact same scene with identical composition, subject, framing, and perspective. The only noticeable differences are in exposure and color processing, suggesting one might be an HDR version.

---

#### Comparison 12: `0059.jpg` vs `0064.jpg`

- **VLM Decision**: kept (confidence: 0.95%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different perspectives and parts of the house. The first image captures the entire front facade, while the second focuses on the entrance. The framing and angles are different.

---

#### Comparison 13: `0064.jpg` vs `0069.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different scenes and perspectives. The first image is of the exterior front view of a house, while the second image is taken from the porch looking outward. The subjects, framing, and perspectives are not identical.

---

#### Comparison 14: `0069.jpg` vs `0074_duplicate.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different scenes. One is an outdoor porch area, and the other is an indoor living space. The subjects, framing, and perspectives are entirely different.

---

#### Comparison 15: `0074_duplicate.jpg` vs `0079.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: SHOULD DROP
- **Correct**: x No

**VLM Reasoning:**
> The images show the same room but from different angles and perspectives. The first image includes more of the dining area and staircase, while the second focuses on the entryway and chandelier. The framing and composition differ significantly.

---

#### Comparison 16: `0079.jpg` vs `0084.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different compositions and perspectives. The first image focuses on the entryway and chandelier, while the second image includes a view of the staircase and dining area. These differences indicate they are not duplicates.

---

#### Comparison 17: `0084.jpg` vs `0089.jpg`

- **VLM Decision**: kept (confidence: 0.95%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different parts of the same house, with different compositions and perspectives. The first image focuses on the dining area and staircase, while the second image shows a different angle with a view of the living area and a different part of the staircase.

---

#### Comparison 18: `0089.jpg` vs `0094.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different scenes within a house. The first image is of a hallway with a staircase, while the second image is of a living room with a fireplace and seating area. The subjects, framing, and perspectives are different.

---

#### Comparison 19: `0094.jpg` vs `0099_duplicate.jpg`

- **VLM Decision**: kept (confidence: 0.95%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different perspectives of the same room. The first image focuses on the kitchen and dining area, while the second image highlights the living room with a bookshelf. The camera angles and framing are different.

---

#### Comparison 20: `0099_duplicate.jpg` vs `0104_duplicate.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: SHOULD DROP
- **Correct**: x No

**VLM Reasoning:**
> The images show the same room but from slightly different angles and perspectives. The first image is taken from a lower angle, while the second image is from a higher angle, showing more of the ceiling and fan. The framing and perspective are not identical.

---

#### Comparison 21: `0104_duplicate.jpg` vs `0109.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: SHOULD DROP
- **Correct**: x No

**VLM Reasoning:**
> The images show the same room but from different angles and perspectives. The first image includes the ceiling and fan, while the second focuses more on the fireplace and seating area. The framing and composition are not identical.

---

#### Comparison 22: `0109.jpg` vs `0114.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show the same room but from different angles and perspectives. The first image is taken from a lower angle focusing on the fireplace and shelves, while the second image is taken from a higher angle showing more of the room, including the upper balcony.

---

#### Comparison 23: `0114.jpg` vs `0119.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show the same room but from slightly different angles and perspectives. The furniture arrangement and decor are similar, but the framing and perspective differ, indicating they were not taken at the exact same moment or position.

---

#### Comparison 24: `0119.jpg` vs `0124.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different perspectives of the same room. The first image focuses on the bookshelf and seating area, while the second image highlights the kitchen and entrance. The framing and angles are different.

---

#### Comparison 25: `0124.jpg` vs `0129.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different scenes within a house. The first image is of a living room with a couch and open kitchen, while the second image focuses on a fireplace with a different angle and composition.

---

#### Comparison 26: `0129.jpg` vs `0134.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different scenes and subjects. One image features a fireplace and the other shows a kitchen area with bar stools. The framing, perspective, and subjects are entirely different.

---

#### Comparison 27: `0134.jpg` vs `0139.jpg`

- **VLM Decision**: kept (confidence: 0.95%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different perspectives of the same kitchen. The first image is taken from the perspective of the bar area, while the second image is taken from the opposite side, facing the kitchen island. The framing and angles are different.

---

#### Comparison 28: `0139.jpg` vs `0144.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different perspectives of the same kitchen. The first image focuses on the refrigerator and stairs, while the second image shows more of the dining area and additional cabinetry. The framing and angles are different.

---

#### Comparison 29: `0144.jpg` vs `0149.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show the same kitchen but from different angles and perspectives. The first image focuses more on the right side of the kitchen, while the second image includes more of the left side and the dining area. The framing and composition are not identical.

---

#### Comparison 30: `0149.jpg` vs `0154.jpg`

- **VLM Decision**: kept (confidence: 0.95%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different perspectives of the same kitchen, indicating they are not duplicates. The first image focuses on the kitchen island and the dining area, while the second image centers on the kitchen cabinets and appliances.

---

#### Comparison 31: `0154.jpg` vs `0159.jpg`

- **VLM Decision**: kept (confidence: 0.95%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different perspectives of the same kitchen. The first image focuses on the kitchen island and cabinets, while the second image shows a wider view including the dining area and additional cabinetry. The framing and angles are different.

---

#### Comparison 32: `0159.jpg` vs `0164.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different scenes within a house. The first image is of a kitchen area, while the second image is of a living room area. The subjects, framing, and perspectives are different.

---

#### Comparison 33: `0164.jpg` vs `0169.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different rooms with distinct furniture and layouts. The first image is a living room with a fireplace and bookshelves, while the second image is a dining room with a table and chairs. The scenes, subjects, and perspectives are different.

---

#### Comparison 34: `0169.jpg` vs `0174.jpg`

- **VLM Decision**: DROPPED (confidence: 0.9%)
- **Ground Truth**: should keep
- **Correct**: x No

**VLM Reasoning:**
> The images show the same room with identical furniture arrangement, perspective, and framing. The differences are mainly in lighting and color processing, suggesting one might be an HDR version.

---

#### Comparison 35: `0174.jpg` vs `0179.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different perspectives of the same room. The first image focuses on the windows and seating area, while the second image shows the kitchen and dining area. The framing and angles are different.

---

#### Comparison 36: `0179.jpg` vs `0184.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different scenes with distinct furniture, decor, and room layouts. The perspectives and compositions are not identical.

---

#### Comparison 37: `0184.jpg` vs `0189.jpg`

- **VLM Decision**: kept (confidence: 0.95%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different perspectives of the same room. The first image focuses on the dining table and chairs with a view towards the window, while the second image shows the same table from the opposite angle, revealing the staircase and additional decor. The framing and composition are different.

---

#### Comparison 38: `0189.jpg` vs `0194.jpg`

- **VLM Decision**: kept (confidence: 0.95%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show the same dining room but from different angles and perspectives. The first image is taken from the side of the table, while the second image is taken from the end of the table. This difference in perspective and framing indicates they are not duplicates.

---

#### Comparison 39: `0194.jpg` vs `0199.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different rooms with distinct furniture, decor, and layout. The scenes are not the same, and the perspectives and subjects differ.

---

#### Comparison 40: `0199.jpg` vs `0204.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show the same room but from slightly different angles and perspectives. The first image is taken from a more leftward angle, while the second is more centered. The furniture arrangement and decor are identical, but the framing and perspective differ.

---

#### Comparison 41: `0204.jpg` vs `0209.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different perspectives and parts of the room. The first image focuses on the couch and wall art, while the second image includes a view of the dining area and staircase. The framing and composition are different.

---

#### Comparison 42: `0209.jpg` vs `0214.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show entirely different scenes and subjects. One is a living room and dining area, while the other is a laundry room.

---

#### Comparison 43: `0214.jpg` vs `0219.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show entirely different scenes and subjects. One is a laundry room, and the other is a bathroom. They have different compositions, subjects, and settings.

---

#### Comparison 44: `0219.jpg` vs `0224_duplicate.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show completely different scenes and compositions. The first image is of a bathroom, while the second image is of a bedroom with a fireplace. The subjects, framing, and perspectives are entirely different.

---

#### Comparison 45: `0224_duplicate.jpg` vs `0229.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: SHOULD DROP
- **Correct**: x No

**VLM Reasoning:**
> The images show different compositions and perspectives. The first image includes a fireplace and a chair, while the second focuses solely on the bed and surrounding furniture. The angles and framing are different, indicating they are not duplicates.

---

#### Comparison 46: `0229.jpg` vs `0234.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show the same room but from different angles, indicating different compositions. The first image focuses more on the bed and windows, while the second image includes a fireplace and a different perspective of the room.

---

#### Comparison 47: `0234.jpg` vs `0239.jpg`

- **VLM Decision**: kept (confidence: 0.95%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different perspectives of the same room. The first image focuses on the bed and the window, while the second image includes the wardrobe and bathroom entrance. The framing and angles are different.

---

#### Comparison 48: `0239.jpg` vs `0244.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different scenes and compositions. The first image is of a bedroom with a bed and wardrobe, while the second image is of a sitting area with chairs and a window. The subjects, framing, and perspectives are different.

---

#### Comparison 49: `0244.jpg` vs `0249.jpg`

- **VLM Decision**: kept (confidence: 0.95%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different scenes and compositions. The first image focuses on a corner with a TV and two chairs, while the second image includes a fireplace and a view into another room. The perspectives and framing are different.

---

#### Comparison 50: `0254.jpg` vs `0259.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show the same bathroom but from different angles and perspectives. The first image focuses on the vanity area, while the second image centers on the bathtub. The framing and composition are different.

---

#### Comparison 51: `0259.jpg` vs `0264.jpg`

- **VLM Decision**: kept (confidence: 0.95%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different perspectives and compositions of the same bathroom. The first image captures a wide view of the entire bathroom, while the second image focuses on the bathtub area. The framing and angles are different.

---

#### Comparison 52: `0264.jpg` vs `0269.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different scenes: one is of a bathtub and the other is of a shower area. The subjects, framing, and perspectives are different.

---

#### Comparison 53: `0269.jpg` vs `0274.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different scenes within a bathroom. The first image focuses on a corner with glass block windows, while the second image centers on a wall with shower fixtures and different windows. The perspectives and compositions are distinct.

---

#### Comparison 54: `0274.jpg` vs `0279.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different perspectives and parts of a bathroom. The first image focuses on a shower wall with two showerheads and windows, while the second image shows a wider view including a bathtub and additional bathroom features.

---

#### Comparison 55: `0279.jpg` vs `0284.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show entirely different scenes. One is a bathroom with a shower and bathtub, and the other is a closet with shelves and hangers. The subjects, framing, and perspectives are not identical.

---

#### Comparison 56: `0284.jpg` vs `0289.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show completely different scenes. One is a closet with wooden shelves and hangers, and the other is a bar area with stools and lighting fixtures. The subjects, framing, and perspectives are entirely different.

---

#### Comparison 57: `0289.jpg` vs `0293.jpg`

- **VLM Decision**: kept (confidence: 0.95%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show the same room but from different angles and perspectives. The first image focuses on the bar area from the side, while the second image captures it from the front. The framing and composition are different, indicating they are not duplicates.

---

#### Comparison 58: `0293.jpg` vs `0299.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different perspectives and parts of the room. The first image focuses on the bar area with stools, while the second image shows a wider view including a pool table and seating area. The framing and composition are different.

---

#### Comparison 59: `0299.jpg` vs `0304.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different perspectives of the same room. The first image includes a view of the pool table and seating area, while the second image focuses on the bar area. The framing and composition are different.

---

#### Comparison 60: `0304.jpg` vs `0309.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show entirely different scenes and compositions. The first image is of a kitchen or bar area, while the second image is of a living room with a pool table. The subjects, framing, and perspectives are completely different.

---

#### Comparison 61: `0309.jpg` vs `0314.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show the same room but from different angles and perspectives. The first image focuses on the fireplace and seating area, while the second image highlights the bar area. The composition and framing are different, indicating they are not duplicates.

---

#### Comparison 62: `0314.jpg` vs `0319.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show the same room but from different angles and perspectives. The composition and framing are not identical, indicating they are not duplicates.

---

#### Comparison 63: `0319.jpg` vs `0324.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different scenes and subjects. The first image features a billiard room with a pool table, while the second image shows a fireplace and seating area. The compositions, subjects, and perspectives are entirely different.

---

#### Comparison 64: `0324.jpg` vs `0329.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different scenes and compositions. The first image focuses on a fireplace and seating area, while the second image shows a living room with a couch and entertainment center. The subjects, framing, and perspectives are different.

---

#### Comparison 65: `0329.jpg` vs `0334.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show the same room but from different angles and perspectives. The first image focuses more on the left side of the room, while the second image captures more of the right side. The framing and composition are not identical.

---

#### Comparison 66: `0334.jpg` vs `0339.jpg`

- **VLM Decision**: kept (confidence: 0.95%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different perspectives and parts of the room. The first image focuses on a corner with a cabinet and a couch, while the second image shows a wider view including a fireplace and more of the room. The framing and composition are different.

---

#### Comparison 67: `0339.jpg` vs `0344.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different scenes and subjects. The first image is of a living room area, while the second image is of a bedroom. The composition, subject, and perspective are entirely different.

---

#### Comparison 68: `0344.jpg` vs `0349.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show the same room but from different angles and perspectives. The first image focuses on the bed and the wall with the window, while the second image includes the door and more of the room's interior. These differences in composition and framing indicate they are not duplicates.

---

#### Comparison 69: `0349.jpg` vs `0354.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show entirely different scenes and compositions. The first image is of a bedroom, while the second image is of a dining area with a foosball table. The subjects, framing, and perspectives are not identical.

---

#### Comparison 70: `0354.jpg` vs `0359.jpg`

- **VLM Decision**: kept (confidence: 0.95%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different parts of the same room but are not the same scene. The first image includes a dining area and a foosball table, while the second image focuses on the foosball table and a cabinet. The perspectives and compositions are different.

---

#### Comparison 71: `0359.jpg` vs `0364.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show entirely different scenes and compositions. The first image features a foosball table and a decorative cabinet, while the second image shows a home gym and a seating area. The subjects, framing, and perspectives are different.

---

#### Comparison 72: `0364.jpg` vs `0369.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different scenes. The first image depicts a room with exercise equipment and a theater room entrance, while the second image shows the interior of a theater room with seating and a screen. The subjects, framing, and perspectives are different.

---

#### Comparison 73: `0369.jpg` vs `0374.jpg`

- **VLM Decision**: kept (confidence: 0.95%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show the same room but from different angles and perspectives. The first image focuses on the screen and seating from the side, while the second image shows the seating from the opposite side. The framing and composition are different.

---

#### Comparison 74: `0374.jpg` vs `0379.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show entirely different scenes and subjects. One is a home theater with seating, and the other is a bathroom with a vanity and shower. The composition, subject, and setting are completely different.

---

#### Comparison 75: `0379.jpg` vs `0384.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show completely different scenes. The first image is of a bathroom, while the second image is of an office or study area. The subjects, framing, and perspectives are entirely different.

---

#### Comparison 76: `0384.jpg` vs `0389.jpg`

- **VLM Decision**: kept (confidence: 0.95%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different perspectives and angles of the same room. The first image focuses on the corner with the desk and chair, while the second image shows a wider view including a door and additional furniture. The framing and composition are not identical.

---

#### Comparison 77: `0389.jpg` vs `0394.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show entirely different scenes with distinct compositions, subjects, and perspectives.

---

#### Comparison 78: `0394.jpg` vs `0399.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show the same location but from different angles. The first image is taken from the right side of the hallway, while the second is from the left. This results in different perspectives and framing.

---

#### Comparison 79: `0399.jpg` vs `0404.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different scenes and perspectives. The first image is of a hallway with a staircase, while the second image is of a living room area viewed from above. The subjects, framing, and perspectives are not identical.

---

#### Comparison 80: `0404.jpg` vs `0409.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show the same room but from different angles and perspectives. The first image is taken from a higher angle looking down towards the fireplace, while the second image is taken from a slightly lower angle focusing more on the living room area. The framing and perspective are not identical.

---

#### Comparison 81: `0409.jpg` vs `0414.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different scenes and perspectives. The first image is a view of a living room from above, while the second image shows a hallway with a bookshelf. The subjects, framing, and perspectives are not identical.

---

#### Comparison 82: `0414.jpg` vs `0419.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different scenes and compositions. The first image depicts a hallway with a railing and bookshelves, while the second image shows a room with chairs and a mural. The subjects, framing, and perspectives are entirely different.

---

#### Comparison 83: `0419.jpg` vs `0424.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different perspectives of the same room. The first image focuses on a wall with a mural, while the second image shows a view towards the staircase and bookshelves. The framing and angles are different.

---

#### Comparison 84: `0424.jpg` vs `0429.jpg`

- **VLM Decision**: kept (confidence: 0.95%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different compositions and perspectives. The first image captures a wider view of a room with multiple chairs and a ceiling fan, while the second image focuses on a desk area with a computer. The framing and subjects are different.

---

#### Comparison 85: `0429.jpg` vs `0434.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different scenes and compositions. The first image depicts a home office setup, while the second image shows an empty room with windows and a ceiling fan. The subjects, framing, and perspectives are entirely different.

---

#### Comparison 86: `0434.jpg` vs `0439.jpg`

- **VLM Decision**: kept (confidence: 0.95%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different perspectives of the same room. The first image focuses on the windows and a door, while the second image shows a different door and part of a bathroom. The framing and angles are different.

---

#### Comparison 87: `0439.jpg` vs `0444.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different scenes. The first image is of a room with a ceiling fan and windows, while the second image is of a bathroom with a double sink and mirror. The perspectives and subjects are different.

---

#### Comparison 88: `0444.jpg` vs `0449.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different scenes within a bathroom. The first image shows a sink area with a mirror, while the second image shows a bathtub and toilet. The compositions, subjects, and perspectives are different.

---

#### Comparison 89: `0449.jpg` vs `0454.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show entirely different scenes and subjects. One is a bathroom, and the other is a room with plants and a ceiling fan. The compositions, subjects, and perspectives are not identical.

---

#### Comparison 90: `0454.jpg` vs `0459.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different perspectives of the same room. The first image focuses on the window and plants, while the second image shows the door and closet. The framing and angles are different, indicating they are not duplicates.

---

#### Comparison 91: `0459.jpg` vs `0464.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different rooms with distinct furniture, wall colors, and layouts. The scenes are not the same, and the perspectives are different.

---

#### Comparison 92: `0464.jpg` vs `0469.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show the same room but from different angles. The first image is taken from the foot of the bed, while the second is taken from the side. This difference in perspective and framing indicates they are not duplicates.

---

#### Comparison 93: `0469.jpg` vs `0474.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show entirely different scenes and subjects. One is a bedroom, and the other is a bathroom. They have different compositions, subjects, and settings.

---

#### Comparison 94: `0474.jpg` vs `0479.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show entirely different scenes and rooms. One is a bathroom and the other is a living room or attic space. The subjects, framing, and perspectives are completely different.

---

#### Comparison 95: `0479.jpg` vs `0484.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show the same room but from different angles and perspectives. The first image is taken from one end of the room looking towards the other, while the second image is taken from the opposite end. The subject, framing, and perspective are not identical.

---

#### Comparison 96: `0484.jpg` vs `0489.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show entirely different scenes. The first image is of a living room area, while the second image is of a closet. The subjects, framing, and perspectives are completely different.

---

#### Comparison 97: `0489.jpg` vs `0494.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The two images show entirely different scenes. One is of a closet interior, and the other is of an outdoor patio with a fireplace. The subjects, framing, and perspectives are completely different.

---

#### Comparison 98: `0494.jpg` vs `0499.jpg`

- **VLM Decision**: kept (confidence: 0.95%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different perspectives and compositions of the same outdoor area. The first image focuses on a fire pit with chairs, while the second image highlights a stone fireplace and sink area. The framing and angles are different, indicating they are not duplicates.

---

#### Comparison 99: `0499.jpg` vs `0504.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different scenes and compositions. The first image focuses on an outdoor kitchen area with a stone fireplace and grill, while the second image shows a patio area with chairs and a fire pit. The perspectives and subjects are distinct.

---

#### Comparison 100: `0504.jpg` vs `0509.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different perspectives and parts of the house. The first image focuses on a patio area with chairs and a fire pit, while the second image shows a wider view of the house and yard, including a different patio area with a table and chairs.

---

#### Comparison 101: `0509.jpg` vs `0514.jpg`

- **VLM Decision**: kept (confidence: 0.95%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different perspectives of the same house. The angles and compositions are different, indicating they were taken from different positions.

---

#### Comparison 102: `0514.jpg` vs `0519.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show the same house but from different angles and perspectives. The first image captures the side of the house with a focus on the windows and a bush, while the second image shows more of the stone wall and patio area. The framing and composition are different.

---

#### Comparison 103: `0519.jpg` vs `0524.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different scenes. The first image is of a house, while the second image is of a wooded area with trees and grass. The subjects, framing, and perspectives are not identical.

---

#### Comparison 104: `0524.jpg` vs `0529.jpg`

- **VLM Decision**: kept (confidence: 0.95%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different compositions and perspectives. The first image focuses on a grassy area with a path and a bench, while the second image highlights a wooden structure and a different angle of the same area. The framing and subject focus are not identical.

---

#### Comparison 105: `0529.jpg` vs `0534.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different scenes. The first image depicts a wooded area with a swing and bench, while the second image shows a house with a driveway. The subjects, framing, and perspectives are entirely different.

---

### test_3

#### Comparison 1: `004_duplicate.jpg` vs `009.jpg`

- **VLM Decision**: DROPPED (confidence: 0.95%)
- **Ground Truth**: SHOULD DROP
- **Correct**: + Yes

**VLM Reasoning:**
> The images show the exact same scene with identical composition, subject, and perspective. The only noticeable differences are in lighting and exposure, suggesting one might be an HDR version.

---

#### Comparison 2: `009.jpg` vs `014.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show the same house but from different angles. The first image is taken from the front, while the second image is from a side angle. This difference in perspective indicates they are not duplicates.

---

#### Comparison 3: `014.jpg` vs `019.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show the same house but from different angles and perspectives. The first image captures the house from the right side, while the second image captures it from the left side. The framing and composition are different, indicating they are not duplicates.

---

#### Comparison 4: `019.jpg` vs `024.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show the same house but from different angles and perspectives. The first image is taken from the side, while the second is from the front. This difference in perspective indicates they are not duplicates.

---

#### Comparison 5: `024.jpg` vs `029.jpg`

- **VLM Decision**: kept (confidence: 0.95%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different compositions and perspectives. The first image captures the entire house from a distance, while the second image focuses on the front door area. The framing and angles are different, indicating they are not duplicates.

---

#### Comparison 6: `029.jpg` vs `034.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different scenes: one is an exterior view of a house entrance, and the other is an interior view of a room. The subjects, framing, and perspectives are entirely different.

---

#### Comparison 7: `034.jpg` vs `039.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different scenes within the same room. The first image focuses on the entrance area, while the second image captures the living room with sofas. The perspectives and subjects are different.

---

#### Comparison 8: `039.jpg` vs `044.jpg`

- **VLM Decision**: kept (confidence: 0.95%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different perspectives of the same room. The first image focuses on the sofas and windows, while the second image includes the door and wall decorations. The framing and composition are different.

---

#### Comparison 9: `044.jpg` vs `049.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different perspectives of the same room. The first image focuses on the front door and windows, while the second image shows the TV and staircase. The framing and angles are different, indicating they are not duplicates.

---

#### Comparison 10: `049.jpg` vs `054.jpg`

- **VLM Decision**: kept (confidence: 0.95%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different scenes and perspectives within the same room. The first image focuses on a wall with a 'Merry Christmas' banner and a view into a dining area, while the second image shows a different wall with a Christmas tree and a different seating arrangement. The camera angles and framing are different.

---

#### Comparison 11: `054.jpg` vs `059.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different scenes: one is a living room and the other is a kitchen. They have different subjects, framing, and perspectives.

---

#### Comparison 12: `059.jpg` vs `064.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show the same kitchen but from slightly different angles and perspectives. The first image is taken from a more leftward angle, while the second is more centered. Additionally, the lighting and shadows differ slightly, indicating different moments or lighting conditions.

---

#### Comparison 13: `064.jpg` vs `069.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show the same kitchen but from different angles and perspectives. The first image focuses on the refrigerator and sink area, while the second image focuses on the stove and sink area. The framing and composition are different.

---

#### Comparison 14: `069.jpg` vs `074.jpg`

- **VLM Decision**: kept (confidence: 0.95%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different parts of a kitchen. The first image focuses on the stove and cabinets, while the second image focuses on the sink and window. The perspectives and compositions are different.

---

#### Comparison 15: `074.jpg` vs `079.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different compositions and perspectives of the kitchen. The first image focuses on the sink area, while the second image includes a wider view showing the refrigerator and more of the kitchen. The framing and angles are different.

---

#### Comparison 16: `079.jpg` vs `084.jpg`

- **VLM Decision**: kept (confidence: 0.95%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different parts of the kitchen with distinct compositions and perspectives. The first image focuses on the refrigerator and sink area, while the second image highlights the stove and dishwasher area. The scenes are not identical.

---

#### Comparison 17: `084.jpg` vs `089.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different parts of a kitchen. The first image focuses on the stove and sink area, while the second image shows a dining table and refrigerator. The scenes, subjects, and perspectives are different.

---

#### Comparison 18: `089.jpg` vs `094.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show the same room but from different angles and perspectives. The first image includes a refrigerator on the right, while the second image does not. The second image shows more of the outdoor scene through the window. These differences indicate they are not duplicates.

---

#### Comparison 19: `094.jpg` vs `099.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show the same room but from different angles and perspectives. The first image focuses on the dining table and the sliding door, while the second image includes more of the kitchen area. The framing and composition are different.

---

#### Comparison 20: `099.jpg` vs `104.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show the same kitchen but from different angles and perspectives. The first image focuses on the dining table and the sliding door, while the second image includes the stove and a view into the living room. These differences in composition and framing indicate they are not duplicates.

---

#### Comparison 21: `104.jpg` vs `109.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show entirely different scenes and rooms. The first image is of a kitchen and dining area, while the second image is of a bedroom or office space. The subjects, framing, and perspectives are completely different.

---

#### Comparison 22: `109.jpg` vs `114.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show the same room but from different angles and perspectives. The first image focuses on the desk area, while the second image focuses on the bed area. The framing and composition are different.

---

#### Comparison 23: `114.jpg` vs `119.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different perspectives of the same room. The first image focuses on the bed and desk area, while the second image shows the bed and a dresser. The camera angles and framing are different.

---

#### Comparison 24: `119.jpg` vs `124.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show entirely different scenes and subjects. One is a bedroom, and the other is a bathroom. The compositions, subjects, and perspectives are not identical.

---

#### Comparison 25: `124.jpg` vs `129.jpg`

- **VLM Decision**: kept (confidence: 0.95%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different scenes within a bathroom. The first image includes a shower curtain and a different angle of the vanity, while the second image shows a different wall and angle. The perspectives and compositions are not identical.

---

#### Comparison 26: `129.jpg` vs `134.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different parts of a bathroom. The first image focuses on the sink and mirror area, while the second image shows the bathtub and shower area. The scenes, subjects, and perspectives are different.

---

#### Comparison 27: `134.jpg` vs `139.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show entirely different scenes and subjects. One is a bathroom with a shower and the other is a laundry room with appliances.

---

#### Comparison 28: `139.jpg` vs `144.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show the same room but from different angles and perspectives. The first image captures more of the left side of the room, including a vacuum cleaner, while the second image focuses more on the right side, showing a drying rack. The framing and composition are different.

---

#### Comparison 29: `144.jpg` vs `149.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show entirely different scenes and subjects. One is a laundry room and the other is a bedroom. The composition, subject, and perspective are not identical.

---

#### Comparison 30: `149.jpg` vs `154.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show the same room but from different angles and perspectives. The first image focuses on the bed and dresser, while the second image includes windows and a different view of the room. The framing and composition are not identical.

---

#### Comparison 31: `154.jpg` vs `159.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show the same room but from different angles and perspectives. The first image is taken from the side of the bed, while the second image is taken from the foot of the bed. This difference in perspective indicates they are not duplicates.

---

#### Comparison 32: `159.jpg` vs `164.jpg`

- **VLM Decision**: kept (confidence: 0.95%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different perspectives of the same room. The first image focuses on the windows and bed, while the second image shows the door and dresser. The framing and angles are different.

---

#### Comparison 33: `164.jpg` vs `169.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show entirely different scenes. One is a bedroom and the other is a bathroom. The subjects, framing, and perspectives are not identical.

---

#### Comparison 34: `169.jpg` vs `174.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different scenes within a bathroom. The first image includes a shower curtain and shelving, while the second image shows a door and light switches. The perspectives and compositions are different.

---

#### Comparison 35: `174.jpg` vs `179.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different parts of a bathroom. The first image focuses on a sink and mirror, while the second image shows a bathtub and shower area. The compositions and subjects are different.

---

#### Comparison 36: `179.jpg` vs `184.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show entirely different scenes and subjects. One is a bathroom, and the other is a bedroom. The compositions, subjects, and perspectives are not identical.

---

#### Comparison 37: `184.jpg` vs `189.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show the same room but from different angles and perspectives. The first image focuses on the crib and dresser, while the second image highlights the changing table and wall decor. The framing and composition are different.

---

#### Comparison 38: `189.jpg` vs `194.jpg`

- **VLM Decision**: kept (confidence: 0.95%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different perspectives and parts of the room. The first image focuses on the dresser and window, while the second image includes the crib and bookshelf. The framing and composition are different.

---

#### Comparison 39: `194.jpg` vs `197.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show entirely different scenes. One is an interior room, and the other is an exterior view of a house. They have different subjects, perspectives, and settings.

---

#### Comparison 40: `197.jpg` vs `204.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different perspectives and parts of the house. The first image focuses on a close-up of the steps and side of the house, while the second image shows a wider view including more of the yard and additional elements like a grill.

---

#### Comparison 41: `204.jpg` vs `209.jpg`

- **VLM Decision**: kept (confidence: 0.95%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different scenes and compositions. The first image focuses on the side of a house with a small porch and grill, while the second image shows a wider view including a shed and more of the yard. The perspectives and framing are different.

---

#### Comparison 42: `209.jpg` vs `214.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different compositions and perspectives. The first image includes a deck and a tree on the left, while the second image focuses more on the shed and the yard. The framing and angles are different.

---

#### Comparison 43: `214.jpg` vs `219.jpg`

- **VLM Decision**: kept (confidence: 0.95%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show the same location but from different angles and perspectives. The first image focuses on the building with a clear view of the yard, while the second image includes a large tree in the foreground, altering the composition significantly.

---

#### Comparison 44: `219.jpg` vs `224.jpg`

- **VLM Decision**: kept (confidence: 0.95%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different compositions and perspectives. The first image includes a large tree and a wider view of the yard, while the second image focuses closely on the shed. The framing and angles are different, indicating they are not duplicates.

---

#### Comparison 45: `224.jpg` vs `229.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different scenes; one is the exterior of a building, and the other is the interior of a garage. They have different subjects, perspectives, and compositions.

---

#### Comparison 46: `229.jpg` vs `234.jpg`

- **VLM Decision**: kept (confidence: 0.95%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different parts of a garage with distinct items and arrangements. The perspectives and compositions are different.

---

#### Comparison 47: `234.jpg` vs `239.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different parts of a garage. The first image focuses on the left side with toys and a lawnmower, while the second image focuses on the right side with different tools and storage items. The perspectives and compositions are different.

---

#### Comparison 48: `239.jpg` vs `244.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show entirely different scenes. One is an interior shot of a garage, and the other is an exterior shot of a house. The subjects, framing, and perspectives are completely different.

---

#### Comparison 49: `244.jpg` vs `249.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show the same house but from different angles and perspectives. The first image is taken directly from the back, while the second image is taken from a side angle. This difference in perspective indicates they are not duplicates.

---

#### Comparison 50: `249.jpg` vs `252.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different scenes and compositions. The first image features a house and a tree, while the second image shows a snowy area with trees and no house in the same position. The perspectives and subjects are different.

---

#### Comparison 51: `252.jpg` vs `259.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different scenes with distinct compositions and perspectives. The first image includes a building on the right side, while the second image focuses more on the trees and does not include the building. The framing and angles are different.

---

#### Comparison 52: `259.jpg` vs `264.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different scenes with distinct subjects and compositions. The first image features a wooded area with trees and snow, while the second image shows a residential area with buildings and snow. The perspectives and subjects are not identical.

---

#### Comparison 53: `264.jpg` vs `267.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show the same location but from different angles and perspectives. The framing and composition are not identical, indicating they are not duplicates.

---

### test_4

#### Comparison 1: `DJI_20251125160056_0648_D.jpg` vs `DJI_20251125160116_0651_D.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show the same house but from different angles and perspectives. The first image is taken from a side angle, while the second image is taken from a more frontal angle. This difference in perspective indicates they are not duplicates.

---

#### Comparison 2: `DJI_20251125160116_0651_D.jpg` vs `DJI_20251125160144_0654_D.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different perspectives of the same house, indicating different scenes and compositions. The angles and framing are not identical.

---

#### Comparison 3: `DJI_20251125160144_0654_D.jpg` vs `DJI_20251125164741_0670_D_re_edit_e6a74749-fafe-47ff-97da-3ff7e673f151.jpg`

- **VLM Decision**: kept (confidence: 0.95%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show the same house but at different times of day, with different lighting conditions and perspectives. The first image is taken during the day with a side view, while the second is at sunset with a frontal view.

---

#### Comparison 4: `DJI_20251125164741_0670_D_re_edit_e6a74749-fafe-47ff-97da-3ff7e673f151.jpg` vs `DJI_20251125164843_0676_D.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different scenes and perspectives. The first image is taken at sunset with a frontal view of a house, while the second image is taken during the day with a side view of a different house.

---

#### Comparison 5: `DJI_20251125164843_0676_D.jpg` vs `DJI_20251125164906_0679_D.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show the same house but from different angles and perspectives. The first image is taken from a side angle, while the second image is taken from a more frontal angle. This difference in perspective indicates they are not duplicates.

---

#### Comparison 6: `DJI_20251125164906_0679_D.jpg` vs `DJI_20251125164932_0682_D.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show the same house but from different angles and perspectives. The first image is taken from a more frontal angle, while the second image is from a side angle. The framing and perspective are not identical.

---

#### Comparison 7: `DJI_20251125164932_0682_D.jpg` vs `DJI_20251125171540_0685_D.jpg`

- **VLM Decision**: kept (confidence: 0.95%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different perspectives and sides of the house, indicating they are not the same scene. The lighting and time of day also appear different.

---

#### Comparison 8: `DJI_20251125171540_0685_D.jpg` vs `DJI_20251125171750_0688_D.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show the same house but from different angles and perspectives. The first image is taken from the side, while the second image is taken from the front. This difference in perspective indicates they are not duplicates.

---

#### Comparison 9: `DJI_20251125171750_0688_D.jpg` vs `DSC05982.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show entirely different scenes. One is an exterior view of a house, and the other is an interior view of a bathroom. They do not share the same subject, framing, or perspective.

---

#### Comparison 10: `DSC05982.jpg` vs `DSC05987.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show the same room but from slightly different angles and perspectives. The first image is taken from a more angled position, showing more of the left side of the room, while the second image is more centered. The composition and framing differ slightly, indicating they are not duplicates.

---

#### Comparison 11: `DSC05987.jpg` vs `DSC05992.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show the same room but from different angles and perspectives. The first image is centered on the bathtub with a straight-on view of the windows, while the second image is taken from a slightly different angle showing more of the room to the right, including the vanity area. This difference in perspective indicates they are not duplicates.

---

#### Comparison 12: `DSC05992.jpg` vs `DSC05997.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different perspectives of the same room. The first image focuses on the bathtub and windows, while the second image includes more of the room, such as the shower and additional decor. The framing and angles are different.

---

#### Comparison 13: `DSC05997.jpg` vs `DSC06002_duplicate.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show entirely different scenes and subjects. One is a bathroom, and the other is a bedroom. The compositions, subjects, and perspectives are not identical.

---

#### Comparison 14: `DSC06002_duplicate.jpg` vs `DSC06007.jpg`

- **VLM Decision**: DROPPED (confidence: 0.95%)
- **Ground Truth**: SHOULD DROP
- **Correct**: + Yes

**VLM Reasoning:**
> The images show the exact same scene with identical composition, subject, framing, and perspective. The only noticeable difference is a slight variation in brightness and color processing, which is consistent with one being an HDR version.

---

#### Comparison 15: `DSC06007.jpg` vs `DSC06012.jpg`

- **VLM Decision**: kept (confidence: 0.95%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different compositions and perspectives of the same room. The first image focuses on the bed and the side of the room, while the second image centers on the fireplace and the wall. The framing and angles are different, indicating they are not duplicates.

---

#### Comparison 16: `DSC06012.jpg` vs `DSC06017.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different compositions and perspectives. The first image focuses on a fireplace and part of a bed, while the second image shows a wider view of the room, including a large window and balcony. The framing and angles are different.

---

#### Comparison 17: `DSC06017.jpg` vs `DSC06022_duplicate.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show entirely different scenes and compositions. The first image is of a bedroom with a view, while the second image is of a vanity area. The subjects, framing, and perspectives are not identical.

---

#### Comparison 18: `DSC06022_duplicate.jpg` vs `DSC06027.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: SHOULD DROP
- **Correct**: x No

**VLM Reasoning:**
> The images show the same room but from slightly different angles. The first image is more zoomed in, while the second image includes more of the surrounding area, such as the window on the left. This indicates a different framing and perspective.

---

#### Comparison 19: `DSC06027.jpg` vs `DSC06032.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different scenes and compositions. The first image features a vanity area with a mirror and cabinetry, while the second image focuses on a countertop with a sink and faucet. The subjects, framing, and perspectives are different.

---

#### Comparison 20: `DSC06032.jpg` vs `DSC06037.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different scenes with distinct compositions and subjects. The first image features a bathroom sink with a marble countertop and wooden cabinets, while the second image shows a vanity area with a different countertop and cabinetry. The perspectives and elements in each scene are different.

---

#### Comparison 21: `DSC06037.jpg` vs `DSC06042.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different scenes with distinct compositions and subjects. The first image features a white countertop with a chair, while the second image shows a wooden vanity with a sink and mirror.

---

#### Comparison 22: `DSC06042.jpg` vs `DSC06047.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different compositions and perspectives. The first image focuses on the sink area, while the second image includes more of the room, showing a window and additional decor. The framing and angles are different.

---

#### Comparison 23: `DSC06047.jpg` vs `DSC06052.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different scenes and subjects. The first image is of a bathroom with a vanity and mirror, while the second image is of a laundry room with a washing machine and sink. The framing, perspective, and subjects are entirely different.

---

#### Comparison 24: `DSC06052.jpg` vs `DSC06057.jpg`

- **VLM Decision**: kept (confidence: 0.95%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different compositions and perspectives of the same room. The first image captures a wider view including the sink and window, while the second image focuses on the washing machine and drawers. The framing and angles are different.

---

#### Comparison 25: `DSC06057.jpg` vs `DSC06062.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show entirely different scenes and subjects. The first image depicts a laundry area with a washing machine, while the second image shows a bedroom with a bed and windows. The compositions, subjects, and settings are distinct.

---

#### Comparison 26: `DSC06062.jpg` vs `DSC06067_duplicate.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show entirely different scenes. One is a bedroom, and the other is a bathroom. The subjects, framing, and perspectives are different.

---

#### Comparison 27: `DSC06067_duplicate.jpg` vs `DSC06072.jpg`

- **VLM Decision**: DROPPED (confidence: 0.95%)
- **Ground Truth**: SHOULD DROP
- **Correct**: + Yes

**VLM Reasoning:**
> Both images show the exact same bathroom scene with identical composition, subject, and perspective. The only noticeable differences are in the exposure and brightness, suggesting one might be an HDR version.

---

#### Comparison 28: `DSC06072.jpg` vs `DSC06077_duplicate.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show entirely different scenes. The first image is of a bathroom vanity, while the second image is of a living room with a Christmas tree and a large wall. The subjects, framing, and perspectives are completely different.

---

#### Comparison 29: `DSC06077_duplicate.jpg` vs `DSC06082.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: SHOULD DROP
- **Correct**: x No

**VLM Reasoning:**
> The images show the same location but from slightly different angles and perspectives. The second image includes more of the hallway on the right side and additional windows on the left, indicating a different framing. The subject and composition are not identical.

---

#### Comparison 30: `DSC06082.jpg` vs `DSC06087_duplicate.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different scenes and compositions. The first image features a view from a balcony with a Christmas tree and large windows, while the second image shows a staircase with a plant and shelves. The perspectives, subjects, and framing are distinct.

---

#### Comparison 31: `DSC06087_duplicate.jpg` vs `DSC06092.jpg`

- **VLM Decision**: DROPPED (confidence: 0.95%)
- **Ground Truth**: SHOULD DROP
- **Correct**: + Yes

**VLM Reasoning:**
> The images show the exact same scene with identical composition, subject, framing, and perspective. The only noticeable difference is in the brightness and exposure, suggesting one might be an HDR version.

---

#### Comparison 32: `DSC06092.jpg` vs `DSC06097.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different scenes. The first image focuses on a staircase and a plant, while the second image includes additional elements like a Christmas tree and a television. The framing and perspective are different, indicating they are not duplicates.

---

#### Comparison 33: `DSC06097.jpg` vs `DSC06107_duplicate.jpg`

- **VLM Decision**: kept (confidence: 0.95%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different scenes with distinct compositions and perspectives. The first image features a Christmas tree and a staircase from one angle, while the second image shows a different view of the staircase and an entrance area. The subjects and framing are not identical.

---

#### Comparison 34: `DSC06107_duplicate.jpg` vs `DSC06112.jpg`

- **VLM Decision**: DROPPED (confidence: 0.95%)
- **Ground Truth**: SHOULD DROP
- **Correct**: + Yes

**VLM Reasoning:**
> The images show the exact same scene with identical composition, subject, framing, and perspective. The only noticeable differences are in exposure and brightness, suggesting one might be an HDR version.

---

#### Comparison 35: `DSC06112.jpg` vs `DSC06117.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different scenes and compositions. The first image features a staircase and entrance area, while the second image shows a living room with a fireplace and shelving. The subjects, framing, and perspectives are distinct.

---

#### Comparison 36: `DSC06117.jpg` vs `DSC06122.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different scenes and compositions. The first image focuses on a staircase and shelving, while the second image includes a wider view of a living room with a Christmas tree and large windows. The perspectives and subjects are different.

---

#### Comparison 37: `DSC06122.jpg` vs `DSC06127.jpg`

- **VLM Decision**: kept (confidence: 0.95%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different compositions and perspectives. The first image captures a wide view of a living room with a Christmas tree and a large fireplace, while the second image focuses on a close-up of shelves and decor. The framing and subjects are different.

---

#### Comparison 38: `DSC06127.jpg` vs `DSC06127_duplicate.jpg`

- **VLM Decision**: DROPPED (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: x No

**VLM Reasoning:**
> The images show the exact same scene with identical composition, subject, framing, and perspective. There are no noticeable differences in the scene itself.

---

#### Comparison 39: `DSC06127_duplicate.jpg` vs `DSC06132.jpg`

- **VLM Decision**: DROPPED (confidence: 0.95%)
- **Ground Truth**: SHOULD DROP
- **Correct**: + Yes

**VLM Reasoning:**
> The images show the exact same scene with identical composition, subject, framing, and perspective. The only noticeable differences are in exposure and brightness, which suggests one might be an HDR version.

---

#### Comparison 40: `DSC06132.jpg` vs `DSC06137.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different scenes. The first image is a close-up of a shelf and cabinet, while the second image shows a wider view of a living room with a Christmas tree and other elements.

---

#### Comparison 41: `DSC06137.jpg` vs `DSC06142.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show the same room but from different perspectives and framing. The first image includes more of the room, showing the staircase and additional furniture, while the second image is a closer view of the fireplace and TV area. The composition and framing are not identical.

---

#### Comparison 42: `DSC06142.jpg` vs `DSC06147.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show the same room but from different perspectives and framing. The first image is a close-up of the fireplace and shelves, while the second image includes more of the room, such as the couch and windows.

---

#### Comparison 43: `DSC06147.jpg` vs `DSC06152.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show entirely different scenes. The first image depicts a living room with a Christmas tree and a fireplace, while the second image shows a bench with pillows and cabinetry. The subjects, framing, and perspectives are completely different.

---

#### Comparison 44: `DSC06152.jpg` vs `DSC06157_duplicate.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show entirely different scenes and subjects. The first image depicts a bench with pillows and cabinetry, while the second image shows a bathroom sink and mirror. The compositions, subjects, and settings are distinct.

---

#### Comparison 45: `DSC06157_duplicate.jpg` vs `DSC06162.jpg`

- **VLM Decision**: DROPPED (confidence: 0.95%)
- **Ground Truth**: SHOULD DROP
- **Correct**: + Yes

**VLM Reasoning:**
> The images show the exact same scene with identical composition, subject, framing, and perspective. The only noticeable differences are in exposure and brightness, suggesting one might be an HDR version.

---

#### Comparison 46: `DSC06162.jpg` vs `DSC06167.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show completely different scenes and subjects. The first image is of a bathroom sink area, while the second image is of a wooden bench with pillows. The compositions, subjects, and perspectives are entirely different.

---

#### Comparison 47: `DSC06167.jpg` vs `DSC06172.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different scenes and compositions. The first image depicts a seating area with pillows, while the second image shows a kitchen with cabinets and an island. The subjects, framing, and perspectives are entirely different.

---

#### Comparison 48: `DSC06172.jpg` vs `DSC06177.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show the same kitchen but from different angles and perspectives. The first image is more focused on the cabinetry and the second image includes more of the room and windows.

---

#### Comparison 49: `DSC06177.jpg` vs `DSC06182.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show the same kitchen but from different angles and perspectives. The first image is taken from a position that shows more of the windows and the view outside, while the second image focuses more on the cabinetry and island. The framing and perspective are not identical.

---

#### Comparison 50: `DSC06182.jpg` vs `DSC06189.jpg`

- **VLM Decision**: kept (confidence: 0.95%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show the same kitchen but from different angles and perspectives. The first image focuses on the island and the left side of the kitchen, while the second image shows a more central view with a focus on the oven and the right side. The framing and composition are different.

---

#### Comparison 51: `DSC06189.jpg` vs `DSC06194.jpg`

- **VLM Decision**: kept (confidence: 0.95%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different perspectives of the same kitchen. The first image focuses on the sink and oven area, while the second image highlights the stove and cabinetry. The framing and angles are different, indicating they are not duplicates.

---

#### Comparison 52: `DSC06194.jpg` vs `DSC06199.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different parts of the kitchen with different perspectives and framing. The first image focuses on the stove area, while the second image shows a wider view including the sink and windows.

---

#### Comparison 53: `DSC06199.jpg` vs `DSC06204_duplicate.jpg`

- **VLM Decision**: kept (confidence: 0.95%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different perspectives and parts of the kitchen. The first image focuses on the right side with a view outside, while the second image shows more of the left side with cabinetry and appliances.

---

#### Comparison 54: `DSC06204_duplicate.jpg` vs `DSC06209.jpg`

- **VLM Decision**: DROPPED (confidence: 0.95%)
- **Ground Truth**: SHOULD DROP
- **Correct**: + Yes

**VLM Reasoning:**
> The images show the exact same scene with identical composition, subject, framing, and perspective. The only noticeable differences are in exposure and brightness, suggesting one might be an HDR version.

---

#### Comparison 55: `DSC06209.jpg` vs `DSC06214.jpg`

- **VLM Decision**: kept (confidence: 0.95%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different parts of the kitchen with different perspectives and angles. The first image focuses on the kitchen island and cabinets, while the second image highlights the stove and adjacent cabinetry.

---

#### Comparison 56: `DSC06214.jpg` vs `DSC06219.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different scenes and compositions. The first image is of a kitchen with a stove and cabinets, while the second image is of a bar area with a sink and wine bottles. The subjects, framing, and perspectives are different.

---

#### Comparison 57: `DSC06219.jpg` vs `DSC06224.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show the same kitchen area but from different angles. The first image focuses on the sink and cabinets directly, while the second image includes more of the surrounding area, such as the hallway and additional cabinetry. The perspective and framing are different.

---

#### Comparison 58: `DSC06224.jpg` vs `DSC06231.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different scenes within a house. The first image focuses on a kitchen area with a sink and cabinets, while the second image shows a living area with a kitchen island and a Christmas tree. The perspectives, subjects, and compositions are different.

---

#### Comparison 59: `DSC06231.jpg` vs `DSC06236.jpg`

- **VLM Decision**: kept (confidence: 0.95%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different perspectives of the same room. The first image focuses on the kitchen area, while the second image highlights the living room area. The framing and angles are different, indicating they are not duplicates.

---

#### Comparison 60: `DSC06236.jpg` vs `DSC06241.jpg`

- **VLM Decision**: kept (confidence: 0.95%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show the same room but from different angles and perspectives. The second image includes a Christmas tree and a TV, which are not visible in the first image. The framing and composition are different.

---

#### Comparison 61: `DSC06241.jpg` vs `DSC06246.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different scenes: one is a living room with a Christmas tree, and the other is a kitchen. The subjects, framing, and perspectives are different.

---

#### Comparison 62: `DSC06246.jpg` vs `DSC06251.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different scenes and subjects. The first image is of a kitchen, while the second image is of a bedroom. The framing, perspective, and subjects are entirely different.

---

#### Comparison 63: `DSC06251.jpg` vs `DSC06256.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show the same room but from different angles and perspectives. The first image includes a wider view with the ceiling fan and more of the room, while the second image focuses more on the fireplace and windows. The framing and perspective are not identical.

---

#### Comparison 64: `DSC06256.jpg` vs `DSC06256_duplicate.jpg`

- **VLM Decision**: DROPPED (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: x No

**VLM Reasoning:**
> The images show the exact same scene with identical composition, subject, framing, and perspective. There are no visible differences in exposure, brightness, or color processing.

---

#### Comparison 65: `DSC06256_duplicate.jpg` vs `DSC06261.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: SHOULD DROP
- **Correct**: x No

**VLM Reasoning:**
> The images show the same room but from slightly different angles. The first image does not include the door on the left, while the second image does. This indicates a different perspective and framing.

---

#### Comparison 66: `DSC06261.jpg` vs `DSC06266.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different scenes and rooms. The first image is of a bedroom with a bed and fireplace, while the second image is of a bathroom with a shower and vanity. The subjects, framing, and perspectives are different.

---

#### Comparison 67: `DSC06266.jpg` vs `DSC06271.jpg`

- **VLM Decision**: kept (confidence: 0.95%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different perspectives and compositions of the same bathroom. The first image focuses on the vanity and mirror, while the second image focuses on the bathtub and window. The framing and angles are different.

---

#### Comparison 68: `DSC06271.jpg` vs `DSC06276.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show the same bathroom but from slightly different angles and perspectives. The framing and composition are not identical, as seen in the position of the bathtub and the visible elements in the shower area. These differences suggest they were not taken at the exact same moment or from the same position.

---

#### Comparison 69: `DSC06276.jpg` vs `DSC06281.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different scenes and compositions. The first image features a bathtub with a window view, while the second image shows a bathroom vanity with a view into a bedroom. The subjects, framing, and perspectives are different.

---

#### Comparison 70: `DSC06281.jpg` vs `DSC06286.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different scenes within what appears to be the same or similar location. The first image shows a bathroom vanity and a view into a bedroom, while the second image shows a shower and bathtub area. The compositions, subjects, and perspectives are different.

---

#### Comparison 71: `DSC06286.jpg` vs `DSC06291.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show entirely different scenes: one is a bathroom and the other is a kitchen. The subjects, framing, and perspectives are different.

---

#### Comparison 72: `DSC06291.jpg` vs `DSC06296.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show the same kitchen but from slightly different angles and perspectives. The first image includes a view of the sink and window, while the second image focuses more on the cabinetry and oven. These differences in framing and perspective indicate they are not duplicates.

---

#### Comparison 73: `DSC06296.jpg` vs `DSC06301.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show entirely different scenes and compositions. The first image is of a kitchen, while the second image is of a living room with a Christmas tree. The subjects, framing, and perspectives are not identical.

---

#### Comparison 74: `DSC06301.jpg` vs `DSC06306.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different perspectives and compositions of the same room. The first image focuses on the fireplace and Christmas tree, while the second image captures a wider view including the kitchen area. The framing and angles are different.

---

#### Comparison 75: `DSC06306.jpg` vs `DSC06311_duplicate.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show the same room but from different angles. The first image focuses more on the kitchen area, while the second image highlights the fireplace and TV. The perspective and framing are different.

---

#### Comparison 76: `DSC06311_duplicate.jpg` vs `DSC06316.jpg`

- **VLM Decision**: DROPPED (confidence: 0.95%)
- **Ground Truth**: SHOULD DROP
- **Correct**: + Yes

**VLM Reasoning:**
> The images show the exact same scene with identical composition, subject, framing, and perspective. The only noticeable differences are in exposure and brightness, which suggest one might be an HDR version.

---

#### Comparison 77: `DSC06316.jpg` vs `DSC06321.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different scenes: one is a living room with a Christmas tree, and the other is a kitchen. The subjects, framing, and perspectives are different.

---

#### Comparison 78: `DSC06321.jpg` vs `DSC06326.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show entirely different scenes: one is a kitchen and the other is a bathroom. The subjects, framing, and perspectives are different.

---

#### Comparison 79: `DSC06326.jpg` vs `DSC06331.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show completely different scenes. One is a bathroom with a sink and the other is a kitchen with a stove and island. The subjects, framing, and perspectives are entirely different.

---

#### Comparison 80: `DSC06331.jpg` vs `DSC06336.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show entirely different scenes. One is an interior kitchen, and the other is an exterior view of a house. The subjects, framing, and perspectives are not identical.

---

#### Comparison 81: `DSC06336.jpg` vs `DSC06341.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show the same house but from different angles and perspectives. The first image is taken from the side, while the second is taken from the front. This difference in perspective indicates they are not duplicates.

---

#### Comparison 82: `DSC06341.jpg` vs `DSC06346.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different perspectives and parts of the house. The first image is a wide shot of the entire house, while the second image is a close-up of the entrance area. The framing, perspective, and composition are different.

---

#### Comparison 83: `DSC06346.jpg` vs `DSC06351.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different perspectives of the same house. The first image is a close-up of the entrance, while the second image shows the entire house from a distance. The framing and composition are different.

---

#### Comparison 84: `DSC06351.jpg` vs `DSC06356_duplicate.jpg`

- **VLM Decision**: DROPPED (confidence: 0.95%)
- **Ground Truth**: should keep
- **Correct**: x No

**VLM Reasoning:**
> The images show the exact same scene with identical composition, subject, framing, and perspective. The only noticeable differences are in exposure and brightness, which suggest one might be an HDR version.

---

#### Comparison 85: `DSC06356_duplicate.jpg` vs `DSC06361.jpg`

- **VLM Decision**: kept (confidence: 0.95%)
- **Ground Truth**: SHOULD DROP
- **Correct**: x No

**VLM Reasoning:**
> The images show the same house but from different angles, indicating different perspectives and compositions. The first image is a frontal view, while the second image is taken from the side. This difference in perspective means they are not duplicates.

---

#### Comparison 86: `DSC06361.jpg` vs `DSC06366.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show entirely different scenes. One is of a house exterior, and the other is of an interior staircase. They do not share the same subject, framing, or perspective.

---

#### Comparison 87: `DSC06366.jpg` vs `DSC06371_duplicate.jpg`

- **VLM Decision**: kept (confidence: 0.95%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different perspectives and angles of a staircase. The first image is taken from above looking down, while the second image is taken from the side. The framing and composition are different, indicating they are not duplicates.

---

#### Comparison 88: `DSC06371_duplicate.jpg` vs `DSC06376.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: SHOULD DROP
- **Correct**: x No

**VLM Reasoning:**
> The images show the same staircase but from slightly different angles and perspectives. The framing and composition are not identical, indicating they were taken from different positions.

---

#### Comparison 89: `DSC06376.jpg` vs `DSC06381.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show the same staircase but from slightly different angles and perspectives. The first image is taken from a higher angle looking down, while the second image is more centered and directly above the stairs. This difference in perspective indicates they are not duplicates.

---

#### Comparison 90: `DSC06381.jpg` vs `DSC06391.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show entirely different scenes. One is of a staircase indoors, and the other is of a house exterior. They have different subjects, compositions, and settings.

---

#### Comparison 91: `DSC06391.jpg` vs `DSC06409.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show the same house but from different angles and perspectives. The first image is taken from the front, while the second image is from the side. This difference in perspective indicates they are not duplicates.

---

### test_5

#### Comparison 1: `95-chilton-dr--stoney-creek---lisa-baxter_001.jpg` vs `95-chilton-dr--stoney-creek---lisa-baxter_002.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show the same room but from different angles and perspectives. The first image includes a window and part of a couch, while the second image focuses more on the dining table and wall. The framing and composition differ significantly.

---

#### Comparison 2: `95-chilton-dr--stoney-creek---lisa-baxter_002.jpg` vs `95-chilton-dr--stoney-creek---lisa-baxter_003.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show the same room but from different angles and perspectives. The first image focuses on the dining table and wall, while the second image includes more of the room, showing the kitchen area. The framing and composition are different.

---

#### Comparison 3: `95-chilton-dr--stoney-creek---lisa-baxter_003.jpg` vs `95-chilton-dr--stoney-creek---lisa-baxter_004.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different scenes within a house. The first image is of a dining area, while the second image is of a living room. The subjects, framing, and perspectives are different.

---

#### Comparison 4: `95-chilton-dr--stoney-creek---lisa-baxter_004.jpg` vs `95-chilton-dr--stoney-creek---lisa-baxter_005.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different perspectives of the same room. The first image focuses on the kitchen and living area, while the second image focuses on the living room and windows. The framing and angles are different.

---

#### Comparison 5: `95-chilton-dr--stoney-creek---lisa-baxter_005.jpg` vs `95-chilton-dr--stoney-creek---lisa-baxter_006.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show the same room but from different angles and perspectives. The first image focuses more on the TV and the left side of the room, while the second image captures the dining area on the right. The framing and composition are different.

---

#### Comparison 6: `95-chilton-dr--stoney-creek---lisa-baxter_006.jpg` vs `95-chilton-dr--stoney-creek---lisa-baxter_007.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show the same room but from different angles and perspectives. The first image focuses on the living area, while the second image includes the kitchen area. The framing and composition are not identical.

---

#### Comparison 7: `95-chilton-dr--stoney-creek---lisa-baxter_007.jpg` vs `95-chilton-dr--stoney-creek---lisa-baxter_008_duplicate.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different parts of a house. The first image is of a living and dining area, while the second image is of a kitchen. The scenes, subjects, and perspectives are different.

---

#### Comparison 8: `95-chilton-dr--stoney-creek---lisa-baxter_008_duplicate.jpg` vs `95-chilton-dr--stoney-creek---lisa-baxter_009.jpg`

- **VLM Decision**: DROPPED (confidence: 0.95%)
- **Ground Truth**: SHOULD DROP
- **Correct**: + Yes

**VLM Reasoning:**
> The images show the exact same kitchen scene with identical composition, subject, framing, and perspective. The only noticeable differences are in lighting and exposure, which suggest one might be an HDR version.

---

#### Comparison 9: `95-chilton-dr--stoney-creek---lisa-baxter_009.jpg` vs `95-chilton-dr--stoney-creek---lisa-baxter_010.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show the same kitchen but from different angles and perspectives. The first image focuses more on the island and dining area, while the second image centers on the stove and sink area. The framing and composition differ significantly.

---

#### Comparison 10: `95-chilton-dr--stoney-creek---lisa-baxter_010.jpg` vs `95-chilton-dr--stoney-creek---lisa-baxter_011.jpg`

- **VLM Decision**: kept (confidence: 0.95%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different perspectives of the same kitchen. The first image captures a wider view including the refrigerator and more of the left side, while the second image focuses more on the sink and the window area. The framing and angles are different.

---

#### Comparison 11: `95-chilton-dr--stoney-creek---lisa-baxter_011.jpg` vs `95-chilton-dr--stoney-creek---lisa-baxter_012.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different perspectives of the same kitchen. The first image is a close-up of the kitchen area, while the second image is a wider shot that includes the kitchen and surrounding area. The framing and perspective are different.

---

#### Comparison 12: `95-chilton-dr--stoney-creek---lisa-baxter_012.jpg` vs `95-chilton-dr--stoney-creek---lisa-baxter_013.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show the same kitchen but from slightly different angles and perspectives. The first image is taken from a more central position, while the second is from a more leftward angle. Additionally, the lighting and window views differ, indicating they were taken at different times.

---

#### Comparison 13: `95-chilton-dr--stoney-creek---lisa-baxter_013.jpg` vs `95-chilton-dr--stoney-creek---lisa-baxter_014.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different scenes within a house. The first image is of a kitchen, while the second image is of a staircase and hallway. The subjects, framing, and perspectives are different.

---

#### Comparison 14: `95-chilton-dr--stoney-creek---lisa-baxter_014.jpg` vs `95-chilton-dr--stoney-creek---lisa-baxter_015.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show entirely different scenes and subjects. One is of a staircase and hallway, and the other is of a bedroom with a bed and wardrobe.

---

#### Comparison 15: `95-chilton-dr--stoney-creek---lisa-baxter_015.jpg` vs `95-chilton-dr--stoney-creek---lisa-baxter_016.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different perspectives of the same room. The first image focuses on the bed and wardrobe, while the second image shows the door, TV, and stairs. The framing and composition are different.

---

#### Comparison 16: `95-chilton-dr--stoney-creek---lisa-baxter_016.jpg` vs `95-chilton-dr--stoney-creek---lisa-baxter_017_duplicate.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different scenes: one is a bedroom and the other is a bathroom. They have different subjects, compositions, and perspectives.

---

#### Comparison 17: `95-chilton-dr--stoney-creek---lisa-baxter_017_duplicate.jpg` vs `95-chilton-dr--stoney-creek---lisa-baxter_018.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: SHOULD DROP
- **Correct**: x No

**VLM Reasoning:**
> The images show the same bathroom but from different angles. The first image focuses more on the shower area, while the second image centers on the sink and mirror. The perspective and framing are not identical.

---

#### Comparison 18: `95-chilton-dr--stoney-creek---lisa-baxter_018.jpg` vs `95-chilton-dr--stoney-creek---lisa-baxter_019_duplicate.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show entirely different scenes and subjects. One is a bathroom, and the other is an office or study room. The compositions, subjects, and perspectives are completely different.

---

#### Comparison 19: `95-chilton-dr--stoney-creek---lisa-baxter_019_duplicate.jpg` vs `95-chilton-dr--stoney-creek---lisa-baxter_020.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: SHOULD DROP
- **Correct**: x No

**VLM Reasoning:**
> The images show the same room but from different angles. The first image focuses more on the bookshelf, while the second image shows more of the desk and wall art. The framing and perspective are not identical.

---

#### Comparison 20: `95-chilton-dr--stoney-creek---lisa-baxter_020.jpg` vs `95-chilton-dr--stoney-creek---lisa-baxter_021.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different parts of the same room. The first image focuses on a desk and window, while the second image shows a door and bookshelf. The perspectives and compositions are different.

---

#### Comparison 21: `95-chilton-dr--stoney-creek---lisa-baxter_021.jpg` vs `95-chilton-dr--stoney-creek---lisa-baxter_022_duplicate.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show completely different scenes and compositions. The first image features a room with a bookshelf and doors, while the second image shows a living area with a couch, treadmill, and TV. The subjects, framing, and perspectives are entirely different.

---

#### Comparison 22: `95-chilton-dr--stoney-creek---lisa-baxter_022_duplicate.jpg` vs `95-chilton-dr--stoney-creek---lisa-baxter_023_duplicate.jpg`

- **VLM Decision**: DROPPED (confidence: 0.95%)
- **Ground Truth**: SHOULD DROP
- **Correct**: + Yes

**VLM Reasoning:**
> The images show the exact same scene with identical composition, subject, and perspective. The only noticeable differences are in brightness and color processing, suggesting one might be an HDR version.

---

#### Comparison 23: `95-chilton-dr--stoney-creek---lisa-baxter_023_duplicate.jpg` vs `95-chilton-dr--stoney-creek---lisa-baxter_024.jpg`

- **VLM Decision**: DROPPED (confidence: 0.95%)
- **Ground Truth**: SHOULD DROP
- **Correct**: + Yes

**VLM Reasoning:**
> The images show the exact same scene with identical composition, subject, framing, and perspective. The only noticeable differences are in exposure and brightness, suggesting one might be an HDR version.

---

#### Comparison 24: `95-chilton-dr--stoney-creek---lisa-baxter_024.jpg` vs `95-chilton-dr--stoney-creek---lisa-baxter_025.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different perspectives of the same room. The first image is taken from one end of the room, while the second image is taken from the opposite end. The subject, framing, and perspective are not identical.

---

#### Comparison 25: `95-chilton-dr--stoney-creek---lisa-baxter_025.jpg` vs `95-chilton-dr--stoney-creek---lisa-baxter_026.jpg`

- **VLM Decision**: DROPPED (confidence: 0.95%)
- **Ground Truth**: should keep
- **Correct**: x No

**VLM Reasoning:**
> The images show the exact same scene with identical composition, subject, framing, and perspective. The only noticeable differences are in the exposure and brightness, which suggests one might be an HDR version.

---

#### Comparison 26: `95-chilton-dr--stoney-creek---lisa-baxter_026.jpg` vs `95-chilton-dr--stoney-creek---lisa-baxter_027.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show entirely different scenes and subjects. The first image is of a living room or play area, while the second image is of a home gym. The composition, subject, and perspective are not identical.

---

#### Comparison 27: `95-chilton-dr--stoney-creek---lisa-baxter_027.jpg` vs `95-chilton-dr--stoney-creek---lisa-baxter_028.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show entirely different scenes. One is an indoor gym setup, and the other is an outdoor entrance. They have different subjects, settings, and compositions.

---

#### Comparison 28: `95-chilton-dr--stoney-creek---lisa-baxter_028.jpg` vs `95-chilton-dr--stoney-creek---lisa-baxter_029.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different perspectives and compositions of the same location. The first image focuses on the entrance area, while the second image shows a wider view including the driveway and additional elements like a car and decorations.

---

#### Comparison 29: `95-chilton-dr--stoney-creek---lisa-baxter_029.jpg` vs `95-chilton-dr--stoney-creek---lisa-baxter_030.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show the same house and driveway, but the camera angles and perspectives are different. The first image is taken from the left side, showing more of the driveway and car, while the second image is taken from the front, focusing on the house facade. These differences in framing and perspective indicate they are not duplicates.

---

#### Comparison 30: `95-chilton-dr--stoney-creek---lisa-baxter_030.jpg` vs `95-chilton-dr--stoney-creek---lisa-baxter_031_duplicate.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show the same house and driveway but from different angles. The perspective and framing are not identical, indicating they are not duplicates.

---

#### Comparison 31: `95-chilton-dr--stoney-creek---lisa-baxter_031_duplicate.jpg` vs `95-chilton-dr--stoney-creek---lisa-baxter_032.jpg`

- **VLM Decision**: DROPPED (confidence: 0.9%)
- **Ground Truth**: SHOULD DROP
- **Correct**: + Yes

**VLM Reasoning:**
> The images show the exact same scene with identical subjects, framing, and perspective. The only noticeable difference is the orientation (one is landscape, the other is portrait), which does not affect the scene composition. The differences in exposure and brightness suggest one might be an HDR version.

---

#### Comparison 32: `95-chilton-dr--stoney-creek---lisa-baxter_032.jpg` vs `95-chilton-dr--stoney-creek---lisa-baxter_033.jpg`

- **VLM Decision**: kept (confidence: 0.95%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show the same house but from different angles and perspectives. The first image is taken from the left side of the house, while the second image is taken from the front. The framing and composition are different, indicating they are not duplicates.

---

#### Comparison 33: `95-chilton-dr--stoney-creek---lisa-baxter_033.jpg` vs `95-chilton-dr--stoney-creek---lisa-baxter_034.jpg`

- **VLM Decision**: kept (confidence: 0.95%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different perspectives and parts of the house. The first image focuses on the front view with a car visible, while the second image shows a side view with more of the driveway and different parts of the house. The framing and angles are different.

---

#### Comparison 34: `95-chilton-dr--stoney-creek---lisa-baxter_034.jpg` vs `95-chilton-dr--stoney-creek---lisa-baxter_035.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different scenes. The first image is of a house with decorations, while the second image is of a backyard with a fence and a table. The subjects, framing, and perspectives are different.

---

#### Comparison 35: `95-chilton-dr--stoney-creek---lisa-baxter_035.jpg` vs `95-chilton-dr--stoney-creek---lisa-baxter_036.jpg`

- **VLM Decision**: kept (confidence: 0.95%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different compositions and perspectives. The first image focuses on a backyard with a shed and fences, while the second image includes a house and a different angle of the same backyard. The framing and subjects are not identical.

---

#### Comparison 36: `95-chilton-dr--stoney-creek---lisa-baxter_036.jpg` vs `95-chilton-dr--stoney-creek---lisa-baxter_037.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different scenes with distinct compositions and subjects. The first image features a house and a table, while the second image shows a yard with a shed. The perspectives and framing are different.

---

#### Comparison 37: `95-chilton-dr--stoney-creek---lisa-baxter_037.jpg` vs `95-chilton-dr--stoney-creek---lisa-baxter_038.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different scenes and subjects. The first image depicts a backyard with a wooden shed and a snow-covered ground, while the second image shows the side of a house with a different layout and objects. The perspectives and compositions are distinct.

---

#### Comparison 38: `95-chilton-dr--stoney-creek---lisa-baxter_038.jpg` vs `95-chilton-dr--stoney-creek---lisa-baxter_039.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different perspectives of the same house, indicating they were taken from different angles. The first image shows more of the side of the house and the fence on the left, while the second image focuses more on the back of the house and the table. The framing and composition are not identical.

---

#### Comparison 39: `95-chilton-dr--stoney-creek---lisa-baxter_039.jpg` vs `95-chilton-dr--stoney-creek---lisa-baxter_040_duplicate.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different scenes with distinct subjects, framing, and perspectives. The first image features a house and a table, while the second image shows a yard with a wooden structure and a fence.

---

#### Comparison 40: `95-chilton-dr--stoney-creek---lisa-baxter_040_duplicate.jpg` vs `95-chilton-dr--stoney-creek---lisa-baxter_041.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: SHOULD DROP
- **Correct**: x No

**VLM Reasoning:**
> The images show the same scene but with different perspectives and framing. The position of the wooden structure and the fence lines differ, indicating a change in camera angle.

---

#### Comparison 41: `95-chilton-dr--stoney-creek---lisa-baxter_041.jpg` vs `95-chilton-dr--stoney-creek---lisa-baxter_042.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different scenes with distinct compositions and perspectives. The first image features a wooden structure and a fence, while the second image shows houses and a different fence layout. The angles and subjects are not identical.

---

#### Comparison 42: `95-chilton-dr--stoney-creek---lisa-baxter_042.jpg` vs `95-chilton-dr--stoney-creek---lisa-baxter_043.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show the same scene but from different perspectives. The first image is taken from a closer position and slightly to the left, while the second image is taken from a farther distance and more centered. This results in different framing and perspective.

---

#### Comparison 43: `95-chilton-dr--stoney-creek---lisa-baxter_043.jpg` vs `95-chilton-dr--stoney-creek---lisa-baxter_044.jpg`

- **VLM Decision**: kept (confidence: 0.95%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different compositions and perspectives. The first image focuses on the houses and fence, while the second image includes a wooden structure and additional elements on the left side. The framing and angles are different.

---

#### Comparison 44: `95-chilton-dr--stoney-creek---lisa-baxter_044.jpg` vs `95-chilton-dr--stoney-creek---lisa-baxter_045.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different perspectives and compositions of the scene. The first image captures a wider view of the yard, while the second image focuses on the side of the wooden structure. The framing and angles are different.

---

#### Comparison 45: `95-chilton-dr--stoney-creek---lisa-baxter_045.jpg` vs `95-chilton-dr--stoney-creek---lisa-baxter_046.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different scenes and subjects. The first image features a small wooden structure, while the second image shows the back of a house. The framing, perspective, and subjects are entirely different.

---

#### Comparison 46: `95-chilton-dr--stoney-creek---lisa-baxter_046.jpg` vs `95-chilton-dr--stoney-creek---lisa-baxter_047_duplicate.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show entirely different scenes. One is an exterior view of a house with snow, and the other is an interior view of a bedroom. The subjects, framing, and perspectives are completely different.

---

#### Comparison 47: `95-chilton-dr--stoney-creek---lisa-baxter_047_duplicate.jpg` vs `95-chilton-dr--stoney-creek---lisa-baxter_048.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: SHOULD DROP
- **Correct**: x No

**VLM Reasoning:**
> The images show the same room but from different angles and perspectives. The first image is taken from the side of the bed, while the second image is taken from the foot of the bed. This difference in perspective indicates they are not duplicates.

---

#### Comparison 48: `95-chilton-dr--stoney-creek---lisa-baxter_048.jpg` vs `95-chilton-dr--stoney-creek---lisa-baxter_049.jpg`

- **VLM Decision**: kept (confidence: 0.95%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different perspectives of the same room. The first image focuses on the bed and window, while the second image focuses on the door and TV. The framing and composition are different.

---

#### Comparison 49: `95-chilton-dr--stoney-creek---lisa-baxter_049.jpg` vs `95-chilton-dr--stoney-creek---lisa-baxter_050.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different parts of the same room. The first image focuses on the closet and TV, while the second image focuses on the bed and lamps. The perspectives and compositions are different.

---

#### Comparison 50: `95-chilton-dr--stoney-creek---lisa-baxter_050.jpg` vs `95-chilton-dr--stoney-creek---lisa-baxter_051_duplicate.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show entirely different scenes and subjects. One is a bedroom, and the other is a bathroom. The composition, subject, and perspective are not identical.

---

#### Comparison 51: `95-chilton-dr--stoney-creek---lisa-baxter_051_duplicate.jpg` vs `95-chilton-dr--stoney-creek---lisa-baxter_052.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: SHOULD DROP
- **Correct**: x No

**VLM Reasoning:**
> The images show the same bathroom but from slightly different angles. The first image is more focused on the sink and mirror, while the second image includes more of the shower curtain and toilet. This indicates a different framing and perspective.

---

#### Comparison 52: `95-chilton-dr--stoney-creek---lisa-baxter_052.jpg` vs `95-chilton-dr--stoney-creek---lisa-baxter_053.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show completely different scenes. One is a bathroom, and the other is a bedroom. They have different subjects, compositions, and settings.

---

#### Comparison 53: `95-chilton-dr--stoney-creek---lisa-baxter_053.jpg` vs `95-chilton-dr--stoney-creek---lisa-baxter_054.jpg`

- **VLM Decision**: kept (confidence: 0.9%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show the same room but from different angles. The first image focuses on the bed and window, while the second image includes the door and closet. The perspective and framing are different.

---

#### Comparison 54: `95-chilton-dr--stoney-creek---lisa-baxter_054.jpg` vs `95-chilton-dr--stoney-creek---lisa-baxter_055.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different perspectives and parts of the room. The first image focuses on the bed and closet, while the second image shows a different angle with a mirror and hallway. The framing and composition are not identical.

---

#### Comparison 55: `95-chilton-dr--stoney-creek---lisa-baxter_055.jpg` vs `95-chilton-dr--stoney-creek---lisa-baxter_056.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different scenes and perspectives. The first image is of a bedroom with a mirror and a bed, while the second image shows a hallway and a view into a kitchen area. The subjects, framing, and perspectives are not identical.

---

#### Comparison 56: `95-chilton-dr--stoney-creek---lisa-baxter_056.jpg` vs `95-chilton-dr--stoney-creek---lisa-baxter_057.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different scenes and compositions. The first image is of a hallway and bedroom, while the second image is of a dining and living area. The subjects, framing, and perspectives are entirely different.

---

#### Comparison 57: `95-chilton-dr--stoney-creek---lisa-baxter_057.jpg` vs `95-chilton-dr--stoney-creek---lisa-baxter_058.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show entirely different scenes. The first image is of a living/dining area, while the second image is of an entryway with a door. The subjects, framing, and perspectives are different.

---

#### Comparison 58: `95-chilton-dr--stoney-creek---lisa-baxter_058.jpg` vs `95-chilton-dr--stoney-creek---lisa-baxter_059.jpg`

- **VLM Decision**: kept (confidence: 1.0%)
- **Ground Truth**: should keep
- **Correct**: + Yes

**VLM Reasoning:**
> The images show different scenes. The first image is of a door and entryway, while the second image is of a kitchen and living area. The subjects, framing, and perspectives are entirely different.

---

## Cost Analysis

- **Total Comparisons**: 340
- **Successful API Calls**: 339
- **Errors**: 1
- **Cost per Comparison**: $0.025 (estimate)
- **Total Cost**: $8.48

### Per-Test Costs

| Test | Comparisons | Successful | Errors | Cost |
|------|-------------|------------|--------|------|
| test_1 | 32 | 32 | 0 | $0.80 |
| test_2 | 106 | 105 | 1 | $2.62 |
| test_3 | 53 | 53 | 0 | $1.33 |
| test_4 | 91 | 91 | 0 | $2.27 |
| test_5 | 58 | 58 | 0 | $1.45 |

