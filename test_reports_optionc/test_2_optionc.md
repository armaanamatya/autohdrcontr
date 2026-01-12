# test_2 - Option C (SIFT + pHash)

**Date:** 2026-01-09 05:25:34

## Configuration (SIFT-Focused Approach)

| Parameter | Value | Note |
|-----------|-------|------|
| USE_CLIP | True | |
| WEIGHT_SIFT | 0.35 | 🔥 **PRIMARY** (was 0.15) |
| WEIGHT_MTB | 0.15 | Reduced (was 0.4) |
| WEIGHT_CLIP | 0.3 | Reduced (was 0.2) - not angle-aware |
| WEIGHT_PDQ | 0.15 | Reduced |
| WEIGHT_SSIM | 0.05 | Reduced |
| COMPOSITE_DUP_THRESHOLD | 0.52 | Stricter (was 0.55) |
| SIFT_HIGH_GATE | 500 | Auto-drop if exceeded |
| SIFT_LOW_GATE | 80 | Auto-keep if below (unless extreme) |
| MTB_HARD_FLOOR | 45.0 | |
| PDQ_HD_CEIL | 125 | |

## SIFT-Based Decision Logic (ADJUSTED for slight angle variations)

```
SIFT > 300:        Same/similar angle → DROP FIRST (keep refined shot)
SIFT 80-300:       Ambiguous → Use composite score (threshold 0.48) → DROP FIRST if dup
SIFT < 80:         Clearly different angle → KEEP (unless composite > 0.70)

CLIP weight = 0.30 (PRIMARY): Catches same room/scene with angle variations
Composite threshold = 0.48: More aggressive detection of slight variations

NOTE: When duplicates detected, FIRST/EARLIER image is dropped (photographer refines shot)
```

## Results

| Image A | Image B | MTB % | Edge % | SSIM % | CLIP % | PDQ HD | SIFT | SCORE | Decision | Reason |
|---------|---------|-------|--------|--------|--------|--------|------|-------|----------|--------|
| 0004 | 0009 | 52.0 | 12.6 | 4.0 | 85.1 | 110 | 154 | 0.42 | KEEP (SIFT ambiguous but score 0.42 ≤ 0.65) | |
| 0009 | 0014 | 52.2 | 11.4 | 5.6 | 79.0 | 128 | 116 | 0.37 | KEEP (SIFT ≤ 150 (different angle)) | |
| 0014 | 0019 | 50.0 | 12.4 | 3.1 | 92.2 | 128 | 348 | 0.51 | KEEP (SIFT med-high but score 0.51 ≤ 0.60) | |
| 0019 | 0024 | 50.1 | 11.5 | 2.6 | 77.4 | 136 | 319 | 0.45 | KEEP (SIFT med-high but score 0.45 ≤ 0.60) | |
| 0024 | 0029 | 52.1 | 9.6 | 3.9 | 82.8 | 130 | 166 | 0.40 | KEEP (PDQ >= 125) | |
| 0029 | 0034 | 50.3 | 9.3 | 4.4 | 90.8 | 118 | 294 | 0.49 | KEEP (SIFT ambiguous but score 0.49 ≤ 0.65) | |
| 0034 | 0039 | 51.8 | 9.2 | 3.6 | 72.0 | 132 | 218 | 0.39 | KEEP (PDQ >= 125) | |
| 0039 | 0044 | 50.8 | 10.2 | 1.9 | 82.2 | 134 | 310 | 0.46 | KEEP (SIFT med-high but score 0.46 ≤ 0.60) | |
| 0044 | 0049 | 47.9 | 9.6 | 1.3 | 93.8 | 150 | 301 | 0.49 | KEEP (SIFT med-high but score 0.49 ≤ 0.60) | |
| 0049 | 0054 | 45.5 | 6.0 | 3.7 | 61.5 | 124 | 417 | 0.44 | KEEP (SIFT med-high but score 0.44 ≤ 0.60) | |
| 0054 | 0059 | 54.7 | 13.4 | 15.9 | 96.4 | 118 | 1895 | 0.74 | DROP (SIFT VERY HIGH (1895) + pHash=0.630 (likely-dup) + pHash=0.630 (likely-dup)) | |
| 0059 | 0064 | 53.7 | 13.8 | 5.2 | 92.8 | 114 | 148 | 0.44 | KEEP (SIFT ≤ 150 (different angle)) | |
| 0064 | 0069 | 50.9 | 15.4 | 3.9 | 90.8 | 126 | 78 | 0.38 | KEEP (SIFT ≤ 150 (different angle)) | |
| 0069 | 0074_duplicate | 47.5 | 11.5 | 10.2 | 86.0 | 126 | 73 | 0.37 | KEEP (SIFT ≤ 150 (different angle)) | |
| 0074_duplicate | 0079 | 56.4 | 7.9 | 17.7 | 96.9 | 126 | 383 | 0.55 | KEEP (SIFT med-high but score 0.55 ≤ 0.60) | |
| 0079 | 0084 | 58.6 | 4.8 | 16.7 | 95.4 | 124 | 68 | 0.41 | KEEP (SIFT ≤ 150 (different angle)) | |
| 0084 | 0089 | 60.0 | 4.9 | 12.2 | 95.3 | 128 | 49 | 0.40 | KEEP (SIFT ≤ 150 (different angle)) | |
| 0089 | 0094 | 60.3 | 7.3 | 15.0 | 93.2 | 126 | 113 | 0.43 | KEEP (SIFT ≤ 150 (different angle)) | |
| 0094 | 0099_duplicate | 58.7 | 8.7 | 12.0 | 94.9 | 120 | 97 | 0.43 | KEEP (SIFT ≤ 150 (different angle)) | |
| 0099_duplicate | 0104_duplicate | 50.7 | 9.6 | 15.2 | 95.2 | 120 | 848 | 0.73 | DROP (SIFT VERY HIGH (848) + pHash=0.630 (likely-dup) + pHash=0.630 (likely-dup)) | |
| 0104_duplicate | 0109 | 51.6 | 8.4 | 15.8 | 93.4 | 110 | 646 | 0.67 | DROP (SIFT HIGH (646) + composite 0.67 + pHash=0.620 (likely-dup) + pHash=0.620 (likely-dup)) | |
| 0109 | 0114 | 49.1 | 8.9 | 3.4 | 95.6 | 124 | 263 | 0.48 | KEEP (SIFT ambiguous but score 0.48 ≤ 0.65) | |
| 0114 | 0119 | 50.4 | 9.5 | 4.9 | 92.0 | 112 | 222 | 0.47 | KEEP (SIFT ambiguous but score 0.47 ≤ 0.65) | |
| 0119 | 0124 | 54.3 | 10.2 | 8.2 | 92.1 | 120 | 171 | 0.44 | KEEP (SIFT ambiguous but score 0.44 ≤ 0.65) | |
| 0124 | 0129 | 56.1 | 7.2 | 9.7 | 86.6 | 126 | 68 | 0.38 | KEEP (SIFT ≤ 150 (different angle)) | |
| 0129 | 0134 | 53.0 | 8.6 | 9.6 | 86.0 | 140 | 73 | 0.37 | KEEP (SIFT ≤ 150 (different angle)) | |
| 0134 | 0139 | 61.0 | 7.7 | 16.2 | 95.7 | 132 | 97 | 0.43 | KEEP (SIFT ≤ 150 (different angle)) | |
| 0139 | 0144 | 66.9 | 7.4 | 20.4 | 96.9 | 110 | 55 | 0.44 | KEEP (SIFT ≤ 150 (different angle)) | |
| 0144 | 0149 | 66.2 | 7.7 | 20.3 | 97.4 | 128 | 144 | 0.46 | KEEP (SIFT ≤ 150 (different angle)) | |
| 0149 | 0154 | 63.5 | 7.7 | 19.9 | 96.9 | 126 | 60 | 0.42 | KEEP (SIFT ≤ 150 (different angle)) | |
| 0154 | 0159 | 58.6 | 6.5 | 17.6 | 97.5 | 122 | 90 | 0.43 | KEEP (SIFT ≤ 150 (different angle)) | |
| 0159 | 0164 | 50.5 | 8.8 | 8.1 | 90.6 | 118 | 125 | 0.41 | KEEP (SIFT ≤ 150 (different angle)) | |
| 0164 | 0169 | 48.7 | 8.8 | 6.9 | 92.8 | 130 | 59 | 0.38 | KEEP (SIFT ≤ 150 (different angle)) | |
| 0169 | 0174 | 60.5 | 10.6 | 14.4 | 95.7 | 132 | 99 | 0.43 | KEEP (SIFT ≤ 150 (different angle)) | |
| 0174 | 0179 | 59.9 | 10.0 | 13.9 | 96.9 | 128 | 68 | 0.42 | KEEP (SIFT ≤ 150 (different angle)) | |
| 0179 | 0184 | 55.3 | 8.8 | 11.5 | 92.8 | 138 | 53 | 0.39 | KEEP (SIFT ≤ 150 (different angle)) | |
| 0184 | 0189 | 56.5 | 9.4 | 13.2 | 96.3 | 142 | 174 | 0.46 | KEEP (PDQ >= 125) | |
| 0189 | 0194 | 50.7 | 8.5 | 9.0 | 95.1 | 150 | 193 | 0.45 | KEEP (PDQ >= 125) | |
| 0194 | 0199 | 58.6 | 6.9 | 11.4 | 91.1 | 126 | 61 | 0.39 | KEEP (SIFT ≤ 150 (different angle)) | |
| 0199 | 0204 | 57.1 | 7.9 | 11.6 | 95.9 | 132 | 164 | 0.45 | KEEP (PDQ >= 125) | |
| 0204 | 0209 | 55.3 | 8.0 | 11.9 | 96.7 | 120 | 56 | 0.41 | KEEP (SIFT ≤ 150 (different angle)) | |
| 0209 | 0214 | 54.1 | 8.8 | 13.9 | 68.3 | 116 | 66 | 0.33 | KEEP (SIFT ≤ 150 (different angle)) | |
| 0214 | 0219 | 55.5 | 2.9 | 19.8 | 73.1 | 118 | 49 | 0.34 | KEEP (SIFT ≤ 150 (different angle)) | |
| 0219 | 0224_duplicate | 48.9 | 2.9 | 15.4 | 73.4 | 132 | 26 | 0.31 | KEEP (SIFT ≤ 150 (different angle)) | |
| 0224_duplicate | 0229 | 52.1 | 5.2 | 17.3 | 91.9 | 120 | 253 | 0.48 | KEEP (SIFT ambiguous but score 0.48 ≤ 0.65) | |
| 0229 | 0234 | 52.6 | 6.1 | 14.8 | 96.8 | 138 | 85 | 0.41 | KEEP (SIFT ≤ 150 (different angle)) | |
| 0234 | 0239 | 49.1 | 4.8 | 12.3 | 93.9 | 134 | 82 | 0.40 | KEEP (SIFT ≤ 150 (different angle)) | |
| 0239 | 0244 | 55.7 | 5.3 | 11.0 | 88.6 | 130 | 44 | 0.37 | KEEP (SIFT ≤ 150 (different angle)) | |
| 0244 | 0249 | 55.7 | 7.5 | 8.8 | 94.4 | 120 | 271 | 0.50 | KEEP (SIFT ambiguous but score 0.50 ≤ 0.65) | |
| 0249 | 0254 | 53.3 | 8.6 | 10.4 | 84.9 | 130 | 69 | 0.37 | KEEP (SIFT ≤ 150 (different angle)) | |
| 0254 | 0259 | 49.6 | 7.0 | 11.6 | 93.4 | 132 | 208 | 0.45 | KEEP (PDQ >= 125) | |
| 0259 | 0264 | 52.6 | 4.2 | 9.2 | 89.6 | 114 | 71 | 0.40 | KEEP (SIFT ≤ 150 (different angle)) | |
| 0264 | 0269 | 50.5 | 8.7 | 5.9 | 84.6 | 114 | 67 | 0.37 | KEEP (SIFT ≤ 150 (different angle)) | |
| 0269 | 0274 | 48.3 | 9.2 | 5.0 | 87.2 | 124 | 221 | 0.43 | KEEP (SIFT ambiguous but score 0.43 ≤ 0.65) | |
| 0274 | 0279 | 51.0 | 4.2 | 6.7 | 84.2 | 120 | 70 | 0.37 | KEEP (SIFT ≤ 150 (different angle)) | |
| 0279 | 0284 | 52.3 | 3.4 | 9.5 | 74.9 | 134 | 40 | 0.33 | KEEP (SIFT ≤ 150 (different angle)) | |
| 0284 | 0289 | 51.7 | 6.3 | 10.4 | 78.2 | 128 | 54 | 0.34 | KEEP (SIFT ≤ 150 (different angle)) | |
| 0289 | 0293 | 64.1 | 6.4 | 17.7 | 91.9 | 122 | 99 | 0.43 | KEEP (SIFT ≤ 150 (different angle)) | |
| 0293 | 0299 | 65.4 | 8.2 | 19.9 | 89.7 | 136 | 62 | 0.40 | KEEP (SIFT ≤ 150 (different angle)) | |
| 0299 | 0304 | 62.3 | 7.0 | 15.2 | 96.3 | 136 | 221 | 0.49 | KEEP (PDQ >= 125) | |
| 0304 | 0309 | 62.1 | 6.3 | 16.2 | 87.9 | 126 | 55 | 0.39 | KEEP (SIFT ≤ 150 (different angle)) | |
| 0309 | 0314 | 60.3 | 5.8 | 17.7 | 96.1 | 140 | 410 | 0.57 | KEEP (SIFT med-high but score 0.57 ≤ 0.60) | |
| 0314 | 0319 | 61.6 | 8.7 | 18.8 | 96.2 | 120 | 100 | 0.44 | KEEP (SIFT ≤ 150 (different angle)) | |
| 0319 | 0324 | 50.5 | 9.9 | 7.7 | 85.5 | 126 | 31 | 0.35 | KEEP (SIFT ≤ 150 (different angle)) | |
| 0324 | 0329 | 49.6 | 10.7 | 6.1 | 91.0 | 128 | 63 | 0.38 | KEEP (SIFT ≤ 150 (different angle)) | |
| 0329 | 0334 | 60.7 | 5.7 | 16.0 | 97.1 | 122 | 105 | 0.44 | KEEP (SIFT ≤ 150 (different angle)) | |
| 0334 | 0339 | 64.3 | 8.9 | 24.0 | 95.2 | 122 | 58 | 0.42 | KEEP (SIFT ≤ 150 (different angle)) | |
| 0339 | 0344 | 57.4 | 10.5 | 22.1 | 88.8 | 128 | 41 | 0.38 | KEEP (SIFT ≤ 150 (different angle)) | |
| 0344 | 0349 | 56.2 | 8.4 | 15.1 | 95.1 | 132 | 137 | 0.44 | KEEP (SIFT ≤ 150 (different angle)) | |
| 0349 | 0354 | 62.1 | 11.2 | 19.1 | 88.5 | 142 | 90 | 0.41 | KEEP (SIFT ≤ 150 (different angle)) | |
| 0354 | 0359 | 63.6 | 6.3 | 16.5 | 91.1 | 124 | 53 | 0.40 | KEEP (SIFT ≤ 150 (different angle)) | |
| 0359 | 0364 | 58.6 | 7.7 | 15.5 | 87.2 | 116 | 65 | 0.40 | KEEP (SIFT ≤ 150 (different angle)) | |
| 0364 | 0369 | 42.6 | 3.7 | 15.6 | 87.0 | 126 | 40 | 0.35 | KEEP (SIFT ≤ 150 (different angle)) | |
| 0369 | 0374 | 59.1 | 5.8 | 13.2 | 96.4 | 134 | 30 | 0.40 | KEEP (SIFT ≤ 150 (different angle)) | |
| 0374 | 0379 | 50.5 | 5.0 | 11.6 | 79.1 | 122 | 32 | 0.34 | KEEP (SIFT ≤ 150 (different angle)) | |
| 0379 | 0384 | 55.4 | 5.1 | 19.5 | 80.3 | 122 | 88 | 0.38 | KEEP (SIFT ≤ 150 (different angle)) | |
| 0384 | 0389 | 58.3 | 5.4 | 31.6 | 92.3 | 116 | 39 | 0.41 | KEEP (SIFT ≤ 150 (different angle)) | |
| 0389 | 0394 | 57.8 | 6.8 | 22.4 | 84.2 | 150 | 36 | 0.37 | KEEP (SIFT ≤ 150 (different angle)) | |
| 0394 | 0399 | 64.8 | 6.1 | 24.8 | 94.2 | 130 | 383 | 0.56 | KEEP (SIFT med-high but score 0.56 ≤ 0.60) | |
| 0399 | 0404 | 55.1 | 8.3 | 11.1 | 87.4 | 126 | 63 | 0.38 | KEEP (SIFT ≤ 150 (different angle)) | |
| 0404 | 0409 | 52.1 | 8.2 | 5.4 | 92.4 | 124 | 262 | 0.47 | KEEP (SIFT ambiguous but score 0.47 ≤ 0.65) | |
| 0409 | 0414 | 59.0 | 9.4 | 13.2 | 88.0 | 124 | 61 | 0.39 | KEEP (SIFT ≤ 150 (different angle)) | |
| 0414 | 0419 | 60.0 | 6.2 | 21.1 | 83.8 | 130 | 132 | 0.41 | KEEP (SIFT ≤ 150 (different angle)) | |
| 0419 | 0424 | 63.5 | 5.0 | 29.7 | 93.6 | 142 | 60 | 0.42 | KEEP (SIFT ≤ 150 (different angle)) | |
| 0424 | 0429 | 63.7 | 7.0 | 29.0 | 91.2 | 136 | 96 | 0.43 | KEEP (SIFT ≤ 150 (different angle)) | |
| 0429 | 0434 | 52.8 | 6.5 | 26.9 | 87.8 | 122 | 93 | 0.40 | KEEP (SIFT ≤ 150 (different angle)) | |
| 0434 | 0439 | 48.8 | 1.0 | 33.9 | 95.3 | 130 | 14 | 0.38 | KEEP (SIFT ≤ 150 (different angle)) | |
| 0439 | 0444 | 43.5 | 3.8 | 21.3 | 85.6 | 136 | 22 | 0.34 | KEEP (SIFT ≤ 150 (different angle)) | |
| 0444 | 0449 | 49.1 | 3.6 | 14.6 | 88.6 | 128 | 29 | 0.36 | KEEP (SIFT ≤ 150 (different angle)) | |
| 0449 | 0454 | 55.1 | 1.7 | 25.5 | 79.9 | 120 | 26 | 0.35 | KEEP (SIFT ≤ 150 (different angle)) | |
| 0454 | 0459 | 61.5 | 0.9 | 34.5 | 94.3 | 118 | 47 | 0.42 | KEEP (SIFT ≤ 150 (different angle)) | |
| 0459 | 0464 | 61.3 | 2.2 | 22.0 | 90.6 | 134 | 39 | 0.39 | KEEP (SIFT ≤ 150 (different angle)) | |
| 0464 | 0469 | 58.3 | 5.5 | 24.3 | 97.2 | 134 | 83 | 0.43 | KEEP (SIFT ≤ 150 (different angle)) | |
| 0469 | 0474 | 51.8 | 8.7 | 8.8 | 80.7 | 122 | 22 | 0.34 | KEEP (SIFT ≤ 150 (different angle)) | |
| 0474 | 0479 | 50.6 | 7.5 | 7.5 | 78.1 | 138 | 75 | 0.35 | KEEP (SIFT ≤ 150 (different angle)) | |
| 0479 | 0484 | 67.1 | 1.3 | 31.2 | 89.6 | 116 | 39 | 0.41 | KEEP (SIFT ≤ 150 (different angle)) | |
| 0484 | 0489 | 66.5 | 7.6 | 21.8 | 73.3 | 128 | 20 | 0.34 | KEEP (SIFT ≤ 150 (different angle)) | |
| 0489 | 0494 | 53.0 | 13.0 | 3.6 | 59.6 | 132 | 54 | 0.28 | KEEP (SIFT ≤ 150 (different angle)) | |
| 0494 | 0499 | 54.5 | 14.6 | 3.7 | 93.2 | 118 | 139 | 0.43 | KEEP (SIFT ≤ 150 (different angle)) | |
| 0499 | 0504 | 49.7 | 13.8 | 2.5 | 80.9 | 128 | 583 | 0.57 | KEEP (pHash weak (0.536) - rejecting SIFT candidate (likely false positive)) | |
| 0504 | 0509 | 52.7 | 11.7 | 7.8 | 90.5 | 132 | 116 | 0.41 | KEEP (SIFT ≤ 150 (different angle)) | |
| 0509 | 0514 | 60.5 | 14.6 | 14.2 | 90.9 | 108 | 130 | 0.45 | KEEP (SIFT ≤ 150 (different angle)) | |
| 0514 | 0519 | 61.5 | 13.7 | 16.9 | 92.3 | 112 | 159 | 0.46 | KEEP (SIFT ambiguous but score 0.46 ≤ 0.65) | |
| 0519 | 0524 | 52.2 | 17.3 | 4.4 | 82.5 | 124 | 93 | 0.37 | KEEP (SIFT ≤ 150 (different angle)) | |
| 0524 | 0529 | 51.7 | 17.9 | 4.0 | 88.6 | 122 | 41 | 0.37 | KEEP (SIFT ≤ 150 (different angle)) | |
| 0529 | 0534 | 50.2 | 14.0 | 4.7 | 77.7 | 128 | 48 | 0.33 | KEEP (SIFT ≤ 150 (different angle)) | |

## Summary

- **Input:** 107 groups
- **Output:** 104 groups
- **Duplicates removed:** 3

## Terminal Output

```
2026-01-09 05:22:08,780 [INFO] [STEP] Pre-computing metrics for 107 middles…
2026-01-09 05:22:19,005 [INFO] [STEP] SIFT-focused dedup (full_scan=False)
2026-01-09 05:22:28,782 [INFO]   • 0004 ↔ 0009 : MTB=52.0  Edge=12.6  SSIM=4.0  CLIP=85.1  PDQ=110  🔥SIFT=154  SCORE=0.42 [REGULAR]
2026-01-09 05:22:28,784 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0004.jpg
2026-01-09 05:22:28,784 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0009.jpg
2026-01-09 05:22:28,784 [INFO]        → TIER 4: SIFT AMBIGUOUS (154 in 150-300) - checking very strong composite
2026-01-09 05:22:28,784 [INFO]        → Composite score 0.42 ≤ 0.65, KEEP
2026-01-09 05:22:28,947 [INFO]        -> pHash check (SIFT said keep): avg=0.667
2026-01-09 05:22:29,107 [INFO]        -> pHash check (SIFT said keep): avg=0.667
2026-01-09 05:22:42,887 [INFO]   • 0009 ↔ 0014 : MTB=52.2  Edge=11.4  SSIM=5.6  CLIP=79.0  PDQ=128  🔥SIFT=116  SCORE=0.37 [REGULAR]
2026-01-09 05:22:42,888 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0009.jpg
2026-01-09 05:22:42,888 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0014.jpg
2026-01-09 05:22:42,888 [INFO]        → TIER 5: SIFT LOW (116 ≤ 150) - different angle, likely keep
2026-01-09 05:22:43,057 [INFO]        -> pHash check (SIFT said keep): avg=0.500
2026-01-09 05:22:43,226 [INFO]        -> pHash check (SIFT said keep): avg=0.500
2026-01-09 05:22:57,458 [INFO]   • 0014 ↔ 0019 : MTB=50.0  Edge=12.4  SSIM=3.1  CLIP=92.2  PDQ=128  🔥SIFT=348  SCORE=0.51 [REGULAR]
2026-01-09 05:22:57,458 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0014.jpg
2026-01-09 05:22:57,458 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0019.jpg
2026-01-09 05:22:57,458 [INFO]        → TIER 3: SIFT MED-HIGH (348 in 300-500) - checking strong composite
2026-01-09 05:22:57,459 [INFO]        → Composite score 0.51 ≤ 0.60, KEEP
2026-01-09 05:22:57,618 [INFO]        -> pHash check (SIFT said keep): avg=0.495
2026-01-09 05:22:57,778 [INFO]        -> pHash check (SIFT said keep): avg=0.495
2026-01-09 05:23:11,751 [INFO]   • 0019 ↔ 0024 : MTB=50.1  Edge=11.5  SSIM=2.6  CLIP=77.4  PDQ=136  🔥SIFT=319  SCORE=0.45 [REGULAR]
2026-01-09 05:23:11,752 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0019.jpg
2026-01-09 05:23:11,752 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0024.jpg
2026-01-09 05:23:11,752 [INFO]        → TIER 3: SIFT MED-HIGH (319 in 300-500) - checking strong composite
2026-01-09 05:23:11,752 [INFO]        → Composite score 0.45 ≤ 0.60, KEEP
2026-01-09 05:23:11,918 [INFO]        -> pHash check (SIFT said keep): avg=0.589
2026-01-09 05:23:12,078 [INFO]        -> pHash check (SIFT said keep): avg=0.589
2026-01-09 05:23:23,145 [INFO]   • 0024 ↔ 0029 : MTB=52.1  Edge=9.6  SSIM=3.9  CLIP=82.8  PDQ=130  🔥SIFT=166  SCORE=0.40 [REGULAR]
2026-01-09 05:23:23,145 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0024.jpg
2026-01-09 05:23:23,145 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0029.jpg
2026-01-09 05:23:23,145 [INFO]        → TIER 4: SIFT AMBIGUOUS (166 in 150-300) - checking very strong composite
2026-01-09 05:23:23,309 [INFO]        -> pHash check (SIFT said keep): avg=0.510
2026-01-09 05:23:23,459 [INFO]        -> pHash check (SIFT said keep): avg=0.510
2026-01-09 05:23:31,400 [INFO]   • 0029 ↔ 0034 : MTB=50.3  Edge=9.3  SSIM=4.4  CLIP=90.8  PDQ=118  🔥SIFT=294  SCORE=0.49 [REGULAR]
2026-01-09 05:23:31,400 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0029.jpg
2026-01-09 05:23:31,400 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0034.jpg
2026-01-09 05:23:31,400 [INFO]        → TIER 4: SIFT AMBIGUOUS (294 in 150-300) - checking very strong composite
2026-01-09 05:23:31,400 [INFO]        → Composite score 0.49 ≤ 0.65, KEEP
2026-01-09 05:23:31,553 [INFO]        -> pHash check (SIFT said keep): avg=0.443
2026-01-09 05:23:31,712 [INFO]        -> pHash check (SIFT said keep): avg=0.443
2026-01-09 05:23:40,030 [INFO]   • 0034 ↔ 0039 : MTB=51.8  Edge=9.2  SSIM=3.6  CLIP=72.0  PDQ=132  🔥SIFT=218  SCORE=0.39 [REGULAR]
2026-01-09 05:23:40,030 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0034.jpg
2026-01-09 05:23:40,030 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0039.jpg
2026-01-09 05:23:40,031 [INFO]        → TIER 4: SIFT AMBIGUOUS (218 in 150-300) - checking very strong composite
2026-01-09 05:23:40,200 [INFO]        -> pHash check (SIFT said keep): avg=0.490
2026-01-09 05:23:40,362 [INFO]        -> pHash check (SIFT said keep): avg=0.490
2026-01-09 05:23:48,910 [INFO]   • 0039 ↔ 0044 : MTB=50.8  Edge=10.2  SSIM=1.9  CLIP=82.2  PDQ=134  🔥SIFT=310  SCORE=0.46 [REGULAR]
2026-01-09 05:23:48,910 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0039.jpg
2026-01-09 05:23:48,910 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0044.jpg
2026-01-09 05:23:48,910 [INFO]        → TIER 3: SIFT MED-HIGH (310 in 300-500) - checking strong composite
2026-01-09 05:23:48,910 [INFO]        → Composite score 0.46 ≤ 0.60, KEEP
2026-01-09 05:23:49,047 [INFO]        -> pHash check (SIFT said keep): avg=0.495
2026-01-09 05:23:49,192 [INFO]        -> pHash check (SIFT said keep): avg=0.495
2026-01-09 05:23:58,422 [INFO]   • 0044 ↔ 0049 : MTB=47.9  Edge=9.6  SSIM=1.3  CLIP=93.8  PDQ=150  🔥SIFT=301  SCORE=0.49 [REGULAR]
2026-01-09 05:23:58,422 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0044.jpg
2026-01-09 05:23:58,422 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0049.jpg
2026-01-09 05:23:58,422 [INFO]        → TIER 3: SIFT MED-HIGH (301 in 300-500) - checking strong composite
2026-01-09 05:23:58,422 [INFO]        → Composite score 0.49 ≤ 0.60, KEEP
2026-01-09 05:23:58,587 [INFO]        -> pHash check (SIFT said keep): avg=0.484
2026-01-09 05:23:58,735 [INFO]        -> pHash check (SIFT said keep): avg=0.484
2026-01-09 05:24:03,589 [INFO]   • 0049 ↔ 0054 : MTB=45.5  Edge=6.0  SSIM=3.7  CLIP=61.5  PDQ=124  🔥SIFT=417  SCORE=0.44 [REGULAR]
2026-01-09 05:24:03,589 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0049.jpg
2026-01-09 05:24:03,589 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0054.jpg
2026-01-09 05:24:03,589 [INFO]        → TIER 3: SIFT MED-HIGH (417 in 300-500) - checking strong composite
2026-01-09 05:24:03,590 [INFO]        → Composite score 0.44 ≤ 0.60, KEEP
2026-01-09 05:24:03,701 [INFO]        -> pHash check (SIFT said keep): avg=0.505
2026-01-09 05:24:03,805 [INFO]        -> pHash check (SIFT said keep): avg=0.505
2026-01-09 05:24:05,564 [INFO]   • 0054 ↔ 0059 : MTB=54.7  Edge=13.4  SSIM=15.9  CLIP=96.4  PDQ=118  🔥SIFT=1895  SCORE=0.74 [REGULAR]
2026-01-09 05:24:05,564 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0054.jpg
2026-01-09 05:24:05,564 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0059.jpg
2026-01-09 05:24:05,564 [INFO]        → TIER 1: SIFT VERY HIGH (1895 > 800) - auto drop
2026-01-09 05:24:05,619 [INFO]        -> pHash validation: avg=0.630 (p=0.625, a=0.766, d=0.500)
2026-01-09 05:24:05,619 [INFO]        -> pHash CONFIRMS (>0.60 + SIFT>400): Likely duplicate
2026-01-09 05:24:05,672 [INFO]        -> pHash validation: avg=0.630 (p=0.625, a=0.766, d=0.500)
2026-01-09 05:24:05,672 [INFO]        -> pHash CONFIRMS (>0.60 + SIFT>400): Likely duplicate
2026-01-09 05:24:05,672 [INFO]        → DROPPING stack 0054 (UUID: unknown) [REGULAR]   ΔMTB=4.0  ΔEdge=2.9  ΔSSIM=11.4  ΔCLIP=13.4  ΔPDQ_HD=-10  ΔSCORE=0.27  (means MTB=50.7 Edge=10.5 SSIM=4.5 CLIP=83.0 PDQ_HD=128 SCORE=0.47)
2026-01-09 05:24:05,672 [INFO]        → Triggered by: SIFT_VERY_HIGH(1895>800)
2026-01-09 05:24:05,672 [INFO]        → Dropped image: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0054.jpg
2026-01-09 05:24:07,786 [INFO]   • 0059 ↔ 0064 : MTB=53.7  Edge=13.8  SSIM=5.2  CLIP=92.8  PDQ=114  🔥SIFT=148  SCORE=0.44 [REGULAR]
2026-01-09 05:24:07,786 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0059.jpg
2026-01-09 05:24:07,786 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0064.jpg
2026-01-09 05:24:07,788 [INFO]        → TIER 5: SIFT LOW (148 ≤ 150) - different angle, likely keep
2026-01-09 05:24:07,840 [INFO]        -> pHash check (SIFT said keep): avg=0.578
2026-01-09 05:24:07,889 [INFO]        -> pHash check (SIFT said keep): avg=0.578
2026-01-09 05:24:09,537 [INFO]   • 0064 ↔ 0069 : MTB=50.9  Edge=15.4  SSIM=3.9  CLIP=90.8  PDQ=126  🔥SIFT=78  SCORE=0.38 [REGULAR]
2026-01-09 05:24:09,537 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0064.jpg
2026-01-09 05:24:09,539 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0069.jpg
2026-01-09 05:24:09,539 [INFO]        → TIER 5: SIFT LOW (78 ≤ 150) - different angle, likely keep
2026-01-09 05:24:09,591 [INFO]        -> pHash check (SIFT said keep): avg=0.547
2026-01-09 05:24:09,641 [INFO]        -> pHash check (SIFT said keep): avg=0.547
2026-01-09 05:24:10,476 [INFO]   • 0069 ↔ 0074_duplicate : MTB=47.5  Edge=11.5  SSIM=10.2  CLIP=86.0  PDQ=126  🔥SIFT=73  SCORE=0.37 [REGULAR]
2026-01-09 05:24:10,476 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0069.jpg
2026-01-09 05:24:10,476 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0074_duplicate.jpg
2026-01-09 05:24:10,476 [INFO]        → TIER 5: SIFT LOW (73 ≤ 150) - different angle, likely keep
2026-01-09 05:24:10,525 [INFO]        -> pHash check (SIFT said keep): avg=0.453
2026-01-09 05:24:10,573 [INFO]        -> pHash check (SIFT said keep): avg=0.453
2026-01-09 05:24:11,243 [INFO]   • 0074_duplicate ↔ 0079 : MTB=56.4  Edge=7.9  SSIM=17.7  CLIP=96.9  PDQ=126  🔥SIFT=383  SCORE=0.55 [REGULAR]
2026-01-09 05:24:11,243 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0074_duplicate.jpg
2026-01-09 05:24:11,243 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0079.jpg
2026-01-09 05:24:11,243 [INFO]        → TIER 3: SIFT MED-HIGH (383 in 300-500) - checking strong composite
2026-01-09 05:24:11,243 [INFO]        → Composite score 0.55 ≤ 0.60, KEEP
2026-01-09 05:24:11,287 [INFO]        -> pHash check (SIFT said keep): avg=0.594
2026-01-09 05:24:11,330 [INFO]        -> pHash check (SIFT said keep): avg=0.594
2026-01-09 05:24:11,994 [INFO]   • 0079 ↔ 0084 : MTB=58.6  Edge=4.8  SSIM=16.7  CLIP=95.4  PDQ=124  🔥SIFT=68  SCORE=0.41 [REGULAR]
2026-01-09 05:24:11,994 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0079.jpg
2026-01-09 05:24:11,995 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0084.jpg
2026-01-09 05:24:11,995 [INFO]        → TIER 5: SIFT LOW (68 ≤ 150) - different angle, likely keep
2026-01-09 05:24:12,038 [INFO]        -> pHash check (SIFT said keep): avg=0.479
2026-01-09 05:24:12,084 [INFO]        -> pHash check (SIFT said keep): avg=0.479
2026-01-09 05:24:12,779 [INFO]   • 0084 ↔ 0089 : MTB=60.0  Edge=4.9  SSIM=12.2  CLIP=95.3  PDQ=128  🔥SIFT=49  SCORE=0.40 [REGULAR]
2026-01-09 05:24:12,780 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0084.jpg
2026-01-09 05:24:12,780 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0089.jpg
2026-01-09 05:24:12,780 [INFO]        → TIER 5: SIFT LOW (49 ≤ 150) - different angle, likely keep
2026-01-09 05:24:12,827 [INFO]        -> pHash check (SIFT said keep): avg=0.521
2026-01-09 05:24:12,872 [INFO]        -> pHash check (SIFT said keep): avg=0.521
2026-01-09 05:24:13,653 [INFO]   • 0089 ↔ 0094 : MTB=60.3  Edge=7.3  SSIM=15.0  CLIP=93.2  PDQ=126  🔥SIFT=113  SCORE=0.43 [REGULAR]
2026-01-09 05:24:13,654 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0089.jpg
2026-01-09 05:24:13,654 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0094.jpg
2026-01-09 05:24:13,654 [INFO]        → TIER 5: SIFT LOW (113 ≤ 150) - different angle, likely keep
2026-01-09 05:24:13,713 [INFO]        -> pHash check (SIFT said keep): avg=0.542
2026-01-09 05:24:13,764 [INFO]        -> pHash check (SIFT said keep): avg=0.542
2026-01-09 05:24:14,613 [INFO]   • 0094 ↔ 0099_duplicate : MTB=58.7  Edge=8.7  SSIM=12.0  CLIP=94.9  PDQ=120  🔥SIFT=97  SCORE=0.43 [REGULAR]
2026-01-09 05:24:14,613 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0094.jpg
2026-01-09 05:24:14,613 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0099_duplicate.jpg
2026-01-09 05:24:14,613 [INFO]        → TIER 5: SIFT LOW (97 ≤ 150) - different angle, likely keep
2026-01-09 05:24:14,662 [INFO]        -> pHash check (SIFT said keep): avg=0.646
2026-01-09 05:24:14,711 [INFO]        -> pHash check (SIFT said keep): avg=0.646
2026-01-09 05:24:15,505 [INFO]   • 0099_duplicate ↔ 0104_duplicate : MTB=50.7  Edge=9.6  SSIM=15.2  CLIP=95.2  PDQ=120  🔥SIFT=848  SCORE=0.73 [REGULAR]
2026-01-09 05:24:15,505 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0099_duplicate.jpg
2026-01-09 05:24:15,505 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0104_duplicate.jpg
2026-01-09 05:24:15,505 [INFO]        → TIER 1: SIFT VERY HIGH (848 > 800) - auto drop
2026-01-09 05:24:15,554 [INFO]        -> pHash validation: avg=0.630 (p=0.656, a=0.750, d=0.484)
2026-01-09 05:24:15,554 [INFO]        -> pHash CONFIRMS (>0.60 + SIFT>400): Likely duplicate
2026-01-09 05:24:15,602 [INFO]        -> pHash validation: avg=0.630 (p=0.656, a=0.750, d=0.484)
2026-01-09 05:24:15,603 [INFO]        -> pHash CONFIRMS (>0.60 + SIFT>400): Likely duplicate
2026-01-09 05:24:15,603 [INFO]        → DROPPING stack 0099_duplicate (UUID: unknown) [REGULAR]   ΔMTB=-2.0  ΔEdge=-0.4  ΔSSIM=7.3  ΔCLIP=7.5  ΔPDQ_HD=-6  ΔSCORE=0.26  (means MTB=52.7 Edge=9.9 SSIM=7.9 CLIP=87.7 PDQ_HD=126 SCORE=0.46)
2026-01-09 05:24:15,603 [INFO]        → Triggered by: SIFT_VERY_HIGH(848>800)
2026-01-09 05:24:15,603 [INFO]        → Dropped image: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0099_duplicate.jpg
2026-01-09 05:24:16,544 [INFO]   • 0104_duplicate ↔ 0109 : MTB=51.6  Edge=8.4  SSIM=15.8  CLIP=93.4  PDQ=110  🔥SIFT=646  SCORE=0.67 [REGULAR]
2026-01-09 05:24:16,544 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0104_duplicate.jpg
2026-01-09 05:24:16,545 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0109.jpg
2026-01-09 05:24:16,545 [INFO]        → TIER 2: SIFT HIGH (646 > 500) - checking composite
2026-01-09 05:24:16,545 [INFO]        → Composite score 0.67 > 0.55, DROP
2026-01-09 05:24:16,593 [INFO]        -> pHash validation: avg=0.620 (p=0.562, a=0.688, d=0.609)
2026-01-09 05:24:16,593 [INFO]        -> pHash CONFIRMS (>0.60 + SIFT>400): Likely duplicate
2026-01-09 05:24:16,639 [INFO]        -> pHash validation: avg=0.620 (p=0.562, a=0.688, d=0.609)
2026-01-09 05:24:16,639 [INFO]        -> pHash CONFIRMS (>0.60 + SIFT>400): Likely duplicate
2026-01-09 05:24:16,639 [INFO]        → DROPPING stack 0104_duplicate (UUID: unknown) [REGULAR]   ΔMTB=-1.1  ΔEdge=-1.5  ΔSSIM=7.5  ΔCLIP=5.5  ΔPDQ_HD=-15  ΔSCORE=0.19  (means MTB=52.6 Edge=9.9 SSIM=8.3 CLIP=88.0 PDQ_HD=125 SCORE=0.47)
2026-01-09 05:24:16,639 [INFO]        → Triggered by: SIFT_HIGH(646>500)+SCORE(0.67>0.55)
2026-01-09 05:24:16,639 [INFO]        → Dropped image: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0104_duplicate.jpg
2026-01-09 05:24:17,644 [INFO]   • 0109 ↔ 0114 : MTB=49.1  Edge=8.9  SSIM=3.4  CLIP=95.6  PDQ=124  🔥SIFT=263  SCORE=0.48 [REGULAR]
2026-01-09 05:24:17,644 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0109.jpg
2026-01-09 05:24:17,644 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0114.jpg
2026-01-09 05:24:17,644 [INFO]        → TIER 4: SIFT AMBIGUOUS (263 in 150-300) - checking very strong composite
2026-01-09 05:24:17,644 [INFO]        → Composite score 0.48 ≤ 0.65, KEEP
2026-01-09 05:24:17,690 [INFO]        -> pHash check (SIFT said keep): avg=0.526
2026-01-09 05:24:17,739 [INFO]        -> pHash check (SIFT said keep): avg=0.526
2026-01-09 05:24:18,768 [INFO]   • 0114 ↔ 0119 : MTB=50.4  Edge=9.5  SSIM=4.9  CLIP=92.0  PDQ=112  🔥SIFT=222  SCORE=0.47 [REGULAR]
2026-01-09 05:24:18,768 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0114.jpg
2026-01-09 05:24:18,768 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0119.jpg
2026-01-09 05:24:18,768 [INFO]        → TIER 4: SIFT AMBIGUOUS (222 in 150-300) - checking very strong composite
2026-01-09 05:24:18,768 [INFO]        → Composite score 0.47 ≤ 0.65, KEEP
2026-01-09 05:24:18,816 [INFO]        -> pHash check (SIFT said keep): avg=0.562
2026-01-09 05:24:18,867 [INFO]        -> pHash check (SIFT said keep): avg=0.562
2026-01-09 05:24:19,901 [INFO]   • 0119 ↔ 0124 : MTB=54.3  Edge=10.2  SSIM=8.2  CLIP=92.1  PDQ=120  🔥SIFT=171  SCORE=0.44 [REGULAR]
2026-01-09 05:24:19,903 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0119.jpg
2026-01-09 05:24:19,903 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0124.jpg
2026-01-09 05:24:19,903 [INFO]        → TIER 4: SIFT AMBIGUOUS (171 in 150-300) - checking very strong composite
2026-01-09 05:24:19,904 [INFO]        → Composite score 0.44 ≤ 0.65, KEEP
2026-01-09 05:24:19,952 [INFO]        -> pHash check (SIFT said keep): avg=0.516
2026-01-09 05:24:20,000 [INFO]        -> pHash check (SIFT said keep): avg=0.516
2026-01-09 05:24:20,903 [INFO]   • 0124 ↔ 0129 : MTB=56.1  Edge=7.2  SSIM=9.7  CLIP=86.6  PDQ=126  🔥SIFT=68  SCORE=0.38 [REGULAR]
2026-01-09 05:24:20,904 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0124.jpg
2026-01-09 05:24:20,904 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0129.jpg
2026-01-09 05:24:20,904 [INFO]        → TIER 5: SIFT LOW (68 ≤ 150) - different angle, likely keep
2026-01-09 05:24:20,950 [INFO]        -> pHash check (SIFT said keep): avg=0.615
2026-01-09 05:24:20,999 [INFO]        -> pHash check (SIFT said keep): avg=0.615
2026-01-09 05:24:21,774 [INFO]   • 0129 ↔ 0134 : MTB=53.0  Edge=8.6  SSIM=9.6  CLIP=86.0  PDQ=140  🔥SIFT=73  SCORE=0.37 [REGULAR]
2026-01-09 05:24:21,774 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0129.jpg
2026-01-09 05:24:21,774 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0134.jpg
2026-01-09 05:24:21,774 [INFO]        → TIER 5: SIFT LOW (73 ≤ 150) - different angle, likely keep
2026-01-09 05:24:21,821 [INFO]        -> pHash check (SIFT said keep): avg=0.495
2026-01-09 05:24:21,867 [INFO]        -> pHash check (SIFT said keep): avg=0.495
2026-01-09 05:24:22,523 [INFO]   • 0134 ↔ 0139 : MTB=61.0  Edge=7.7  SSIM=16.2  CLIP=95.7  PDQ=132  🔥SIFT=97  SCORE=0.43 [REGULAR]
2026-01-09 05:24:22,523 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0134.jpg
2026-01-09 05:24:22,523 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0139.jpg
2026-01-09 05:24:22,523 [INFO]        → TIER 5: SIFT LOW (97 ≤ 150) - different angle, likely keep
2026-01-09 05:24:22,573 [INFO]        -> pHash check (SIFT said keep): avg=0.568
2026-01-09 05:24:22,616 [INFO]        -> pHash check (SIFT said keep): avg=0.568
2026-01-09 05:24:23,286 [INFO]   • 0139 ↔ 0144 : MTB=66.9  Edge=7.4  SSIM=20.4  CLIP=96.9  PDQ=110  🔥SIFT=55  SCORE=0.44 [REGULAR]
2026-01-09 05:24:23,286 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0139.jpg
2026-01-09 05:24:23,286 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0144.jpg
2026-01-09 05:24:23,286 [INFO]        → TIER 5: SIFT LOW (55 ≤ 150) - different angle, likely keep
2026-01-09 05:24:23,335 [INFO]        -> pHash check (SIFT said keep): avg=0.651
2026-01-09 05:24:23,378 [INFO]        -> pHash check (SIFT said keep): avg=0.651
2026-01-09 05:24:24,059 [INFO]   • 0144 ↔ 0149 : MTB=66.2  Edge=7.7  SSIM=20.3  CLIP=97.4  PDQ=128  🔥SIFT=144  SCORE=0.46 [REGULAR]
2026-01-09 05:24:24,059 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0144.jpg
2026-01-09 05:24:24,059 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0149.jpg
2026-01-09 05:24:24,059 [INFO]        → TIER 5: SIFT LOW (144 ≤ 150) - different angle, likely keep
2026-01-09 05:24:24,106 [INFO]        -> pHash check (SIFT said keep): avg=0.641
2026-01-09 05:24:24,152 [INFO]        -> pHash check (SIFT said keep): avg=0.641
2026-01-09 05:24:24,855 [INFO]   • 0149 ↔ 0154 : MTB=63.5  Edge=7.7  SSIM=19.9  CLIP=96.9  PDQ=126  🔥SIFT=60  SCORE=0.42 [REGULAR]
2026-01-09 05:24:24,855 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0149.jpg
2026-01-09 05:24:24,855 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0154.jpg
2026-01-09 05:24:24,855 [INFO]        → TIER 5: SIFT LOW (60 ≤ 150) - different angle, likely keep
2026-01-09 05:24:24,900 [INFO]        -> pHash check (SIFT said keep): avg=0.630
2026-01-09 05:24:24,948 [INFO]        -> pHash check (SIFT said keep): avg=0.630
2026-01-09 05:24:25,655 [INFO]   • 0154 ↔ 0159 : MTB=58.6  Edge=6.5  SSIM=17.6  CLIP=97.5  PDQ=122  🔥SIFT=90  SCORE=0.43 [REGULAR]
2026-01-09 05:24:25,656 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0154.jpg
2026-01-09 05:24:25,656 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0159.jpg
2026-01-09 05:24:25,656 [INFO]        → TIER 5: SIFT LOW (90 ≤ 150) - different angle, likely keep
2026-01-09 05:24:25,702 [INFO]        -> pHash check (SIFT said keep): avg=0.583
2026-01-09 05:24:25,749 [INFO]        -> pHash check (SIFT said keep): avg=0.583
2026-01-09 05:24:26,541 [INFO]   • 0159 ↔ 0164 : MTB=50.5  Edge=8.8  SSIM=8.1  CLIP=90.6  PDQ=118  🔥SIFT=125  SCORE=0.41 [REGULAR]
2026-01-09 05:24:26,541 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0159.jpg
2026-01-09 05:24:26,541 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0164.jpg
2026-01-09 05:24:26,541 [INFO]        → TIER 5: SIFT LOW (125 ≤ 150) - different angle, likely keep
2026-01-09 05:24:26,585 [INFO]        -> pHash check (SIFT said keep): avg=0.547
2026-01-09 05:24:26,631 [INFO]        -> pHash check (SIFT said keep): avg=0.547
2026-01-09 05:24:27,484 [INFO]   • 0164 ↔ 0169 : MTB=48.7  Edge=8.8  SSIM=6.9  CLIP=92.8  PDQ=130  🔥SIFT=59  SCORE=0.38 [REGULAR]
2026-01-09 05:24:27,484 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0164.jpg
2026-01-09 05:24:27,484 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0169.jpg
2026-01-09 05:24:27,484 [INFO]        → TIER 5: SIFT LOW (59 ≤ 150) - different angle, likely keep
2026-01-09 05:24:27,532 [INFO]        -> pHash check (SIFT said keep): avg=0.583
2026-01-09 05:24:27,575 [INFO]        -> pHash check (SIFT said keep): avg=0.583
2026-01-09 05:24:28,464 [INFO]   • 0169 ↔ 0174 : MTB=60.5  Edge=10.6  SSIM=14.4  CLIP=95.7  PDQ=132  🔥SIFT=99  SCORE=0.43 [REGULAR]
2026-01-09 05:24:28,464 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0169.jpg
2026-01-09 05:24:28,464 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0174.jpg
2026-01-09 05:24:28,464 [INFO]        → TIER 5: SIFT LOW (99 ≤ 150) - different angle, likely keep
2026-01-09 05:24:28,511 [INFO]        -> pHash check (SIFT said keep): avg=0.589
2026-01-09 05:24:28,559 [INFO]        -> pHash check (SIFT said keep): avg=0.589
2026-01-09 05:24:29,482 [INFO]   • 0174 ↔ 0179 : MTB=59.9  Edge=10.0  SSIM=13.9  CLIP=96.9  PDQ=128  🔥SIFT=68  SCORE=0.42 [REGULAR]
2026-01-09 05:24:29,482 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0174.jpg
2026-01-09 05:24:29,482 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0179.jpg
2026-01-09 05:24:29,482 [INFO]        → TIER 5: SIFT LOW (68 ≤ 150) - different angle, likely keep
2026-01-09 05:24:29,528 [INFO]        -> pHash check (SIFT said keep): avg=0.620
2026-01-09 05:24:29,575 [INFO]        -> pHash check (SIFT said keep): avg=0.620
2026-01-09 05:24:30,403 [INFO]   • 0179 ↔ 0184 : MTB=55.3  Edge=8.8  SSIM=11.5  CLIP=92.8  PDQ=138  🔥SIFT=53  SCORE=0.39 [REGULAR]
2026-01-09 05:24:30,403 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0179.jpg
2026-01-09 05:24:30,403 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0184.jpg
2026-01-09 05:24:30,403 [INFO]        → TIER 5: SIFT LOW (53 ≤ 150) - different angle, likely keep
2026-01-09 05:24:30,449 [INFO]        -> pHash check (SIFT said keep): avg=0.547
2026-01-09 05:24:30,495 [INFO]        -> pHash check (SIFT said keep): avg=0.547
2026-01-09 05:24:31,328 [INFO]   • 0184 ↔ 0189 : MTB=56.5  Edge=9.4  SSIM=13.2  CLIP=96.3  PDQ=142  🔥SIFT=174  SCORE=0.46 [REGULAR]
2026-01-09 05:24:31,330 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0184.jpg
2026-01-09 05:24:31,330 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0189.jpg
2026-01-09 05:24:31,330 [INFO]        → TIER 4: SIFT AMBIGUOUS (174 in 150-300) - checking very strong composite
2026-01-09 05:24:31,375 [INFO]        -> pHash check (SIFT said keep): avg=0.646
2026-01-09 05:24:31,420 [INFO]        -> pHash check (SIFT said keep): avg=0.646
2026-01-09 05:24:32,263 [INFO]   • 0189 ↔ 0194 : MTB=50.7  Edge=8.5  SSIM=9.0  CLIP=95.1  PDQ=150  🔥SIFT=193  SCORE=0.45 [REGULAR]
2026-01-09 05:24:32,263 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0189.jpg
2026-01-09 05:24:32,263 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0194.jpg
2026-01-09 05:24:32,263 [INFO]        → TIER 4: SIFT AMBIGUOUS (193 in 150-300) - checking very strong composite
2026-01-09 05:24:32,307 [INFO]        -> pHash check (SIFT said keep): avg=0.656
2026-01-09 05:24:32,354 [INFO]        -> pHash check (SIFT said keep): avg=0.656
2026-01-09 05:24:33,145 [INFO]   • 0194 ↔ 0199 : MTB=58.6  Edge=6.9  SSIM=11.4  CLIP=91.1  PDQ=126  🔥SIFT=61  SCORE=0.39 [REGULAR]
2026-01-09 05:24:33,145 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0194.jpg
2026-01-09 05:24:33,145 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0199.jpg
2026-01-09 05:24:33,145 [INFO]        → TIER 5: SIFT LOW (61 ≤ 150) - different angle, likely keep
2026-01-09 05:24:33,191 [INFO]        -> pHash check (SIFT said keep): avg=0.594
2026-01-09 05:24:33,235 [INFO]        -> pHash check (SIFT said keep): avg=0.594
2026-01-09 05:24:34,060 [INFO]   • 0199 ↔ 0204 : MTB=57.1  Edge=7.9  SSIM=11.6  CLIP=95.9  PDQ=132  🔥SIFT=164  SCORE=0.45 [REGULAR]
2026-01-09 05:24:34,060 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0199.jpg
2026-01-09 05:24:34,060 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0204.jpg
2026-01-09 05:24:34,060 [INFO]        → TIER 4: SIFT AMBIGUOUS (164 in 150-300) - checking very strong composite
2026-01-09 05:24:34,106 [INFO]        -> pHash check (SIFT said keep): avg=0.604
2026-01-09 05:24:34,154 [INFO]        -> pHash check (SIFT said keep): avg=0.604
2026-01-09 05:24:35,012 [INFO]   • 0204 ↔ 0209 : MTB=55.3  Edge=8.0  SSIM=11.9  CLIP=96.7  PDQ=120  🔥SIFT=56  SCORE=0.41 [REGULAR]
2026-01-09 05:24:35,012 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0204.jpg
2026-01-09 05:24:35,013 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0209.jpg
2026-01-09 05:24:35,013 [INFO]        → TIER 5: SIFT LOW (56 ≤ 150) - different angle, likely keep
2026-01-09 05:24:35,061 [INFO]        -> pHash check (SIFT said keep): avg=0.604
2026-01-09 05:24:35,106 [INFO]        -> pHash check (SIFT said keep): avg=0.604
2026-01-09 05:24:35,822 [INFO]   • 0209 ↔ 0214 : MTB=54.1  Edge=8.8  SSIM=13.9  CLIP=68.3  PDQ=116  🔥SIFT=66  SCORE=0.33 [REGULAR]
2026-01-09 05:24:35,822 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0209.jpg
2026-01-09 05:24:35,822 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0214.jpg
2026-01-09 05:24:35,822 [INFO]        → TIER 5: SIFT LOW (66 ≤ 150) - different angle, likely keep
2026-01-09 05:24:35,866 [INFO]        -> pHash check (SIFT said keep): avg=0.552
2026-01-09 05:24:35,912 [INFO]        -> pHash check (SIFT said keep): avg=0.552
2026-01-09 05:24:36,486 [INFO]   • 0214 ↔ 0219 : MTB=55.5  Edge=2.9  SSIM=19.8  CLIP=73.1  PDQ=118  🔥SIFT=49  SCORE=0.34 [REGULAR]
2026-01-09 05:24:36,486 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0214.jpg
2026-01-09 05:24:36,486 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0219.jpg
2026-01-09 05:24:36,486 [INFO]        → TIER 5: SIFT LOW (49 ≤ 150) - different angle, likely keep
2026-01-09 05:24:36,525 [INFO]        -> pHash check (SIFT said keep): avg=0.568
2026-01-09 05:24:36,564 [INFO]        -> pHash check (SIFT said keep): avg=0.568
2026-01-09 05:24:37,159 [INFO]   • 0219 ↔ 0224_duplicate : MTB=48.9  Edge=2.9  SSIM=15.4  CLIP=73.4  PDQ=132  🔥SIFT=26  SCORE=0.31 [REGULAR]
2026-01-09 05:24:37,159 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0219.jpg
2026-01-09 05:24:37,159 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0224_duplicate.jpg
2026-01-09 05:24:37,160 [INFO]        → TIER 5: SIFT LOW (26 ≤ 150) - different angle, likely keep
2026-01-09 05:24:37,204 [INFO]        -> pHash check (SIFT said keep): avg=0.542
2026-01-09 05:24:37,245 [INFO]        -> pHash check (SIFT said keep): avg=0.542
2026-01-09 05:24:37,924 [INFO]   • 0224_duplicate ↔ 0229 : MTB=52.1  Edge=5.2  SSIM=17.3  CLIP=91.9  PDQ=120  🔥SIFT=253  SCORE=0.48 [REGULAR]
2026-01-09 05:24:37,924 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0224_duplicate.jpg
2026-01-09 05:24:37,925 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0229.jpg
2026-01-09 05:24:37,925 [INFO]        → TIER 4: SIFT AMBIGUOUS (253 in 150-300) - checking very strong composite
2026-01-09 05:24:37,925 [INFO]        → Composite score 0.48 ≤ 0.65, KEEP
2026-01-09 05:24:37,973 [INFO]        -> pHash check (SIFT said keep): avg=0.630
2026-01-09 05:24:38,019 [INFO]        -> pHash check (SIFT said keep): avg=0.630
2026-01-09 05:24:38,721 [INFO]   • 0229 ↔ 0234 : MTB=52.6  Edge=6.1  SSIM=14.8  CLIP=96.8  PDQ=138  🔥SIFT=85  SCORE=0.41 [REGULAR]
2026-01-09 05:24:38,721 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0229.jpg
2026-01-09 05:24:38,721 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0234.jpg
2026-01-09 05:24:38,722 [INFO]        → TIER 5: SIFT LOW (85 ≤ 150) - different angle, likely keep
2026-01-09 05:24:38,770 [INFO]        -> pHash check (SIFT said keep): avg=0.625
2026-01-09 05:24:38,817 [INFO]        -> pHash check (SIFT said keep): avg=0.625
2026-01-09 05:24:39,487 [INFO]   • 0234 ↔ 0239 : MTB=49.1  Edge=4.8  SSIM=12.3  CLIP=93.9  PDQ=134  🔥SIFT=82  SCORE=0.40 [REGULAR]
2026-01-09 05:24:39,487 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0234.jpg
2026-01-09 05:24:39,487 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0239.jpg
2026-01-09 05:24:39,487 [INFO]        → TIER 5: SIFT LOW (82 ≤ 150) - different angle, likely keep
2026-01-09 05:24:39,534 [INFO]        -> pHash check (SIFT said keep): avg=0.495
2026-01-09 05:24:39,579 [INFO]        -> pHash check (SIFT said keep): avg=0.495
2026-01-09 05:24:40,379 [INFO]   • 0239 ↔ 0244 : MTB=55.7  Edge=5.3  SSIM=11.0  CLIP=88.6  PDQ=130  🔥SIFT=44  SCORE=0.37 [REGULAR]
2026-01-09 05:24:40,379 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0239.jpg
2026-01-09 05:24:40,379 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0244.jpg
2026-01-09 05:24:40,379 [INFO]        → TIER 5: SIFT LOW (44 ≤ 150) - different angle, likely keep
2026-01-09 05:24:40,428 [INFO]        -> pHash check (SIFT said keep): avg=0.609
2026-01-09 05:24:40,475 [INFO]        -> pHash check (SIFT said keep): avg=0.609
2026-01-09 05:24:41,484 [INFO]   • 0244 ↔ 0249 : MTB=55.7  Edge=7.5  SSIM=8.8  CLIP=94.4  PDQ=120  🔥SIFT=271  SCORE=0.50 [REGULAR]
2026-01-09 05:24:41,484 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0244.jpg
2026-01-09 05:24:41,484 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0249.jpg
2026-01-09 05:24:41,485 [INFO]        → TIER 4: SIFT AMBIGUOUS (271 in 150-300) - checking very strong composite
2026-01-09 05:24:41,485 [INFO]        → Composite score 0.50 ≤ 0.65, KEEP
2026-01-09 05:24:41,531 [INFO]        -> pHash check (SIFT said keep): avg=0.630
2026-01-09 05:24:41,577 [INFO]        -> pHash check (SIFT said keep): avg=0.630
2026-01-09 05:24:42,449 [INFO]   • 0249 ↔ 0254 : MTB=53.3  Edge=8.6  SSIM=10.4  CLIP=84.9  PDQ=130  🔥SIFT=69  SCORE=0.37 [REGULAR]
2026-01-09 05:24:42,449 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0249.jpg
2026-01-09 05:24:42,449 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0254.jpg
2026-01-09 05:24:42,449 [INFO]        → TIER 5: SIFT LOW (69 ≤ 150) - different angle, likely keep
2026-01-09 05:24:42,496 [INFO]        -> pHash check (SIFT said keep): avg=0.589
2026-01-09 05:24:42,543 [INFO]        -> pHash check (SIFT said keep): avg=0.589
2026-01-09 05:24:43,324 [INFO]   • 0254 ↔ 0259 : MTB=49.6  Edge=7.0  SSIM=11.6  CLIP=93.4  PDQ=132  🔥SIFT=208  SCORE=0.45 [REGULAR]
2026-01-09 05:24:43,324 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0254.jpg
2026-01-09 05:24:43,324 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0259.jpg
2026-01-09 05:24:43,325 [INFO]        → TIER 4: SIFT AMBIGUOUS (208 in 150-300) - checking very strong composite
2026-01-09 05:24:43,368 [INFO]        -> pHash check (SIFT said keep): avg=0.542
2026-01-09 05:24:43,412 [INFO]        -> pHash check (SIFT said keep): avg=0.542
2026-01-09 05:24:44,155 [INFO]   • 0259 ↔ 0264 : MTB=52.6  Edge=4.2  SSIM=9.2  CLIP=89.6  PDQ=114  🔥SIFT=71  SCORE=0.40 [REGULAR]
2026-01-09 05:24:44,156 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0259.jpg
2026-01-09 05:24:44,156 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0264.jpg
2026-01-09 05:24:44,156 [INFO]        → TIER 5: SIFT LOW (71 ≤ 150) - different angle, likely keep
2026-01-09 05:24:44,204 [INFO]        -> pHash check (SIFT said keep): avg=0.578
2026-01-09 05:24:44,252 [INFO]        -> pHash check (SIFT said keep): avg=0.578
2026-01-09 05:24:45,132 [INFO]   • 0264 ↔ 0269 : MTB=50.5  Edge=8.7  SSIM=5.9  CLIP=84.6  PDQ=114  🔥SIFT=67  SCORE=0.37 [REGULAR]
2026-01-09 05:24:45,132 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0264.jpg
2026-01-09 05:24:45,134 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0269.jpg
2026-01-09 05:24:45,134 [INFO]        → TIER 5: SIFT LOW (67 ≤ 150) - different angle, likely keep
2026-01-09 05:24:45,180 [INFO]        -> pHash check (SIFT said keep): avg=0.552
2026-01-09 05:24:45,225 [INFO]        -> pHash check (SIFT said keep): avg=0.552
2026-01-09 05:24:46,161 [INFO]   • 0269 ↔ 0274 : MTB=48.3  Edge=9.2  SSIM=5.0  CLIP=87.2  PDQ=124  🔥SIFT=221  SCORE=0.43 [REGULAR]
2026-01-09 05:24:46,161 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0269.jpg
2026-01-09 05:24:46,161 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0274.jpg
2026-01-09 05:24:46,161 [INFO]        → TIER 4: SIFT AMBIGUOUS (221 in 150-300) - checking very strong composite
2026-01-09 05:24:46,161 [INFO]        → Composite score 0.43 ≤ 0.65, KEEP
2026-01-09 05:24:46,208 [INFO]        -> pHash check (SIFT said keep): avg=0.542
2026-01-09 05:24:46,255 [INFO]        -> pHash check (SIFT said keep): avg=0.542
2026-01-09 05:24:47,037 [INFO]   • 0274 ↔ 0279 : MTB=51.0  Edge=4.2  SSIM=6.7  CLIP=84.2  PDQ=120  🔥SIFT=70  SCORE=0.37 [REGULAR]
2026-01-09 05:24:47,037 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0274.jpg
2026-01-09 05:24:47,037 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0279.jpg
2026-01-09 05:24:47,038 [INFO]        → TIER 5: SIFT LOW (70 ≤ 150) - different angle, likely keep
2026-01-09 05:24:47,086 [INFO]        -> pHash check (SIFT said keep): avg=0.490
2026-01-09 05:24:47,135 [INFO]        -> pHash check (SIFT said keep): avg=0.490
2026-01-09 05:24:47,799 [INFO]   • 0279 ↔ 0284 : MTB=52.3  Edge=3.4  SSIM=9.5  CLIP=74.9  PDQ=134  🔥SIFT=40  SCORE=0.33 [REGULAR]
2026-01-09 05:24:47,800 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0279.jpg
2026-01-09 05:24:47,800 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0284.jpg
2026-01-09 05:24:47,800 [INFO]        → TIER 5: SIFT LOW (40 ≤ 150) - different angle, likely keep
2026-01-09 05:24:47,845 [INFO]        -> pHash check (SIFT said keep): avg=0.568
2026-01-09 05:24:47,894 [INFO]        -> pHash check (SIFT said keep): avg=0.568
2026-01-09 05:24:48,504 [INFO]   • 0284 ↔ 0289 : MTB=51.7  Edge=6.3  SSIM=10.4  CLIP=78.2  PDQ=128  🔥SIFT=54  SCORE=0.34 [REGULAR]
2026-01-09 05:24:48,504 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0284.jpg
2026-01-09 05:24:48,504 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0289.jpg
2026-01-09 05:24:48,504 [INFO]        → TIER 5: SIFT LOW (54 ≤ 150) - different angle, likely keep
2026-01-09 05:24:48,547 [INFO]        -> pHash check (SIFT said keep): avg=0.510
2026-01-09 05:24:48,592 [INFO]        -> pHash check (SIFT said keep): avg=0.510
2026-01-09 05:24:49,248 [INFO]   • 0289 ↔ 0293 : MTB=64.1  Edge=6.4  SSIM=17.7  CLIP=91.9  PDQ=122  🔥SIFT=99  SCORE=0.43 [REGULAR]
2026-01-09 05:24:49,248 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0289.jpg
2026-01-09 05:24:49,248 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0293.jpg
2026-01-09 05:24:49,248 [INFO]        → TIER 5: SIFT LOW (99 ≤ 150) - different angle, likely keep
2026-01-09 05:24:49,292 [INFO]        -> pHash check (SIFT said keep): avg=0.672
2026-01-09 05:24:49,338 [INFO]        -> pHash check (SIFT said keep): avg=0.672
2026-01-09 05:24:50,003 [INFO]   • 0293 ↔ 0299 : MTB=65.4  Edge=8.2  SSIM=19.9  CLIP=89.7  PDQ=136  🔥SIFT=62  SCORE=0.40 [REGULAR]
2026-01-09 05:24:50,003 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0293.jpg
2026-01-09 05:24:50,003 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0299.jpg
2026-01-09 05:24:50,003 [INFO]        → TIER 5: SIFT LOW (62 ≤ 150) - different angle, likely keep
2026-01-09 05:24:50,051 [INFO]        -> pHash check (SIFT said keep): avg=0.641
2026-01-09 05:24:50,101 [INFO]        -> pHash check (SIFT said keep): avg=0.641
2026-01-09 05:24:50,803 [INFO]   • 0299 ↔ 0304 : MTB=62.3  Edge=7.0  SSIM=15.2  CLIP=96.3  PDQ=136  🔥SIFT=221  SCORE=0.49 [REGULAR]
2026-01-09 05:24:50,805 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0299.jpg
2026-01-09 05:24:50,805 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0304.jpg
2026-01-09 05:24:50,805 [INFO]        → TIER 4: SIFT AMBIGUOUS (221 in 150-300) - checking very strong composite
2026-01-09 05:24:50,849 [INFO]        -> pHash check (SIFT said keep): avg=0.536
2026-01-09 05:24:50,892 [INFO]        -> pHash check (SIFT said keep): avg=0.536
2026-01-09 05:24:51,708 [INFO]   • 0304 ↔ 0309 : MTB=62.1  Edge=6.3  SSIM=16.2  CLIP=87.9  PDQ=126  🔥SIFT=55  SCORE=0.39 [REGULAR]
2026-01-09 05:24:51,708 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0304.jpg
2026-01-09 05:24:51,708 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0309.jpg
2026-01-09 05:24:51,708 [INFO]        → TIER 5: SIFT LOW (55 ≤ 150) - different angle, likely keep
2026-01-09 05:24:51,757 [INFO]        -> pHash check (SIFT said keep): avg=0.484
2026-01-09 05:24:51,803 [INFO]        -> pHash check (SIFT said keep): avg=0.484
2026-01-09 05:24:52,673 [INFO]   • 0309 ↔ 0314 : MTB=60.3  Edge=5.8  SSIM=17.7  CLIP=96.1  PDQ=140  🔥SIFT=410  SCORE=0.57 [REGULAR]
2026-01-09 05:24:52,673 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0309.jpg
2026-01-09 05:24:52,673 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0314.jpg
2026-01-09 05:24:52,673 [INFO]        → TIER 3: SIFT MED-HIGH (410 in 300-500) - checking strong composite
2026-01-09 05:24:52,673 [INFO]        → Composite score 0.57 ≤ 0.60, KEEP
2026-01-09 05:24:52,718 [INFO]        -> pHash check (SIFT said keep): avg=0.599
2026-01-09 05:24:52,762 [INFO]        -> pHash check (SIFT said keep): avg=0.599
2026-01-09 05:24:53,513 [INFO]   • 0314 ↔ 0319 : MTB=61.6  Edge=8.7  SSIM=18.8  CLIP=96.2  PDQ=120  🔥SIFT=100  SCORE=0.44 [REGULAR]
2026-01-09 05:24:53,513 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0314.jpg
2026-01-09 05:24:53,513 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0319.jpg
2026-01-09 05:24:53,514 [INFO]        → TIER 5: SIFT LOW (100 ≤ 150) - different angle, likely keep
2026-01-09 05:24:53,558 [INFO]        -> pHash check (SIFT said keep): avg=0.641
2026-01-09 05:24:53,603 [INFO]        -> pHash check (SIFT said keep): avg=0.641
2026-01-09 05:24:54,405 [INFO]   • 0319 ↔ 0324 : MTB=50.5  Edge=9.9  SSIM=7.7  CLIP=85.5  PDQ=126  🔥SIFT=31  SCORE=0.35 [REGULAR]
2026-01-09 05:24:54,405 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0319.jpg
2026-01-09 05:24:54,405 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0324.jpg
2026-01-09 05:24:54,405 [INFO]        → TIER 5: SIFT LOW (31 ≤ 150) - different angle, likely keep
2026-01-09 05:24:54,450 [INFO]        -> pHash check (SIFT said keep): avg=0.594
2026-01-09 05:24:54,497 [INFO]        -> pHash check (SIFT said keep): avg=0.594
2026-01-09 05:24:55,398 [INFO]   • 0324 ↔ 0329 : MTB=49.6  Edge=10.7  SSIM=6.1  CLIP=91.0  PDQ=128  🔥SIFT=63  SCORE=0.38 [REGULAR]
2026-01-09 05:24:55,400 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0324.jpg
2026-01-09 05:24:55,400 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0329.jpg
2026-01-09 05:24:55,400 [INFO]        → TIER 5: SIFT LOW (63 ≤ 150) - different angle, likely keep
2026-01-09 05:24:55,446 [INFO]        -> pHash check (SIFT said keep): avg=0.406
2026-01-09 05:24:55,492 [INFO]        -> pHash check (SIFT said keep): avg=0.406
2026-01-09 05:24:56,376 [INFO]   • 0329 ↔ 0334 : MTB=60.7  Edge=5.7  SSIM=16.0  CLIP=97.1  PDQ=122  🔥SIFT=105  SCORE=0.44 [REGULAR]
2026-01-09 05:24:56,376 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0329.jpg
2026-01-09 05:24:56,376 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0334.jpg
2026-01-09 05:24:56,376 [INFO]        → TIER 5: SIFT LOW (105 ≤ 150) - different angle, likely keep
2026-01-09 05:24:56,421 [INFO]        -> pHash check (SIFT said keep): avg=0.542
2026-01-09 05:24:56,467 [INFO]        -> pHash check (SIFT said keep): avg=0.542
2026-01-09 05:24:57,234 [INFO]   • 0334 ↔ 0339 : MTB=64.3  Edge=8.9  SSIM=24.0  CLIP=95.2  PDQ=122  🔥SIFT=58  SCORE=0.42 [REGULAR]
2026-01-09 05:24:57,234 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0334.jpg
2026-01-09 05:24:57,234 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0339.jpg
2026-01-09 05:24:57,234 [INFO]        → TIER 5: SIFT LOW (58 ≤ 150) - different angle, likely keep
2026-01-09 05:24:57,280 [INFO]        -> pHash check (SIFT said keep): avg=0.568
2026-01-09 05:24:57,320 [INFO]        -> pHash check (SIFT said keep): avg=0.568
2026-01-09 05:24:58,112 [INFO]   • 0339 ↔ 0344 : MTB=57.4  Edge=10.5  SSIM=22.1  CLIP=88.8  PDQ=128  🔥SIFT=41  SCORE=0.38 [REGULAR]
2026-01-09 05:24:58,113 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0339.jpg
2026-01-09 05:24:58,113 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0344.jpg
2026-01-09 05:24:58,113 [INFO]        → TIER 5: SIFT LOW (41 ≤ 150) - different angle, likely keep
2026-01-09 05:24:58,161 [INFO]        -> pHash check (SIFT said keep): avg=0.578
2026-01-09 05:24:58,204 [INFO]        -> pHash check (SIFT said keep): avg=0.578
2026-01-09 05:24:59,004 [INFO]   • 0344 ↔ 0349 : MTB=56.2  Edge=8.4  SSIM=15.1  CLIP=95.1  PDQ=132  🔥SIFT=137  SCORE=0.44 [REGULAR]
2026-01-09 05:24:59,004 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0344.jpg
2026-01-09 05:24:59,004 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0349.jpg
2026-01-09 05:24:59,004 [INFO]        → TIER 5: SIFT LOW (137 ≤ 150) - different angle, likely keep
2026-01-09 05:24:59,052 [INFO]        -> pHash check (SIFT said keep): avg=0.557
2026-01-09 05:24:59,097 [INFO]        -> pHash check (SIFT said keep): avg=0.557
2026-01-09 05:24:59,776 [INFO]   • 0349 ↔ 0354 : MTB=62.1  Edge=11.2  SSIM=19.1  CLIP=88.5  PDQ=142  🔥SIFT=90  SCORE=0.41 [REGULAR]
2026-01-09 05:24:59,776 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0349.jpg
2026-01-09 05:24:59,776 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0354.jpg
2026-01-09 05:24:59,776 [INFO]        → TIER 5: SIFT LOW (90 ≤ 150) - different angle, likely keep
2026-01-09 05:24:59,820 [INFO]        -> pHash check (SIFT said keep): avg=0.495
2026-01-09 05:24:59,864 [INFO]        -> pHash check (SIFT said keep): avg=0.495
2026-01-09 05:25:00,524 [INFO]   • 0354 ↔ 0359 : MTB=63.6  Edge=6.3  SSIM=16.5  CLIP=91.1  PDQ=124  🔥SIFT=53  SCORE=0.40 [REGULAR]
2026-01-09 05:25:00,526 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0354.jpg
2026-01-09 05:25:00,526 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0359.jpg
2026-01-09 05:25:00,526 [INFO]        → TIER 5: SIFT LOW (53 ≤ 150) - different angle, likely keep
2026-01-09 05:25:00,572 [INFO]        -> pHash check (SIFT said keep): avg=0.604
2026-01-09 05:25:00,617 [INFO]        -> pHash check (SIFT said keep): avg=0.604
2026-01-09 05:25:01,287 [INFO]   • 0359 ↔ 0364 : MTB=58.6  Edge=7.7  SSIM=15.5  CLIP=87.2  PDQ=116  🔥SIFT=65  SCORE=0.40 [REGULAR]
2026-01-09 05:25:01,287 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0359.jpg
2026-01-09 05:25:01,287 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0364.jpg
2026-01-09 05:25:01,287 [INFO]        → TIER 5: SIFT LOW (65 ≤ 150) - different angle, likely keep
2026-01-09 05:25:01,333 [INFO]        -> pHash check (SIFT said keep): avg=0.589
2026-01-09 05:25:01,374 [INFO]        -> pHash check (SIFT said keep): avg=0.589
2026-01-09 05:25:01,980 [INFO]   • 0364 ↔ 0369 : MTB=42.6  Edge=3.7  SSIM=15.6  CLIP=87.0  PDQ=126  🔥SIFT=40  SCORE=0.35 [REGULAR]
2026-01-09 05:25:01,980 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0364.jpg
2026-01-09 05:25:01,980 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0369.jpg
2026-01-09 05:25:01,980 [INFO]        → TIER 5: SIFT LOW (40 ≤ 150) - different angle, likely keep
2026-01-09 05:25:02,028 [INFO]        -> pHash check (SIFT said keep): avg=0.453
2026-01-09 05:25:02,069 [INFO]        -> pHash check (SIFT said keep): avg=0.453
2026-01-09 05:25:02,689 [INFO]   • 0369 ↔ 0374 : MTB=59.1  Edge=5.8  SSIM=13.2  CLIP=96.4  PDQ=134  🔥SIFT=30  SCORE=0.40 [REGULAR]
2026-01-09 05:25:02,689 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0369.jpg
2026-01-09 05:25:02,689 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0374.jpg
2026-01-09 05:25:02,691 [INFO]        → TIER 5: SIFT LOW (30 ≤ 150) - different angle, likely keep
2026-01-09 05:25:02,738 [INFO]        -> pHash check (SIFT said keep): avg=0.557
2026-01-09 05:25:02,781 [INFO]        -> pHash check (SIFT said keep): avg=0.557
2026-01-09 05:25:03,444 [INFO]   • 0374 ↔ 0379 : MTB=50.5  Edge=5.0  SSIM=11.6  CLIP=79.1  PDQ=122  🔥SIFT=32  SCORE=0.34 [REGULAR]
2026-01-09 05:25:03,444 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0374.jpg
2026-01-09 05:25:03,444 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0379.jpg
2026-01-09 05:25:03,444 [INFO]        → TIER 5: SIFT LOW (32 ≤ 150) - different angle, likely keep
2026-01-09 05:25:03,488 [INFO]        -> pHash check (SIFT said keep): avg=0.510
2026-01-09 05:25:03,532 [INFO]        -> pHash check (SIFT said keep): avg=0.510
2026-01-09 05:25:04,175 [INFO]   • 0379 ↔ 0384 : MTB=55.4  Edge=5.1  SSIM=19.5  CLIP=80.3  PDQ=122  🔥SIFT=88  SCORE=0.38 [REGULAR]
2026-01-09 05:25:04,175 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0379.jpg
2026-01-09 05:25:04,175 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0384.jpg
2026-01-09 05:25:04,176 [INFO]        → TIER 5: SIFT LOW (88 ≤ 150) - different angle, likely keep
2026-01-09 05:25:04,217 [INFO]        -> pHash check (SIFT said keep): avg=0.688
2026-01-09 05:25:04,258 [INFO]        -> pHash check (SIFT said keep): avg=0.688
2026-01-09 05:25:04,825 [INFO]   • 0384 ↔ 0389 : MTB=58.3  Edge=5.4  SSIM=31.6  CLIP=92.3  PDQ=116  🔥SIFT=39  SCORE=0.41 [REGULAR]
2026-01-09 05:25:04,825 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0384.jpg
2026-01-09 05:25:04,825 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0389.jpg
2026-01-09 05:25:04,825 [INFO]        → TIER 5: SIFT LOW (39 ≤ 150) - different angle, likely keep
2026-01-09 05:25:04,869 [INFO]        -> pHash check (SIFT said keep): avg=0.630
2026-01-09 05:25:04,913 [INFO]        -> pHash check (SIFT said keep): avg=0.630
2026-01-09 05:25:05,523 [INFO]   • 0389 ↔ 0394 : MTB=57.8  Edge=6.8  SSIM=22.4  CLIP=84.2  PDQ=150  🔥SIFT=36  SCORE=0.37 [REGULAR]
2026-01-09 05:25:05,525 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0389.jpg
2026-01-09 05:25:05,525 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0394.jpg
2026-01-09 05:25:05,525 [INFO]        → TIER 5: SIFT LOW (36 ≤ 150) - different angle, likely keep
2026-01-09 05:25:05,567 [INFO]        -> pHash check (SIFT said keep): avg=0.542
2026-01-09 05:25:05,610 [INFO]        -> pHash check (SIFT said keep): avg=0.542
2026-01-09 05:25:06,254 [INFO]   • 0394 ↔ 0399 : MTB=64.8  Edge=6.1  SSIM=24.8  CLIP=94.2  PDQ=130  🔥SIFT=383  SCORE=0.56 [REGULAR]
2026-01-09 05:25:06,254 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0394.jpg
2026-01-09 05:25:06,256 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0399.jpg
2026-01-09 05:25:06,256 [INFO]        → TIER 3: SIFT MED-HIGH (383 in 300-500) - checking strong composite
2026-01-09 05:25:06,256 [INFO]        → Composite score 0.56 ≤ 0.60, KEEP
2026-01-09 05:25:06,300 [INFO]        -> pHash check (SIFT said keep): avg=0.562
2026-01-09 05:25:06,347 [INFO]        -> pHash check (SIFT said keep): avg=0.562
2026-01-09 05:25:07,228 [INFO]   • 0399 ↔ 0404 : MTB=55.1  Edge=8.3  SSIM=11.1  CLIP=87.4  PDQ=126  🔥SIFT=63  SCORE=0.38 [REGULAR]
2026-01-09 05:25:07,228 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0399.jpg
2026-01-09 05:25:07,228 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0404.jpg
2026-01-09 05:25:07,228 [INFO]        → TIER 5: SIFT LOW (63 ≤ 150) - different angle, likely keep
2026-01-09 05:25:07,276 [INFO]        -> pHash check (SIFT said keep): avg=0.562
2026-01-09 05:25:07,320 [INFO]        -> pHash check (SIFT said keep): avg=0.562
2026-01-09 05:25:08,351 [INFO]   • 0404 ↔ 0409 : MTB=52.1  Edge=8.2  SSIM=5.4  CLIP=92.4  PDQ=124  🔥SIFT=262  SCORE=0.47 [REGULAR]
2026-01-09 05:25:08,351 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0404.jpg
2026-01-09 05:25:08,351 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0409.jpg
2026-01-09 05:25:08,351 [INFO]        → TIER 4: SIFT AMBIGUOUS (262 in 150-300) - checking very strong composite
2026-01-09 05:25:08,351 [INFO]        → Composite score 0.47 ≤ 0.65, KEEP
2026-01-09 05:25:08,406 [INFO]        -> pHash check (SIFT said keep): avg=0.604
2026-01-09 05:25:08,454 [INFO]        -> pHash check (SIFT said keep): avg=0.604
2026-01-09 05:25:09,245 [INFO]   • 0409 ↔ 0414 : MTB=59.0  Edge=9.4  SSIM=13.2  CLIP=88.0  PDQ=124  🔥SIFT=61  SCORE=0.39 [REGULAR]
2026-01-09 05:25:09,247 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0409.jpg
2026-01-09 05:25:09,247 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0414.jpg
2026-01-09 05:25:09,247 [INFO]        → TIER 5: SIFT LOW (61 ≤ 150) - different angle, likely keep
2026-01-09 05:25:09,293 [INFO]        -> pHash check (SIFT said keep): avg=0.583
2026-01-09 05:25:09,338 [INFO]        -> pHash check (SIFT said keep): avg=0.583
2026-01-09 05:25:09,995 [INFO]   • 0414 ↔ 0419 : MTB=60.0  Edge=6.2  SSIM=21.1  CLIP=83.8  PDQ=130  🔥SIFT=132  SCORE=0.41 [REGULAR]
2026-01-09 05:25:09,995 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0414.jpg
2026-01-09 05:25:09,995 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0419.jpg
2026-01-09 05:25:09,995 [INFO]        → TIER 5: SIFT LOW (132 ≤ 150) - different angle, likely keep
2026-01-09 05:25:10,042 [INFO]        -> pHash check (SIFT said keep): avg=0.495
2026-01-09 05:25:10,086 [INFO]        -> pHash check (SIFT said keep): avg=0.495
2026-01-09 05:25:10,676 [INFO]   • 0419 ↔ 0424 : MTB=63.5  Edge=5.0  SSIM=29.7  CLIP=93.6  PDQ=142  🔥SIFT=60  SCORE=0.42 [REGULAR]
2026-01-09 05:25:10,676 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0419.jpg
2026-01-09 05:25:10,676 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0424.jpg
2026-01-09 05:25:10,676 [INFO]        → TIER 5: SIFT LOW (60 ≤ 150) - different angle, likely keep
2026-01-09 05:25:10,722 [INFO]        -> pHash check (SIFT said keep): avg=0.531
2026-01-09 05:25:10,767 [INFO]        -> pHash check (SIFT said keep): avg=0.531
2026-01-09 05:25:11,359 [INFO]   • 0424 ↔ 0429 : MTB=63.7  Edge=7.0  SSIM=29.0  CLIP=91.2  PDQ=136  🔥SIFT=96  SCORE=0.43 [REGULAR]
2026-01-09 05:25:11,359 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0424.jpg
2026-01-09 05:25:11,359 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0429.jpg
2026-01-09 05:25:11,359 [INFO]        → TIER 5: SIFT LOW (96 ≤ 150) - different angle, likely keep
2026-01-09 05:25:11,406 [INFO]        -> pHash check (SIFT said keep): avg=0.625
2026-01-09 05:25:11,452 [INFO]        -> pHash check (SIFT said keep): avg=0.625
2026-01-09 05:25:12,056 [INFO]   • 0429 ↔ 0434 : MTB=52.8  Edge=6.5  SSIM=26.9  CLIP=87.8  PDQ=122  🔥SIFT=93  SCORE=0.40 [REGULAR]
2026-01-09 05:25:12,056 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0429.jpg
2026-01-09 05:25:12,056 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0434.jpg
2026-01-09 05:25:12,056 [INFO]        → TIER 5: SIFT LOW (93 ≤ 150) - different angle, likely keep
2026-01-09 05:25:12,101 [INFO]        -> pHash check (SIFT said keep): avg=0.505
2026-01-09 05:25:12,144 [INFO]        -> pHash check (SIFT said keep): avg=0.505
2026-01-09 05:25:12,722 [INFO]   • 0434 ↔ 0439 : MTB=48.8  Edge=1.0  SSIM=33.9  CLIP=95.3  PDQ=130  🔥SIFT=14  SCORE=0.38 [REGULAR]
2026-01-09 05:25:12,724 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0434.jpg
2026-01-09 05:25:12,724 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0439.jpg
2026-01-09 05:25:12,724 [INFO]        → TIER 5: SIFT LOW (14 ≤ 150) - different angle, likely keep
2026-01-09 05:25:12,769 [INFO]        -> pHash check (SIFT said keep): avg=0.542
2026-01-09 05:25:12,809 [INFO]        -> pHash check (SIFT said keep): avg=0.542
2026-01-09 05:25:13,351 [INFO]   • 0439 ↔ 0444 : MTB=43.5  Edge=3.8  SSIM=21.3  CLIP=85.6  PDQ=136  🔥SIFT=22  SCORE=0.34 [REGULAR]
2026-01-09 05:25:13,352 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0439.jpg
2026-01-09 05:25:13,352 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0444.jpg
2026-01-09 05:25:13,352 [INFO]        → TIER 5: SIFT LOW (22 ≤ 150) - different angle, likely keep
2026-01-09 05:25:13,393 [INFO]        -> pHash check (SIFT said keep): avg=0.464
2026-01-09 05:25:13,434 [INFO]        -> pHash check (SIFT said keep): avg=0.464
2026-01-09 05:25:13,967 [INFO]   • 0444 ↔ 0449 : MTB=49.1  Edge=3.6  SSIM=14.6  CLIP=88.6  PDQ=128  🔥SIFT=29  SCORE=0.36 [REGULAR]
2026-01-09 05:25:13,967 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0444.jpg
2026-01-09 05:25:13,967 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0449.jpg
2026-01-09 05:25:13,967 [INFO]        → TIER 5: SIFT LOW (29 ≤ 150) - different angle, likely keep
2026-01-09 05:25:14,011 [INFO]        -> pHash check (SIFT said keep): avg=0.562
2026-01-09 05:25:14,054 [INFO]        -> pHash check (SIFT said keep): avg=0.562
2026-01-09 05:25:14,598 [INFO]   • 0449 ↔ 0454 : MTB=55.1  Edge=1.7  SSIM=25.5  CLIP=79.9  PDQ=120  🔥SIFT=26  SCORE=0.35 [REGULAR]
2026-01-09 05:25:14,598 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0449.jpg
2026-01-09 05:25:14,599 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0454.jpg
2026-01-09 05:25:14,599 [INFO]        → TIER 5: SIFT LOW (26 ≤ 150) - different angle, likely keep
2026-01-09 05:25:14,644 [INFO]        -> pHash check (SIFT said keep): avg=0.589
2026-01-09 05:25:14,685 [INFO]        -> pHash check (SIFT said keep): avg=0.589
2026-01-09 05:25:15,257 [INFO]   • 0454 ↔ 0459 : MTB=61.5  Edge=0.9  SSIM=34.5  CLIP=94.3  PDQ=118  🔥SIFT=47  SCORE=0.42 [REGULAR]
2026-01-09 05:25:15,257 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0454.jpg
2026-01-09 05:25:15,257 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0459.jpg
2026-01-09 05:25:15,257 [INFO]        → TIER 5: SIFT LOW (47 ≤ 150) - different angle, likely keep
2026-01-09 05:25:15,300 [INFO]        -> pHash check (SIFT said keep): avg=0.656
2026-01-09 05:25:15,343 [INFO]        -> pHash check (SIFT said keep): avg=0.656
2026-01-09 05:25:15,976 [INFO]   • 0459 ↔ 0464 : MTB=61.3  Edge=2.2  SSIM=22.0  CLIP=90.6  PDQ=134  🔥SIFT=39  SCORE=0.39 [REGULAR]
2026-01-09 05:25:15,976 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0459.jpg
2026-01-09 05:25:15,976 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0464.jpg
2026-01-09 05:25:15,976 [INFO]        → TIER 5: SIFT LOW (39 ≤ 150) - different angle, likely keep
2026-01-09 05:25:16,022 [INFO]        -> pHash check (SIFT said keep): avg=0.677
2026-01-09 05:25:16,064 [INFO]        -> pHash check (SIFT said keep): avg=0.677
2026-01-09 05:25:16,697 [INFO]   • 0464 ↔ 0469 : MTB=58.3  Edge=5.5  SSIM=24.3  CLIP=97.2  PDQ=134  🔥SIFT=83  SCORE=0.43 [REGULAR]
2026-01-09 05:25:16,697 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0464.jpg
2026-01-09 05:25:16,697 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0469.jpg
2026-01-09 05:25:16,698 [INFO]        → TIER 5: SIFT LOW (83 ≤ 150) - different angle, likely keep
2026-01-09 05:25:16,742 [INFO]        -> pHash check (SIFT said keep): avg=0.599
2026-01-09 05:25:16,788 [INFO]        -> pHash check (SIFT said keep): avg=0.599
2026-01-09 05:25:17,406 [INFO]   • 0469 ↔ 0474 : MTB=51.8  Edge=8.7  SSIM=8.8  CLIP=80.7  PDQ=122  🔥SIFT=22  SCORE=0.34 [REGULAR]
2026-01-09 05:25:17,406 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0469.jpg
2026-01-09 05:25:17,406 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0474.jpg
2026-01-09 05:25:17,406 [INFO]        → TIER 5: SIFT LOW (22 ≤ 150) - different angle, likely keep
2026-01-09 05:25:17,451 [INFO]        -> pHash check (SIFT said keep): avg=0.542
2026-01-09 05:25:17,495 [INFO]        -> pHash check (SIFT said keep): avg=0.542
2026-01-09 05:25:18,269 [INFO]   • 0474 ↔ 0479 : MTB=50.6  Edge=7.5  SSIM=7.5  CLIP=78.1  PDQ=138  🔥SIFT=75  SCORE=0.35 [REGULAR]
2026-01-09 05:25:18,269 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0474.jpg
2026-01-09 05:25:18,269 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0479.jpg
2026-01-09 05:25:18,269 [INFO]        → TIER 5: SIFT LOW (75 ≤ 150) - different angle, likely keep
2026-01-09 05:25:18,314 [INFO]        -> pHash check (SIFT said keep): avg=0.458
2026-01-09 05:25:18,357 [INFO]        -> pHash check (SIFT said keep): avg=0.458
2026-01-09 05:25:19,098 [INFO]   • 0479 ↔ 0484 : MTB=67.1  Edge=1.3  SSIM=31.2  CLIP=89.6  PDQ=116  🔥SIFT=39  SCORE=0.41 [REGULAR]
2026-01-09 05:25:19,098 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0479.jpg
2026-01-09 05:25:19,098 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0484.jpg
2026-01-09 05:25:19,098 [INFO]        → TIER 5: SIFT LOW (39 ≤ 150) - different angle, likely keep
2026-01-09 05:25:19,145 [INFO]        -> pHash check (SIFT said keep): avg=0.620
2026-01-09 05:25:19,188 [INFO]        -> pHash check (SIFT said keep): avg=0.620
2026-01-09 05:25:19,849 [INFO]   • 0484 ↔ 0489 : MTB=66.5  Edge=7.6  SSIM=21.8  CLIP=73.3  PDQ=128  🔥SIFT=20  SCORE=0.34 [REGULAR]
2026-01-09 05:25:19,849 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0484.jpg
2026-01-09 05:25:19,849 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0489.jpg
2026-01-09 05:25:19,849 [INFO]        → TIER 5: SIFT LOW (20 ≤ 150) - different angle, likely keep
2026-01-09 05:25:19,895 [INFO]        -> pHash check (SIFT said keep): avg=0.568
2026-01-09 05:25:19,941 [INFO]        -> pHash check (SIFT said keep): avg=0.568
2026-01-09 05:25:21,020 [INFO]   • 0489 ↔ 0494 : MTB=53.0  Edge=13.0  SSIM=3.6  CLIP=59.6  PDQ=132  🔥SIFT=54  SCORE=0.28 [REGULAR]
2026-01-09 05:25:21,020 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0489.jpg
2026-01-09 05:25:21,020 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0494.jpg
2026-01-09 05:25:21,020 [INFO]        → TIER 5: SIFT LOW (54 ≤ 150) - different angle, likely keep
2026-01-09 05:25:21,072 [INFO]        -> pHash check (SIFT said keep): avg=0.552
2026-01-09 05:25:21,123 [INFO]        -> pHash check (SIFT said keep): avg=0.552
2026-01-09 05:25:22,723 [INFO]   • 0494 ↔ 0499 : MTB=54.5  Edge=14.6  SSIM=3.7  CLIP=93.2  PDQ=118  🔥SIFT=139  SCORE=0.43 [REGULAR]
2026-01-09 05:25:22,724 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0494.jpg
2026-01-09 05:25:22,724 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0499.jpg
2026-01-09 05:25:22,724 [INFO]        → TIER 5: SIFT LOW (139 ≤ 150) - different angle, likely keep
2026-01-09 05:25:22,776 [INFO]        -> pHash check (SIFT said keep): avg=0.552
2026-01-09 05:25:22,828 [INFO]        -> pHash check (SIFT said keep): avg=0.552
2026-01-09 05:25:24,238 [INFO]   • 0499 ↔ 0504 : MTB=49.7  Edge=13.8  SSIM=2.5  CLIP=80.9  PDQ=128  🔥SIFT=583  SCORE=0.57 [REGULAR]
2026-01-09 05:25:24,238 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0499.jpg
2026-01-09 05:25:24,238 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0504.jpg
2026-01-09 05:25:24,238 [INFO]        → TIER 2: SIFT HIGH (583 > 500) - checking composite
2026-01-09 05:25:24,238 [INFO]        → Composite score 0.57 > 0.55, DROP
2026-01-09 05:25:24,291 [INFO]        -> pHash validation: avg=0.536 (p=0.438, a=0.594, d=0.578)
2026-01-09 05:25:24,291 [INFO]        -> pHash WEAK (0.50-0.60): REJECTING SIFT candidate (likely FP)
2026-01-09 05:25:24,338 [INFO]        -> pHash check (SIFT said keep): avg=0.536
2026-01-09 05:25:25,719 [INFO]   • 0504 ↔ 0509 : MTB=52.7  Edge=11.7  SSIM=7.8  CLIP=90.5  PDQ=132  🔥SIFT=116  SCORE=0.41 [REGULAR]
2026-01-09 05:25:25,719 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0504.jpg
2026-01-09 05:25:25,719 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0509.jpg
2026-01-09 05:25:25,719 [INFO]        → TIER 5: SIFT LOW (116 ≤ 150) - different angle, likely keep
2026-01-09 05:25:25,774 [INFO]        -> pHash check (SIFT said keep): avg=0.568
2026-01-09 05:25:25,829 [INFO]        -> pHash check (SIFT said keep): avg=0.568
2026-01-09 05:25:27,422 [INFO]   • 0509 ↔ 0514 : MTB=60.5  Edge=14.6  SSIM=14.2  CLIP=90.9  PDQ=108  🔥SIFT=130  SCORE=0.45 [REGULAR]
2026-01-09 05:25:27,423 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0509.jpg
2026-01-09 05:25:27,423 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0514.jpg
2026-01-09 05:25:27,423 [INFO]        → TIER 5: SIFT LOW (130 ≤ 150) - different angle, likely keep
2026-01-09 05:25:27,472 [INFO]        -> pHash check (SIFT said keep): avg=0.589
2026-01-09 05:25:27,519 [INFO]        -> pHash check (SIFT said keep): avg=0.589
2026-01-09 05:25:29,186 [INFO]   • 0514 ↔ 0519 : MTB=61.5  Edge=13.7  SSIM=16.9  CLIP=92.3  PDQ=112  🔥SIFT=159  SCORE=0.46 [REGULAR]
2026-01-09 05:25:29,186 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0514.jpg
2026-01-09 05:25:29,186 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0519.jpg
2026-01-09 05:25:29,186 [INFO]        → TIER 4: SIFT AMBIGUOUS (159 in 150-300) - checking very strong composite
2026-01-09 05:25:29,186 [INFO]        → Composite score 0.46 ≤ 0.65, KEEP
2026-01-09 05:25:29,237 [INFO]        -> pHash check (SIFT said keep): avg=0.677
2026-01-09 05:25:29,283 [INFO]        -> pHash check (SIFT said keep): avg=0.677
2026-01-09 05:25:31,086 [INFO]   • 0519 ↔ 0524 : MTB=52.2  Edge=17.3  SSIM=4.4  CLIP=82.5  PDQ=124  🔥SIFT=93  SCORE=0.37 [REGULAR]
2026-01-09 05:25:31,088 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0519.jpg
2026-01-09 05:25:31,088 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0524.jpg
2026-01-09 05:25:31,088 [INFO]        → TIER 5: SIFT LOW (93 ≤ 150) - different angle, likely keep
2026-01-09 05:25:31,143 [INFO]        -> pHash check (SIFT said keep): avg=0.521
2026-01-09 05:25:31,195 [INFO]        -> pHash check (SIFT said keep): avg=0.521
2026-01-09 05:25:33,105 [INFO]   • 0524 ↔ 0529 : MTB=51.7  Edge=17.9  SSIM=4.0  CLIP=88.6  PDQ=122  🔥SIFT=41  SCORE=0.37 [REGULAR]
2026-01-09 05:25:33,105 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0524.jpg
2026-01-09 05:25:33,105 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0529.jpg
2026-01-09 05:25:33,107 [INFO]        → TIER 5: SIFT LOW (41 ≤ 150) - different angle, likely keep
2026-01-09 05:25:33,164 [INFO]        -> pHash check (SIFT said keep): avg=0.630
2026-01-09 05:25:33,213 [INFO]        -> pHash check (SIFT said keep): avg=0.630
2026-01-09 05:25:34,652 [INFO]   • 0529 ↔ 0534 : MTB=50.2  Edge=14.0  SSIM=4.7  CLIP=77.7  PDQ=128  🔥SIFT=48  SCORE=0.33 [REGULAR]
2026-01-09 05:25:34,652 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_2\0529.jpg
2026-01-09 05:25:34,652 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_2\0534.jpg
2026-01-09 05:25:34,653 [INFO]        → TIER 5: SIFT LOW (48 ≤ 150) - different angle, likely keep
2026-01-09 05:25:34,705 [INFO]        -> pHash check (SIFT said keep): avg=0.521
2026-01-09 05:25:34,756 [INFO]        -> pHash check (SIFT said keep): avg=0.521
2026-01-09 05:25:34,757 [INFO] [RESULT] stacks: 107 → 104
```
