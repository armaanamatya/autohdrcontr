# test_1 - Option C (SIFT + pHash)

**Date:** 2026-01-09 05:22:08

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
| 004 | 009 | 50.3 | 10.6 | 9.2 | 91.8 | 120 | 797 | 0.71 | DROP (SIFT HIGH (797) + composite 0.71 + pHash=0.531 (weak-but-strong-sift) + pHash=0.531 (weak-but-strong-sift)) | |
| 009 | 014 | 51.4 | 9.6 | 11.1 | 86.0 | 132 | 181 | 0.42 | KEEP (PDQ >= 125) | |
| 014 | 019 | 58.5 | 7.9 | 13.3 | 76.8 | 126 | 158 | 0.39 | KEEP (PDQ >= 125) | |
| 019 | 024 | 64.8 | 5.3 | 21.7 | 94.9 | 132 | 503 | 0.61 | DROP (SIFT HIGH (503) + composite 0.61 + pHash=0.641 (likely-dup) + pHash=0.641 (likely-dup)) | |
| 024 | 029 | 60.4 | 6.1 | 17.6 | 88.3 | 122 | 157 | 0.44 | KEEP (SIFT ambiguous but score 0.44 ≤ 0.65) | |
| 029 | 034 | 64.7 | 5.6 | 21.8 | 89.0 | 122 | 122 | 0.43 | KEEP (SIFT ≤ 150 (different angle)) | |
| 034 | 039 | 61.9 | 4.7 | 27.4 | 92.1 | 148 | 128 | 0.44 | KEEP (SIFT ≤ 150 (different angle)) | |
| 039 | 044_duplicate | 60.2 | 6.8 | 21.1 | 97.8 | 138 | 240 | 0.50 | KEEP (PDQ >= 125) | |
| 044_duplicate | 049 | 67.1 | 5.6 | 28.6 | 96.2 | 116 | 818 | 0.76 | DROP (SIFT VERY HIGH (818) + pHash=0.786 (very-similar) + pHash=0.786 (very-similar)) | |
| 049 | 054 | 58.3 | 5.8 | 24.6 | 90.9 | 114 | 100 | 0.43 | KEEP (SIFT ≤ 150 (different angle)) | |
| 054 | 059 | 63.7 | 5.1 | 22.6 | 92.4 | 120 | 316 | 0.53 | KEEP (SIFT med-high but score 0.53 ≤ 0.60) | |
| 059 | 064 | 57.3 | 3.8 | 23.7 | 94.5 | 124 | 144 | 0.45 | KEEP (SIFT ≤ 150 (different angle)) | |
| 064 | 069 | 52.2 | 3.3 | 23.9 | 90.7 | 126 | 44 | 0.38 | KEEP (SIFT ≤ 150 (different angle)) | |
| 069 | 074 | 57.5 | 5.0 | 20.5 | 91.5 | 128 | 242 | 0.48 | KEEP (PDQ >= 125) | |
| 074 | 079 | 57.3 | 3.1 | 15.8 | 87.6 | 112 | 118 | 0.42 | KEEP (SIFT ≤ 150 (different angle)) | |
| 079 | 084 | 59.2 | 3.9 | 21.5 | 92.1 | 126 | 336 | 0.52 | KEEP (SIFT med-high but score 0.52 ≤ 0.60) | |
| 084 | 089 | 57.9 | 2.8 | 14.1 | 95.1 | 146 | 114 | 0.43 | KEEP (SIFT ≤ 150 (different angle)) | |
| 089 | 094 | 51.0 | 3.9 | 18.8 | 87.9 | 142 | 90 | 0.39 | KEEP (SIFT ≤ 150 (different angle)) | |
| 094 | 099 | 41.4 | 1.0 | 26.7 | 81.0 | 124 | 28 | 0.33 | KEEP (SIFT ≤ 150 (different angle)) | |
| 099 | 104 | 70.5 | 2.8 | 37.4 | 95.4 | 120 | 66 | 0.45 | KEEP (SIFT ≤ 150 (different angle)) | |
| 104 | 109 | 72.6 | 3.9 | 36.1 | 95.7 | 118 | 55 | 0.45 | KEEP (SIFT ≤ 150 (different angle)) | |
| 109 | 114 | 42.3 | 2.5 | 28.2 | 84.7 | 128 | 77 | 0.37 | KEEP (SIFT ≤ 150 (different angle)) | |
| 114 | 119 | 55.7 | 3.5 | 19.8 | 95.5 | 130 | 54 | 0.40 | KEEP (SIFT ≤ 150 (different angle)) | |
| 119 | 124 | 54.1 | 3.3 | 21.2 | 90.6 | 122 | 94 | 0.41 | KEEP (SIFT ≤ 150 (different angle)) | |
| 124 | 129 | 47.5 | 1.1 | 34.9 | 86.5 | 114 | 45 | 0.38 | KEEP (SIFT ≤ 150 (different angle)) | |
| 129 | 134 | 54.0 | 2.1 | 40.8 | 84.2 | 124 | 41 | 0.37 | KEEP (SIFT ≤ 150 (different angle)) | |
| 134 | 139 | 69.0 | 4.6 | 37.8 | 96.2 | 146 | 33 | 0.43 | KEEP (SIFT ≤ 150 (different angle)) | |
| 139 | 144 | 48.0 | 1.9 | 30.1 | 84.8 | 134 | 53 | 0.36 | KEEP (SIFT ≤ 150 (different angle)) | |
| 144 | 149_duplicate | 53.0 | 2.4 | 34.2 | 94.1 | 126 | 35 | 0.39 | KEEP (SIFT ≤ 150 (different angle)) | |
| 149_duplicate | 154 | 68.5 | 8.6 | 20.0 | 97.3 | 124 | 504 | 0.63 | DROP (SIFT HIGH (504) + composite 0.63 + pHash=0.656 (likely-dup) + pHash=0.656 (likely-dup)) | |
| 154 | 159_duplicate | 47.0 | 2.7 | 25.5 | 84.8 | 126 | 74 | 0.37 | KEEP (SIFT ≤ 150 (different angle)) | |
| 159_duplicate | 164 | 65.3 | 1.8 | 26.5 | 98.4 | 122 | 186 | 0.49 | KEEP (SIFT ambiguous but score 0.49 ≤ 0.65) | |

## Summary

- **Input:** 33 groups
- **Output:** 29 groups
- **Duplicates removed:** 4

## Terminal Output

```
2026-01-09 05:21:05,735 [INFO] [STEP] Pre-computing metrics for 33 middles…
2026-01-09 05:21:08,242 [INFO] CLIP model loaded on CPU (CUDA not available)
2026-01-09 05:21:11,395 [INFO] [STEP] SIFT-focused dedup (full_scan=False)
2026-01-09 05:21:14,397 [INFO]   • 004 ↔ 009 : MTB=50.3  Edge=10.6  SSIM=9.2  CLIP=91.8  PDQ=120  🔥SIFT=797  SCORE=0.71 [REGULAR]
2026-01-09 05:21:14,399 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_1\004.jpg
2026-01-09 05:21:14,399 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_1\009.jpg
2026-01-09 05:21:14,399 [INFO]        → TIER 2: SIFT HIGH (797 > 500) - checking composite
2026-01-09 05:21:14,400 [INFO]        → Composite score 0.71 > 0.55, DROP
2026-01-09 05:21:14,500 [INFO]        -> pHash validation: avg=0.531 (p=0.469, a=0.578, d=0.547)
2026-01-09 05:21:14,500 [INFO]        -> pHash WEAK but SIFT VERY STRONG (>600): Accepting
2026-01-09 05:21:14,597 [INFO]        -> pHash validation: avg=0.531 (p=0.469, a=0.578, d=0.547)
2026-01-09 05:21:14,597 [INFO]        -> pHash WEAK but SIFT VERY STRONG (>600): Accepting
2026-01-09 05:21:14,599 [INFO]        → DROPPING stack 004 (UUID: unknown) [REGULAR]   ΔMTB=0.0  ΔEdge=0.0  ΔSSIM=0.0  ΔCLIP=0.0  ΔPDQ_HD=+0  ΔSCORE=0.00  (means MTB=50.3 Edge=10.6 SSIM=9.2 CLIP=91.8 PDQ_HD=120 SCORE=0.71)
2026-01-09 05:21:14,599 [INFO]        → Triggered by: SIFT_HIGH(797>500)+SCORE(0.71>0.55)
2026-01-09 05:21:14,599 [INFO]        → Dropped image: C:\Users\Armaan\Desktop\autohdrtask1\test_1\004.jpg
2026-01-09 05:21:17,798 [INFO]   • 009 ↔ 014 : MTB=51.4  Edge=9.6  SSIM=11.1  CLIP=86.0  PDQ=132  🔥SIFT=181  SCORE=0.42 [REGULAR]
2026-01-09 05:21:17,798 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_1\009.jpg
2026-01-09 05:21:17,798 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_1\014.jpg
2026-01-09 05:21:17,798 [INFO]        → TIER 4: SIFT AMBIGUOUS (181 in 150-300) - checking very strong composite
2026-01-09 05:21:17,899 [INFO]        -> pHash check (SIFT said keep): avg=0.396
2026-01-09 05:21:17,999 [INFO]        -> pHash check (SIFT said keep): avg=0.396
2026-01-09 05:21:20,645 [INFO]   • 014 ↔ 019 : MTB=58.5  Edge=7.9  SSIM=13.3  CLIP=76.8  PDQ=126  🔥SIFT=158  SCORE=0.39 [REGULAR]
2026-01-09 05:21:20,645 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_1\014.jpg
2026-01-09 05:21:20,645 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_1\019.jpg
2026-01-09 05:21:20,645 [INFO]        → TIER 4: SIFT AMBIGUOUS (158 in 150-300) - checking very strong composite
2026-01-09 05:21:20,752 [INFO]        -> pHash check (SIFT said keep): avg=0.635
2026-01-09 05:21:20,858 [INFO]        -> pHash check (SIFT said keep): avg=0.635
2026-01-09 05:21:23,331 [INFO]   • 019 ↔ 024 : MTB=64.8  Edge=5.3  SSIM=21.7  CLIP=94.9  PDQ=132  🔥SIFT=503  SCORE=0.61 [REGULAR]
2026-01-09 05:21:23,331 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_1\019.jpg
2026-01-09 05:21:23,331 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_1\024.jpg
2026-01-09 05:21:23,331 [INFO]        → TIER 2: SIFT HIGH (503 > 500) - checking composite
2026-01-09 05:21:23,332 [INFO]        → Composite score 0.61 > 0.55, DROP
2026-01-09 05:21:23,430 [INFO]        -> pHash validation: avg=0.641 (p=0.500, a=0.828, d=0.594)
2026-01-09 05:21:23,430 [INFO]        -> pHash CONFIRMS (>0.60 + SIFT>400): Likely duplicate
2026-01-09 05:21:23,529 [INFO]        -> pHash validation: avg=0.641 (p=0.500, a=0.828, d=0.594)
2026-01-09 05:21:23,530 [INFO]        -> pHash CONFIRMS (>0.60 + SIFT>400): Likely duplicate
2026-01-09 05:21:23,530 [INFO]        → DROPPING stack 019 (UUID: unknown) [REGULAR]   ΔMTB=8.5  ΔEdge=-3.0  ΔSSIM=7.9  ΔCLIP=7.5  ΔPDQ_HD=+4  ΔSCORE=0.08  (means MTB=56.3 Edge=8.4 SSIM=13.8 CLIP=87.4 PDQ_HD=128 SCORE=0.53)
2026-01-09 05:21:23,530 [INFO]        → Triggered by: SIFT_HIGH(503>500)+SCORE(0.61>0.55)
2026-01-09 05:21:23,530 [INFO]        → Dropped image: C:\Users\Armaan\Desktop\autohdrtask1\test_1\019.jpg
2026-01-09 05:21:25,429 [INFO]   • 024 ↔ 029 : MTB=60.4  Edge=6.1  SSIM=17.6  CLIP=88.3  PDQ=122  🔥SIFT=157  SCORE=0.44 [REGULAR]
2026-01-09 05:21:25,429 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_1\024.jpg
2026-01-09 05:21:25,429 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_1\029.jpg
2026-01-09 05:21:25,429 [INFO]        → TIER 4: SIFT AMBIGUOUS (157 in 150-300) - checking very strong composite
2026-01-09 05:21:25,429 [INFO]        → Composite score 0.44 ≤ 0.65, KEEP
2026-01-09 05:21:25,530 [INFO]        -> pHash check (SIFT said keep): avg=0.625
2026-01-09 05:21:25,629 [INFO]        -> pHash check (SIFT said keep): avg=0.625
2026-01-09 05:21:27,307 [INFO]   • 029 ↔ 034 : MTB=64.7  Edge=5.6  SSIM=21.8  CLIP=89.0  PDQ=122  🔥SIFT=122  SCORE=0.43 [REGULAR]
2026-01-09 05:21:27,307 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_1\029.jpg
2026-01-09 05:21:27,307 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_1\034.jpg
2026-01-09 05:21:27,307 [INFO]        → TIER 5: SIFT LOW (122 ≤ 150) - different angle, likely keep
2026-01-09 05:21:27,406 [INFO]        -> pHash check (SIFT said keep): avg=0.620
2026-01-09 05:21:27,504 [INFO]        -> pHash check (SIFT said keep): avg=0.620
2026-01-09 05:21:29,136 [INFO]   • 034 ↔ 039 : MTB=61.9  Edge=4.7  SSIM=27.4  CLIP=92.1  PDQ=148  🔥SIFT=128  SCORE=0.44 [REGULAR]
2026-01-09 05:21:29,138 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_1\034.jpg
2026-01-09 05:21:29,138 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_1\039.jpg
2026-01-09 05:21:29,138 [INFO]        → TIER 5: SIFT LOW (128 ≤ 150) - different angle, likely keep
2026-01-09 05:21:29,239 [INFO]        -> pHash check (SIFT said keep): avg=0.620
2026-01-09 05:21:29,334 [INFO]        -> pHash check (SIFT said keep): avg=0.620
2026-01-09 05:21:30,952 [INFO]   • 039 ↔ 044_duplicate : MTB=60.2  Edge=6.8  SSIM=21.1  CLIP=97.8  PDQ=138  🔥SIFT=240  SCORE=0.50 [REGULAR]
2026-01-09 05:21:30,954 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_1\039.jpg
2026-01-09 05:21:30,954 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_1\044_duplicate.jpg
2026-01-09 05:21:30,954 [INFO]        → TIER 4: SIFT AMBIGUOUS (240 in 150-300) - checking very strong composite
2026-01-09 05:21:31,055 [INFO]        -> pHash check (SIFT said keep): avg=0.448
2026-01-09 05:21:31,151 [INFO]        -> pHash check (SIFT said keep): avg=0.448
2026-01-09 05:21:33,083 [INFO]   • 044_duplicate ↔ 049 : MTB=67.1  Edge=5.6  SSIM=28.6  CLIP=96.2  PDQ=116  🔥SIFT=818  SCORE=0.76 [REGULAR]
2026-01-09 05:21:33,083 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_1\044_duplicate.jpg
2026-01-09 05:21:33,083 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_1\049.jpg
2026-01-09 05:21:33,083 [INFO]        → TIER 1: SIFT VERY HIGH (818 > 800) - auto drop
2026-01-09 05:21:33,182 [INFO]        -> pHash validation: avg=0.786 (p=0.781, a=0.812, d=0.766)
2026-01-09 05:21:33,182 [INFO]        -> pHash CONFIRMS (>0.75): Very similar images
2026-01-09 05:21:33,278 [INFO]        -> pHash validation: avg=0.786 (p=0.781, a=0.812, d=0.766)
2026-01-09 05:21:33,278 [INFO]        -> pHash CONFIRMS (>0.75): Very similar images
2026-01-09 05:21:33,279 [INFO]        → DROPPING stack 044_duplicate (UUID: unknown) [REGULAR]   ΔMTB=7.2  ΔEdge=-1.4  ΔSSIM=9.5  ΔCLIP=5.9  ΔPDQ_HD=-12  ΔSCORE=0.24  (means MTB=59.9 Edge=6.9 SSIM=19.1 CLIP=90.3 PDQ_HD=128 SCORE=0.52)
2026-01-09 05:21:33,279 [INFO]        → Triggered by: SIFT_VERY_HIGH(818>800)
2026-01-09 05:21:33,279 [INFO]        → Dropped image: C:\Users\Armaan\Desktop\autohdrtask1\test_1\044_duplicate.jpg
2026-01-09 05:21:34,853 [INFO]   • 049 ↔ 054 : MTB=58.3  Edge=5.8  SSIM=24.6  CLIP=90.9  PDQ=114  🔥SIFT=100  SCORE=0.43 [REGULAR]
2026-01-09 05:21:34,854 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_1\049.jpg
2026-01-09 05:21:34,854 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_1\054.jpg
2026-01-09 05:21:34,854 [INFO]        → TIER 5: SIFT LOW (100 ≤ 150) - different angle, likely keep
2026-01-09 05:21:34,952 [INFO]        -> pHash check (SIFT said keep): avg=0.641
2026-01-09 05:21:35,053 [INFO]        -> pHash check (SIFT said keep): avg=0.641
2026-01-09 05:21:36,483 [INFO]   • 054 ↔ 059 : MTB=63.7  Edge=5.1  SSIM=22.6  CLIP=92.4  PDQ=120  🔥SIFT=316  SCORE=0.53 [REGULAR]
2026-01-09 05:21:36,483 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_1\054.jpg
2026-01-09 05:21:36,484 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_1\059.jpg
2026-01-09 05:21:36,484 [INFO]        → TIER 3: SIFT MED-HIGH (316 in 300-500) - checking strong composite
2026-01-09 05:21:36,484 [INFO]        → Composite score 0.53 ≤ 0.60, KEEP
2026-01-09 05:21:36,580 [INFO]        -> pHash check (SIFT said keep): avg=0.698
2026-01-09 05:21:36,675 [INFO]        -> pHash check (SIFT said keep): avg=0.698
2026-01-09 05:21:38,114 [INFO]   • 059 ↔ 064 : MTB=57.3  Edge=3.8  SSIM=23.7  CLIP=94.5  PDQ=124  🔥SIFT=144  SCORE=0.45 [REGULAR]
2026-01-09 05:21:38,114 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_1\059.jpg
2026-01-09 05:21:38,114 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_1\064.jpg
2026-01-09 05:21:38,115 [INFO]        → TIER 5: SIFT LOW (144 ≤ 150) - different angle, likely keep
2026-01-09 05:21:38,207 [INFO]        -> pHash check (SIFT said keep): avg=0.635
2026-01-09 05:21:38,303 [INFO]        -> pHash check (SIFT said keep): avg=0.635
2026-01-09 05:21:39,791 [INFO]   • 064 ↔ 069 : MTB=52.2  Edge=3.3  SSIM=23.9  CLIP=90.7  PDQ=126  🔥SIFT=44  SCORE=0.38 [REGULAR]
2026-01-09 05:21:39,791 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_1\064.jpg
2026-01-09 05:21:39,791 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_1\069.jpg
2026-01-09 05:21:39,791 [INFO]        → TIER 5: SIFT LOW (44 ≤ 150) - different angle, likely keep
2026-01-09 05:21:39,894 [INFO]        -> pHash check (SIFT said keep): avg=0.583
2026-01-09 05:21:39,989 [INFO]        -> pHash check (SIFT said keep): avg=0.583
2026-01-09 05:21:41,440 [INFO]   • 069 ↔ 074 : MTB=57.5  Edge=5.0  SSIM=20.5  CLIP=91.5  PDQ=128  🔥SIFT=242  SCORE=0.48 [REGULAR]
2026-01-09 05:21:41,440 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_1\069.jpg
2026-01-09 05:21:41,440 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_1\074.jpg
2026-01-09 05:21:41,442 [INFO]        → TIER 4: SIFT AMBIGUOUS (242 in 150-300) - checking very strong composite
2026-01-09 05:21:41,547 [INFO]        -> pHash check (SIFT said keep): avg=0.510
2026-01-09 05:21:41,649 [INFO]        -> pHash check (SIFT said keep): avg=0.510
2026-01-09 05:21:43,116 [INFO]   • 074 ↔ 079 : MTB=57.3  Edge=3.1  SSIM=15.8  CLIP=87.6  PDQ=112  🔥SIFT=118  SCORE=0.42 [REGULAR]
2026-01-09 05:21:43,117 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_1\074.jpg
2026-01-09 05:21:43,117 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_1\079.jpg
2026-01-09 05:21:43,117 [INFO]        → TIER 5: SIFT LOW (118 ≤ 150) - different angle, likely keep
2026-01-09 05:21:43,214 [INFO]        -> pHash check (SIFT said keep): avg=0.620
2026-01-09 05:21:43,311 [INFO]        -> pHash check (SIFT said keep): avg=0.620
2026-01-09 05:21:44,744 [INFO]   • 079 ↔ 084 : MTB=59.2  Edge=3.9  SSIM=21.5  CLIP=92.1  PDQ=126  🔥SIFT=336  SCORE=0.52 [REGULAR]
2026-01-09 05:21:44,744 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_1\079.jpg
2026-01-09 05:21:44,745 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_1\084.jpg
2026-01-09 05:21:44,745 [INFO]        → TIER 3: SIFT MED-HIGH (336 in 300-500) - checking strong composite
2026-01-09 05:21:44,745 [INFO]        → Composite score 0.52 ≤ 0.60, KEEP
2026-01-09 05:21:44,838 [INFO]        -> pHash check (SIFT said keep): avg=0.583
2026-01-09 05:21:44,932 [INFO]        -> pHash check (SIFT said keep): avg=0.583
2026-01-09 05:21:46,315 [INFO]   • 084 ↔ 089 : MTB=57.9  Edge=2.8  SSIM=14.1  CLIP=95.1  PDQ=146  🔥SIFT=114  SCORE=0.43 [REGULAR]
2026-01-09 05:21:46,315 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_1\084.jpg
2026-01-09 05:21:46,315 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_1\089.jpg
2026-01-09 05:21:46,316 [INFO]        → TIER 5: SIFT LOW (114 ≤ 150) - different angle, likely keep
2026-01-09 05:21:46,417 [INFO]        -> pHash check (SIFT said keep): avg=0.547
2026-01-09 05:21:46,511 [INFO]        -> pHash check (SIFT said keep): avg=0.547
2026-01-09 05:21:47,869 [INFO]   • 089 ↔ 094 : MTB=51.0  Edge=3.9  SSIM=18.8  CLIP=87.9  PDQ=142  🔥SIFT=90  SCORE=0.39 [REGULAR]
2026-01-09 05:21:47,870 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_1\089.jpg
2026-01-09 05:21:47,870 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_1\094.jpg
2026-01-09 05:21:47,870 [INFO]        → TIER 5: SIFT LOW (90 ≤ 150) - different angle, likely keep
2026-01-09 05:21:47,963 [INFO]        -> pHash check (SIFT said keep): avg=0.542
2026-01-09 05:21:48,053 [INFO]        -> pHash check (SIFT said keep): avg=0.542
2026-01-09 05:21:49,384 [INFO]   • 094 ↔ 099 : MTB=41.4  Edge=1.0  SSIM=26.7  CLIP=81.0  PDQ=124  🔥SIFT=28  SCORE=0.33 [REGULAR]
2026-01-09 05:21:49,384 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_1\094.jpg
2026-01-09 05:21:49,385 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_1\099.jpg
2026-01-09 05:21:49,385 [INFO]        → TIER 5: SIFT LOW (28 ≤ 150) - different angle, likely keep
2026-01-09 05:21:49,483 [INFO]        -> pHash check (SIFT said keep): avg=0.526
2026-01-09 05:21:49,575 [INFO]        -> pHash check (SIFT said keep): avg=0.526
2026-01-09 05:21:50,880 [INFO]   • 099 ↔ 104 : MTB=70.5  Edge=2.8  SSIM=37.4  CLIP=95.4  PDQ=120  🔥SIFT=66  SCORE=0.45 [REGULAR]
2026-01-09 05:21:50,880 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_1\099.jpg
2026-01-09 05:21:50,880 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_1\104.jpg
2026-01-09 05:21:50,880 [INFO]        → TIER 5: SIFT LOW (66 ≤ 150) - different angle, likely keep
2026-01-09 05:21:50,977 [INFO]        -> pHash check (SIFT said keep): avg=0.589
2026-01-09 05:21:51,073 [INFO]        -> pHash check (SIFT said keep): avg=0.589
2026-01-09 05:21:52,364 [INFO]   • 104 ↔ 109 : MTB=72.6  Edge=3.9  SSIM=36.1  CLIP=95.7  PDQ=118  🔥SIFT=55  SCORE=0.45 [REGULAR]
2026-01-09 05:21:52,365 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_1\104.jpg
2026-01-09 05:21:52,365 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_1\109.jpg
2026-01-09 05:21:52,365 [INFO]        → TIER 5: SIFT LOW (55 ≤ 150) - different angle, likely keep
2026-01-09 05:21:52,463 [INFO]        -> pHash check (SIFT said keep): avg=0.667
2026-01-09 05:21:52,560 [INFO]        -> pHash check (SIFT said keep): avg=0.667
2026-01-09 05:21:53,873 [INFO]   • 109 ↔ 114 : MTB=42.3  Edge=2.5  SSIM=28.2  CLIP=84.7  PDQ=128  🔥SIFT=77  SCORE=0.37 [REGULAR]
2026-01-09 05:21:53,873 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_1\109.jpg
2026-01-09 05:21:53,873 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_1\114.jpg
2026-01-09 05:21:53,873 [INFO]        → TIER 5: SIFT LOW (77 ≤ 150) - different angle, likely keep
2026-01-09 05:21:53,974 [INFO]        -> pHash check (SIFT said keep): avg=0.448
2026-01-09 05:21:54,065 [INFO]        -> pHash check (SIFT said keep): avg=0.448
2026-01-09 05:21:55,371 [INFO]   • 114 ↔ 119 : MTB=55.7  Edge=3.5  SSIM=19.8  CLIP=95.5  PDQ=130  🔥SIFT=54  SCORE=0.40 [REGULAR]
2026-01-09 05:21:55,371 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_1\114.jpg
2026-01-09 05:21:55,371 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_1\119.jpg
2026-01-09 05:21:55,371 [INFO]        → TIER 5: SIFT LOW (54 ≤ 150) - different angle, likely keep
2026-01-09 05:21:55,468 [INFO]        -> pHash check (SIFT said keep): avg=0.594
2026-01-09 05:21:55,566 [INFO]        -> pHash check (SIFT said keep): avg=0.594
2026-01-09 05:21:56,814 [INFO]   • 119 ↔ 124 : MTB=54.1  Edge=3.3  SSIM=21.2  CLIP=90.6  PDQ=122  🔥SIFT=94  SCORE=0.41 [REGULAR]
2026-01-09 05:21:56,814 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_1\119.jpg
2026-01-09 05:21:56,814 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_1\124.jpg
2026-01-09 05:21:56,814 [INFO]        → TIER 5: SIFT LOW (94 ≤ 150) - different angle, likely keep
2026-01-09 05:21:56,909 [INFO]        -> pHash check (SIFT said keep): avg=0.526
2026-01-09 05:21:57,001 [INFO]        -> pHash check (SIFT said keep): avg=0.526
2026-01-09 05:21:58,163 [INFO]   • 124 ↔ 129 : MTB=47.5  Edge=1.1  SSIM=34.9  CLIP=86.5  PDQ=114  🔥SIFT=45  SCORE=0.38 [REGULAR]
2026-01-09 05:21:58,163 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_1\124.jpg
2026-01-09 05:21:58,165 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_1\129.jpg
2026-01-09 05:21:58,165 [INFO]        → TIER 5: SIFT LOW (45 ≤ 150) - different angle, likely keep
2026-01-09 05:21:58,261 [INFO]        -> pHash check (SIFT said keep): avg=0.469
2026-01-09 05:21:58,342 [INFO]        -> pHash check (SIFT said keep): avg=0.469
2026-01-09 05:21:59,564 [INFO]   • 129 ↔ 134 : MTB=54.0  Edge=2.1  SSIM=40.8  CLIP=84.2  PDQ=124  🔥SIFT=41  SCORE=0.37 [REGULAR]
2026-01-09 05:21:59,564 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_1\129.jpg
2026-01-09 05:21:59,564 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_1\134.jpg
2026-01-09 05:21:59,564 [INFO]        → TIER 5: SIFT LOW (41 ≤ 150) - different angle, likely keep
2026-01-09 05:21:59,664 [INFO]        -> pHash check (SIFT said keep): avg=0.547
2026-01-09 05:21:59,764 [INFO]        -> pHash check (SIFT said keep): avg=0.547
2026-01-09 05:22:01,124 [INFO]   • 134 ↔ 139 : MTB=69.0  Edge=4.6  SSIM=37.8  CLIP=96.2  PDQ=146  🔥SIFT=33  SCORE=0.43 [REGULAR]
2026-01-09 05:22:01,125 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_1\134.jpg
2026-01-09 05:22:01,125 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_1\139.jpg
2026-01-09 05:22:01,125 [INFO]        → TIER 5: SIFT LOW (33 ≤ 150) - different angle, likely keep
2026-01-09 05:22:01,226 [INFO]        -> pHash check (SIFT said keep): avg=0.573
2026-01-09 05:22:01,324 [INFO]        -> pHash check (SIFT said keep): avg=0.573
2026-01-09 05:22:02,672 [INFO]   • 139 ↔ 144 : MTB=48.0  Edge=1.9  SSIM=30.1  CLIP=84.8  PDQ=134  🔥SIFT=53  SCORE=0.36 [REGULAR]
2026-01-09 05:22:02,672 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_1\139.jpg
2026-01-09 05:22:02,672 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_1\144.jpg
2026-01-09 05:22:02,672 [INFO]        → TIER 5: SIFT LOW (53 ≤ 150) - different angle, likely keep
2026-01-09 05:22:02,770 [INFO]        -> pHash check (SIFT said keep): avg=0.469
2026-01-09 05:22:02,867 [INFO]        -> pHash check (SIFT said keep): avg=0.469
2026-01-09 05:22:04,183 [INFO]   • 144 ↔ 149_duplicate : MTB=53.0  Edge=2.4  SSIM=34.2  CLIP=94.1  PDQ=126  🔥SIFT=35  SCORE=0.39 [REGULAR]
2026-01-09 05:22:04,183 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_1\144.jpg
2026-01-09 05:22:04,183 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_1\149_duplicate.jpg
2026-01-09 05:22:04,183 [INFO]        → TIER 5: SIFT LOW (35 ≤ 150) - different angle, likely keep
2026-01-09 05:22:04,271 [INFO]        -> pHash check (SIFT said keep): avg=0.562
2026-01-09 05:22:04,368 [INFO]        -> pHash check (SIFT said keep): avg=0.562
2026-01-09 05:22:05,688 [INFO]   • 149_duplicate ↔ 154 : MTB=68.5  Edge=8.6  SSIM=20.0  CLIP=97.3  PDQ=124  🔥SIFT=504  SCORE=0.63 [REGULAR]
2026-01-09 05:22:05,688 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_1\149_duplicate.jpg
2026-01-09 05:22:05,688 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_1\154.jpg
2026-01-09 05:22:05,688 [INFO]        → TIER 2: SIFT HIGH (504 > 500) - checking composite
2026-01-09 05:22:05,688 [INFO]        → Composite score 0.63 > 0.55, DROP
2026-01-09 05:22:05,780 [INFO]        -> pHash validation: avg=0.656 (p=0.562, a=0.688, d=0.719)
2026-01-09 05:22:05,780 [INFO]        -> pHash CONFIRMS (>0.60 + SIFT>400): Likely duplicate
2026-01-09 05:22:05,870 [INFO]        -> pHash validation: avg=0.656 (p=0.562, a=0.688, d=0.719)
2026-01-09 05:22:05,870 [INFO]        -> pHash CONFIRMS (>0.60 + SIFT>400): Likely duplicate
2026-01-09 05:22:05,870 [INFO]        → DROPPING stack 149_duplicate (UUID: unknown) [REGULAR]   ΔMTB=10.8  ΔEdge=4.0  ΔSSIM=-4.2  ΔCLIP=6.6  ΔPDQ_HD=-3  ΔSCORE=0.17  (means MTB=57.7 Edge=4.6 SSIM=24.2 CLIP=90.7 PDQ_HD=127 SCORE=0.46)
2026-01-09 05:22:05,870 [INFO]        → Triggered by: SIFT_HIGH(504>500)+SCORE(0.63>0.55)
2026-01-09 05:22:05,870 [INFO]        → Dropped image: C:\Users\Armaan\Desktop\autohdrtask1\test_1\149_duplicate.jpg
2026-01-09 05:22:07,154 [INFO]   • 154 ↔ 159_duplicate : MTB=47.0  Edge=2.7  SSIM=25.5  CLIP=84.8  PDQ=126  🔥SIFT=74  SCORE=0.37 [REGULAR]
2026-01-09 05:22:07,154 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_1\154.jpg
2026-01-09 05:22:07,154 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_1\159_duplicate.jpg
2026-01-09 05:22:07,154 [INFO]        → TIER 5: SIFT LOW (74 ≤ 150) - different angle, likely keep
2026-01-09 05:22:07,246 [INFO]        -> pHash check (SIFT said keep): avg=0.589
2026-01-09 05:22:07,338 [INFO]        -> pHash check (SIFT said keep): avg=0.589
2026-01-09 05:22:08,594 [INFO]   • 159_duplicate ↔ 164 : MTB=65.3  Edge=1.8  SSIM=26.5  CLIP=98.4  PDQ=122  🔥SIFT=186  SCORE=0.49 [REGULAR]
2026-01-09 05:22:08,595 [INFO]      Comparing: C:\Users\Armaan\Desktop\autohdrtask1\test_1\159_duplicate.jpg
2026-01-09 05:22:08,595 [INFO]      With:      C:\Users\Armaan\Desktop\autohdrtask1\test_1\164.jpg
2026-01-09 05:22:08,595 [INFO]        → TIER 4: SIFT AMBIGUOUS (186 in 150-300) - checking very strong composite
2026-01-09 05:22:08,595 [INFO]        → Composite score 0.49 ≤ 0.65, KEEP
2026-01-09 05:22:08,686 [INFO]        -> pHash check (SIFT said keep): avg=0.703
2026-01-09 05:22:08,778 [INFO]        -> pHash check (SIFT said keep): avg=0.703
2026-01-09 05:22:08,778 [INFO] [RESULT] stacks: 33 → 29
```
