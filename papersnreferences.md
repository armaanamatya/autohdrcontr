# Papers & References for Angle-Based Deduplication

This document lists key research directions relevant to your real-estate dedup problem, which is fundamentally about **relative camera pose** and **near-duplicate image detection**.

---

## 1. Geometry & Structure-from-Motion (SfM)

These works underpin the Tier 1 approach (SfM-style angle estimation).

- **Multiple View Geometry in Computer Vision – Hartley & Zisserman (Book)**  
  - Core references for:
    - Epipolar geometry.
    - Essential/Fundamental matrices.
    - Pose recovery from two views.
  - Relevant concepts:
    - Essential matrix \(E\) and its decomposition: \(E = [t]_x R\).
    - Cheirality check to pick correct (R, t).
    - Relationship between trace(R) and rotation angle.

- **SIFT – Lowe (2004)**  
  - “Distinctive Image Features from Scale-Invariant Keypoints.”
  - Foundation for SIFT descriptors, which you’re already using for augmentation/hard negatives.

- **RANSAC – Fischler & Bolles (1981)**  
  - “Random Sample Consensus.”
  - Robust model fitting in presence of outliers.
  - Matches how `cv2.findEssentialMat` is used with RANSAC.

Why they matter:

- They justify using SIFT + Essential Matrix + `recoverPose` as a sound geometric baseline.
- They give you theoretical backing if you write this up or compare methods.

---

## 2. Relative Pose Estimation with Deep Learning

These are most relevant if you push into Tier 2 (learning pose / pose-aware similarity).

- **Leveraging Image Matching Toward End-to-End Relative Camera Pose Regression (GRelPose)**  
  - Uses a feature matcher (e.g. LoFTR) as a front-end.
  - Learns to regress relative pose (rotation + translation).
  - Key idea: strong image matching + learned regression improves generalization.

- **Learning Relative Camera Pose with Geometry-Guided Uncertainty**  
  - Combines classical geometry and deep nets.
  - Uses uncertainty estimates to fuse different hypotheses.
  - Matches nicely with a hybrid approach where you trust geometry but learn to refine.

- **Camera Localization with Siamese Neural Networks using Iterative Relative Pose Estimation**  
  - Siamese architecture for pose.
  - Conceptually close to turning your DL2 Siamese into a pose regressor.

Why they matter:

- Provide architectural inspiration if you adapt DL2 to output pose or a geometry-aware embedding.
- Give you benchmarks and evaluation patterns for pose regression problems.

---

## 3. Near-Duplicate Detection / Forensics

While your duplicates are not exactly copy-move forgeries, these works are conceptually related:

- Region-based duplication detection (e.g., SIFT/SURF + matching + geometric verification).
- Often differ in the sense of “same region pasted within same image,” but the underlying detection (local features + geometric constraints) is similar to what you want across images.

Useful for:

- Ideas on robust features and thresholds.
- Handling illumination changes, partial overlaps, etc.

---

## 4. Practical Libraries and Systems

You already have some of these ideas implemented implicitly (e.g. via SIFT, VLMs). For geometry:

- **OpenCV**  
  - `SIFT_create`, `BFMatcher`, `findEssentialMat`, `recoverPose`.
  - Gives you everything you need for a simple Tier 1 prototype.

- **COLMAP / Theia / HLoc** (external tools)  
  - Full SfM and visual localization pipelines.
  - Overkill for pairwise dedup, but useful references for:
    - Parameter choices.
    - Robustness tricks (e.g., filtering matches, multi-stage RANSAC).
    - Benchmarks.

---

## 5. How to Use These References in Your Project

You do **not** need to reproduce full SOTA systems. Instead:

1. Use classical geometry papers to justify:
   - Why a simple SIFT + Essential Matrix + pose threshold is theoretically sound.
2. Use pose-regression papers to:
   - Inform architecture choices if you adapt DL2 beyond pure metric learning.
3. Use near-duplicate/forensics work to:
   - Understand failure modes and evaluation metrics.

If you later write this as a project report or blog:

- Frame the progression:
  1. CLIP / metric learning (semantic similarity) → limited because label is geometric.
  2. Geometry-only baseline (SfM-style) → more aligned with task.
  3. Learned pose / hybrid models → combining strengths of both worlds.

That gives a clean narrative for “why angle-based deduplication” is the right framing for your problem.

---
