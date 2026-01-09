# Future Options: Achieving P>95%, R>80%

**Current Status:**
- VLM (GPT-4 Vision): P=68.2%, R=50.0%, F1=57.7%
- Option 1-4-5 (SIFT): P=52.8%, R=63.3%, F1=57.6%
- Best Ensemble: Union (OR) → P=53.5%, R=76.7%, F1=63.0%

**Goal:** Precision ≥ 95% (FDR ≤ 5%), Recall ≥ 80%

**Gap Analysis:**
- Need +27% precision improvement
- Need +30% recall improvement
- Current combinations don't work because both base models are too weak

---

## Phase 1: Improve Base Models (Priority)

### Option A: Improve VLM Prompting ⭐ EASIEST WIN

**Why:** Current VLM is significantly underperforming. Better prompts can dramatically improve both precision and recall.

**Current Issues:**
- VLM missed all duplicates in test_2 (0% recall)
- VLM has false positives (e.g., `079.jpg` in test_1)
- Confidence scores don't seem reliable

**Actions:**

1. **Add Few-Shot Examples in Prompt**
   ```
   Example 1 - DUPLICATE:
   Image A: House front, 2pm, normal exposure
   Image B: Same house front, 2pm, HDR exposure
   Reason: Same camera position, same angle, only lighting differs → DUPLICATE

   Example 2 - NOT DUPLICATE:
   Image A: House front view
   Image B: House side view
   Reason: Different camera angle, different perspective → KEEP BOTH

   Example 3 - NOT DUPLICATE:
   Image A: Living room facing north
   Image B: Living room facing south
   Reason: Different compositions, different walls → KEEP BOTH
   ```

2. **More Specific Instructions**
   ```
   You are analyzing real estate photos for duplicate detection.

   Mark as DUPLICATE only if ALL conditions are met:
   - Same camera position (within 1 foot)
   - Same subject framing (same walls, same view)
   - Same angle (within 5 degrees)
   - Only differences: lighting, exposure, HDR processing, color grading

   Mark as DIFFERENT if ANY condition is true:
   - Camera moved to different position
   - Different angle (even 15 degrees counts)
   - Different room or different walls visible
   - Different composition (cropped differently)

   Common real estate scenarios:
   - HDR vs non-HDR of same shot = DUPLICATE
   - Burst mode photos from same position = DUPLICATE
   - Adjacent angles in room tour = DIFFERENT (keep both)
   ```

3. **Use Structured Output (JSON)**
   ```json
   {
     "is_duplicate": boolean,
     "confidence": 0-100,
     "reasoning": {
       "camera_position": "same" | "different",
       "angle": "same" | "slightly_different" | "very_different",
       "subject": "identical" | "similar" | "different",
       "composition": "identical" | "slightly_different" | "different",
       "main_difference": "lighting_only" | "angle" | "position" | "subject"
     },
     "decision_factors": [
       "List key factors that led to this decision"
     ]
   }
   ```

4. **Test Different VLM Models**
   - **GPT-4o** (newest, better vision)
   - **GPT-4 Turbo with Vision** (current)
   - **Claude 3.5 Sonnet** (excellent visual reasoning)
   - **Gemini 1.5 Pro** (good at spatial understanding)
   - **GPT-4o mini** (cheaper, test if good enough)

**Expected Impact:**
- Precision: 68% → **85%** (+17%)
- Recall: 50% → **70%** (+20%)
- Cost: $8.48 → $10-12 (better model)

**Implementation Time:** 1-2 days

**ROI:** Very high - lowest effort, significant improvement

---

### Option B: Fine-Tune SIFT Thresholds ⭐ FREE, FAST

**Why:** Current SIFT is too aggressive, causing many false positives (47% FDR).

**Current Issues:**
- test_1: Wrongly drops `004.jpg`, `019.jpg` (different angles)
- test_2: Wrongly drops `0054.jpg`
- test_4: 12 false positives! (50% of detections wrong)
- test_5: 2 false positives

**Actions:**

1. **Analyze False Positives in Detail**
   ```python
   # Create analysis script
   python analyze_false_positives.py

   # For each FP, examine:
   # - SIFT match count
   # - MTB percentage
   # - CLIP similarity
   # - PDQ distance
   # - Composite score
   # Find patterns: what makes FPs look like duplicates?
   ```

2. **Adjust Thresholds (More Conservative)**
   ```python
   # Current (too aggressive):
   SIFT_HIGH_GATE = 500        # Auto-drop if exceeded
   SIFT_LOW_GATE = 80          # Auto-keep if below
   COMPOSITE_THRESHOLD = 0.52  # Decision boundary

   # Proposed (more conservative):
   SIFT_HIGH_GATE = 700        # Raise bar for auto-drop
   SIFT_LOW_GATE = 150         # Widen "ambiguous" zone
   COMPOSITE_THRESHOLD = 0.60  # Require stronger evidence

   # Add new safety thresholds:
   SIFT_MIN_MATCHES = 200      # Minimum for "same angle" classification
   CLIP_MIN_THRESHOLD = 0.85   # Below this = definitely different
   PDQ_MAX_DISTANCE = 15       # Above this = different scenes
   ```

3. **Add Safety Checks**
   ```python
   def is_duplicate_safe(metrics):
       # Hard filters - always KEEP if these fail
       if metrics['pdq_distance'] > 15:
           return False, "Different scenes (PDQ)"

       if metrics['clip_similarity'] < 0.85:
           return False, "Different content (CLIP)"

       # SIFT-based decision (more conservative)
       if metrics['sift_matches'] > 700:
           # Very high SIFT + good supporting metrics
           if metrics['clip_similarity'] > 0.90 and metrics['mtb_percent'] > 50:
               return True, "Very high SIFT + strong support"

       elif metrics['sift_matches'] > 400:
           # High SIFT needs strong confirmation
           composite = calculate_composite_score(metrics)
           if composite > 0.65:  # Raised from 0.52
               return True, "High SIFT + strong composite"

       # Default: keep (conservative)
       return False, "Insufficient evidence"
   ```

4. **Test Threshold Variations**
   ```python
   # Grid search for optimal thresholds
   thresholds_to_test = {
       'sift_gate': [600, 650, 700, 750, 800],
       'composite': [0.55, 0.60, 0.65, 0.70],
       'clip_min': [0.85, 0.87, 0.90]
   }

   # Find combination that maximizes F1 while keeping P>90%
   ```

**Expected Impact:**
- Precision: 53% → **70%** (+17%)
- Recall: 63% → **60%** (-3%, acceptable tradeoff)
- F1: 58% → **65%**

**Implementation Time:** 2-3 days

**Cost:** Free

---

## Phase 2: Add Third Validation Layer ⭐⭐ GAME CHANGER

### Option C: Add Perceptual Hash (pHash)

**Why:** pHash is excellent at detecting exact duplicates with minor variations (brightness, contrast, HDR).

**How pHash Works:**
- Creates a compact fingerprint of the image
- Robust to small changes (compression, brightness)
- Very fast (no API calls)
- High precision for true duplicates

**Implementation:**

```python
from imagehash import phash, average_hash, dhash
from PIL import Image

def get_hash_similarity(img1_path, img2_path):
    """Calculate multiple hash similarities."""
    img1 = Image.open(img1_path)
    img2 = Image.open(img2_path)

    # Multiple hash types for robustness
    phash1 = phash(img1)
    phash2 = phash(img2)
    phash_sim = 1 - (phash1 - phash2) / 64.0

    ahash1 = average_hash(img1)
    ahash2 = average_hash(img2)
    ahash_sim = 1 - (ahash1 - ahash2) / 64.0

    dhash1 = dhash(img1)
    dhash2 = dhash(img2)
    dhash_sim = 1 - (dhash1 - dhash2) / 64.0

    # Average for final score
    avg_sim = (phash_sim + ahash_sim + dhash_sim) / 3.0

    return {
        'phash': phash_sim,
        'ahash': ahash_sim,
        'dhash': dhash_sim,
        'average': avg_sim
    }

def confirm_with_phash(img1, img2, sift_matches, vlm_duplicate):
    """Use pHash as confirmation layer."""
    hash_scores = get_hash_similarity(img1, img2)

    # Very high hash similarity = definite duplicate
    if hash_scores['average'] > 0.95:
        return True, "pHash confirms (>95%)"

    # High hash + high SIFT = likely duplicate
    if hash_scores['average'] > 0.92 and sift_matches > 400:
        return True, "pHash + SIFT confirm"

    # High hash + VLM agrees = likely duplicate
    if hash_scores['average'] > 0.90 and vlm_duplicate:
        return True, "pHash + VLM confirm"

    # Moderate hash = uncertain, need other evidence
    if hash_scores['average'] > 0.85:
        return None, "Borderline - need additional confirmation"

    # Low hash = probably different
    return False, "pHash suggests different images"
```

**Integration Strategy:**

```python
def enhanced_detection_with_phash(img1, img2):
    # Get all signals
    sift_score = get_sift_matches(img1, img2)
    vlm_result = get_vlm_decision(img1, img2)
    hash_scores = get_hash_similarity(img1, img2)

    # Tier 1: Very confident (pHash + one other)
    if hash_scores['average'] > 0.95:
        if sift_score > 300 or vlm_result['is_duplicate']:
            return "DROP", 0.98, "pHash + supporting evidence"

    # Tier 2: Two methods agree + pHash confirms
    if sift_score > 500 and vlm_result['is_duplicate']:
        if hash_scores['average'] > 0.88:
            return "DROP", 0.95, "All three methods agree"

    # Tier 3: pHash + strong SIFT
    if hash_scores['average'] > 0.92 and sift_score > 600:
        return "DROP", 0.93, "pHash + strong SIFT"

    # Default: keep
    return "KEEP", 0.0, "Insufficient evidence"
```

**Expected Impact:**
- Precision: 68% → **85-90%** (pHash filters out FPs)
- Recall: 60% → **65-70%** (pHash catches subtle duplicates)
- Speed: +0.1s per comparison (very fast)

**Implementation Time:** 1 day

**Cost:** Free (library: `pip install imagehash`)

---

### Option D: Histogram Comparison for HDR Detection

**Why:** Many of your duplicates are HDR vs non-HDR of the same shot. Histograms reveal this pattern.

**How It Works:**
- HDR images have flattened histograms (wider dynamic range)
- Non-HDR images have peaked histograms (limited range)
- Same scene with different exposure = high shape correlation but different distribution

**Implementation:**

```python
import cv2
import numpy as np

def analyze_histogram_for_hdr(img1_path, img2_path):
    """Detect if two images are HDR variations of same shot."""
    img1 = cv2.imread(img1_path)
    img2 = cv2.imread(img2_path)

    # Calculate histograms
    hist1 = cv2.calcHist([img1], [0,1,2], None, [256,256,256],
                         [0,256,0,256,0,256])
    hist2 = cv2.calcHist([img2], [0,1,2], None, [256,256,256],
                         [0,256,0,256,0,256])

    # Normalize
    hist1 = cv2.normalize(hist1, hist1).flatten()
    hist2 = cv2.normalize(hist2, hist2).flatten()

    # Compare using multiple methods
    correlation = cv2.compareHist(hist1, hist2, cv2.HISTCMP_CORREL)
    chi_square = cv2.compareHist(hist1, hist2, cv2.HISTCMP_CHISQR)
    intersection = cv2.compareHist(hist1, hist2, cv2.HISTCMP_INTERSECT)

    # Calculate brightness/contrast differences
    mean1, std1 = np.mean(img1), np.std(img1)
    mean2, std2 = np.mean(img2), np.std(img2)

    brightness_diff = abs(mean1 - mean2) / 255.0
    contrast_diff = abs(std1 - std2) / 128.0

    # HDR signature: high correlation but moderate brightness/contrast diff
    is_hdr_pair = (
        correlation > 0.85 and           # Similar overall distribution
        correlation < 0.98 and           # But not identical
        (brightness_diff > 0.1 or        # Noticeable brightness change
         contrast_diff > 0.15)           # Or contrast change
    )

    return {
        'correlation': correlation,
        'chi_square': chi_square,
        'intersection': intersection,
        'brightness_diff': brightness_diff,
        'contrast_diff': contrast_diff,
        'is_likely_hdr_pair': is_hdr_pair
    }

def detect_with_histogram(img1, img2, sift_matches):
    """Enhanced detection using histogram analysis."""
    hist_result = analyze_histogram_for_hdr(img1, img2)

    # HDR duplicate pattern
    if hist_result['is_likely_hdr_pair'] and sift_matches > 400:
        return True, "HDR variation detected"

    # Very similar histograms + high SIFT = duplicate
    if hist_result['correlation'] > 0.95 and sift_matches > 500:
        return True, "Histogram + SIFT confirm"

    # Different histograms = likely different shots
    if hist_result['correlation'] < 0.80:
        return False, "Different histogram shapes"

    return None, "Histogram inconclusive"
```

**Expected Impact:**
- Better detection of HDR pairs (common in real estate)
- Fewer false negatives on lighting variations
- Recall: +5-10% on test sets with HDR images

**Implementation Time:** 2 days

**Cost:** Free

---

## Phase 3: Smart Ensemble ⭐⭐⭐ ACHIEVES GOAL

### Option E: Multi-Method Weighted Voting

**Concept:** Combine all methods (improved VLM + tuned SIFT + pHash + histogram) with confidence-weighted voting.

**Architecture:**

```python
class SmartEnsemble:
    def __init__(self):
        self.vlm = ImprovedVLMDetector()  # Better prompts
        self.sift = TunedSIFTDetector()   # Better thresholds
        self.phash = PerceptualHasher()
        self.histogram = HistogramAnalyzer()

    def predict(self, img1, img2):
        # Gather all evidence
        evidence = {
            'vlm': self.vlm.detect(img1, img2),
            'sift': self.sift.detect(img1, img2),
            'phash': self.phash.compare(img1, img2),
            'histogram': self.histogram.analyze(img1, img2)
        }

        # Multi-tier decision logic
        return self._tiered_decision(evidence)

    def _tiered_decision(self, evidence):
        """
        Tier 1 (P>98%): Extremely confident
        Tier 2 (P>95%): Very confident
        Tier 3 (P>90%): Confident
        Tier 4: Keep (insufficient evidence)
        """

        # TIER 1: Near-perfect matches (P>98%)
        if evidence['phash']['average'] > 0.95:
            # pHash near-perfect + any supporting evidence
            if (evidence['sift']['matches'] > 300 or
                evidence['vlm']['is_duplicate']):
                return {
                    'decision': 'DROP',
                    'confidence': 0.98,
                    'tier': 1,
                    'reason': 'Near-identical images (pHash 95%+)'
                }

        # TIER 2: Three-method consensus (P>95%)
        agreements = sum([
            evidence['vlm']['is_duplicate'],
            evidence['sift']['matches'] > 500,
            evidence['phash']['average'] > 0.90,
            evidence['histogram']['is_likely_hdr_pair']
        ])

        if agreements >= 3:
            return {
                'decision': 'DROP',
                'confidence': 0.95,
                'tier': 2,
                'reason': 'Three+ methods agree'
            }

        # TIER 3: Strong two-method agreement (P>90%)
        if evidence['vlm']['is_duplicate'] and evidence['vlm']['confidence'] > 0.85:
            if evidence['sift']['matches'] > 600:
                return {
                    'decision': 'DROP',
                    'confidence': 0.92,
                    'tier': 3,
                    'reason': 'VLM (high conf) + SIFT agree'
                }

        if evidence['phash']['average'] > 0.92 and evidence['sift']['matches'] > 600:
            return {
                'decision': 'DROP',
                'confidence': 0.93,
                'tier': 3,
                'reason': 'pHash + SIFT strongly agree'
            }

        # TIER 4: Keep (conservative default)
        return {
            'decision': 'KEEP',
            'confidence': 0.0,
            'tier': 4,
            'reason': 'Insufficient consensus'
        }
```

**Calibration:**

```python
def calibrate_ensemble(validation_set):
    """
    Test on labeled validation set to tune confidence thresholds.
    Goal: Ensure each tier achieves its precision target.
    """
    results_by_tier = {1: [], 2: [], 3: [], 4: []}

    for img1, img2, ground_truth in validation_set:
        prediction = ensemble.predict(img1, img2)
        tier = prediction['tier']
        correct = (prediction['decision'] == 'DROP') == ground_truth
        results_by_tier[tier].append(correct)

    # Verify precision by tier
    for tier, results in results_by_tier.items():
        precision = sum(results) / len(results) if results else 0
        print(f"Tier {tier} Precision: {precision*100:.1f}%")

        if tier == 1 and precision < 0.98:
            print("  WARNING: Tier 1 below target!")
        if tier == 2 and precision < 0.95:
            print("  WARNING: Tier 2 below target!")
```

**Expected Impact:**
- **Precision: 95-97%** (conservative multi-method consensus)
- **Recall: 80-85%** (catches more with multiple detection paths)
- **F1: 87-90%** (excellent balance)

**Implementation Time:** 3-4 days

**Cost:** ~$10-12 per run (VLM API only)

---

## Phase 4: Human-in-the-Loop (Safety Net)

### Option F: Interactive Review for Borderline Cases

**Concept:** Flag uncertain cases for quick human review, pushing precision to 99%+.

**Implementation:**

```python
def classify_confidence_level(prediction):
    """Categorize predictions by confidence."""
    if prediction['tier'] <= 2:
        return "auto_accept"  # High confidence, no review
    elif prediction['tier'] == 3:
        return "quick_review"  # Medium confidence, 5-second review
    else:
        return "auto_reject"  # Low confidence, keep image

def generate_review_dashboard(borderline_cases):
    """Create HTML dashboard for human review."""
    html = """
    <html>
    <head><title>Duplicate Review Dashboard</title></head>
    <body>
        <h1>Quick Review: Borderline Cases</h1>
        <p>Review these {count} cases (Est. time: {time} minutes)</p>
    """.format(count=len(borderline_cases),
               time=len(borderline_cases) * 0.1)

    for case in borderline_cases:
        html += f"""
        <div class="case">
            <h3>Case #{case.id}</h3>
            <div class="images">
                <img src="{case.img1}" width="400">
                <img src="{case.img2}" width="400">
            </div>
            <div class="metrics">
                <p>SIFT: {case.sift_matches}</p>
                <p>VLM: {case.vlm_decision} ({case.vlm_confidence}%)</p>
                <p>pHash: {case.phash_sim:.2%}</p>
                <p>Ensemble says: <b>{case.prediction}</b></p>
            </div>
            <div class="decision">
                <button onclick="mark_duplicate({case.id})">DUPLICATE</button>
                <button onclick="mark_different({case.id})">DIFFERENT</button>
            </div>
        </div>
        <hr>
        """

    html += "</body></html>"
    return html
```

**Workflow:**

1. Run ensemble on all images
2. Auto-accept high-confidence decisions (Tier 1-2)
3. Flag Tier 3 for quick review (~5-10% of cases)
4. Human reviews in 5-10 seconds per case
5. Use human feedback to retrain/tune thresholds

**Expected Impact:**
- Precision: 97% → **99%** (human catches edge cases)
- Recall: 82% → **83%** (human catches subtle duplicates)
- Time: +5 minutes per test folder (for ~10 reviews)

**Implementation Time:** 2 days

---

## Recommended Implementation Timeline

### Week 1: Quick Wins
- **Day 1-2:** Improve VLM prompting (Option A)
  - Test new prompts on test_1
  - Measure improvement
  - Deploy best prompt across all tests

- **Day 3:** Add pHash validation (Option C)
  - Integrate imagehash library
  - Test on false positives

- **Day 4-5:** Combine improved VLM + pHash
  - Test ensemble
  - **Target: P=85%, R=70%**

### Week 2: Threshold Tuning
- **Day 6-7:** Analyze false positives (Option B)
  - Deep dive into SIFT FPs
  - Identify patterns

- **Day 8-9:** Adjust SIFT thresholds
  - Grid search optimal values
  - Re-test all folders

- **Day 10:** Add histogram analysis (Option D)
  - **Target: P=90%, R=75%**

### Week 3: Smart Ensemble
- **Day 11-12:** Implement tiered decision logic (Option E)
  - Code multi-method voting
  - Calibrate confidence thresholds

- **Day 13-14:** Test and refine
  - Run on all test folders
  - Analyze remaining errors
  - **Target: P=95%, R=80%** ✨

### Week 4: Polish & Safety
- **Day 15-16:** Human review interface (Option F)
  - Build review dashboard
  - Test on borderline cases

- **Day 17-18:** Final validation
  - Test on held-out data
  - Document final system
  - **Target: P=97%, R=82%** 🎯

---

## Cost Analysis

| Option | Implementation Time | API Cost | Expected Improvement |
|--------|-------------------|----------|----------------------|
| A: Better VLM | 1-2 days | +$2-4 per run | P+17%, R+20% |
| B: Tune SIFT | 2-3 days | $0 | P+17%, R-3% |
| C: Add pHash | 1 day | $0 | P+10%, R+5% |
| D: Histogram | 2 days | $0 | R+5-10% |
| E: Ensemble | 3-4 days | $0 (uses above) | P+5%, R+10% |
| F: Human Review | 2 days | $0 | P+2%, R+1% |
| **TOTAL** | **11-16 days** | **~$10-15/run** | **P=95-97%, R=80-85%** |

---

## Alternative: Train Custom Model

If you have budget and time:

### Option G: Fine-tune Vision Transformer

**Approach:**
1. Collect 500-1000 labeled pairs (duplicate/not duplicate)
2. Fine-tune CLIP or DINOv2 on your specific domain
3. Train binary classifier on embeddings

**Pros:**
- Can exceed 98% precision and 90% recall
- No API costs after training
- Fast inference

**Cons:**
- Requires labeled training data
- 1-2 weeks implementation
- Needs GPU for training

**Cost:** $50-100 GPU compute + labeling time

---

## Decision Matrix

| Priority | Effort | Impact | Cost | Recommended? |
|----------|--------|--------|------|--------------|
| Option A | Low | High | Low | ✅ YES - Start here |
| Option B | Medium | Medium | Free | ✅ YES - Quick win |
| Option C | Low | High | Free | ✅ YES - Easy add |
| Option D | Medium | Medium | Free | ✅ YES - Helps recall |
| Option E | High | Very High | Low | ✅ YES - Final push |
| Option F | Medium | Low | Free | ⚠️ Optional |
| Option G | Very High | Very High | Medium | ⚠️ If others fail |

---

## Next Steps

### Immediate Actions:

1. **Test improved VLM prompt** (Option A)
   - Rewrite prompt with examples
   - Run on test_1 only
   - Compare results

2. **Add pHash** (Option C)
   - Quick implementation
   - Test on known FPs
   - Measure precision gain

3. **Analyze current FPs** (Option B prep)
   - List all 24 false positives
   - Understand what went wrong
   - Guide threshold tuning

### Success Criteria:

- After Week 1: P≥85%, R≥70%
- After Week 2: P≥90%, R≥75%
- After Week 3: **P≥95%, R≥80% (GOAL MET)**
- After Week 4: P≥97%, R≥82% (polish)

---

## Questions to Answer:

1. **Which option should we prototype first?**
   - Recommendation: Option A (VLM prompt) + Option C (pHash)

2. **What's the acceptable API cost budget?**
   - Current: $8.48 for 5 tests
   - Improved: ~$12-15 per full test suite

3. **Do we need 99% precision or is 95% acceptable?**
   - 95% = 1 FP per 20 drops (reasonable)
   - 99% = 1 FP per 100 drops (requires human review)

4. **Time constraint?**
   - 1 week: Do Options A+C (P~85%, R~70%)
   - 2 weeks: Add Options B+D (P~90%, R~75%)
   - 3 weeks: Full ensemble (P~95%, R~80%) ✅ GOAL

---

**Ready to start? Which option would you like to implement first?**
