# Option 1-4-5 vs OpenAI GPT-4 Vision - Complete Comparison

**Generated:** 2026-01-13 16:31:07
**Total Pairs Tested:** 91

## Option 1-4-5 (Tiered SIFT) Results

### Confusion Matrix

| Metric | Count |
|--------|-------|
| True Positives (TP) | 16 |
| False Positives (FP) | 7 |
| False Negatives (FN) | 10 |
| True Negatives (TN) | 58 |

### Performance Metrics

| Metric | Value |
|--------|-------|
| Precision | 69.6% |
| Recall | 61.5% |
| F1-Score | 65.3% |
| Accuracy | 81.3% |
| Specificity | 89.2% |

## OpenAI GPT-4 Vision Results

### Confusion Matrix

| Metric | Count |
|--------|-------|
| True Positives (TP) | 14 |
| False Positives (FP) | 6 |
| False Negatives (FN) | 10 |
| True Negatives (TN) | 58 |

### Performance Metrics

| Metric | Value |
|--------|-------|
| Precision | 70.0% |
| Recall | 58.3% |
| F1-Score | 63.6% |
| Accuracy | 81.8% |
| Specificity | 90.6% |

## Comparison

| Metric | Option 1-4-5 | OpenAI VLM | Winner |
|--------|--------------|------------|--------|
| Precision | 69.6% | 70.0% | OpenAI |
| Recall | 61.5% | 58.3% | Option 1-4-5 |
| F1-Score | 65.3% | 63.6% | Option 1-4-5 |
| Accuracy | 81.3% | 81.8% | OpenAI |
| Specificity | 89.2% | 90.6% | OpenAI |

## Agreement Rate

Methods agreed on **76/88** pairs (86.4%)

## Detailed Results

| Pair | Ground Truth | Option 1-4-5 | OpenAI | Agreement |
|------|--------------|--------------|--------|------------|
| DJI_20251125160056_0648_D.jpg / DJI_20251125160116_0651_D.jpg | NOT | DUP | NOT | NO |
| DJI_20251125160116_0651_D.jpg / DJI_20251125160144_0654_D.jpg | NOT | NOT | NOT | YES |
| DJI_20251125160144_0654_D.jpg / DJI_20251125164741_0670_D_re_edit_e6a74749-fafe-47ff-97da-3ff7e673f151.jpg | NOT | NOT | NOT | YES |
| DJI_20251125164741_0670_D_re_edit_e6a74749-fafe-47ff-97da-3ff7e673f151.jpg / DJI_20251125164843_0676_D.jpg | NOT | NOT | NOT | YES |
| DJI_20251125164843_0676_D.jpg / DJI_20251125164906_0679_D.jpg | NOT | DUP | NOT | NO |
| DJI_20251125164906_0679_D.jpg / DJI_20251125164932_0682_D.jpg | NOT | DUP | NOT | NO |
| DJI_20251125164932_0682_D.jpg / DJI_20251125171540_0685_D.jpg | NOT | NOT | NOT | YES |
| DJI_20251125171540_0685_D.jpg / DJI_20251125171750_0688_D.jpg | NOT | NOT | DUP | NO |
| DJI_20251125171750_0688_D.jpg / DSC05982.jpg | NOT | NOT | NOT | YES |
| DSC05982.jpg / DSC05987.jpg | NOT | NOT | DUP | NO |
| DSC05987.jpg / DSC05992.jpg | NOT | NOT | DUP | NO |
| DSC05992.jpg / DSC05997.jpg | NOT | NOT | NOT | YES |
| DSC05997.jpg / DSC06002_duplicate.jpg | DUP | NOT | NOT | YES |
| DSC06002_duplicate.jpg / DSC06007.jpg | DUP | DUP | DUP | YES |
| DSC06007.jpg / DSC06012.jpg | NOT | NOT | NOT | YES |
| DSC06012.jpg / DSC06017.jpg | NOT | NOT | NOT | YES |
| DSC06017.jpg / DSC06022_duplicate.jpg | DUP | NOT | NOT | YES |
| DSC06022_duplicate.jpg / DSC06027.jpg | DUP | DUP | DUP | YES |
| DSC06027.jpg / DSC06032.jpg | NOT | NOT | NOT | YES |
| DSC06032.jpg / DSC06037.jpg | NOT | NOT | NOT | YES |
| DSC06037.jpg / DSC06042.jpg | NOT | NOT | NOT | YES |
| DSC06042.jpg / DSC06047.jpg | NOT | NOT | NOT | YES |
| DSC06047.jpg / DSC06052.jpg | NOT | NOT | NOT | YES |
| DSC06052.jpg / DSC06057.jpg | NOT | NOT | NOT | YES |
| DSC06057.jpg / DSC06062.jpg | NOT | NOT | NOT | YES |
| DSC06062.jpg / DSC06067_duplicate.jpg | DUP | NOT | NOT | YES |
| DSC06067_duplicate.jpg / DSC06072.jpg | DUP | DUP | DUP | YES |
| DSC06072.jpg / DSC06077_duplicate.jpg | DUP | NOT | NOT | YES |
| DSC06077_duplicate.jpg / DSC06082.jpg | DUP | DUP | DUP | YES |
| DSC06082.jpg / DSC06087_duplicate.jpg | DUP | NOT | NOT | YES |
| DSC06087_duplicate.jpg / DSC06092.jpg | DUP | DUP | DUP | YES |
| DSC06092.jpg / DSC06097.jpg | NOT | NOT | NOT | YES |
| DSC06097.jpg / DSC06107_duplicate.jpg | DUP | NOT | NOT | YES |
| DSC06107_duplicate.jpg / DSC06112.jpg | DUP | DUP | DUP | YES |
| DSC06112.jpg / DSC06117.jpg | NOT | NOT | NOT | YES |
| DSC06117.jpg / DSC06122.jpg | NOT | NOT | NOT | YES |
| DSC06122.jpg / DSC06127.jpg | NOT | NOT | NOT | YES |
| DSC06127.jpg / DSC06127_duplicate.jpg | DUP | DUP | DUP | YES |
| DSC06127_duplicate.jpg / DSC06132.jpg | DUP | DUP | DUP | YES |
| DSC06132.jpg / DSC06137.jpg | NOT | NOT | NOT | YES |
| DSC06137.jpg / DSC06142.jpg | NOT | DUP | NOT | NO |
| DSC06142.jpg / DSC06147.jpg | NOT | DUP | NOT | NO |
| DSC06147.jpg / DSC06152.jpg | NOT | NOT | NOT | YES |
| DSC06152.jpg / DSC06157_duplicate.jpg | DUP | NOT | NOT | YES |
| DSC06157_duplicate.jpg / DSC06162.jpg | DUP | DUP | DUP | YES |
| DSC06162.jpg / DSC06167.jpg | NOT | NOT | NOT | YES |
| DSC06167.jpg / DSC06172.jpg | NOT | NOT | NOT | YES |
| DSC06172.jpg / DSC06177.jpg | NOT | NOT | NOT | YES |
| DSC06177.jpg / DSC06182.jpg | NOT | NOT | NOT | YES |
| DSC06182.jpg / DSC06189.jpg | NOT | NOT | NOT | YES |
| DSC06189.jpg / DSC06194.jpg | NOT | NOT | NOT | YES |
| DSC06194.jpg / DSC06199.jpg | NOT | NOT | NOT | YES |
| DSC06199.jpg / DSC06204_duplicate.jpg | DUP | DUP | NOT | NO |
| DSC06204_duplicate.jpg / DSC06209.jpg | DUP | DUP | DUP | YES |
| DSC06209.jpg / DSC06214.jpg | NOT | NOT | NOT | YES |
| DSC06214.jpg / DSC06219.jpg | NOT | NOT | NOT | YES |
| DSC06219.jpg / DSC06224.jpg | NOT | NOT | NOT | YES |
| DSC06224.jpg / DSC06231.jpg | NOT | NOT | NOT | YES |
| DSC06231.jpg / DSC06236.jpg | NOT | NOT | NOT | YES |
| DSC06236.jpg / DSC06241.jpg | NOT | NOT | NOT | YES |
| DSC06241.jpg / DSC06246.jpg | NOT | NOT | NOT | YES |
| DSC06246.jpg / DSC06251.jpg | NOT | NOT | NOT | YES |
| DSC06251.jpg / DSC06256.jpg | NOT | NOT | NOT | YES |
| DSC06256.jpg / DSC06256_duplicate.jpg | DUP | DUP | DUP | YES |
| DSC06256_duplicate.jpg / DSC06261.jpg | DUP | DUP | ERROR | N/A |
| DSC06261.jpg / DSC06266.jpg | NOT | NOT | NOT | YES |
| DSC06266.jpg / DSC06271.jpg | NOT | NOT | NOT | YES |
| DSC06271.jpg / DSC06276.jpg | NOT | NOT | DUP | NO |
| DSC06276.jpg / DSC06281.jpg | NOT | NOT | NOT | YES |
| DSC06281.jpg / DSC06286.jpg | NOT | NOT | NOT | YES |
| DSC06286.jpg / DSC06291.jpg | NOT | NOT | NOT | YES |
| DSC06291.jpg / DSC06296.jpg | NOT | DUP | DUP | YES |
| DSC06296.jpg / DSC06301.jpg | NOT | NOT | ERROR | N/A |
| DSC06301.jpg / DSC06306.jpg | NOT | NOT | NOT | YES |
| DSC06306.jpg / DSC06311_duplicate.jpg | DUP | NOT | ERROR | N/A |
| DSC06311_duplicate.jpg / DSC06316.jpg | DUP | DUP | DUP | YES |
| DSC06316.jpg / DSC06321.jpg | NOT | NOT | NOT | YES |
| DSC06321.jpg / DSC06326.jpg | NOT | NOT | NOT | YES |
| DSC06326.jpg / DSC06331.jpg | NOT | NOT | NOT | YES |
| DSC06331.jpg / DSC06336.jpg | NOT | NOT | NOT | YES |
| DSC06336.jpg / DSC06341.jpg | NOT | NOT | NOT | YES |
| DSC06341.jpg / DSC06346.jpg | NOT | NOT | NOT | YES |
| DSC06346.jpg / DSC06351.jpg | NOT | NOT | NOT | YES |
| DSC06351.jpg / DSC06356_duplicate.jpg | DUP | DUP | DUP | YES |
| DSC06356_duplicate.jpg / DSC06361.jpg | DUP | DUP | NOT | NO |
| DSC06361.jpg / DSC06366.jpg | NOT | NOT | NOT | YES |
| DSC06366.jpg / DSC06371_duplicate.jpg | DUP | NOT | NOT | YES |
| DSC06371_duplicate.jpg / DSC06376.jpg | DUP | NOT | DUP | NO |
| DSC06376.jpg / DSC06381.jpg | NOT | DUP | DUP | YES |
| DSC06381.jpg / DSC06391.jpg | NOT | NOT | NOT | YES |
| DSC06391.jpg / DSC06409.jpg | NOT | NOT | NOT | YES |
