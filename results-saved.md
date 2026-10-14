DL1 (CLIP):
INFO:__main__:  Threshold: 0.9800
INFO:__main__:  Accuracy:  0.9658
INFO:__main__:  Precision: 0.6087
INFO:__main__:  Recall:    0.1818
INFO:__main__:  F1 Score:  0.2800
INFO:__main__:  TP: 14 FP: 9
INFO:__main__:  FN: 63 TN: 2020
INFO:__main__:
DL2 (Siamese):
INFO:__main__:  Threshold: 0.9800
INFO:__main__:  Accuracy:  0.9326
INFO:__main__:  Precision: 0.2556
INFO:__main__:  Recall:    0.4416
INFO:__main__:  F1 Score:  0.805
INFO:__main__:  TP: 62 FP: 15
INFO:__main__:  FN: 15 TN: 2014
INFO:__main__:
Ensemble:
INFO:__main__:  Threshold: 0.9800
INFO:__main__:  Accuracy:  0.9482
INFO:__main__:  Precision: 0.3333
INFO:__main__:  Recall:    0.4156
INFO:__main__:  F1 Score:  0.3699
INFO:__main__:  TP: 32 FP: 64
INFO:__main__:  FN: 45 TN: 1965

actual duplicates: 407

Comparison: v1 vs v2 vs v3
  ┌───────────┬────────────────────────┬───────────────────────┬─────────────────────┐
  │  Metric   │ v1 (OnlineContrastive) │ v2 (Balanced Batches) │ v3 (Augmented Data) │
  ├───────────┼────────────────────────┼───────────────────────┼─────────────────────┤
  │ Accuracy  │ 96.5%                  │ 96.6%                 │ 95.8%               │
  ├───────────┼────────────────────────┼───────────────────────┼─────────────────────┤
  │ Precision │ 3.7%                   │ 60.9%                 │ 37.8%               │
  ├───────────┼────────────────────────┼───────────────────────┼─────────────────────┤
  │ Recall    │ 100%                   │ 18.2%                 │ 22.1%               │
  ├───────────┼────────────────────────┼───────────────────────┼─────────────────────┤
  │ F1        │ 0.07                   │ 0.28                  │ 0.28                │
  ├───────────┼────────────────────────┼───────────────────────┼─────────────────────┤
  │ TP / FP   │ ?/?                    │ 14 / 9                │ 17 / 28             │
  ├───────────┼────────────────────────┼───────────────────────┼─────────────────────┤
  │ FN        │ ?                      │ 63                    │ 60                  │
  ├───────────┼────────────────────────┼───────────────────────┼─────────────────────┤
  │ Threshold │ 0.99+                  │ 0.98                  │ 0.975               │


   How to Improve Beyond Augmentation

  Since you've already exhausted data augmentation, here are the most promising directions:

  1. Switch to a larger CLIP backbone — You're using clip-ViT-B-32 (512-dim). Try clip-ViT-L-14 (768-dim) which 
  has significantly better visual representations, especially for subtle differences like HDR vs SDR.
  2. Use a different loss function — Try TripletLoss or MultipleNegativesRankingLoss instead of ContrastiveLoss.
   These are often better for fine-grained similarity tasks. Triplet loss with hard mining specifically targets 
  the "hard negatives" problem.
  3. Two-stage approach — Use the current CLIP model as a coarse filter (high recall, low threshold), then a    
  second lightweight classifier (MLP head) on the embeddings to refine predictions. This decouples "finding     
  candidates" from "confirming duplicates."
  4. Focal Loss — Replace ContrastiveLoss with a focal-loss variant that down-weights easy negatives and focuses
   learning on the hard boundary cases. This directly addresses the 38:1 imbalance better than oversampling.    
  5. Increase training data — The core issue is only 255 positive pairs in training. More labeled duplicate     
  pairs would help more than any algorithmic change. Even 500-1000 positive pairs could dramatically improve    
  recall.
  6. Fine-tune only later layers — Freeze the first N layers of CLIP and only fine-tune the last few transformer
   blocks + projection head. This prevents catastrophic forgetting of CLIP's strong pretrained features.        
  7. Learn a projection head instead — Instead of fine-tuning CLIP end-to-end, freeze CLIP entirely and train a 
  small MLP projection head on top. This is less prone to overfitting with limited data.

  The biggest bang for your buck would likely be (5) more positive data + (7) frozen CLIP with learned
  projection head + (1) larger backbone. Would you like me to implement any of these?