# Credit Card Fraud Detection — Deep Learning Agent

A compact, fast-to-train deep learning pipeline for the [ULB Credit Card Fraud dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud).

## Dataset
| Property | Value |
|----------|-------|
| Rows | 284,807 |
| Features | 30 (Time, Amount, V1–V28 PCA) |
| Fraud rate | 0.172% (highly imbalanced) |

## Architecture

```
Input (30) → Linear(128) → BN → GELU → Dropout
           → Linear(64)  → BN → GELU → Dropout
           → Linear(32)  → BN → GELU → Dropout
           → Linear(1)   → Sigmoid
```

### Key Techniques for Imbalanced Data
| Technique | Why |
|-----------|-----|
| **WeightedRandomSampler** | Balanced mini-batches so the model sees enough frauds per step |
| **Focal Loss** (α=0.25, γ=2) | Down-weights easy negatives, focuses on hard positives |
| **BatchNorm + GELU** | Faster convergence than ReLU/no-norm |
| **AdamW + Cosine LR** | Stable training, avoids learning-rate decay cliffs |
| **PR-AUC as checkpoint metric** | ROC-AUC is misleading on imbalanced sets; PR-AUC is preferred |

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Place creditcard.csv in this folder

# 3. Train
python train.py
```

Training on CPU takes ~5–10 min for 30 epochs.  
On GPU it finishes in under 2 min.

## Outputs
| File | Description |
|------|-------------|
| `best_model.pt` | Best checkpoint (highest Val PR-AUC) |
| `training_curves.png` | Loss / AUC / Accuracy over epochs |
| `confusion_matrix.png` | Test-set confusion matrix |

## Expected Results (30 epochs, CPU)
| Metric | ~Value |
|--------|--------|
| ROC-AUC | ≥ 0.97 |
| PR-AUC | ≥ 0.80 |
| Fraud Recall | ≥ 0.82 |

Tune `THRESHOLD` in `train.py` to trade off precision vs recall.
