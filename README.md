# Sneaker classification with PyTorch

Individual machine learning project: classifying 50 sneaker models from images, first with a CNN written from scratch, then with a fine-tuned pretrained ResNet18. Everything is written in pure PyTorch, without high-level training frameworks.

## Dataset

[Popular Sneakers Classification](https://www.kaggle.com/datasets/nikolasgegenava/sneakers-classification) (Kaggle): 5,953 images, 50 classes, between 74 and 150 images per class. The notebooks download it automatically with `kagglehub`.

Split: stratified 70 / 15 / 15 (4,167 train, 893 validation, 893 test images), `random_state=42`.

## Repository structure

```text
├── README.md
├── requirements.txt
├── milestone1_baseline.ipynb   # custom Dataset, DataLoader, CNN baseline, overfit sanity check
├── milestone2_resnet.ipynb     # transfer learning, regularization, scheduling, failure analysis
└── logs/
    ├── logs_no_mixup.json      # per-epoch metrics of the final model
    └── logs_mixup.json         # per-epoch metrics of the Mixup ablation
```

## Approach

**Milestone 1 — baseline.** A 3-block CNN (Conv 3×3 → ReLU → MaxPool, then global average pooling and a linear layer) trained from scratch on 128×128 images with Adam, after an overfit sanity check on 16 images.

**Milestone 2 — ResNet18 fine-tuning**, in three phases:

| Phase | Trained layers | Optimizer | Epochs |
|---|---|---|---|
| 1 | Head only (frozen backbone) | Adam, lr 1e-3 | 5 |
| 2 | `layer4` + head | Adam, lr 1e-4 / 1e-3 | 5 |
| 3 | Whole network | AdamW (weight decay 1e-2), lr 1e-5 → 5e-4 from first to last layers, cosine annealing | 15 |

Regularization: data augmentation (random resized crop, horizontal flip, color jitter, random erasing), dropout 0.3 before the classifier, weight decay. Frozen BatchNorm layers are kept in eval mode so their running statistics stay fixed.

Mixup (α = 0.2) was tested in phase 3 as an ablation, with every other setting unchanged.

## Results (test set, 893 images)

| Model | Accuracy | Macro-F1 |
|---|---|---|
| Baseline CNN (Milestone 1) | 32.6 % | 0.311 |
| **ResNet18 without Mixup (final model)** | **75.1 %** | **0.742** |
| ResNet18 with Mixup | 75.3 % | 0.745 |

Random guessing gives about 2 %. The final model was chosen on the validation set before evaluating on the test set. Mixup reduced the train/validation gap, but both ResNet18 models perform on par: their difference (0.2 point, about 2 test images) is well within the uncertainty of a 893-image test set (about ±2.8 points at 95 %).

## Failure analysis

- Most remaining errors are fine-grained confusions between near-identical models of the same brand: Gazelle and Samba, Air Force 1 high and mid, Chuck Taylor and Chuck 70, New Balance 992 and 990.
- The highest-loss images show unusual views (worn shoes, several shoes, shoes in a box, top views), atypical colorways, and at least one image that is not a shoe at all. The dataset was collected from the web and contains label noise.

## Reproducing the results

1. Open `milestone2_resnet.ipynb` in Google Colab and select a GPU runtime.
2. Run all cells (Runtime → Run all). Both experiments run one after the other and write their logs to `logs/`.
3. To include the baseline in the comparison table, first run `milestone1_baseline.ipynb` and upload the resulting `best_baseline.pt`.

Model weights (`.pt` files) are not stored in the repository; the notebooks recreate them. Small differences from the reported numbers are possible because some GPU operations are not fully deterministic.
