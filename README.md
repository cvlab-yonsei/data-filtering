# User-Data-Aware Web Data Filtering for Self-Supervised Pretraining

We select, from a large pool of web images, only the images related to a user's small labelled dataset and use them
for self-supervised pretraining. Two filters are provided, and the better one is chosen for each dataset without training:

* **CBF** (default): the same number of images for every class of the user's dataset.
* **RCB**: the same, but only among the web images most similar to the user's images.

## Pre-requisites
* Python 3.10, PyTorch 2.3.1, torchvision 0.18.1

Paths: `configs/paths.json`. Hyper-parameters: `configs/recipe.json`.

## Getting Started
```bash
# 1. data
python prepare_target.py food101
python build_pool.py --root /dataset/CC3M --pattern "images/*.jpg" --protect food101

# 2. filtering (needs weights/scorer/resnet18/food101.pt and weights/relevance_encoder_resnet18.pt)
python score_pool.py --features food101
python build_filter.py food101

# 3. pretraining, fine-tuning, evaluation
python train_ssl.py --images data/food101/selection/RCB_73937.json --out weights/food101_RCB.pt
python finetune.py --target food101 --init weights/food101_RCB.pt --out work/food101_RCB.pt
python eval.py --target food101 --out results/food101_RCB.json finetune=work/food101_RCB.pt
```

## Results
Test top-1 (%), ResNet-18, up to 40 labelled images per class.

| Pretraining data | Food-101 | Pets | CUB-200 | Flowers-102 | Caltech-256 |
|---|---|---|---|---|---|
| None (scratch) | 24.61 | 39.06 | 50.71 | 48.77 | 39.86 |
| All web images (2.19M) | 51.79 | 71.46 | 65.31 | 84.21 | 60.39 |
| Random web images (74K) | 51.41 | 72.14 | 66.62 | 83.62 | 60.74 |
| CBF (74K) | 53.05 | 74.16 | 66.72 | 86.32 | 64.18 |
| RCB (74K) | 56.86 | 74.52 | 68.12 | 87.90 | 59.12 |
| **Ours** (chosen filter, 74K) | **56.86** | **74.52** | **68.12** | **87.90** | **64.18** |
