# User-Data-Aware Web Data Filtering for Self-Supervised Pretraining

Select, from a large pool of web-crawled images, only the images useful for a user's small labelled dataset, and use
them for self-supervised pretraining (SSL). With 3% of the pool, the selected images pretrain better than the whole pool.

## Method
1. **Pool**: deduplicate the web images and remove those overlapping the user's datasets.
2. **Score**: predict a class and a confidence for every web image with a classifier trained on the user's labelled
   images, and measure its relevance (similarity to the user's images).
3. **Filter**: select 73,937 images with one of two filters.
   * **CBF** (class-balanced, default): per predicted class, the most confident images.
   * **RCB** (relevance-first class-balanced): the same, restricted to the images most similar to the user's data.
4. **Choose**: use RCB when the similar web images cover the user's classes evenly, otherwise CBF (no training needed).
5. **Pretrain and fine-tune**: SSL on the selected images (MoCo-v2), then fine-tune on the user's labelled images.

## Pre-requisites
* Python 3.10
* PyTorch 2.3.1, torchvision 0.18.1 (`requirements.txt`)

Paths are set in `configs/paths.json` and all hyper-parameters in `configs/recipe.json`.

## Data
**User datasets**: Food-101, Oxford-IIIT Pets, CUB-200, Flowers-102, Caltech-256, DTD, EuroSAT, FGVC-Aircraft.
```bash
python prepare_target.py food101     # image cache + labelled / development / test splits
```

**Web-image pool**: any folder of web-crawled images (we used CC3M, 2.19M images after deduplication).
```bash
python build_pool.py --root /dataset/CC3M --pattern "images/*.jpg" --protect food101 pets
```

## Usage
```bash
# relevance encoder (once, shared by all datasets)
python train_ssl.py --images data/web/random_73937.json --local-crops 0 --out weights/relevance_encoder_resnet18.pt

# score the pool (scorer: a classifier trained on the dataset's labelled images, weights/scorer/resnet18/food101.pt)
for k in 0 1 2 3 4 5 6 7; do CUDA_VISIBLE_DEVICES=$k python score_pool.py --shard $k --shards 8 --features food101 & done; wait

# both filters + the choice (data/food101/selection/: CBF_*.json, RCB_*.json, selection.json)
python build_filter.py food101

# pretrain on the chosen filter, fine-tune, evaluate
python train_ssl.py --images data/food101/selection/RCB_73937.json --out weights/ssl/resnet18/food101_RCB.pt
python finetune.py --target food101 --init weights/ssl/resnet18/food101_RCB.pt --out work/finetune/food101_RCB.pt
python eval.py --target food101 --out results/food101_RCB.json finetune=work/finetune/food101_RCB.pt
```

Baselines use the same fine-tuning and evaluation:
```bash
python finetune.py --target food101 --init random --out work/finetune/food101_scratch.pt                 # no pretraining
python train_ssl.py --images data/web/pool.json --out weights/ssl/resnet18/all_web.pt                      # all web images
python train_ssl.py --images data/web/random_73937.json --out weights/ssl/resnet18/random_web.pt           # random 74K
```

## Results
Test top-1 (%), ResNet-18, up to 40 labelled images per class (Flowers-102: 10, CUB-200: 24-25), fine-tuning only,
multiscale evaluation, seed 17.

| Pretraining data | Food-101 | Pets | CUB-200 | Flowers-102 | Caltech-256 |
|---|---|---|---|---|---|
| None (scratch) | 24.61 | 39.06 | 50.71 | 48.77 | 39.86 |
| All web images (2.19M) | 51.79 | 71.46 | 65.31 | 84.21 | 60.39 |
| Random web images (74K) | 51.41 | 72.14 | 66.62 | 83.62 | 60.74 |
| CBF (74K) | 53.05 | 74.16 | 66.72 | 86.32 | 64.18 |
| RCB (74K) | 56.86 | 74.52 | 68.12 | 87.90 | 59.12 |
| **Ours**: filter chosen per dataset (74K) | **56.86** | **74.52** | **68.12** | **87.90** | **64.18** |

Filter choice (RCB if class coverage >= 0.5 and relevance lift >= 0.15):

| | Food-101 | Pets | CUB-200 | Flowers-102 | Caltech-256 |
|---|---|---|---|---|---|
| Class coverage | 0.674 | 0.808 | 0.630 | 0.593 | 0.309 |
| Relevance lift | 0.251 | 0.235 | 0.246 | 0.304 | 0.104 |
| Chosen filter | RCB | RCB | RCB | RCB | CBF |
