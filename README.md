# User-Data-Aware Web Data Filtering for Self-Supervised Pretraining

Select, from a large pool of web-crawled images, only the images useful for a user's small labelled dataset, and use
them for self-supervised pretraining.

## Pre-requisites
* Python 3.10
* PyTorch 2.3.1, torchvision 0.18.1 (`requirements.txt`)

Paths are set in `configs/paths.json` and hyper-parameters in `configs/recipe.json`.

## Getting Started

### User datasets
Food-101, Oxford-IIIT Pets, CUB-200, Flowers-102, Caltech-256, DTD, EuroSAT, FGVC-Aircraft.
```bash
python prepare_target.py food101     # image cache + labelled / development / test splits
```

### Web-image pool
Any folder of web-crawled images (we used CC3M). Duplicates and images overlapping the user datasets are removed.
```bash
python build_pool.py --root /dataset/CC3M --pattern "images/*.jpg" --protect food101 pets
```

### Scratch baseline
Fine-tune from a random initialisation (no pretraining) and evaluate on the test split.
```bash
python finetune.py --target food101 --init random --out work/finetune/resnet18/food101/L1_40/scratch.pt
python eval.py --target food101 --out results/food101_scratch.json finetune=work/finetune/resnet18/food101/L1_40/scratch.pt
```

### SSL on all web images
Pretrain on the whole pool (MoCo-v2, multi-crop, 30M image draws), then fine-tune and evaluate.
```bash
python train_ssl.py --images data/web/pool.json --out weights/ssl/resnet18/all_web.pt
python finetune.py --target food101 --init weights/ssl/resnet18/all_web.pt --out work/finetune/resnet18/food101/L1_40/all_web.pt
python eval.py --target food101 --out results/food101_all_web.json finetune=work/finetune/resnet18/food101/L1_40/all_web.pt
```

### SSL on random web images
The same number of images as a filter selects (73,937), drawn uniformly from the pool by `build_pool.py`.
```bash
python train_ssl.py --images data/web/random_73937.json --out weights/ssl/resnet18/random_web.pt
python finetune.py --target food101 --init weights/ssl/resnet18/random_web.pt --out work/finetune/resnet18/food101/L1_40/random_web.pt
```

### Class-balanced filtering (CBF)
Score every web image with a classifier trained on the user's labelled images, then keep, per predicted class, the most
confident images that pass a quality rule (73,937 images for SSL, 141,726 for self-training).
```bash
for k in 0 1 2 3 4 5 6 7; do CUDA_VISIBLE_DEVICES=$k python score_pool.py --shard $k --shards 8 food101 & done; wait
python build_filter.py food101                       # data/food101/selection/CBF_{73937,141726}.json
python train_ssl.py --images data/food101/selection/CBF_73937.json --out weights/ssl/resnet18/food101_CBF.pt
```

### Relevance-first class-balanced filtering (RCB)
Keep only the web images most similar to the user's labelled images (top 3x by relevance), then apply the same class
balance. Relevance is the mean of the top-10 cosine similarities to the user's images, in the feature space of a relevance
encoder (SSL on random web images, two views).
```bash
python train_ssl.py --images data/web/random_73937.json --local-crops 0 --out weights/relevance_encoder_resnet18.pt
for k in 0 1 2 3 4 5 6 7; do CUDA_VISIBLE_DEVICES=$k python score_pool.py --shard $k --shards 8 --features food101 & done; wait
python build_filter.py food101                       # data/food101/selection/{CBF,RCB}_{73937,141726}.json
```

### Choosing the filter for each dataset
`build_filter.py` also chooses between the two filters without any training. Among the 73,937 web images most similar
to the user's data, it measures how evenly they spread over the user's classes (class coverage) and how much more
similar they are than the rest of the pool (relevance lift). RCB is used when coverage >= 0.5 and lift >= 0.15,
otherwise CBF (the default). The choice is written to `data/<dataset>/selection/selection.json` (`chosen_filter`).

| | Food-101 | Pets | CUB-200 | Flowers-102 | Caltech-256 |
|---|---|---|---|---|---|
| Class coverage | 0.674 | 0.808 | 0.630 | 0.593 | 0.309 |
| Relevance lift | 0.251 | 0.235 | 0.246 | 0.304 | 0.104 |
| Chosen filter | RCB | RCB | RCB | RCB | CBF |

## Results
Test top-1 (%), ResNet-18, up to 40 labelled images per class, fine-tuning only, multiscale evaluation, seed 17.

| Method | Food-101 | Pets | CUB-200 | Flowers-102 | Caltech-256 |
|---|---|---|---|---|---|
| Scratch | 24.61 | 39.06 | 50.71 | 48.77 | 39.86 |
| SSL on all web images (2.19M) | 51.79 | 71.46 | 65.31 | 84.21 | 60.39 |
| SSL on random web images (74K) | 51.41 | 72.14 | 66.62 | 83.62 | 60.74 |
| SSL on CBF-filtered images (74K) | 53.05 | 74.16 | 66.72 | 86.32 | 64.18 |
| SSL on RCB-filtered images (74K) | 56.86 | 74.52 | 68.12 | 87.90 | 59.12 |
| **Ours** (filter chosen per dataset, 74K) | **56.86** | **74.52** | **68.12** | **87.90** | **64.18** |
