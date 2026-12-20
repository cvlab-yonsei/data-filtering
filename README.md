# User-Data-Aware Web Data Filtering for Self-Supervised Pretraining

From a large pool of web images, we select only the images related to a user's small labelled dataset (tens of images
per class) and use them for self-supervised pretraining. The pretrained network is then fine-tuned on the user's
labels and improved by self-training on the selected web images.

## Method
1. **Quality filter**: drop small, extremely elongated, nearly blank or flat web images.
2. **Scoring**: for every web image, a classifier trained on the user's labels predicts a class and its confidence,
   and the *relevance* is the mean cosine similarity to the 10 most similar labelled images.
3. **Filtering** (73,937 images, about 3% of the pool), with one of three filters:
   * **CEB** (class- and exemplar-balanced): the same number of images per predicted class; within a class the images
     are spread over the user's labelled images (each web image belongs to its most similar labelled image, and the
     labelled images take their images in turn, by confidence).
   * **RCEB** (relevance-first CEB): keep the most relevant images (3x the target size), then CEB within them.
   * **RCB** (relevance-first class-balanced): keep the most relevant images (3x the target size), then the same number
     of images per predicted class within them, by confidence.
4. **Choosing the filter, without training**: among the 73,937 most relevant web images,
   * *class coverage*: how evenly they spread over the user's classes (exp(entropy) / classes; 1 = even);
   * *relevance lift*: how much more relevant they are than the rest of the pool (median minus pool median).

   RCB is chosen when lift >= 0.31 (very similar web images are plentiful); otherwise RCEB when coverage >= 0.5 and
   lift >= 0.15 (similar web images exist for most classes); otherwise CEB.

| | Intel-Scene | CIFAR-100 | Food-101 | Pets | Flowers-102 | STL-10 | EuroSAT | Caltech-256 | Caltech-101 | Aircraft | GTSRB | RESISC45 |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Class coverage | 0.884 | 0.563 | 0.674 | 0.808 | 0.593 | 0.861 | 0.709 | 0.309 | 0.414 | 0.325 | 0.393 | 0.405 |
| Relevance lift | 0.358 | 0.313 | 0.251 | 0.235 | 0.304 | 0.225 | 0.244 | 0.104 | 0.147 | 0.259 | 0.210 | 0.253 |
| Chosen filter | RCB | RCB | RCEB | RCEB | RCEB | RCEB | RCEB | CEB | CEB | CEB | CEB | CEB |

## Getting Started
```bash
pip install -r requirements.txt
```
Paths are set in `configs/paths.json` and hyper-parameters in `configs/recipe.json`.

```bash
# 1. data: user dataset (cache + splits) and web-image pool (deduplicated, overlaps with the user dataset removed)
python prepare_target.py food101
python build_pool.py --root /dataset/CC3M --pattern "images/*.jpg" --protect food101

# 2. scorer and relevance encoder, both from random web images (the scorer is also the "random" baseline)
python train_ssl.py --images data/web/random_73937.json --out weights/random.pt
python train_ssl.py --images data/web/random_73937.json --local-crops 0 --out weights/relevance_encoder_resnet18.pt
python finetune.py --target food101 --init weights/random.pt --out work/food101_random.pt
python selftrain.py --target food101 --teacher work/food101_random.pt --encoder weights/random.pt \
    --pool data/web/random_141726.json --out weights/scorer/resnet18/food101.pt

# 3. filtering: score the pool, build every filter and choose one (data/food101/selection/selection.json)
python score_pool.py --features food101
python build_filter.py food101

# 4. pretraining, fine-tuning, self-training, evaluation (with the chosen filter, here RCEB)
python train_ssl.py --images data/food101/selection/RCEB_73937.json --out weights/food101_RCEB.pt
python finetune.py --target food101 --init weights/food101_RCEB.pt --out work/food101_RCEB.pt
python selftrain.py --target food101 --teacher work/food101_RCEB.pt --encoder weights/food101_RCEB.pt \
    --pool data/food101/selection/RCEB_141726.json --out work/food101_RCEB_st.pt
python eval.py --target food101 --out results/food101_RCEB.json --pick finetune=work/food101_RCEB.pt selftrain=work/food101_RCEB_st.pt
```
Baselines: scratch (`finetune.py --init random`, `selftrain.py --encoder random`) and SSL on all web images
(`--images data/web/pool.json`).

## Results
Test top-1 (%). Each entry is the fine-tuned or the self-trained model, whichever has the higher development accuracy.
**Bold**: the filter chosen by the rule. Unless stated otherwise: ResNet-18, up to 40 labelled images per class.

| Pretraining data | Intel-Scene | CIFAR-100 | Food-101 | Pets | Flowers-102 | STL-10 |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| None (scratch) | 62.53 | 34.11 | 27.40 | 39.06 | 48.77 | 37.90 |
| All web images (2.19M) | 87.90 | 50.71 | 51.79 | 71.46 | 84.21 | 69.67 |
| Random web images (74K) | 86.13 | 49.29 | 51.73 | 72.14 | 83.62 | 68.84 |
| RCB (74K) | **89.03** | **54.86** | 57.85 | 75.42 | 87.90 | 73.55 |
| RCEB (74K) | 88.73 | 53.27 | **58.51** | **78.00** | **88.10** | **74.71** |
| CEB (74K) | 86.60 | 53.38 | 55.31 | 77.79 | 86.94 | 73.49 |

| Pretraining data | EuroSAT | Caltech-256 | Caltech-101 | Aircraft | GTSRB | RESISC45 |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| None (scratch) | 78.44 | 42.36 | 63.86 | 45.45 | 86.63 | 66.67 |
| All web images (2.19M) | 91.14 | 61.54 | 75.59 | 68.59 | 93.60 | 81.84 |
| Random web images (74K) | 90.08 | 61.39 | 75.44 | 67.72 | 94.05 | 81.90 |
| RCB (74K) | 91.06 | 60.64 | 76.73 | 67.42 | 93.49 | 82.27 |
| RCEB (74K) | **91.70** | 61.13 | 75.77 | 66.22 | 93.86 | 81.59 |
| CEB (74K) | 90.34 | **66.07** | **78.71** | **68.86** | **94.28** | **82.57** |

### Number of labelled images (Pets, Food-101)
Only the earlier two filters (CBF, RCB) were run here; **bold** marks the better of the two.
The same chain with a different number of labelled images per class (`--labels`). The filtered lists and pretrained
encoders of the 40-image setting are reused; only fine-tuning and self-training change.
```bash
python prepare_target.py pets --max-labels 80      # splits above 40 per class (Food-101: --max-labels 640)
python finetune.py --target pets --init weights/pets_RCB.pt --labels 10 --out work/pets_RCB_10.pt
python selftrain.py --target pets --labels 10 --teacher work/pets_RCB_10.pt --encoder weights/pets_RCB.pt \
    --pool data/pets/selection/RCB_141726.json --out work/pets_RCB_10_st.pt
```

| Pets | 10 per class | 20 per class | 40 per class | 80 per class |
|:---|:---:|:---:|:---:|:---:|
| None (scratch) | 11.39 | 22.05 | 39.06 | 61.57 |
| All web images (2.19M) | 38.35 | 57.43 | 71.46 | 81.17 |
| Random web images (74K) | 37.31 | 57.07 | 72.14 | 80.84 |
| CBF (74K) | 46.82 | 64.38 | 74.27 | 82.99 |
| RCB (74K) | **49.63** | **65.33** | **75.42** | **83.24** |

| Food-101 | 10 per class | 20 per class | 40 per class | 80 per class | 160 per class | 320 per class | 640 per class |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| None (scratch) | 7.84 | 14.08 | 27.40 | 39.50 | 58.43 | 72.03 | 80.09 |
| All web images (2.19M) | 27.92 | 40.54 | 51.79 | 61.24 | 71.37 | 77.78 | 83.10 |
| Random web images (74K) | 27.71 | 39.77 | 51.73 | 61.17 | 70.41 | 77.29 | 82.82 |
| CBF (74K) | 31.52 | 43.53 | 54.42 | 64.12 | 71.56 | 78.86 | 83.21 |
| RCB (74K) | **36.04** | **47.54** | **57.85** | **66.61** | **74.60** | **80.27** | **84.47** |

### Other architectures (Flowers-102, Food-101)
Only the earlier two filters (CBF, RCB) were run here; **bold** marks the better of the two.
The same filtered lists (scored with ResNet-18) pretrain another encoder (`--arch`; ViT-S/16 uses MoCo-v3).
Fine-tuning and self-training read the architecture from the checkpoint; for the scratch baseline use
`--init random --arch vit_s16`.
```bash
python train_ssl.py --arch vit_s16 --images data/food101/selection/RCB_73937.json --out weights/food101_RCB_vit.pt
python finetune.py --target food101 --init weights/food101_RCB_vit.pt --out work/food101_RCB_vit.pt
```

| Flowers-102 | ResNet-18 | ResNet-34 | ResNet-50 | ViT-S/16 |
|:---|:---:|:---:|:---:|:---:|
| None (scratch) | 48.77 | 49.16 | 38.22 | 38.38 |
| All web images (2.19M) | 84.21 | 85.66 | 85.14 | 85.27 |
| Random web images (74K) | 83.62 | 84.16 | 85.38 | 83.15 |
| CBF (74K) | 86.32 | 87.53 | 86.57 | 86.83 |
| RCB (74K) | **87.90** | **89.72** | **90.13** | **88.78** |

| Food-101 | ResNet-18 | ResNet-34 | ResNet-50 | ViT-S/16 |
|:---|:---:|:---:|:---:|:---:|
| None (scratch) | 27.40 | 24.65 | 19.09 | 13.20 |
| All web images (2.19M) | 51.79 | 51.75 | 53.26 | 51.00 |
| Random web images (74K) | 51.73 | 51.09 | 53.24 | 47.29 |
| CBF (74K) | 54.42 | 54.02 | 56.39 | 53.08 |
| RCB (74K) | **57.85** | **59.51** | **61.29** | **58.19** |
