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
