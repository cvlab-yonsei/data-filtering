# User-Data-Aware Web Data Filtering for Self-Supervised Pretraining

A data filtering method that selects, from a large pool of web-crawled images (CC3M, 2.19M images), only the images
useful for a user's small labelled dataset, and uses them for self-supervised (SSL) pretraining.

> Work in progress: code is added step by step.

## Pre-requisites
Python 3.10, PyTorch 2.3.1, torchvision 0.18.1 (see `requirements.txt`).

## Configuration
* `configs/paths.json`: data and output locations (paths starting with `./` are relative to the repository root).
* `configs/recipe.json`: every hyper-parameter (SSL, fine-tuning, self-training, filtering, filter-selection rule).
* `utils/common.py`: seed derivation (`derive_seed`), state digests, JSON records, configuration loading.
