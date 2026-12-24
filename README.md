# 多模态学习课程期末项目：权重回收对齐复现

本仓库是课程期末项目的代码仓库，代码主体来自 ICML 2026 论文
*"Supervised Classification Heads as Semantic Prototypes: Unlocking Vision-Language Alignment via Weight Recycling"*
（Mendez, Confalonieri, Diaz-Rodriguez）的官方开源实现
<https://github.com/david-mnd/recycling4vlalignment>（MIT License，版权与引用信息见 `LICENSE` 与 `CITATION.cff`）。
论文、方法与原始实现均归原作者所有；除本说明与下方列出的两个新增文件外，上游代码与文档未作改动。

## 本仓库新增的内容

- `clip_prompt_ensemble.py`：CLIP ViT-B/32 零样本分类基线（21 个 prompt 模板取平均），覆盖 9 个分类数据集，对应复现中的 Base 方法。
- `fetch_url.sh`：分块并行下载并做大小 / MD5 校验的数据集下载辅助脚本。

数据集、模型权重、对齐器 checkpoint 与实验结果文件体积较大且可再生成，均未纳入版本控制（沿用上游 `.gitignore`）。
本次复现的实验结果数据不包含在仓库中。

复现补充说明：

- 数据集与模型权重按下方上游 README 的 Setup / Local Paths 准备。
- Base 基线运行方式：`python clip_prompt_ensemble.py dtd cifar10 cifar100 eurosat flowers102 oxfordpets resisc45 places365 food101`
- 论文方法（权重回收）使用上游主入口 `classification_and_retrieval.py`，示例见下方 Example。

---

# Supervised Classification Heads as Semantic Prototypes

Official implementation for the article **"Supervised Classification Heads as Semantic Prototypes: Unlocking Vision-Language Alignment via Weight Recycling"**
ICML 2026 [[arXiv](https://arxiv.org/abs/2605.22484)].
Project page: [Recycling4VLAlignment](https://david-mnd.github.io/recycling4vlalignment/).

This repository is a clean reproducibility release derived from the research workspace used for the paper.

![Graphical abstract for Supervised Classification Heads as Semantic Prototypes](assets/graphical_abstract.png)

## Abstract

Vision-Language Models (VLMs) excel at tasks like zero-shot classification and
cross-modal retrieval by mapping images and text to a shared space, but this
requires expensive end-to-end training with massive paired datasets. Current
post-hoc alignment methods reduce computational costs by connecting pretrained
encoders through lightweight mappings, yet still demand substantial paired data.
In this work, we investigate the potential of repurposing the classification
heads of pretrained vision models as semantic prototypes. The recycling of these
weights, typically discarded after pretraining, unlocks two distinct
capabilities: it enables zero-shot alignment by using weights as semantic
anchors, and serves as a robust data augmentation strategy by mixing these
prototypes with real image-text pairs. We demonstrate that integrating our
approach with several state-of-the-art post-hoc alignment techniques
consistently boosts accuracy in cross-modal retrieval, zero- and few-shot
classification tasks.

## Repository Layout

```text
classification_and_retrieval.py   Main experiment CLI
alignment/                        Alignment models and training code
config/                           Model, dataset, and path configuration
dataloaders/                      Dataset loading utilities
evaluation/                       Classification and retrieval evaluation
utils/                            Model, text, data, and helper utilities
analyses/                         Selected paper analysis scripts
other_methods/csa/                Minimal CCA dependency used by the paper code
data/                             Small label/split metadata only
assets/                           README figures and lightweight public assets
paper/                            Local ignored PDF staging directory
```

## Setup

Create the environment with Conda:

```bash
conda env create -f environment.yml
conda activate recycling4vlalignment
```

The code downloads public torchvision datasets when possible. Large datasets,
model weights, cached embeddings, and checkpoints are intentionally not tracked
in Git.

## Local Paths

By default, paths are repo-relative:

- data: `./data`
- model weights: `./weights`
- embeddings: `./data/embeddings`
- aligner checkpoints: `./aligner_checkpoints`

You can override these paths:

```bash
export RECYCLING4VLALIGNMENT_DATA_DIR=/path/to/data
export RECYCLING4VLALIGNMENT_WEIGHTS_DIR=/path/to/weights
export RECYCLING4VLALIGNMENT_EMBEDDINGS_DIR=/path/to/embeddings
export RECYCLING4VLALIGNMENT_CHECKPOINT_DIR=/path/to/checkpoints
```

## Example

Run zero-shot DTD classification with MLP alignment:

```bash
python classification_and_retrieval.py \
  --image_models "timm/beit_base_patch16_224.in22k_ft_in22k" \
  --text_models "clip_vitb32" \
  --task classification \
  --mode MLP \
  --datasets dtd \
  --seed 42
```

## Paper Reproduction

The main CLI supports the paper's classification and retrieval experiments:

- `--task classification` or `--task retrieval`
- `--mode MLP`, `--mode CCA`, or `--mode text2concepts`
- `--sequential_training` for few-shot sequential training
- `--dataset_img_repr` and `--few_shot_samples` for image-representation and few-shot settings

For full-scale reproduction, make sure the required datasets and cached model
weights are available through the path variables above.

## Extra Analysis

The selected analysis scripts include Mutual K-NN alignment checks for comparing
semantic neighborhood preservation between visual and textual representations.

## Citation

If you use this repository, please cite the ICML 2026 paper:

```bibtex
@inproceedings{mendez2026supervised,
  title = {Supervised Classification Heads as Semantic Prototypes: Unlocking Vision-Language Alignment via Weight Recycling},
  author = {Mendez, David and Confalonieri, Roberto and Diaz-Rodriguez, Natalia},
  booktitle = {Proceedings of the International Conference on Machine Learning (ICML)},
  year = {2026},
  archivePrefix = {arXiv},
  eprint = {2605.22484},
  primaryClass = {cs.CV},
  url = {https://arxiv.org/abs/2605.22484}
}
```
