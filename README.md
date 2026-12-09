# LensCT: Fine-Grained AI-Involved Text Detection via Temporal-Hierarchical Tomograms of LLM Internals

[![CC BY-SA 4.0][cc-by-sa-shield]][cc-by-sa]
[![Python 3.12+](https://img.shields.io/badge/Python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.11+-red.svg)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/Transformers-5.4.0+-green.svg)](https://github.com/huggingface/transformers)

[cc-by-sa]: http://creativecommons.org/licenses/by-sa/4.0/
[cc-by-sa-image]: https://licensebuttons.net/l/by-sa/4.0/88x31.png
[cc-by-sa-shield]: https://img.shields.io/badge/License-CC%20BY--SA%204.0-lightgrey.svg

---

Table of Contents
---
- [LensCT: Fine-Grained AI-Involved Text Detection via Temporal-Hierarchical Tomograms of LLM Internals](#lensct-fine-grained-ai-involved-text-detection-via-temporal-hierarchical-tomograms-of-llm-internals)
  - [Table of Contents](#table-of-contents)
  - [Overview](#overview)
  - [Dataset](#dataset)
  - [Code Implementation](#code-implementation)
    - [Code Structure](#code-structure)
    - [Running the Code](#running-the-code)
    - [Output Organization](#output-organization)
  - [Cite Our Work](#cite-our-work)

## Overview
- This is the official implementation for NeurIPS 2026 paper "[LensCT: Fine-Grained AI-Involved Text Detection via Temporal-Hierarchical Tomograms of LLM Internals](https://neurips.cc/virtual/2026/poster/151027)".
- [[video](https://neurips.cc/virtual/2026/poster/151027)\] | \[[slides](https://neurips.cc/media/neurips-2026/Slides/151027.pdf)\] | \[[poster](https://neurips.cc/media/PosterPDFs/NeurIPS%202026/151027.png)\] | \[[paper](https://openreview.net/pdf?id=dWfmHmnjCZ)\]
- LensCT makes a frozen LLM's internal predictive behavior visible as a tomogram: an image-like map of how the model responds across tokens and layers. A vision backbone then reads this tomogram to classify the level of AI involvement in a text: **Human**, **AI-Polished**, **AI-Extended**, or **AI-Generated**.

<img src="Imgs/Overview.png" width="900px"/>

## Dataset
- Our benchmark covers four levels of AI involvement (Human, AI-Polished, AI-Extended, AI-Generated) across five domains (Peer Review, Student Essay, News, Customer Review, QA Forum) and six frontier LLM generators (Sonnet-4.6, GPT-5.4, DeepSeek-V3.2, Kimi-K2.5, GLM-5, Qwen-3-235B).
- It contains **697,500** samples in total: 237,500 clean English samples (2,000 for training and 500 for testing per domain-class combination, with the three AI-involved classes paired with each generator), 190,000 test samples translated into four languages (Chinese, German, Spanish, French), and 270,000 test samples under six adversarial attacks (DIPPER, back-translation through Chinese, back-translation through German, DeepWordBug, TextFooler, TextBugger).
- We have uploaded our dataset to Hugging Face <img src="https://huggingface.co/front/assets/huggingface_logo.svg"
    alt="Hugging Face Logo"
    width="25"
    style="vertical-align: middle; margin-left: 5px;" />.  Please refer to the [link](https://huggingface.co/datasets/HanxiGuo/LensCT_Dataset) for more details. The code loads the dataset from Hugging Face automatically, so no manual download is needed.

## Code Implementation

### Code Structure

The project is organized into two main Python files:

- **lensct.py:**
  This is the main script that:
  - Parses command line arguments.
  - Loads the dataset from Hugging Face.
  - Trains LensCT on one domain and one generator, and evaluates it under one of five settings:
    - **In-distribution:** train and test on the same domain and generator.
    - **Cross-model:** train on one generator, test on another generator within the same domain.
    - **Cross-domain:** train on one domain, test on another domain with the same generator.
    - **Cross-language:** train on English text, test on translations in Chinese, German, Spanish, or French.
    - **Adversarial:** train on normal text, test on text attacked by one of the six attacks.
  - Reports macro-AUROC as the primary metric, with macro-accuracy, macro-precision, macro-recall, and macro-F1 as complementary metrics.
  - Saves the tomograms, the trained vision backbone, and the evaluation results in a structured output directory.

- **lensct_utils.py:**
  Contains the three stages of LensCT:
  - **Layer-Wise Internal Probing:** feeds the text to a frozen surrogate LLM in a single forward pass, applies the logit lens at every transformer layer, and probes each position along three context directions: *Input Recall*, *Next Prediction*, and *Future Forecast*.
  - **Tomogram Assembly:** stacks the probes into a three-channel raw tomogram of shape 3 × L × (T−2), applies per-sample z-score normalization, and resizes it to the canonical tomogram of shape 3 × 224 × 224 with bilinear interpolation.
  - **AI-Involvement Classification:** trains a vision backbone on the canonical tomograms to classify the level of AI involvement. Only the vision backbone is updated; the surrogate LLM stays frozen.

---

### Running the Code

**1. Set up your environment:**
```bash
conda create -n lensct_env python=3.12
conda activate lensct_env
# install pytorch, please refer to https://pytorch.org/get-started/previous-versions/ to install the newest version that fits your device. We only show the install commands for the latest pytorch version.
pip3 install torch torchvision
# install other dependencies
pip install transformers timm datasets scikit-learn tqdm numpy accelerate
```

**2. Run the code:**

First, please set up the GPU devices, e.g.,
```bash
export CUDA_VISIBLE_DEVICES=0
```

The Gemma and Llama surrogate LLMs are gated on Hugging Face. If you want to use them, please request access on their model pages and log in first:
```bash
huggingface-cli login
```

Then, you can run the code with the following command:
```bash
python lensct.py --domain={domain} --generator={generator}
```

**Example commands:**

*In-distribution (train and test on the same domain and generator):*
```bash
python lensct.py \
    --domain Student_Essay \
    --generator DeepSeek-V3.2
```

*Cross-model (test on another generator):*
```bash
python lensct.py \
    --domain Student_Essay \
    --generator DeepSeek-V3.2 \
    --test_generator GPT-5.4
```

*Cross-domain (test on another domain):*
```bash
python lensct.py \
    --domain Student_Essay \
    --generator DeepSeek-V3.2 \
    --test_domain News
```

*Cross-language (test on translated text):*
```bash
python lensct.py \
    --domain Student_Essay \
    --generator DeepSeek-V3.2 \
    --test_variant zh
```

*Adversarial (test on attacked text):*
```bash
python lensct.py \
    --domain Student_Essay \
    --generator DeepSeek-V3.2 \
    --test_variant DIPPER
```

*Another surrogate LLM or vision backbone:*
```bash
python lensct.py \
    --domain Student_Essay \
    --generator DeepSeek-V3.2 \
    --surrogate Qwen3.5-4B \
    --backbone ViT-Tiny \
    --pretrained
```

The first run for a domain and generator extracts and saves the tomograms and trains the vision backbone. Later runs with the same training setting reuse the saved tomograms and the trained vision backbone, so the out-of-distribution and adversarial evaluations only extract the tomograms of the new test set.

**Argument Reference:**

| **Argument**       | **Default / Choices**                                                                                   | **Explanation**                                                                                                                                                                                                 |
|--------------------|---------------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `--seed`           | *Default:* 42                                                                                           | Sets the random seed for reproducibility in Python's `random`, NumPy, and PyTorch.                                                                                                                              |
| `--surrogate`      | *Default:* `Qwen3.5-9B` <br> *Choices:* `Gemma-3-270M`, `Gemma-3-1B`, `Gemma-2-2B`, `Gemma-2-9B`, `Llama-3.2-1B`, `Llama-3.2-3B`, `Llama-3.1-8B`, `Qwen3.5-0.8B`, `Qwen3.5-2B`, `Qwen3.5-4B`, `Qwen3.5-9B` | Specifies the frozen surrogate LLM used for layer-wise internal probing.                                                                                              |
| `--backbone`       | *Default:* `ResNet-18` <br> *Choices:* `ResNet-18`, `ViT-Tiny`, `ViT-Small`, `ViT-Base`, `Swin-Tiny`, `CLIP-ViT-B/16` | Specifies the vision backbone that classifies the tomogram.                                                                                                                                       |
| `--pretrained`     | *Default:* off                                                                                          | Starts the vision backbone from pretrained weights. By default, the vision backbone is trained from scratch.                                                                                                    |
| `--domain`         | **Required** <br> *Choices:* `Peer_Review`, `Student_Essay`, `News`, `Customer_Review`, `QA_Forum`      | Specifies the training domain.                                                                                                                                                                                  |
| `--generator`      | **Required** <br> *Choices:* `Sonnet-4.6`, `GPT-5.4`, `DeepSeek-V3.2`, `Kimi-K2.5`, `GLM-5`, `Qwen-3-235B` | Specifies the training generator.                                                                                                                                                                            |
| `--test_domain`    | *Default:* same as `--domain`                                                                           | Specifies the test domain. Set it to another domain for the cross-domain setting.                                                                                                                               |
| `--test_generator` | *Default:* same as `--generator`                                                                        | Specifies the test generator. Set it to another generator for the cross-model setting.                                                                                                                          |
| `--test_variant`   | *Default:* `en` <br> *Choices:* `en`, `zh`, `de`, `es`, `fr`, `DIPPER`, `BackTrans-ZH`, `BackTrans-DE`, `DeepWordBug`, `TextFooler`, `TextBugger` | Specifies the test text variant. `en` is clean English. A language code selects the cross-language setting. An attack name selects the adversarial setting, where the three AI-involved classes are attacked and Human text stays clean. |

The remaining hyperparameters are fixed in `lensct_utils.py` to the values used in the paper: inputs truncated to 2,048 tokens, AdamW with peak learning rate 2e-4, minimum learning rate 1e-6, weight decay 0.05, a three-epoch linear warmup followed by cosine decay, up to 50 epochs with early stopping patience 10, and batch size 64.

---

### Output Organization
- Tomograms: `./results/{surrogate}/tomograms/{domain}/Human/{variant}_{split}.pt` and `./results/{surrogate}/tomograms/{domain}/{generator}/{class}/{variant}_{split}.pt`
- Trained vision backbone: `./results/{surrogate}/{backbone}_{scratch or pretrained}/{domain}_{generator}_seed{seed}/detector.pt`
- Evaluation results: `{test_domain}_{test_generator}_{test_variant}.json` in the same directory as the trained vision backbone
- Example: `./results/Qwen3.5-9B/ResNet-18_scratch/Student_Essay_DeepSeek-V3.2_seed42/Student_Essay_GPT-5.4_en.json`

---

## Cite Our Work
 If you find our work helpful, please consider citing our paper and giving us a star &star;:
 ```bibtex
 @inproceedings{guo2026lensct,
    title={Lens{CT}: Fine-Grained {AI}-Involved Text Detection via Temporal-Hierarchical Tomograms of {LLM} Internals},
    author={Guo, Hanxi and Cheng, Siyuan and Zhang, Kaiyuan and Shen, Guangyu and Zhang, Xiangyu},
    booktitle={The Fortieth Annual Conference on Neural Information Processing Systems},
    year={2026},
    url={https://openreview.net/forum?id=dWfmHmnjCZ}
  }
 ```
