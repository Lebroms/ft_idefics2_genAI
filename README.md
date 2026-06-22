# Fine-Tuning IDEFICS2 for Structured Vision-Language Tasks

This repository contains a university Generative AI project on IDEFICS2, based on the paper *What matters when building vision-language models?*. The project studies the model and evaluates parameter-efficient fine-tuning on two structured multimodal generation tasks: receipt information extraction and mathematical plot analysis.

The work was designed for Google Colab GPU constraints. The notebooks therefore use QLoRA/LoRA adapters, 4-bit quantization, and Hugging Face tooling rather than full model fine-tuning.

## Project Overview

IDEFICS2 is an 8B vision-language model that combines image inputs and text prompts to generate text outputs. This project focuses on whether adapter-based fine-tuning can adapt IDEFICS2 to domains that require structured JSON-style outputs.

The repository includes:

- Course materials and presentation artifacts in `docs/`.
- Colab-oriented notebooks for training, evaluation, and demos in `notebooks/`.
- Lightweight reusable utilities in `src/idefics2_ft/`.

## Experiments

### Experiment 1: Receipt JSON Extraction

- **Model:** `HuggingFaceM4/idefics2-8b`
- **Dataset:** CORD-v2 (`naver-clova-ix/cord-v2`)
- **Task:** extract receipt menu items into a structured format with item name, count, price, and notes.
- **Training setup:** 700 training samples, 100 validation samples, 4 epochs, LoRA with 4-bit quantization.
- **Result summary:** the fine-tuned model improved field-level similarity across item names, counts, prices, and notes. The largest improvement was observed for item-specific notes, from 0.19 to 0.81 average similarity.

### Experiment 2: Mathematical Plot Analysis

- **Model:** `HuggingFaceM4/idefics2-8b-base`
- **Dataset:** synthetic mathematical plot images with JSON annotations.
- **Task:** generate structured JSON containing function type, equation parameters, and plot color.
- **Training setup:** 2,400 training images, 300 validation images, 300 in-distribution test images, and 50 out-of-distribution stress-test images.
- **Result summary:** fine-tuning achieved strong schema compliance and function-type recognition. Numerical parameter extraction and out-of-distribution generalization remained the main limitations.

## Repository Structure

```text
.
├── docs/
│   ├── exam_guidelines.pdf
│   ├── idefics2_paper.pdf
│   ├── math_experiment_log.md
│   ├── presentation_slides.pdf
│   ├── receipt_experiment_log.pdf
│   └── source_list.pdf
├── notebooks/
│   ├── math/
│   │   ├── 01_finetune_idefics2_math_plots.ipynb
│   │   ├── 02_evaluate_math_models.ipynb
│   │   └── 03_evaluate_math_ood_robustness.ipynb
│   └── receipts/
│       ├── 01_finetune_idefics2_receipts.ipynb
│       └── 02_receipt_live_demo.ipynb
├── src/
│   └── idefics2_ft/
├── .gitignore
├── README.md
└── requirements.txt
```

## Installation

The notebooks are intended for a GPU runtime, preferably Google Colab with a T4 or better GPU.

```bash
pip install -r requirements.txt
```

For Colab usage, clone the repository or upload the notebooks, then install the dependencies from the first notebook cell.

## Usage

Recommended execution order:

1. Run `notebooks/math/01_finetune_idefics2_math_plots.ipynb` to train the math-plot adapter.
2. Run `notebooks/math/02_evaluate_math_models.ipynb` to compare base, instructed, and fine-tuned variants on the in-distribution test set.
3. Run `notebooks/math/03_evaluate_math_ood_robustness.ipynb` to evaluate the fine-tuned math model on out-of-distribution plots.
4. Run `notebooks/receipts/01_finetune_idefics2_receipts.ipynb` to train the receipt adapter on CORD-v2.
5. Run `notebooks/receipts/02_receipt_live_demo.ipynb` to compare the default and fine-tuned receipt models.

The original experiments used Google Drive paths for datasets and adapter checkpoints. Update the configuration variables near the top of each notebook before running:

- `BASE_DRIVE_PATH`
- `TRAIN_FILE`
- `VALIDATION_FILE`
- `TEST_FILE_PATH`
- `OOD_TEST_FILE_PATH`
- `ADAPTER_PATH`
- `OUTPUT_DIR`

Large datasets, model checkpoints, adapters, and generated prediction files are intentionally excluded from version control.

## Results Summary

### Mathematical Plot Evaluation

| Model | Samples | JSON Syntax % | Strict Schema % | Type Acc % | Param Acc % |
|:--|--:|--:|--:|--:|--:|
| Base Model | 300 | 0.0 | 0.0 | 0.0 | 0.0 |
| Instruct Model | 300 | 10.7 | 10.7 | 0.3 | 0.0 |
| Fine-tuned | 300 | 100.0 | 100.0 | 100.0 | 11.7 |

### Mathematical Plot Robustness

| Test Set | Samples | JSON Syntax % | Strict Schema % | Type Acc % | Param MAE | Color Avg Error (RGB) |
|:--|--:|--:|--:|--:|--:|--:|
| Standard Test | 50 | 100.0 | 100.0 | 100.0 | 0.9477 | 0.0 |
| OOD Test | 50 | 100.0 | 100.0 | 76.0 | 2.4233 | 125.5 |

### Receipt Extraction

| Field | Default Model Score | Fine-Tuned Score |
|:--|--:|--:|
| Item names (`nm`) | 0.87 | 0.90 |
| Count (`cnt`) | 0.33 | 0.81 |
| Prices (`price`) | 0.75 | 0.87 |
| Notes (`notes`) | 0.19 | 0.81 |

## Limitations

- The math model produces valid structured output but has limited numerical precision.
- Out-of-distribution plot styles reduce function-type accuracy and color generalization.
- Receipt extraction remains vulnerable to low-resolution images, dense layouts, and ambiguous text.
- The original experiments depend on external datasets, Hugging Face model downloads, and local Google Drive checkpoint paths.

## References

- Source list: `docs/source_list.pdf`
- Hugo Laurençon et al., *What matters when building vision-language models?*
- Hugging Face IDEFICS2 model documentation
- Hugging Face Transformers
- Hugging Face PEFT
- CORD-v2 dataset: `naver-clova-ix/cord-v2`
