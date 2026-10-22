# Fine-Tuning IDEFICS2 for Structured Vision-Language Tasks

This repository contains a university Generative AI project on IDEFICS2, based on the paper [*What matters when building vision-language models?*](https://arxiv.org/abs/2405.02246). The project studies the model and evaluates parameter-efficient fine-tuning on two structured multimodal generation tasks: receipt information extraction and mathematical plot analysis.

The work was designed for Google Colab GPU constraints. The notebooks therefore use QLoRA/LoRA adapters, 4-bit quantization, and Hugging Face tooling rather than full model fine-tuning.

## Project Overview

IDEFICS2 is an 8B vision-language model that combines image inputs and text prompts to generate text outputs. This project focuses on whether adapter-based fine-tuning can adapt IDEFICS2 to domains that require structured JSON-style outputs.

The repository includes:

- Exam guidelines, presentation slides, experiment logs, and source list in `docs/`.
- Colab-oriented notebooks for training, evaluation, and demos in `notebooks/`.
- The JSON parsing, metric, and model-loading helpers in `src/idefics2_ft/`, collected as a small package. The notebooks keep inline copies so that each one runs on its own in Colab.

## Experiments

### Experiment 1: Receipt JSON Extraction

- **Model:** `HuggingFaceM4/idefics2-8b`
- **Dataset:** [CORD-v2](https://huggingface.co/datasets/naver-clova-ix/cord-v2) (`naver-clova-ix/cord-v2`)
- **Task:** extract receipt menu items into a structured format with item name, count, price, and notes.
- **Training setup:** 700 training samples, 100 validation samples (the first 800 receipts of the CORD-v2 training split), 4 epochs, LoRA with 4-bit quantization.
- **Result summary:** in the live demo on three receipts from the CORD-v2 test split (16 menu items), the fine-tuned model scored a higher field-level similarity than the instructed model without the adapter for item names, counts, prices, and notes. The largest improvement was for item-specific notes, from 0.19 to 0.81 average similarity. This is a qualitative check, not a full test-set evaluation.

### Experiment 2: Mathematical Plot Analysis

- **Model:** `HuggingFaceM4/idefics2-8b-base`
- **Dataset:** synthetic mathematical plot images with JSON annotations (not included in this repository).
- **Task:** generate structured JSON containing function type, equation parameters, and plot color.
- **Training setup:** 2,400 training images, 300 validation images, 300 in-distribution test images, and 50 out-of-distribution stress-test images (random colors, parameter values outside the training ranges, different line styles and grids).
- **Result summary:** fine-tuning achieved strong schema compliance and function-type recognition. Numerical parameter extraction and out-of-distribution generalization remained the main limitations.

## Repository Structure

```text
.
├── docs/
│   ├── exam_guidelines.pdf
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

For Colab usage, clone the repository or upload the notebooks, then install the dependencies from the first notebook cell. That cell installs the `transformers` version each notebook was run with: 4.41.2 for the receipt notebooks and 4.46.1 for the math notebooks. `requirements.txt` is meant for a local environment and excludes `transformers` 5, which no longer provides `AutoModelForVision2Seq`, used by the receipt notebooks.

## Usage

Recommended execution order:

1. Run `notebooks/math/01_finetune_idefics2_math_plots.ipynb` to train the math-plot adapter.
2. Run the inference cell of `notebooks/math/02_evaluate_math_models.ipynb` once for each `SCENARIO` (`BASE`, `INSTRUCT`, `FINETUNED`), then its metrics cell to compare the three variants on the in-distribution test set.
3. Run `notebooks/math/03_evaluate_math_ood_robustness.ipynb` to evaluate the fine-tuned math model on out-of-distribution plots.
4. Run `notebooks/receipts/01_finetune_idefics2_receipts.ipynb` to train the receipt adapter on CORD-v2.
5. Run `notebooks/receipts/02_receipt_live_demo.ipynb` to compare the default and fine-tuned receipt models.

The original experiments used Google Drive paths for datasets and adapter checkpoints. Update the configuration variables near the top of each notebook before running:

- `math/01`: `BASE_DRIVE_PATH`, `OUTPUT_DIR`
- `math/02`: `SCENARIO`, `DATASET_DIR`, `MATH_ADAPTER_PATH`
- `math/03`: `DATASET_DIR`, `ADAPTER_PATH`
- `receipts/01`: `SAVE_PATH`
- `receipts/02`: `ADAPTER_PATH`

The receipt notebooks download CORD-v2 from the Hugging Face Hub, while the math notebooks need a copy of the synthetic plot dataset. Large datasets, model checkpoints, adapters, and generated prediction files are intentionally excluded from version control.

## Results Summary

### Mathematical Plot Evaluation

| Model | Samples | JSON Syntax % | Strict Schema % | Type Acc % | Param Acc % |
|:--|--:|--:|--:|--:|--:|
| Base Model | 300 | 0.0 | 0.0 | 0.0 | 0.0 |
| Instruct Model | 300 | 10.7 | 10.7 | 0.3 | 0.0 |
| Fine-tuned | 300 | 100.0 | 100.0 | 100.0 | 11.7 |

A sample counts towards Param Acc when every predicted parameter is within ±0.1 of the target value.

### Mathematical Plot Robustness

| Test Set | Samples | JSON Syntax % | Strict Schema % | Type Acc % | Param MAE | Color Avg Error (RGB) |
|:--|--:|--:|--:|--:|--:|--:|
| Standard Test | 50 | 100.0 | 100.0 | 100.0 | 0.9477 | 0.0 |
| OOD Test | 50 | 100.0 | 100.0 | 76.0 | 2.4233 | 125.5 |

The standard test row is a random subset of 50 in-distribution test predictions (seed 42), sized to match the OOD set. Color Avg Error is the Euclidean distance between predicted and target RGB values.

### Receipt Extraction

| Field | Default Model Score | Fine-Tuned Score |
|:--|--:|--:|
| Item names (`nm`) | 0.87 | 0.90 |
| Count (`cnt`) | 0.33 | 0.81 |
| Prices (`price`) | 0.75 | 0.87 |
| Notes (`notes`) | 0.19 | 0.81 |

Scores are average `difflib` similarities (0–1) over the 16 menu items of three CORD-v2 test receipts (indices 46, 70, and 74), from the live demo notebook. Each ground-truth item is compared with the predicted item whose name is most similar. The default model is `idefics2-8b` without the adapter, with image splitting enabled.

## Limitations

- The math model produces valid structured output but has limited numerical precision.
- Out-of-distribution plot styles reduce function-type accuracy and color generalization.
- Receipt extraction remains vulnerable to low-resolution images, dense layouts, and ambiguous text.
- The receipt scores come from three receipts, so they show a trend rather than a benchmark result.
- The original experiments depend on external datasets, Hugging Face model downloads, and local Google Drive checkpoint paths. The synthetic plot dataset and the script that generated it are not part of this repository.

## References

- Source list: `docs/source_list.pdf`
- Hugo Laurençon et al., [*What matters when building vision-language models?*](https://arxiv.org/abs/2405.02246), 2024
- [Hugging Face IDEFICS2 model documentation](https://huggingface.co/docs/transformers/model_doc/idefics2)
- [Hugging Face Transformers](https://github.com/huggingface/transformers)
- [Hugging Face PEFT](https://github.com/huggingface/peft)
- CORD-v2 dataset: [`naver-clova-ix/cord-v2`](https://huggingface.co/datasets/naver-clova-ix/cord-v2)

## Team

Team project for the course *Generative AI* (MSc in Intelligent Systems Engineering, Università Campus Bio-Medico di Roma, 2025/26), developed by Luca Scorza, Federico Principi and Gianluca Barnaba.
