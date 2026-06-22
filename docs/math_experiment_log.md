# Experiment Log: Fine-Tuning IDEFICS2 for Mathematical Plot Analysis

## Introduction

This project explores the adaptation of IDEFICS-2, a pre-trained Vision-Language Model, to a specialized task: extracting structured mathematical information from plot images. The goal is to input an image of a mathematical function (such as a parabola, sine wave, or exponential curve) and obtain a JSON representation containing the function type, its equation, numerical parameters, and the plot color.

---

## Experimental Setup

### Model Architecture and Training Strategy

The base model is `HuggingFaceM4/idefics2-8b-base`, an 8-billion parameter vision-language model. Given the computational constraints of our environment (Google Colab with a T4 GPU), we adopted a parameter-efficient fine-tuning approach using LoRA with 4-bit quantization (QLoRA). This strategy reduced the number of trainable parameters to approximately 49.6 million, while preserving the pre-trained knowledge encoded in the frozen weights.

The training was conducted over 2 epochs with a learning rate of 2×10⁻⁴. Due to memory limitations, we used a batch size of 1 with gradient accumulation over 16 steps, effectively simulating a batch size of 16.

### Dataset Composition

The dataset consists of synthetically generated plot images with corresponding JSON annotations. Each image depicts a single mathematical function plotted on a standard Cartesian grid, and the annotation specifies the function type (e.g., "quadratic", "sine", "exponential"), the symbolic equation, the numerical parameters, and the curve color.

The data was split as follows: 2,400 images for training, 300 for validation, and 300 for in-distribution testing. Additionally, we created a separate set of 50 out-of-distribution (OOD) images designed to stress-test the model's generalization. Compared to the training data, these OOD samples differ in several ways: completely random colors instead of the fixed training palette, parameter values outside the ranges seen during training, variable line styles and thicknesses, and modified or absent grid patterns.

---

## Experiments and Results

### Test 1: Comparison of Model Variants

The first experiment aimed to establish a baseline by comparing three model configurations on the standard test set: the original IDEFICS2 base model (without any fine-tuning), the instruction-tuned variant, and our fine-tuned version.

The results revealed a striking difference in capabilities. As we expected, the base model completely failed to produce valid JSON output, generating free-form text instead. The instruction-tuned model showed marginal improvement, successfully outputting valid JSON in about 10% of cases, but the content accuracy remained essentially zero. In contrast, our fine-tuned model achieved perfect JSON format compliance and correctly identified the function type and color in almost all cases.

However, the numerical parameter extraction proved to be a persistent challenge. Even on in-distribution test data, the model correctly predicted parameters within a tolerance of ±0.1 in only about 12% of cases. This suggests that while the model learned the structural and categorical aspects of the task, numerical precision remains difficult for the architecture.

The evaluation measures whether each model produces:
- a correct json syntax
- a matching json with the one in the ground truth
- the correct type of the function
- the correct parameters of the function

In the table below the results are summarized.


| Model          |   Samples |   JSON Syntax % |   Strict Schema % |   Type Acc % |   Param Acc % |
|:---------------|----------:|----------------:|------------------:|-------------:|--------------:|
| Base Model     |       300 |             0   |               0   |          0   |           0   |
| Instruct Model |       300 |            10.7 |              10.7 |          0.3 |           0   |
| Finetuned      |       300 |           100   |             100   |        100   |          11.7 |      




### Test 2: Robustness Evaluation on Out-of-Distribution Data

To assess how well the model generalizes beyond its training distribution, we evaluated it on 50 OOD images featuring visual variations not seen during training (different color palettes, grid configurations, and plotting styles).

The model maintained perfect structural compliance even on unfamiliar visual inputs (100% JSON Syntax and Strict Schema validity), demonstrating that it robustly learned the format requirements. However, the other task performances degraded: function type accuracy dropped from 100% to 76%, and parameter estimation became less precise, with the Mean Absolute Error (MAE) increasing from 0.95 to 2.42. Furthermore, the model struggled significantly with color generalization, as the average RGB error spiked from 0 (perfect match) to 125.5.

We utilized the following metrics for evaluation:

- JSON Syntax & Strict Schema %: Measures the structural validity of the output and adherence to the required JSON keys.

- Type Accuracy %: The classification accuracy of the identified function or geometric shape.

- Param MAE: The Mean Absolute Error (macro-averaged) between the predicted and ground truth numerical parameters.

- Color Avg Error (RGB): The average Euclidean distance between the predicted and actual rgb color codes.

| Model                     |   Samples |   JSON Syntax % |   Strict Schema % |   Type Acc % |   Param MAE |   Color Avg Error (RGB) |
|:--------------------------|----------:|----------------:|------------------:|-------------:|------------:|------------------------:|
| Standard Test (Reference) |        50 |             100 |               100 |          100 |      0.9477 |                     0   |
| OOD Test (Stress Test)    |        50 |             100 |               100 |           76 |      2.4233 |                   125.5 |

---

## Reflections and Conclusions

### Successes

The most significant achievement of this project is demonstrating that parameter-efficient fine-tuning can successfully adapt a large vision-language model to a specialized structured output task with minimal computational resources. The model learned to produce syntactically correct JSON with the exact required schema for the task and categorical recognition (function type and color).
### Limitations

The main weakness lies in numerical precision. The model struggles to accurately extract quantitative parameters from visual information, even when it correctly identifies what type of function is depicted.

The poor generalization to out-of-distribution data also reveals that the model learned visual correlations rather than mathematical understanding.

### Directions for Future Work

Several avenues could address these limitations. First, expanding the training dataset with greater visual diversity would likely improve generalization. Second, the numerical extraction problem might benefit from architectural modifications, such as adding a dedicated regression head for parameter prediction.
