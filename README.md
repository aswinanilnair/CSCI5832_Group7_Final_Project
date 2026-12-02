# CSCI 5832 SemEval 2027 Final Project

- Task website: https://propaganda.math.unipd.it/semeval2027task9/index.html
- Codabench page: https://artist.math.unipd.it/competitions/4/

## Team: Group 7

| Name | Email |
|---|---|
| Aswin Anil Nair | [Aswin.Nair@colorado.edu](mailto:Aswin.Nair@colorado.edu) |
| Harshitha Ravishankar | [Harshitha.Ravishankar@colorado.edu](mailto:Harshitha.Ravishankar@colorado.edu) |

# SemEval-2027 Task 9: Analysis of Multimodal Framing in the News

### Paragraph-Level News Framing Detection using Context-Aware Transformers and Ensemble Learning

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Transformers-FFD21E)
![NLP](https://img.shields.io/badge/Domain-NLP-blue)
![SemEval](https://img.shields.io/badge/SemEval-2027-green)

## Overview

This project explores multilingual and multi-label news framing detection as part of **SemEval-2027 Task 9, Subtask 1**, focusing on the English track.

News framing refers to how journalists and media outlets select, emphasize, and organize information to influence how audiences interpret events. The objective of this task is to identify zero or more of 14 predefined framing categories expressed in each paragraph of a news article.

We investigate three context-aware transformer-based approaches using XLM-RoBERTa-large and DeBERTa-v3-large, exploring the effectiveness of multilingual training, additional historical framing data, machine translation, and ensemble learning.

Our final ensemble achieves a **micro-F1 score of 0.436** and a **macro-F1 score of 0.414**, outperforming the organizers' baseline by approximately **23.9% in relative micro-F1** under five-fold document-level cross-validation.

## Project Objectives

- Develop context-aware transformer models for paragraph-level framing detection.
- Investigate the effectiveness of additional training data from SemEval-2023.
- Compare multilingual training with a translate-train approach.
- Address class imbalance and paragraphs without framing labels.
- Optimize classification thresholds and decision rules.
- Evaluate ensemble learning for improving classification performance.
- Assess performance using statistical significance testing and per-frame analysis.

## Task Description

Given a news article and the character offsets of its paragraphs, the system assigns zero or more of the following 14 framing categories to each paragraph.

| ID | Framing Category |
|---|---|
| 1 | Economic |
| 2 | Capacity and Resources |
| 3 | Morality |
| 4 | Fairness and Equality |
| 5 | Legality |
| 6 | Policy Prescription |
| 7 | Crime and Punishment |
| 8 | Security and Defense |
| 9 | Health and Safety |
| 10 | Quality of Life |
| 11 | Cultural Identity |
| 12 | Public Opinion |
| 13 | Political |
| 14 | External Regulation and Reputation |

Paragraphs that do not express any of these frames are assigned the **None** category, which is treated as an additional label during evaluation.

## Dataset

We use multilingual framing datasets from SemEval-2027 Task 9 and SemEval-2023 Task 3.

| Dataset | Articles | Paragraphs | Frameless Paragraphs |
|---|---:|---:|---:|
| SemEval-2027 English | 97 | 1,049 | 24.8% |
| SemEval-2027 Bulgarian | 100 | 881 | 34.7% |
| SemEval-2027 Portuguese | 105 | 1,298 | 8.0% |
| SemEval-2023 (9 languages) | 1,547 | 5,876 | 0.0% |
| SemEval-2027 English Development | 55 | 558 | Unavailable |

The SemEval-2023 dataset provides additional multilingual training examples but introduces a distribution mismatch because it does not contain frameless examples.

The English development dataset does not have publicly available labels and is reserved for leaderboard submissions.

## System Architecture

```mermaid
flowchart TD
    A[SemEval-2027 Dataset] --> D[Data Preprocessing]
    B[SemEval-2023 Dataset] --> D
    C[English Translations of Bulgarian and Portuguese Data] --> D

    D --> E[Context-Aware Paragraph Representation]
    E --> F[Five-Fold Document-Level Splitting]

    F --> G[Approach A: XLM-R Large + 2023 Data]
    F --> H[Approach B: XLM-R Large]
    F --> I[Approach C: DeBERTa-v3 Large]

    G --> J[Two-Stage Fine-Tuning]
    H --> J
    I --> J

    J --> K[Frame Probability Predictions]
    K --> L[Weighted Ensemble]
    L --> M[Threshold and Decision Rule Optimization]
    M --> N[Final Frame Predictions]
```

## Methodology

### 1. Context-Aware Input Representation

Rather than classifying paragraphs in isolation, each paragraph is paired with its surrounding article context.

The input consists of:

- Target paragraph
- Article title
- Up to 700 characters preceding the paragraph
- Up to 700 characters following the paragraph

The resulting input is truncated to a maximum sequence length of 384 tokens.

This approach provides additional information for identifying frames that depend on the broader article context.

### 2. Model Approaches

We investigate three transformer-based approaches alongside the organizers' baseline.

| System | Encoder | Training Data | Input |
|---|---|---|---|
| Baseline | XLM-RoBERTa-base | SemEval-2027 | Paragraph only |
| Approach A | XLM-RoBERTa-large | SemEval-2027 + SemEval-2023 | Paragraph + context |
| Approach B | XLM-RoBERTa-large | SemEval-2027 | Paragraph + context |
| Approach C | DeBERTa-v3-large | English + translated Bulgarian and Portuguese | Paragraph + context |

**Approach A – Multilingual Training with Additional Framing Data**

Investigates whether incorporating historical framing annotations from SemEval-2023 improves performance, particularly for underrepresented framing categories.

**Approach B – Multilingual Training**

Uses only SemEval-2027 training data to isolate the contribution of additional historical framing data.

**Approach C – Translate-Train**

Uses DeBERTa-v3-large with English training data and English translations of Bulgarian and Portuguese paragraphs. The translations were generated with assistance from Claude.

### 3. Two-Stage Fine-Tuning

All three proposed approaches follow a two-stage training strategy.

- **Stage 1:** Train on the broader dataset associated with each approach to learn general framing representations.
- **Stage 2:** Continue fine-tuning on English training examples at a lower learning rate to adapt the model to the target language and annotation distribution.

Early stopping is applied during training, and the Stage 2 checkpoint is retained only if it improves validation performance.

### 4. Class Imbalance and Frameless Paragraphs

To address class imbalance and differences in label distributions, we use:

- Weighted binary cross-entropy loss
- Positive class weighting for rare frames
- Dataset-specific training weights
- Retention of frameless paragraphs as all-zero training targets

Unlike the starter-kit implementation, which discards frameless paragraphs during training, our approaches retain these examples.

Each model produces 14 sigmoid probabilities, with the None category assigned during inference through the decision rule.

### 5. Decision Rule Optimization

Model probabilities are converted into final frame predictions using a combination of:

- Global classification threshold
- Maximum number of predicted frames
- None gate based on the highest predicted frame probability

Decision rules are tuned to maximize micro-F1 on held-out data.

We also investigate per-frame thresholds but find that they tend to overfit the available training data.

### 6. Ensemble Learning

The final system combines probability predictions from all three approaches using weighted averaging.

| Model | Ensemble Weight |
|---|---:|
| Approach A | 0.5 |
| Approach B | 0.2 |
| Approach C | 0.3 |

The final inference configuration uses:

- Classification threshold: 0.29
- None gate: 0.54
- Maximum predicted frames: 4

The reported ensemble performance uses nested selection of decision rules and ensemble weights. The configuration above is selected using all available English training folds for final inference.

## Experimental Setup

### Cross-Validation

We use five-fold document-level cross-validation on the 97 English articles containing 1,049 paragraphs.

- Paragraphs from the same article remain in the same fold.
- Near-duplicate articles are grouped together.
- All systems use the same cross-validation splits.
- Non-English and additional SemEval-2023 data are used only for training.
- Decision rules and ensemble weights are selected using held-out procedures.

### Training Configuration

| Parameter | Configuration |
|---|---|
| Optimizer | AdamW |
| Stage 1 Learning Rate | 1e-5 |
| Stage 2 Learning Rate | 5e-6 |
| Stage 1 Epoch Budget | 5–8 |
| Stage 2 Epoch Budget | 3 |
| Maximum Sequence Length | 384 |
| Effective Batch Size | 16 |
| Weight Decay | 0.01 |
| Learning Rate Warm-up | 10% |
| Gradient Clipping | 1.0 |
| Early Stopping Patience | 2 |
| Hardware | NVIDIA A100 GPU |
| Training Environment | Google Colab |

These configurations apply to the proposed transformer approaches.

### Evaluation Metrics

- Micro-F1 (official evaluation metric)
- Macro-F1
- Precision
- Recall
- Per-frame F1
- Predicted None frequency
- Average predicted frames per paragraph

### Statistical Analysis

We evaluate hyperparameter alternatives and model performance using:

- Paired bootstrap resampling at the article level
- Bonferroni correction for multiple hyperparameter comparisons
- Confidence intervals for performance differences
- Nested selection of ensemble weights and decision rules

## Results

### Overall Model Performance

| Model | Micro-F1 | Macro-F1 | Precision | Recall |
|---|---:|---:|---:|---:|
| Always None | 0.203 | 0.027 | 0.248 | 0.171 |
| Organizers' Baseline | 0.352 | 0.329 | 0.306 | 0.414 |
| Baseline + Optimized Decision Rule | 0.354 | 0.332 | 0.294 | 0.443 |
| Approach A: XLM-R + 2023 Data | 0.417 | 0.404 | 0.360 | 0.495 |
| Approach B: XLM-R | 0.401 | 0.374 | 0.392 | 0.409 |
| Approach C: DeBERTa Translate-Train | 0.389 | 0.345 | 0.350 | 0.436 |
| **Final Ensemble (Nested Selection)** | **0.436** | **0.414** | **0.371** | **0.530** |

All results are obtained from five-fold document-level cross-validation on the English training dataset, not the official held-out test dataset.

### Performance Improvements

| Metric | Baseline | Final Ensemble | Relative Improvement |
|---|---:|---:|---:|
| Micro-F1 | 0.352 | 0.436 | 23.9% |
| Macro-F1 | 0.329 | 0.414 | 25.8% |
| Precision | 0.306 | 0.371 | 21.2% |
| Recall | 0.414 | 0.530 | 28.0% |

### Ensemble Comparison

| Ensemble | Optimized Weights | Equal-Weight F1 | Nested Micro-F1 |
|---|---|---:|---:|
| A + B | 0.6 / 0.4 | 0.413 | 0.405 |
| A + C | 0.6 / 0.4 | 0.421 | 0.417 |
| B + C | 0.5 / 0.5 | 0.415 | 0.405 |
| **A + B + C** | **0.5 / 0.2 / 0.3** | **0.425** | **0.436** |

The three-model ensemble is the only ensemble configuration that significantly improves upon the strongest individual model under nested selection.

## Key Findings

- **Additional framing data improves performance:** Approach A achieves the highest individual model micro-F1 of 0.417.
- **Frameless paragraphs are important:** The baseline predicts None for only 45 paragraphs, compared with 260 in the ground truth. Our final ensemble predicts None for 247 paragraphs.
- **Multilingual training outperforms translate-train:** XLM-RoBERTa-based approaches outperform DeBERTa-v3 trained on translated examples in our experiments.
- **Model diversity improves ensemble performance:** Although Approach C has the lowest individual performance among the proposed approaches, its complementary predictions contribute to the final ensemble.
- **Per-frame thresholds tend to overfit:** A global classification threshold generalizes better in our experiments.
- **Rare framing categories remain challenging:** Morality and Cultural Identity achieve F1 scores below 0.3 across all systems.
- **Ensembling improves per-frame performance:** The final ensemble achieves the highest F1 score on 8 of the 15 evaluated labels.

## Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | PyTorch |
| Pretrained Models | Hugging Face Transformers |
| Model Architectures | XLM-RoBERTa, DeBERTa-v3 |
| Machine Learning | scikit-learn, Iterative Stratification |
| Data Processing | NumPy, pandas |
| Visualization | Matplotlib |
| Machine Translation | Claude |
| Computing Environment | Google Colab, NVIDIA A100 GPU |
| Version Control | Git, GitHub |

## Getting Started

Clone the repository:

```bash
git clone https://github.com/aswinanilnair/CSCI5832_Group7_Final_Project.git
cd CSCI5832_Group7_Final_Project
```

The experimental workflow is implemented using Python and Google Colab notebooks.

The project contains two primary experimental workflows:

1. **Hyperparameter Study:** Evaluates learning rates, epoch budgets, and statistical significance of performance differences.
2. **Model Training and Evaluation:** Implements data preprocessing, cross-validation, two-stage fine-tuning, decision rule optimization, ensemble learning, and evaluation.

The training datasets can be obtained through the official SemEval task resources linked below.

GPU acceleration is recommended for fine-tuning the large transformer models.

## Colab Notebooks

Run the Hyperparameter Study first: it writes the selected settings that the SemEval Task9 notebook reads.

| Notebook | Description | Link |
|---|---|---|
| Hyperparameter Study | Learning-rate and epoch-budget grid search with paired bootstrap significance tests | [Open in Colab](https://colab.research.google.com/drive/1fbq41gzoWMyck6aZMuxTDGwCqyTUzCiB?usp=sharing) |
| SemEval Task9 | Data preprocessing, two-stage fine-tuning, decision rules, ensembles and evaluation | [Open in Colab](https://colab.research.google.com/drive/1AXwgKyZsuqM2x7WbM9hxgFVojvoDkxLk?usp=sharing) |

Executed copies of both notebooks are in [`notebooks/`](notebooks/), and the final result tables, figures and ensemble predictions are in [`results/submission_final/`](results/submission_final/).

## Limitations

- The target English training dataset contains only 97 articles.
- Experiments use a single random seed for each approach.
- Validation folds are used for checkpoint selection, which may introduce selection bias into reported cross-validation estimates.
- Historical framing datasets differ in their annotation granularity and label distributions.
- Machine translation may affect subtle linguistic cues relevant to framing.
- Rare framing categories remain difficult to classify reliably.
- The current system focuses on textual information and does not incorporate image-based features.

## Future Work

- Incorporate additional labelled framing datasets.
- Explore fully nested model and hyperparameter selection.
- Evaluate model robustness across multiple random seeds.
- Improve classification of rare framing categories.
- Investigate more robust threshold selection strategies.
- Incorporate visual features for multimodal framing detection.
- Evaluate generalization on the official held-out test dataset.

## Resources

- [Official SemEval-2027 Task 9 Website](https://propaganda.math.unipd.it/semeval2027task9/index.html)
- [Competition and Leaderboard](https://artist.math.unipd.it/competitions/4/)
- [SemEval-2023 Task 3](https://propaganda.math.unipd.it/semeval2023task3/)
- [XLM-RoBERTa Paper](https://aclanthology.org/2020.acl-main.747/)
- [DeBERTa-v3 Paper](https://arxiv.org/abs/2111.09543)
- [Media Frames Corpus](https://aclanthology.org/P15-2072/)
- [Hugging Face Transformers](https://huggingface.co/docs/transformers/)

## Acknowledgments

We thank the organizers of SemEval-2027 Task 9 for providing the datasets, starter kit, and evaluation framework. We also acknowledge the resources and guidance provided through the CSCI 5832 Natural Language Processing course at the University of Colorado Boulder.
