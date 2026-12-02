# SemEval-2027 Task 9: Analysis of Multimodal Framing in the News

### Paragraph-Level News Framing Detection using Context-Aware Transformers and Ensemble Learning

**CSCI 5832 – Natural Language Processing | University of Colorado Boulder | Fall 2026**

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Transformers-FFD21E)
![Google Colab](https://img.shields.io/badge/Google%20Colab-F9AB00?logo=googlecolab&logoColor=white)
![SemEval](https://img.shields.io/badge/SemEval-2027-green)

## Team: Group 7

| Name | Email |
|---|---|
| Aswin Anil Nair | [Aswin.Nair@colorado.edu](mailto:Aswin.Nair@colorado.edu) |
| Harshitha Ravishankar | [Harshitha.Ravishankar@colorado.edu](mailto:Harshitha.Ravishankar@colorado.edu) |

## Overview

This project explores multilingual and multi-label news framing detection as part of **SemEval-2027 Task 9, Subtask 1**, focusing on the English track.

News framing refers to how journalists and media outlets select, emphasize, and organize information to influence how audiences interpret events. The objective is to identify zero or more of 14 predefined framing categories expressed in each paragraph of a news article.

We investigate three context-aware transformer-based approaches using XLM-RoBERTa-large and DeBERTa-v3-large, exploring multilingual training, cross-dataset transfer, machine translation, and ensemble learning.

Our final ensemble achieves a **micro-F1 of 0.436** and a **macro-F1 of 0.414**, representing a **23.9% relative improvement in micro-F1** over the organizers' baseline under five-fold document-level cross-validation.

### Key Contributions

- Context-aware paragraph classification using pretrained transformers.
- Two-stage multilingual training followed by English-specific fine-tuning.
- Cross-dataset transfer using additional SemEval-2023 framing data.
- Explicit handling of frameless paragraphs and class imbalance.
- Optimized classification thresholds and probability-based ensemble learning.
- Document-level evaluation with paired bootstrap significance testing.

## Table of Contents

- [Task and Dataset](#task-and-dataset)
- [System Architecture](#system-architecture)
- [Methodology](#methodology)
- [Experimental Setup](#experimental-setup)
- [Results](#results)
- [Key Findings](#key-findings)
- [Technologies Used](#technologies-used)
- [Repository Structure](#repository-structure)
- [Getting Started](#getting-started)
- [Limitations and Future Work](#limitations-and-future-work)
- [Resources](#resources)
- [Team](#team--group-7)

## Task and Dataset

Given a news article about migration and the character offsets of its paragraphs, the system predicts zero or more of the following framing categories.

| | |
|---|---|
| Economic | Capacity and Resources |
| Morality | Fairness and Equality |
| Legality, Constitutionality and Jurisprudence | Policy Prescription and Evaluation |
| Crime and Punishment | Security and Defense |
| Health and Safety | Quality of Life |
| Cultural Identity | Public Opinion |
| Political | External Regulation and Reputation |

Paragraphs without any of these frames are assigned the **None** category, which is treated as the 15th label during evaluation.

### Dataset Statistics

| Dataset | Articles | Paragraphs | Frameless Paragraphs |
|---|---:|---:|---:|
| SemEval-2027 English | 97 | 1,049 | 24.8% |
| SemEval-2027 Bulgarian | 100 | 881 | 34.7% |
| SemEval-2027 Portuguese | 105 | 1,298 | 8.0% |
| SemEval-2023 (9 languages) | 1,547 | 5,876 | 0.0% |
| SemEval-2027 English Development | 55 | 558 | Unavailable |

The SemEval-2023 dataset provides additional multilingual training examples but introduces differences in annotation granularity and label distributions.

The English development dataset does not have publicly available labels and is used for competition submission predictions.

## System Architecture

```mermaid
flowchart TD
    D1[SemEval-2027 English] --> A
    D1 --> B
    D1 --> C

    D2[SemEval-2027 Bulgarian and Portuguese] --> A
    D2 --> B
    D2 --> MT[English Translations]
    MT --> C

    D3[SemEval-2023 Multilingual Data] --> A

    A[Approach A: XLM-R Large]
    B[Approach B: XLM-R Large]
    C[Approach C: DeBERTa-v3 Large]

    A --> P1[Context-Aware Preprocessing]
    B --> P2[Context-Aware Preprocessing]
    C --> P3[Context-Aware Preprocessing]

    CV[Shared Document-Level CV Splits] -.-> P1
    CV -.-> P2
    CV -.-> P3

    P1 --> T1[Two-Stage Fine-Tuning]
    P2 --> T2[Two-Stage Fine-Tuning]
    P3 --> T3[Two-Stage Fine-Tuning]

    T1 --> O1[Approach A Probabilities]
    T2 --> O2[Approach B Probabilities]
    T3 --> O3[Approach C Probabilities]

    O1 --> E[Weighted Ensemble]
    O2 --> E
    O3 --> E

    E --> R[Threshold, None Gate and Prediction Cap]
    R --> F[Final Frame Predictions]
```

The three approaches share the same training and evaluation pipeline but differ in their pretrained encoders and training data. Each approach is trained independently before its probability predictions are combined.

## Methodology

### 1. Context-Aware Input Representation

Instead of classifying paragraphs in isolation, each paragraph is paired with its article context.

The model receives two input segments:

- **Segment A:** Target paragraph.
- **Segment B:** Article title and up to 700 characters before and after the paragraph.

The combined input is limited to 384 tokens.

### 2. Model Approaches

| System | Encoder | Training Data |
|---|---|---|
| Baseline | XLM-RoBERTa-base | SemEval-2027, framed paragraphs only |
| Approach A | XLM-RoBERTa-large | SemEval-2027 + SemEval-2023 |
| Approach B | XLM-RoBERTa-large | SemEval-2027 only |
| Approach C | DeBERTa-v3-large | English + translated Bulgarian and Portuguese |

- **Approach A:** Investigates the effectiveness of additional multilingual framing annotations from SemEval-2023.
- **Approach B:** Isolates the contribution of additional historical framing data by training only on SemEval-2027.
- **Approach C:** Investigates a translate-train strategy using English translations of Bulgarian and Portuguese examples generated with assistance from Claude.

### 3. Two-Stage Fine-Tuning and Class Imbalance

All three proposed approaches follow a two-stage training strategy:

- **Stage 1:** Fine-tune on all training sources associated with the approach.
- **Stage 2:** Continue fine-tuning on English examples at a lower learning rate.

The models use weighted binary cross-entropy with class-specific and data-source-specific weights. Frameless paragraphs are retained as all-zero training targets, unlike the starter-kit baseline.

Each model produces 14 independent sigmoid probabilities. The None category is assigned during inference rather than through a separate model output.

### 4. Decision Rules and Ensemble Learning

The final system combines probability predictions from all three approaches using weighted averaging.

| Model | Final Ensemble Weight |
|---|---:|
| Approach A | 0.5 |
| Approach B | 0.2 |
| Approach C | 0.3 |

The final inference configuration uses:

- Global classification threshold: `0.29`
- None gate: `0.54`
- Maximum predicted frames: `4`

The final system consists of 15 fold models, with five models from each approach.

These weights and decision-rule parameters are selected using all available English training folds for final inference. Reported ensemble performance uses nested selection over held-out folds.

The configuration is available in [ensemble_ABC_rule.json](results/submission_final/ensemble_ABC_rule.json).

## Experimental Setup

Experiments use shared five-fold document-level cross-validation on 97 English articles containing 1,049 paragraphs.

- Paragraphs from the same article remain in the same fold.
- Near-duplicate articles are grouped using word-level 8-gram Jaccard similarity with a threshold of 0.5.
- Document groups are assigned greedily to balance paragraph counts across folds.
- All systems use the same evaluation splits.
- Non-English and additional SemEval-2023 examples are used only for training.
- Random seed: 42.

Learning rates and Stage-1 epoch budgets are selected through a hyperparameter grid search with paired bootstrap testing and Bonferroni correction.

Models are trained using AdamW with an effective batch size of 16 and early stopping on NVIDIA A100 GPUs in Google Colab.

The primary evaluation metric is micro-F1 over the 14 framing categories and the None category. Macro-F1, precision, recall, and per-frame F1 are also reported.

Detailed training configurations are available in the experimental notebooks.

## Results

### Overall Model Performance

| Model | Micro-F1 | Macro-F1 | Precision | Recall |
|---|---:|---:|---:|---:|
| Always None | 0.203 | 0.026 | 0.248 | 0.171 |
| Organizers' Baseline | 0.352 | 0.329 | 0.306 | 0.414 |
| Baseline + Optimized Decision Rule | 0.354 | 0.332 | 0.294 | 0.443 |
| Approach A: XLM-R + 2023 Data | 0.417 | 0.404 | 0.360 | 0.495 |
| Approach B: XLM-R | 0.401 | 0.374 | 0.392 | 0.409 |
| Approach C: DeBERTa Translate-Train | 0.388 | 0.345 | 0.350 | 0.436 |
| **Final Ensemble (Nested Selection)** | **0.436** | **0.414** | **0.371** | **0.530** |

The final ensemble achieves approximately **23.9% higher micro-F1** and **25.8% higher macro-F1** relative to the baseline, calculated using the displayed rounded scores.

These are five-fold cross-validation results on the English training dataset, not official held-out test-set or leaderboard results.

![Overall Model Performance](results/submission_final/fig1_overall_f1.png)

Full results: [single_systems.csv](results/submission_final/single_systems.csv)

### Ensemble Comparison

| Ensemble | Weights Selected on All Folds | Equal-Weight Micro-F1 | Nested Micro-F1 |
|---|---|---:|---:|
| A + B | 0.6 / 0.4 | 0.413 | 0.405 |
| A + C | 0.6 / 0.4 | 0.421 | 0.417 |
| B + C | 0.5 / 0.5 | 0.415 | 0.405 |
| **A + B + C** | **0.5 / 0.2 / 0.3** | **0.425** | **0.436** |

Nested evaluation selects weights independently for each held-out fold.

The three-model ensemble is the only ensemble configuration that significantly improves upon the strongest individual model under nested selection.

Full results: [ensembles.csv](results/submission_final/ensembles.csv)

### Per-Frame Performance

![Per-Frame F1 Heatmap](results/submission_final/fig2_per_frame_f1_heatmap.png)

The final ensemble achieves the highest F1 score on 8 of the 15 evaluated labels. Rare framing categories, particularly Morality and Cultural Identity, remain challenging.

Additional results:

- [Per-Frame F1 Scores](results/submission_final/per_frame_f1.csv)
- [Per-Frame Precision, Recall and F1](results/submission_final/per_frame_precision_recall_f1.csv)
- [Performance Gains over the Baseline](results/submission_final/fig3_gain_over_Baseline.png)
- [Performance Gains over Approach A](results/submission_final/fig4_gain_over_A.png)

### Statistical Significance

All three proposed approaches outperform the starter-kit baseline under article-level paired bootstrap testing.

The final ensemble improves micro-F1 by **0.019** over the strongest individual approach (Approach A), with a paired bootstrap **95% confidence interval of [0.002, 0.037]**.

Detailed statistical results: [bootstrap.csv](results/submission_final/bootstrap.csv)

## Key Findings

- **Additional framing data is beneficial:** Approach A achieves the highest individual micro-F1 of 0.417.
- **Frameless paragraphs matter:** The baseline predicts None for only 45 paragraphs, compared with 260 in the ground truth. The final ensemble predicts None for 247 paragraphs.
- **Model diversity improves ensemble performance:** Although Approach C performs worse individually, its complementary predictions contribute to the final ensemble.
- **Per-frame thresholds tend to overfit:** A global threshold generalizes better in our experiments.
- **Rare framing categories remain challenging:** Morality and Cultural Identity achieve F1 scores below 0.3 across all systems.

## Technologies Used

| Category | Technologies |
|---|---|
| Programming and Deep Learning | Python, PyTorch |
| Pretrained Models | Hugging Face Transformers, XLM-RoBERTa, DeBERTa-v3 |
| Data Processing and Evaluation | NumPy, pandas, scikit-learn |
| Visualization | Matplotlib |
| Machine Translation | Claude |
| Training Environment | Google Colab, NVIDIA A100 GPU |

## Repository Structure

```text
CSCI5832_Group7_Final_Project/
├── README.md
├── notebooks/
│   ├── SemEval_2027_Task9_Hyperparameter_Study_FINAL.ipynb
│   └── SemEval_2027_Task9_Submission_FINAL.ipynb
└── results/
    └── submission_final/
        ├── single_systems.csv
        ├── ensembles.csv
        ├── bootstrap.csv
        ├── per_frame_*.csv
        ├── ensemble_*_rule.json
        ├── fig*.png
        ├── oof_pred_ensemble_ABC_nested.tsv
        └── submission_subtask1_EN_ensemble_*.txt
```

- [`notebooks/`](notebooks/): Executed notebooks for hyperparameter tuning, model training, and evaluation.
- [`results/submission_final/`](results/submission_final/): Evaluation tables, statistical tests, visualizations, ensemble configurations, out-of-fold predictions, and development-set submission files.

## Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/aswinanilnair/CSCI5832_Group7_Final_Project.git
cd CSCI5832_Group7_Final_Project
```

### 2. Prepare the Environment and Data

Use a GPU-enabled Google Colab runtime. An NVIDIA A100 or another GPU with native bfloat16 support is recommended.

The main Python dependencies are PyTorch, Transformers, NumPy, pandas, scikit-learn, Matplotlib, and SentencePiece.

Obtain the training and development datasets through the official SemEval task resources.

The translate-train approach additionally requires English translations of the Bulgarian and Portuguese training examples.

The original datasets, translation files, and model checkpoints are not included in this repository.

### 3. Configure Google Drive

Both notebooks use Google Drive to store datasets, checkpoints, and experimental outputs.

The default input directory structure is:

```text
MyDrive/
├── SemEval2027/
│   ├── st1_colab_data.zip
│   └── dev/
│       ├── dev-spans-subtask-1.txt
│       └── raw-documents/
└── SemEval/
    └── translations_current_year/
        ├── BG.jsonl
        └── PT.jsonl
```

The training archive should contain the SemEval-2027 and SemEval-2023 training data and the official Subtask-1 scorer.

Update `DRIVE_ROOT`, `DATA_ZIP`, `TRANS_DIR`, `TEST_SPANS_FILE`, and `TEST_RAW_DIR` in the configuration cells to match your environment.

Use the same dataset and configuration in both notebooks to preserve the shared cross-validation splits.

### 4. Run the Notebooks

Run the Hyperparameter Study notebook first, followed by the SemEval Task 9 Submission notebook.

| Notebook | GitHub | Google Colab |
|---|---|---|
| Hyperparameter Study | [View Notebook](notebooks/SemEval_2027_Task9_Hyperparameter_Study_FINAL.ipynb) | [Open in Colab](https://colab.research.google.com/drive/1fbq41gzoWMyck6aZMuxTDGwCqyTUzCiB?usp=sharing) |
| Model Training and Submission | [View Notebook](notebooks/SemEval_2027_Task9_Submission_FINAL.ipynb) | [Open in Colab](https://colab.research.google.com/drive/1AXwgKyZsuqM2x7WbM9hxgFVojvoDkxLk?usp=sharing) |

**Hyperparameter Study:** Evaluates learning rates and epoch budgets using statistical significance testing. Selected configurations are saved to:

```text
SemEval2027/hparam_sweep/results/selection.json
```

**Model Training and Submission:** Loads the selected configurations, trains and evaluates all systems, optimizes decision rules, constructs ensembles, and generates submission predictions.

Training checkpoints are stored on Google Drive, allowing completed runs to be reused.

Generated evaluation tables, visualizations, ensemble configurations, and predictions are saved to:

```text
SemEval2027/submission_final/
```

Previously generated results are available in the repository's [results directory](results/submission_final/).

Note that saved ensemble configuration files contain Google Drive paths from the original experiments. Update these paths when using a different environment.

## Limitations and Future Work

- The English training dataset contains only 97 articles, and experiments use a single random seed. Future work could incorporate additional labelled data and evaluate robustness across multiple seeds.
- Validation folds are used for checkpoint selection, and two folds are used for hyperparameter selection. Nested decision-rule and ensemble-weight selection does not constitute fully nested model selection.
- Differences in annotation granularity, label distributions, and translation quality may affect cross-dataset transfer.
- Rare framing categories remain difficult to classify, motivating further investigation of class imbalance and decision-rule optimization.
- The current system focuses on textual information. Future work could incorporate visual features and evaluate performance on the official held-out test dataset.

## Resources

- [Official SemEval-2027 Task 9 Website](https://propaganda.math.unipd.it/semeval2027task9/index.html)
- [Codabench Competition Page](https://artist.math.unipd.it/competitions/4/)
- [SemEval-2023 Task 3](https://propaganda.math.unipd.it/semeval2023task3/)
- [Media Frames Corpus](https://aclanthology.org/P15-2072/)
- [XLM-RoBERTa Paper](https://aclanthology.org/2020.acl-main.747/)
- [DeBERTa-v3 Paper](https://arxiv.org/abs/2111.09543)
- [Hugging Face Transformers](https://huggingface.co/docs/transformers/)

## Acknowledgments

We thank the organizers of SemEval-2027 Task 9 for providing the datasets, starter kit, and evaluation framework. We also acknowledge the resources and guidance provided through the CSCI 5832 Natural Language Processing course at the University of Colorado Boulder.
