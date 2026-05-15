# Binary Sexism Detection using NLP and Machine Learning

## Overview
This project is based on [SemEval 2023 - Task 10 - Explainable Detection of Online Sexism (EDOS)](https://codalab.lisn.upsaclay.fr/competitions/7124#learn_the_details-overview): **TASK A - Binary Sexism Detection: a two-class (or binary) classification where systems have to predict whether a post is sexist or not sexist**.

**Objective**: Build and compare traditional NLP models for binary classification, and analyze sparse vs dense representations.

A subset of the original EDOS dataset (5k out of 20k) is used to reduce training time while preserving class balance. This is included in the repository as `edos_labelled_data.csv`

Pretrained GloVe embeddings from Stanford NLP are used. Download and extract `glove.6B.zip` from: https://nlp.stanford.edu/projects/glove/

## Quick Start
```bash
git clone https://github.com/t-do05/binary-sexism-detection.git
cd binary-sexism-detection
python -m venv venv
venv\Scripts\activate   # Windows
pip install -r requirements.txt
jupyter notebook
```

Then open: `final_project.ipynb`

## Setup (Optional Details)

<details>
<summary>Click to expand</summary>

### Clone Repository
```bash
git clone https://github.com/t-do05/binary-sexism-detection.git
cd binary-sexism-detection
```

### Create Virtual Environment
```bash
python -m venv venv
```

### Activate Virtual Environment

Windows:
```bash
venv\Scripts\activate
```

Mac/Linux:
```bash
source venv/bin/activate
```

### Install Dependencies
```bash
pip install -r requirements.txt
```

### Running the Project
Open `final_project.ipynb` in:
- VS Code
- Jupyter Notebook
</details>

## Project Summary

### Data Preprocessing
- Lowercasing
- URL, punctuation, and digit removal
- Stopword removal
- Lemmatization
- Emoji conversion

### Feature Engineering
- TF-IDF
- GloVe

### Models Evaluated
- Logistic Regression
- Support Vector Machine (SVM)
- XGBoost

### Results

Evaluation metric: Weighted F1-Score is the primary metric used for comparison.

| Feature + Model        | S-P  | S-R  | S-F1 | NS-P | NS-R | NS-F1 | W-P  | W-R  | W-F1 |
|------------------------|------|------|------|------|------|-------|------|------|------|
| TF-IDF + LR            | 0.61 | 0.53 | 0.57 | 0.83 | 0.87 | 0.85  | 0.77 | 0.78 | 0.77 |
| TF-IDF + SVM           | 0.67 | 0.51 | 0.58 | 0.83 | 0.91 | 0.87  | 0.79 | 0.80 | 0.79 |
| **TF-IDF + XGBoost**       | 0.74 | 0.50 | 0.60 | 0.83 | 0.93 | 0.88  | 0.81 | 0.81 | 0.80 |
| GloVe + LR             | 0.54 | 0.32 | 0.40 | 0.78 | 0.89 | 0.83  | 0.71 | 0.74 | 0.72 |
| GloVe + SVM            | 0.64 | 0.34 | 0.45 | 0.79 | 0.93 | 0.85  | 0.75 | 0.77 | 0.74 |
| GloVe + XGBoost        | 0.59 | 0.35 | 0.44 | 0.79 | 0.91 | 0.84  | 0.73 | 0.76 | 0.73 |

*Legend*: **S** = Sexist, **NS** = Non-Sexist, **P** = Precision, **R** = Recall, **F1** = F1-Score, **W** = Weighted

## Key Insights
TF-IDF consistently outperformed GloVe embeddings across all models, likely due to:
- Limited dataset size (5k samples), which reduces the benefits of dense embeddings.
- Sexism detection relies on explicit lexical patterns (e.g. slang, offensive phrases), which TF-IDF captures more directly.

Best Overall Performance
- **Feature Method**: TF-IDF
- **Model**: XGBoost
- **Weighted F1-Score**: 0.80