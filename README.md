# Binary Sexism Detection using NLP and Machine Learning

## Overview
This project is based on [SemEval 2023 - Task 10 - Explainable Detection of Online Sexism (EDOS)](https://codalab.lisn.upsaclay.fr/competitions/7124#learn_the_details-overview): **TASK A - Binary Sexism Detection: a two-class (or binary) classification where systems have to predict whether a post is sexist or not sexist**. To cut down training time, only a subset of the original dataset (5k out of 20k) is used. The dataset can be found in the same folder.

## Project Summary

### Data Preprocessing
- Lowercasing
- URL removal
- Puncutation and digit removal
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
| Feature + Model        | S-P  | S-R  | S-F1 | NS-P | NS-R | NS-F1 | W-P  | W-R  | W-F1 |
|------------------------|------|------|------|------|------|-------|------|------|------|
| TF-IDF + LR            | 0.61 | 0.53 | 0.57 | 0.83 | 0.87 | 0.85  | 0.77 | 0.78 | 0.77 |
| TF-IDF + SVM           | 0.67 | 0.51 | 0.58 | 0.83 | 0.91 | 0.87  | 0.79 | 0.80 | 0.79 |
| TF-IDF + XGBoost       | 0.74 | 0.50 | 0.60 | 0.83 | 0.93 | 0.88  | 0.81 | 0.81 | 0.80 |
| GloVe + LR             | 0.54 | 0.32 | 0.40 | 0.78 | 0.89 | 0.83  | 0.71 | 0.74 | 0.72 |
| GloVe + SVM            | 0.64 | 0.34 | 0.45 | 0.79 | 0.93 | 0.85  | 0.75 | 0.77 | 0.74 |
| GloVe + XGBoost        | 0.59 | 0.35 | 0.44 | 0.79 | 0.91 | 0.84  | 0.73 | 0.76 | 0.73 |

#### Best Performance
- **Feature Method**: TF-IDF
- **Model**: XGBoost
- **Weighted F1-Score**: 0.80