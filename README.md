# Persion Lawyer Recommender System

A recommender system for legal services that predicts suitable lawyers for user requests using two strategies: similarity‑based scoring and model‑based prediction.

## Overview

This project processes legal request data, lawyer profiles, and user feedback to estimate lawyer suitability for a given applicant/request pair. The implementation focuses on two complementary recommendation strategies:

- **Similarity-based recommendation** using text and structured feature similarity
- **Model-based recommendation** using regression-oriented data preparation and evaluation

The codebase includes a part of  data preprocessing, feature preparation, prediction logic, and metric computation.

## Repository Structure

```text
RS_Code/
├── data_preprocessing/
│   ├── lawyers.py
│   └── users.py
├── model_based/
│   └── use_models.py
│  
├── similarity_based/
│   ├── similarity_calculation.py
└── README.md
```

## Methodology

### 1) Data Preprocessing

- `data_preprocessing/lawyers.py`
  - Loads and cleans lawyer data
  - Standardizes city/location fields
  - Uses geocoding (`geopy`/Nominatim) for coordinate enrichment

- `data_preprocessing/users.py`
  - Loads and processes user/applicant data
  - Prepares structured user features used in downstream recommendation

### 2) Similarity-Based Recommendation

- `similarity_based/similarity_calculation.py`
  - Computes similarity using both descriptive and numeric signals
  - Uses weighted combination of text-related and structured-feature similarity
  - Predicts ratings via neighbor-style weighted aggregation
  - Tunes similarity weighting through a genetic algorithm search

### 3) Model-Based Pipeline

- `model_based/regression_model/use_models.py`: model training/inference workflow


## Tech Stack

- Python 3
- pandas
- numpy
- scipy
- scikit-learn
- geopy

## Author

**Nadia (Fetemeh) Ravanbakhsh**
