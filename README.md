# Learned Query Optimizer

A machine learning project for ranking alternative PostgreSQL
execution plans and selecting efficient query execution strategies.

Instead of predicting absolute query runtimes, the model learns
relative runtime differences between candidate execution plans.

## Technical Overview

- Recursive feature extraction from PostgreSQL query plan trees
- Structural, operator-based and optimizer-estimated features
- Pairwise learning-to-rank using XGBoost
- Log-transformed runtime targets
- Optuna-based hyperparameter optimization
- Benchmark evaluation against an oracle baseline

All input features are available before query execution,
avoiding leakage from post-execution statistics.

## Architecture

    PostgreSQL Query Plans
              |
      Feature Extraction
              |
     Pairwise Feature Differences
              |
       XGBoost Regressor
              |
      Runtime Difference Scores
              |
       Best Plan Selection

## Experimental Results

| Metric | Result |
|---|---:|
| Extracted training plans | 3,612 |
| Pairwise training samples | 210,000 |
| Optuna trials | 50 |
| Best validation MAE | 0.04974 |
| Selected plans' total runtime | 1,041.05 s |
| Oracle total runtime | 970 s |

The training workload contained only one query group with multiple
candidate plans, limiting conclusions about generalization.

## Hyperparameter Optimization

![Optuna optimization history](optuna_history.png)

## Project Structure

- feature_extraction.py: Query plan featurization
- train_test_model.py: Model training and local evaluation
- evaluate_model.py: Benchmark evaluation
- model/ranking_model_wrapper.py: Pairwise ranking and inference
- requirements.txt: Python dependencies

## Setup and Usage

    python -m venv venv
    source venv/bin/activate
    pip install -r requirements.txt

After obtaining compatible query plan datasets:

    mkdir -p datasets

    python feature_extraction.py --file_path plans/train_plans1.json --output_path datasets/train_features.json

    python feature_extraction.py --file_path plans/test_plans.json --output_path datasets/test_features.json

    python train_test_model.py --train_data datasets/train_features.json --test_data datasets/test_features.json

The original benchmark datasets and serialized model are not
included in this public repository.

## Technologies

Python, XGBoost, Optuna, NumPy, Pandas, scikit-learn, PostgreSQL

## Academic Context

Developed as part of my Master's studies in Computer Science
at TU Darmstadt.
