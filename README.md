
# Car Evaluation Using Machine Learning

## Project Overview

This project compares two supervised machine learning
algorithms for car acceptability classification as part
of CPU5006 Artificial Intelligence Assessment 2.

## Research Question

To what extent does Random Forest outperform Decision
Tree in car acceptability classification, particularly
in addressing class imbalance and improving model
generalisation?

## Dataset

- Dataset: UCI Car Evaluation Dataset
- Author: Marko Bohanec (1997)
- Total records: 1,728
- Input attributes: 6
- Target classes: unacc, acc, good, vgood
- Source: https://archive.ics.uci.edu/dataset/19/car+evaluation

## Machine Learning Algorithms

1. Decision Tree Classifier
2. Random Forest Classifier

## Methodology

- Exploratory data analysis
- Data validation
- One-hot encoding
- Stratified 80:20 training and testing split
- Five-fold stratified cross-validation
- GridSearchCV hyperparameter optimisation
- Class weighting analysis
- Majority-class baseline comparison
- Feature importance analysis
- Training and testing accuracy comparison

## Experimental Results

| Metric | Decision Tree | Random Forest |
|---|---:|---:|
| Training Accuracy | 100% | 97.32% |
| Testing Accuracy | 99.13% | 97.40% |
| Cross-validation Macro F1 | 94.92% | 92.32% |
| Optimisation and Training Time | 21.22 s | 152.15 s |
| Correct Predictions | 343 | 337 |
| Incorrect Predictions | 3 | 9 |

## Key Findings

- Decision Tree achieved the highest testing accuracy.
- Random Forest benefited from balanced class weighting
  in the hyperparameter search.
- Both algorithms outperformed the majority-class baseline.
- Safety was the most influential attribute in both models.
- Decision Tree required less optimisation and training time.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Visual Studio Code

## Project Files

- car.data: Original dataset
- data_analysis.py: Exploratory data analysis
- preprocessing.py: Data validation and preprocessing
- decision_tree.py: Decision Tree implementation
- random_forest.py: Random Forest implementation
- comparison.py: Comparative performance analysis
- requirements.txt: Python dependencies
- results/: Experimental results and visualisations

## Installation

Install the required Python libraries:

    python -m pip install -r requirements.txt

## Running the Project

Execute the following commands in order:

    python data_analysis.py
    python preprocessing.py
    python decision_tree.py
    python random_forest.py
    python comparison.py

Close each graph window to continue execution.

## Reproducibility

A fixed random state of 42 is used for data splitting,
cross-validation and model training.

## Limitations

The dataset represents a structured car evaluation model
rather than real-world vehicle testing. Results may not
generalise to actual vehicle purchasing decisions.

