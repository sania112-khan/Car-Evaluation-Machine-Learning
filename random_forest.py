
# Algorithm 2 - Random Forest Classifier
# AI-assisted code development using ChatGPT (OpenAI).

import time
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix
)

from preprocessing import (
    prepare_data,
    create_preprocessor,
    CLASS_ORDER,
    RANDOM_STATE
)

RESULTS_FOLDER = Path(__file__).resolve().parent / "results"
RESULTS_FOLDER.mkdir(exist_ok=True)


# Create Random Forest pipeline
def create_model():
    pipeline = Pipeline([
        ("preprocessor", create_preprocessor()),
        ("classifier", RandomForestClassifier(
            random_state=RANDOM_STATE,
            n_jobs=1
        ))
    ])

    return pipeline


# Hyperparameter optimisation
def train_model(X_train, y_train):
    pipeline = create_model()

    parameters = {
        "classifier__n_estimators": [50, 100, 200],
        "classifier__criterion": ["gini", "entropy"],
        "classifier__max_depth": [10, 20, None],
        "classifier__min_samples_split": [2, 5],
        "classifier__min_samples_leaf": [1, 2],
        "classifier__class_weight": [None, "balanced"]
    }

    cross_validation = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid=parameters,
        scoring="f1_macro",
        cv=cross_validation,
        n_jobs=-1,
        return_train_score=True,
        verbose=1
    )

    print("\nTraining Random Forest...")
    print("Performing hyperparameter optimisation...")

    start_time = time.perf_counter()

    grid_search.fit(X_train, y_train)

    training_time = time.perf_counter() - start_time

    print("\nBest hyperparameters:")

    for parameter, value in grid_search.best_params_.items():
        print(parameter, ":", value)

    print(
        "\nBest cross-validation macro F1:",
        round(grid_search.best_score_, 4)
    )

    print(
        "Optimisation and training time:",
        round(training_time, 4),
        "seconds"
    )

    pd.DataFrame(grid_search.cv_results_).to_csv(
        RESULTS_FOLDER / "random_forest_cv_results.csv",
        index=False
    )

    return grid_search, training_time


# Evaluate model performance
def evaluate_model(search, X_train, X_test,
                   y_train, y_test, training_time):

    model = search.best_estimator_

    start_time = time.perf_counter()
    predictions = model.predict(X_test)
    prediction_time = time.perf_counter() - start_time

    training_predictions = model.predict(X_train)

    train_accuracy = accuracy_score(
        y_train, training_predictions
    )

    test_accuracy = accuracy_score(
        y_test, predictions
    )

    results = {
        "Algorithm": "Random Forest",
        "Training Accuracy": train_accuracy,
        "Testing Accuracy": test_accuracy,

        "Macro Precision": precision_score(
            y_test, predictions,
            average="macro", zero_division=0
        ),

        "Macro Recall": recall_score(
            y_test, predictions,
            average="macro", zero_division=0
        ),

        "Macro F1": f1_score(
            y_test, predictions,
            average="macro", zero_division=0
        ),

        "Balanced Accuracy": balanced_accuracy_score(
            y_test, predictions
        ),

        "Cross-validation F1": search.best_score_,

        "Overfitting Gap": train_accuracy - test_accuracy,

        "Training Time": training_time,
        "Prediction Time": prediction_time
    }

    print("\n========== RANDOM FOREST RESULTS ==========")

    for metric, value in results.items():
        if isinstance(value, str):
            print(f"{metric}: {value}")
        else:
            print(f"{metric}: {value:.4f}")

    print("\n========== CLASSIFICATION REPORT ==========")

    print(classification_report(
        y_test,
        predictions,
        labels=CLASS_ORDER,
        zero_division=0
    ))

    pd.DataFrame([results]).to_csv(
        RESULTS_FOLDER / "random_forest_results.csv",
        index=False
    )

    report = classification_report(
        y_test,
        predictions,
        labels=CLASS_ORDER,
        output_dict=True,
        zero_division=0
    )

    pd.DataFrame(report).transpose().to_csv(
        RESULTS_FOLDER / "random_forest_classification.csv"
    )

    return predictions


# Generate confusion matrix
def plot_confusion_matrix(y_test, predictions):
    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=CLASS_ORDER
    )

    print("\n========== CONFUSION MATRIX ==========")
    print(matrix)

    plt.figure(figsize=(8, 6))

    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Greens",
        xticklabels=CLASS_ORDER,
        yticklabels=CLASS_ORDER
    )

    plt.title("Random Forest Confusion Matrix")
    plt.xlabel("Predicted Class")
    plt.ylabel("Actual Class")
    plt.tight_layout()

    plt.savefig(
        RESULTS_FOLDER / "random_forest_confusion_matrix.png",
        dpi=300
    )

    plt.show()
    plt.close()


# Generate feature importance graph
def plot_feature_importance(model):
    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]

    feature_names = preprocessor.get_feature_names_out()

    importance = pd.DataFrame({
        "Feature": [
            name.replace("categorical__", "")
            for name in feature_names
        ],
        "Importance": classifier.feature_importances_
    })

    importance = importance.sort_values(
        by="Importance",
        ascending=False
    )

    importance.to_csv(
        RESULTS_FOLDER / "random_forest_feature_importance.csv",
        index=False
    )

    plt.figure(figsize=(10, 7))

    sns.barplot(
        data=importance,
        x="Importance",
        y="Feature",
        color="seagreen"
    )

    plt.title("Random Forest Feature Importance")
    plt.xlabel("Importance Score")
    plt.ylabel("Encoded Feature")
    plt.tight_layout()

    plt.savefig(
        RESULTS_FOLDER / "random_forest_feature_importance.png",
        dpi=300
    )

    plt.show()
    plt.close()


# Main program
def main():
    X_train, X_test, y_train, y_test = prepare_data()

    search, training_time = train_model(
        X_train, y_train
    )

    predictions = evaluate_model(
        search,
        X_train,
        X_test,
        y_train,
        y_test,
        training_time
    )

    plot_confusion_matrix(y_test, predictions)

    plot_feature_importance(search.best_estimator_)

    print("\nRandom Forest experiment completed successfully.")
    print("All results have been saved in the results folder.")


if __name__ == "__main__":
    main()
