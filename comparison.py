
# Comparative Analysis of Machine Learning Algorithms
 

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score
)

from preprocessing import prepare_data

RESULTS_FOLDER = Path(__file__).resolve().parent / "results"

sns.set_theme(style="whitegrid")


# Load experimental results
def load_results():
    decision_tree = pd.read_csv(
        RESULTS_FOLDER / "decision_tree_results.csv"
    )

    random_forest = pd.read_csv(
        RESULTS_FOLDER / "random_forest_results.csv"
    )

    return pd.concat(
        [decision_tree, random_forest],
        ignore_index=True
    )


# Calculate majority-class baseline
def calculate_baseline():
    X_train, X_test, y_train, y_test = prepare_data()

    baseline = DummyClassifier(
        strategy="most_frequent"
    )

    baseline.fit(X_train, y_train)
    predictions = baseline.predict(X_test)

    results = {
        "Algorithm": "Majority Baseline",

        "Testing Accuracy": accuracy_score(
            y_test, predictions
        ),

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
        )
    }

    return pd.DataFrame([results])


# Save and display comparison table
def display_comparison(results):
    print("\n========== MODEL COMPARISON ==========")

    print(
        results.round(4).to_string(index=False)
    )

    results.to_csv(
        RESULTS_FOLDER / "model_comparison.csv",
        index=False
    )

    best_model = results.loc[
        results["Macro F1"].idxmax()
    ]

    print("\nBest model based on macro F1:")
    print(best_model["Algorithm"])


# Save and display graphs
def save_graph(filename):
    plt.tight_layout()

    plt.savefig(
        RESULTS_FOLDER / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()
    plt.close()


# Compare classification performance
def plot_performance(results):
    metrics = [
        "Testing Accuracy",
        "Macro Precision",
        "Macro Recall",
        "Macro F1",
        "Balanced Accuracy"
    ]

    comparison = results.set_index(
        "Algorithm"
    )[metrics].transpose()

    ax = comparison.plot(
        kind="bar",
        figsize=(12, 7),
        color=["steelblue", "seagreen", "gray"],
        width=0.8
    )

    for container in ax.containers:
        ax.bar_label(
            container,
            fmt="%.2f",
            fontsize=8,
            padding=3
        )

    plt.title("Classification Performance Comparison")
    plt.ylabel("Performance Score")
    plt.xlabel("Evaluation Metric")
    plt.ylim(0, 1.12)
    plt.xticks(rotation=15)
    plt.legend(title="Algorithm")

    save_graph("performance_comparison.png")


# Compare training and testing accuracy
def plot_overfitting(results):
    comparison = results.set_index("Algorithm")[
        ["Training Accuracy", "Testing Accuracy"]
    ]

    ax = comparison.plot(
        kind="bar",
        figsize=(9, 6),
        color=["royalblue", "orange"]
    )

    for container in ax.containers:
        ax.bar_label(
            container,
            fmt="%.4f",
            padding=3
        )

    plt.title("Training and Testing Accuracy Comparison")
    plt.ylabel("Accuracy")
    plt.xlabel("Algorithm")
    plt.ylim(0, 1.12)
    plt.xticks(rotation=0)

    save_graph("overfitting_analysis.png")


# Compare computational efficiency
def plot_execution_time(results):
    comparison = results.set_index("Algorithm")[
        "Training Time"
    ]

    ax = comparison.plot(
        kind="bar",
        figsize=(9, 6),
        color=["steelblue", "seagreen"]
    )

    for container in ax.containers:
        ax.bar_label(
            container,
            fmt="%.2f",
            padding=3
        )

    plt.title("Optimisation and Training Time")
    plt.ylabel("Time in Seconds")
    plt.xlabel("Algorithm")
    plt.ylim(0, comparison.max() * 1.15)
    plt.xticks(rotation=0)

    save_graph("execution_time_comparison.png")


# Compare class-specific F1 scores
def plot_class_performance():
    decision_tree = pd.read_csv(
        RESULTS_FOLDER / "decision_tree_classification.csv",
        index_col=0
    )

    random_forest = pd.read_csv(
        RESULTS_FOLDER / "random_forest_classification.csv",
        index_col=0
    )

    classes = ["unacc", "acc", "good", "vgood"]

    comparison = pd.DataFrame({
        "Decision Tree": decision_tree.loc[
            classes, "f1-score"
        ],

        "Random Forest": random_forest.loc[
            classes, "f1-score"
        ]
    })

    print("\n========== CLASS-SPECIFIC F1 ==========")
    print(comparison.round(4))

    comparison.to_csv(
        RESULTS_FOLDER / "class_performance.csv"
    )

    ax = comparison.plot(
        kind="bar",
        figsize=(10, 6),
        color=["steelblue", "seagreen"]
    )

    for container in ax.containers:
        ax.bar_label(
            container,
            fmt="%.3f",
            padding=3
        )

    plt.title("F1-Score Comparison Across Classes")
    plt.xlabel("Car Acceptability Class")
    plt.ylabel("F1-Score")
    plt.ylim(0, 1.12)
    plt.xticks(rotation=0)

    save_graph("class_performance_comparison.png")


# Investigate class weighting using validation results
def analyse_class_weights():
    records = []

    algorithms = {
        "Decision Tree": "decision_tree_cv_results.csv",
        "Random Forest": "random_forest_cv_results.csv"
    }

    for algorithm, filename in algorithms.items():
        data = pd.read_csv(
            RESULTS_FOLDER / filename
        )

        weights = data[
            "param_classifier__class_weight"
        ].fillna("None")

        for weight in ["None", "balanced"]:
            subset = data[weights == weight]

            best = subset.loc[
                subset["mean_test_score"].idxmax()
            ]

            records.append({
                "Algorithm": algorithm,
                "Class Weight": weight,
                "Best CV Macro F1": best["mean_test_score"],
                "CV Standard Deviation": best["std_test_score"]
            })

    comparison = pd.DataFrame(records)

    print("\n========== CLASS WEIGHT ANALYSIS ==========")
    print(comparison.round(4).to_string(index=False))

    comparison.to_csv(
        RESULTS_FOLDER / "class_weight_analysis.csv",
        index=False
    )

    table = comparison.pivot(
        index="Algorithm",
        columns="Class Weight",
        values="Best CV Macro F1"
    )

    ax = table.plot(
        kind="bar",
        figsize=(9, 6),
        color=["steelblue", "orange"]
    )

    for container in ax.containers:
        ax.bar_label(
            container,
            fmt="%.4f",
            padding=3
        )

    plt.title("Effect of Class Weight on Validation F1")
    plt.ylabel("Best Cross-validation Macro F1")
    plt.xlabel("Algorithm")
    plt.ylim(0, 1.12)
    plt.xticks(rotation=0)

    save_graph("class_weight_comparison.png")


# Compare original attribute importance
def plot_feature_importance():
    records = []

    algorithms = {
        "Decision Tree":
            "decision_tree_feature_importance.csv",

        "Random Forest":
            "random_forest_feature_importance.csv"
    }

    for algorithm, filename in algorithms.items():
        data = pd.read_csv(
            RESULTS_FOLDER / filename
        )

        # Combine encoded categories into original features
        data["Original Feature"] = data[
            "Feature"
        ].str.rsplit("_", n=1).str[0]

        grouped = data.groupby(
            "Original Feature"
        )["Importance"].sum()

        for feature, importance in grouped.items():
            records.append({
                "Algorithm": algorithm,
                "Feature": feature,
                "Importance": importance
            })

    comparison = pd.DataFrame(records)

    table = comparison.pivot(
        index="Feature",
        columns="Algorithm",
        values="Importance"
    )

    print("\n========== FEATURE IMPORTANCE ==========")
    print(table.round(4))

    table.to_csv(
        RESULTS_FOLDER / "feature_importance_comparison.csv"
    )

    table.plot(
        kind="bar",
        figsize=(11, 6),
        color=["steelblue", "seagreen"]
    )

    plt.title("Original Attribute Importance Comparison")
    plt.xlabel("Input Attribute")
    plt.ylabel("Importance Score")
    plt.xticks(rotation=15)

    save_graph("feature_importance_comparison.png")


# Main program
def main():
    try:
        model_results = load_results()
        baseline_results = calculate_baseline()

        all_results = pd.concat(
            [model_results, baseline_results],
            ignore_index=True
        )

        display_comparison(all_results)

        plot_performance(all_results)
        plot_overfitting(model_results)
        plot_execution_time(model_results)
        plot_class_performance()
        analyse_class_weights()
        plot_feature_importance()

        print("\nComparative analysis completed successfully.")
        print("All comparison results have been saved.")

    except (FileNotFoundError, ValueError, KeyError) as error:
        print("Error:", error)


if __name__ == "__main__":
    main()
