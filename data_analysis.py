
# Exploratory Data Analysis - Car Evaluation Dataset
# AI-assisted code development using ChatGPT (OpenAI).

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

DATA_FILE = "car.data"
RESULTS_FOLDER = "results"

COLUMNS = [
    "buying", "maint", "doors", "persons",
    "lug_boot", "safety", "class"
]

CLASS_ORDER = ["unacc", "acc", "good", "vgood"]

# Create a folder for experimental results
os.makedirs(RESULTS_FOLDER, exist_ok=True)


# Load the dataset
def load_dataset():
    try:
        data = pd.read_csv(DATA_FILE, names=COLUMNS)
        print("Dataset loaded successfully.")
        return data

    except FileNotFoundError:
        print("Error: car.data file not found.")
        return None


# Display dataset information
def analyse_dataset(data):
    print("\n========== DATASET OVERVIEW ==========")
    print("Total records:", len(data))
    print("Input features:", len(data.columns) - 1)

    print("\nFirst five records:")
    print(data.head())

    print("\nData types:")
    print(data.dtypes)

    print("\nMissing values:")
    print(data.isnull().sum())

    print("\nDuplicate records:", data.duplicated().sum())

    print("\nUnique values in each attribute:")
    for column in data.columns:
        print(column, ":", data[column].unique())


# Analyse class distribution
def analyse_classes(data):
    counts = data["class"].value_counts().reindex(CLASS_ORDER)
    percentages = (counts / len(data) * 100).round(2)

    summary = pd.DataFrame({
        "Frequency": counts,
        "Percentage": percentages
    })

    print("\n========== CLASS DISTRIBUTION ==========")
    print(summary)

    imbalance_ratio = counts.max() / counts.min()

    print("\nClass imbalance ratio:",
          round(imbalance_ratio, 2))

    summary.to_csv(
        os.path.join(RESULTS_FOLDER, "class_distribution.csv")
    )


# Generate class distribution graph
def plot_class_distribution(data):
    plt.figure(figsize=(9, 6))

    ax = sns.countplot(
        data=data,
        x="class",
        order=CLASS_ORDER,
        hue="class",
        palette="viridis",
        legend=False
    )

    for container in ax.containers:
        ax.bar_label(container)

    plt.title("Distribution of Car Evaluation Classes")
    plt.xlabel("Car Acceptability Class")
    plt.ylabel("Number of Records")
    plt.tight_layout()

    plt.savefig(
        os.path.join(
            RESULTS_FOLDER, "class_distribution.png"
        ),
        dpi=300
    )

    plt.show()
    plt.close()


# Analyse the relationship between features and target class
def plot_feature_relationships(data):
    features = COLUMNS[:-1]

    fig, axes = plt.subplots(2, 3, figsize=(16, 10))

    for feature, ax in zip(features, axes.flatten()):
        sns.countplot(
            data=data,
            x=feature,
            hue="class",
            hue_order=CLASS_ORDER,
            palette="viridis",
            ax=ax
        )

        ax.set_title(f"{feature.title()} vs Car Class")
        ax.set_xlabel(feature.title())
        ax.set_ylabel("Frequency")
        ax.legend(title="Class", fontsize=8)

    fig.suptitle(
        "Relationship Between Input Features and Car Acceptability",
        fontsize=16
    )

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            RESULTS_FOLDER, "feature_relationships.png"
        ),
        dpi=300
    )

    plt.show()
    plt.close()


# Generate safety and classification heatmap
def plot_safety_heatmap(data):
    safety_table = pd.crosstab(
        data["safety"],
        data["class"],
        normalize="index"
    )

    safety_table = safety_table.reindex(
        index=["low", "med", "high"],
        columns=CLASS_ORDER
    )

    plt.figure(figsize=(9, 6))

    sns.heatmap(
        safety_table,
        annot=True,
        fmt=".2%",
        cmap="Blues"
    )

    plt.title("Car Acceptability by Safety Level")
    plt.xlabel("Car Acceptability Class")
    plt.ylabel("Safety Level")
    plt.tight_layout()

    plt.savefig(
        os.path.join(
            RESULTS_FOLDER, "safety_heatmap.png"
        ),
        dpi=300
    )

    plt.show()
    plt.close()


# Main program
def main():
    data = load_dataset()

    if data is None:
        return

    analyse_dataset(data)
    analyse_classes(data)

    plot_class_distribution(data)
    plot_feature_relationships(data)
    plot_safety_heatmap(data)

    print("\nExploratory Data Analysis completed successfully.")
    print("All graphs have been saved in the results folder.")


if __name__ == "__main__":
    main()
