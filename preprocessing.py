
# Data Preprocessing - Car Evaluation Dataset
# AI-assisted code development using ChatGPT (OpenAI).

import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer

DATA_FILE = Path(__file__).resolve().parent / "car.data"
RANDOM_STATE = 42
TEST_SIZE = 0.20

FEATURES = [
    "buying", "maint", "doors",
    "persons", "lug_boot", "safety"
]

TARGET = "class"
COLUMNS = FEATURES + [TARGET]

CLASS_ORDER = ["unacc", "acc", "good", "vgood"]

VALID_VALUES = {
    "buying": ["vhigh", "high", "med", "low"],
    "maint": ["vhigh", "high", "med", "low"],
    "doors": ["2", "3", "4", "5more"],
    "persons": ["2", "4", "more"],
    "lug_boot": ["small", "med", "big"],
    "safety": ["low", "med", "high"],
    "class": CLASS_ORDER
}


# Load and validate the dataset
def load_dataset():
    data = pd.read_csv(
        DATA_FILE,
        names=COLUMNS,
        dtype=str
    )

    if data.empty:
        raise ValueError("The dataset is empty.")

    if data.isnull().sum().sum() > 0:
        raise ValueError("Missing values detected.")

    if data.duplicated().sum() > 0:
        raise ValueError("Duplicate records detected.")

    # Validate categorical values
    for column, allowed_values in VALID_VALUES.items():
        invalid = ~data[column].isin(allowed_values)

        if invalid.any():
            raise ValueError(
                f"Invalid values detected in {column}"
            )

    return data


# Separate features and target variable
def separate_features(data):
    X = data[FEATURES]
    y = data[TARGET]

    return X, y


# Create stratified training and testing sets
def split_dataset(X, y):
    return train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )


# Create categorical preprocessing transformer
def create_preprocessor():
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                FEATURES
            )
        ]
    )

    return preprocessor


# Prepare data for both ML algorithms
def prepare_data():
    data = load_dataset()
    X, y = separate_features(data)

    return split_dataset(X, y)


# Display training and testing information
def display_summary(X_train, X_test, y_train, y_test):
    total = len(X_train) + len(X_test)

    print("\n========== DATA PREPROCESSING ==========")

    print("Total records:", total)
    print("Input features:", X_train.shape[1])

    print("\n========== DATASET SPLIT ==========")

    print("Training records:", len(X_train))
    print("Testing records:", len(X_test))

    print(
        f"Training percentage: "
        f"{len(X_train) / total * 100:.2f}%"
    )

    print(
        f"Testing percentage: "
        f"{len(X_test) / total * 100:.2f}%"
    )

    distribution = pd.DataFrame({
        "Training": y_train.value_counts(),
        "Testing": y_test.value_counts()
    }).reindex(CLASS_ORDER)

    print("\n========== CLASS DISTRIBUTION ==========")
    print(distribution)

    # Demonstrate one-hot encoding using training data only
    preprocessor = create_preprocessor()

    X_train_encoded = preprocessor.fit_transform(X_train)
    X_test_encoded = preprocessor.transform(X_test)

    print("\n========== ENCODING RESULTS ==========")

    print("Original features:", X_train.shape[1])
    print("Encoded features:", X_train_encoded.shape[1])

    print("Encoded training shape:", X_train_encoded.shape)
    print("Encoded testing shape:", X_test_encoded.shape)

    print("\nEncoded feature names:")

    for feature in preprocessor.get_feature_names_out():
        print(feature)

    print("\nData preprocessing completed successfully.")


# Main program
def main():
    try:
        X_train, X_test, y_train, y_test = prepare_data()

        display_summary(
            X_train,
            X_test,
            y_train,
            y_test
        )

    except (FileNotFoundError, ValueError) as error:
        print("Error:", error)


if __name__ == "__main__":
    main()