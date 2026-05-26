"""Home Price Prediction with XGBoost
This script is written for beginners and shows a complete workflow:
1. Load data
2. Clean data
3. Explore the dataset
4. Select features
5. Split data into train/test sets
6. Train an XGBoost model
7. Evaluate model performance
8. Plot results
9. Predict price for new input
"""

import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

USD_TO_INR = 83.0

PLOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "plots"))


def ensure_plot_dir() -> None:
    """Create the directory where plots are saved."""
    os.makedirs(PLOT_DIR, exist_ok=True)


def save_plot(filename: str) -> None:
    """Save the current Matplotlib figure to the plots directory."""
    ensure_plot_dir()
    path = os.path.join(PLOT_DIR, filename)
    plt.savefig(path, bbox_inches="tight")
    print(f"Saved plot to {path}")
    plt.close()


def create_sample_dataset(file_path: str) -> pd.DataFrame:
    """Create a sample housing dataset and save it as a CSV file."""
    sample_data = {
        "Income": [65, 72, 80, 55, 90, 68, 58, 77, 82, 50, 95, 62, 70, 85, 60, 78, 88, 53, 67, 73],
        "SchoolsNearby": [3, 4, 2, 1, 5, 3, 2, 4, 5, 1, 6, 2, 3, 5, 2, 4, 5, 1, 3, 4],
        "HospitalsNearby": [1, 2, 1, 1, 3, 2, 1, 2, 3, 1, 4, 1, 2, 3, 1, 2, 3, 1, 2, 2],
        "CrimeRate": [25, 18, 12, 45, 10, 20, 35, 15, 11, 55, 8, 30, 22, 13, 40, 16, 9, 50, 28, 19],
        "HousePrice": [210000, 240000, 255000, 170000, 320000, 230000, 185000, 270000, 300000, 150000, 350000, 215000, 245000, 290000, 190000, 275000, 330000, 160000, 220000, 250000],
    }
    df = pd.DataFrame(sample_data)
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    df.to_csv(file_path, index=False)
    print(f"Sample dataset saved to {file_path}")
    return df


def load_data(file_path: str) -> pd.DataFrame:
    """Load the housing dataset from a CSV file. Create sample data if file does not exist."""
    if not os.path.exists(file_path):
        print(f"File not found: {file_path}")
        print("Creating a new sample dataset...")
        return create_sample_dataset(file_path)

    try:
        df = pd.read_csv(file_path)
        print(f"Loaded data from {file_path}")
        return df
    except Exception as exc:
        print(f"Error reading the CSV file: {exc}")
        print("Creating a new sample dataset instead.")
        return create_sample_dataset(file_path)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the dataset and enforce basic validation rules."""
    print("\nStarting data cleaning...")
    initial_rows = len(df)
    df = df.dropna()
    cleaned_rows = len(df)
    print(f"Dropped {initial_rows - cleaned_rows} rows with missing values.")

    numeric_cols = ["Income", "SchoolsNearby", "HospitalsNearby", "CrimeRate", "HousePrice"]
    df = df[numeric_cols].copy()

    df = df[(df["Income"] > 0) & (df["CrimeRate"] >= 0) & (df["CrimeRate"] <= 100)]
    print(f"Dataset has {len(df)} rows after validation.")
    return df


def explore_data(df: pd.DataFrame) -> None:
    """Show basic statistics and simple plots for the dataset."""
    print("\nExploratory Data Analysis (EDA)")
    print(df.head())
    print("\nSummary statistics:")
    print(df.describe())

    plt.figure(figsize=(10, 5))
    df.hist(bins=10, figsize=(12, 8), layout=(2, 3), color="#4c72b0", edgecolor="black")
    plt.suptitle("Feature Distributions")
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    save_plot("feature_distributions.png")

    plt.figure(figsize=(8, 6))
    pd.plotting.scatter_matrix(df, alpha=0.8, figsize=(12, 12), diagonal="kde")
    plt.suptitle("Scatter Matrix")
    save_plot("scatter_matrix.png")


def select_features(df: pd.DataFrame):
    """Select input features and target for the model."""
    X = df[["Income", "SchoolsNearby", "HospitalsNearby", "CrimeRate"]]
    y = df["HousePrice"]
    print("\nSelected features:")
    print(X.head())
    return X, y


def train_model(X_train, y_train):
    """Train an XGBoost regression model."""
    model = XGBRegressor(
        objective="reg:squarederror",
        n_estimators=100,
        learning_rate=0.1,
        max_depth=4,
        random_state=42,
    )

    print("\nTraining XGBoost Regressor...")
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test):
    """Evaluate the model and return metrics and predictions."""
    predictions = model.predict(X_test)
    mae = mean_absolute_error(y_test, predictions)
    mse = mean_squared_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)

    print("\nModel Evaluation")
    print(f"Mean Absolute Error (MAE): {mae:.2f}")
    print(f"Mean Squared Error (MSE): {mse:.2f}")
    print(f"R2 Score: {r2:.4f}")
    return predictions, mae, mse, r2


def plot_feature_importance(model, feature_names):
    """Plot the feature importance values from the trained model."""
    importance = model.feature_importances_
    sorted_idx = np.argsort(importance)
    plt.figure(figsize=(8, 5))
    plt.barh([feature_names[i] for i in sorted_idx], importance[sorted_idx], color="#2a9d8f")
    plt.title("Feature Importance")
    plt.xlabel("Importance")
    plt.tight_layout()
    save_plot("feature_importance.png")


def plot_actual_vs_predicted(y_test, predictions):
    """Visualize actual vs predicted house prices."""
    plt.figure(figsize=(8, 6))
    plt.scatter(y_test, predictions, color="#e76f51", alpha=0.8)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], color="#264653", linewidth=2)
    plt.title("Actual vs Predicted House Prices")
    plt.xlabel("Actual Price")
    plt.ylabel("Predicted Price")
    plt.tight_layout()
    save_plot("actual_vs_predicted.png")


def prompt_for_float(prompt: str, min_value: float = None, max_value: float = None) -> float:
    """Prompt the user for a numeric value and validate the input."""
    while True:
        try:
            value = float(input(prompt))
            if min_value is not None and value < min_value:
                print(f"Value must be at least {min_value}. Please try again.")
                continue
            if max_value is not None and value > max_value:
                print(f"Value must be at most {max_value}. Please try again.")
                continue
            return value
        except ValueError:
            print("Please enter a valid number.")


def predict_new_house_price(model):
    """Predict house price for a new sample input from the user."""
    print("\nEnter new house details for prediction:")
    income = prompt_for_float("Income (in thousands): ", min_value=0)
    schools = prompt_for_float("Number of schools nearby: ", min_value=0)
    hospitals = prompt_for_float("Number of hospitals nearby: ", min_value=0)
    crime_rate = prompt_for_float("Crime rate (0-100): ", min_value=0, max_value=100)

    sample_input = np.array([[income, schools, hospitals, crime_rate]])
    try:
        prediction = model.predict(sample_input)
        inr_price = prediction[0] * USD_TO_INR
        print("\nNew house price prediction")
        print(f"Input: Income={income}, SchoolsNearby={schools}, HospitalsNearby={hospitals}, CrimeRate={crime_rate}")
        print(f"Predicted House Price: ${prediction[0]:,.2f}")
        print(f"Predicted House Price in Rupees: ₹{inr_price:,.2f}")
    except Exception as exc:
        print(f"Error predicting new house price: {exc}")


def main():
    csv_path = os.path.join(os.path.dirname(__file__), "..", "data", "housing.csv")
    csv_path = os.path.abspath(csv_path)

    df = load_data(csv_path)
    df = clean_data(df)
    explore_data(df)

    X, y = select_features(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42
    )
    print(f"\nTrain size: {len(X_train)}, Test size: {len(X_test)}")

    model = train_model(X_train, y_train)
    predictions, mae, mse, r2 = evaluate_model(model, X_test, y_test)

    plot_feature_importance(model, X.columns.tolist())
    plot_actual_vs_predicted(y_test, predictions)
    predict_new_house_price(model)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"Unexpected error: {exc}")
        sys.exit(1)
