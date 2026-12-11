from pathlib import Path

import pandas as pd


# prepare_data.py is inside code/, and data/ is in the project folder.
project_folder = Path(__file__).resolve().parents[1]
csv_path = project_folder / "data" / "exoTrain.csv"


def load_training_data():
    train = pd.read_csv(csv_path)

    # X contains one row per star and one column per brightness reading.
    X = train.loc[:, "FLUX.1":"FLUX.3197"].to_numpy(dtype="float32")

    # y contains one label per star: 1 for a labelled host, 0 for negative.
    y = (train["LABEL"] == 2).to_numpy(dtype="int32")

    return X, y


def normalize_curves(X):
    # axis=1 calculates the mean and standard deviation across each star's row.
    mean = X.mean(axis=1, keepdims=True)
    std = X.std(axis=1, keepdims=True)

    # A constant curve becomes all zeros after subtracting its mean.
    # Dividing by 1 keeps those zeros and avoids division by zero.
    std[std == 0] = 1.0

    return (X - mean) / std


def smooth_curves(X_normalized):
    # Keep the original normalized readings available for comparison.
    smoothed = X_normalized.copy()

    # For each interior reading, average its left neighbour, itself,
    # and its right neighbour. Each calculation stays within one star.
    smoothed[:, 1:-1] = (
        X_normalized[:, :-2]
        + X_normalized[:, 1:-1]
        + X_normalized[:, 2:]
    ) / 3

    # The first and last readings each have only one neighbour.
    smoothed[:, 0] = X_normalized[:, :2].mean(axis=1)
    smoothed[:, -1] = X_normalized[:, -2:].mean(axis=1)

    return smoothed


if __name__ == "__main__":
    X, y = load_training_data()
    X_normalized = normalize_curves(X)
    X_smoothed = smooth_curves(X_normalized)

    print("Original shape:", X.shape)
    print("Normalized shape:", X_normalized.shape)
    print("Smoothed shape:", X_smoothed.shape)
    print("Labels shape:", y.shape)
    print("Labelled planet hosts:", y.sum())

    # Check normalization using the first star.
    print("\nFirst star's normalized mean:", round(float(X_normalized[0].mean()), 4))
    print("First star's normalized standard deviation:", round(float(X_normalized[0].std()), 4))

    # Check smoothing using the first three readings of the first star.
    first_three = X_normalized[0, :3]
    print("\nFirst three normalized readings:", first_three)
    print("Average of those three readings:", first_three.mean())
    print("Second smoothed reading:", X_smoothed[0, 1])
