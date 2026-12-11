from pathlib import Path
import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import train_test_split

from prepare_data import load_training_data
from train_cnn import prepare_cnn_inputs


if __name__ == "__main__":
    project_folder = Path(__file__).resolve().parents[1]
    model = tf.keras.models.load_model(
        project_folder / "exoplanet_cnn.keras",
        compile=False,
    )

    # Recreate the same validation group used during training.
    X, y = load_training_data()
    _, X_val, _, y_val = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    # Get one score per validation star.
    scores = model.predict(prepare_cnn_inputs(X_val), verbose=0).ravel()

    # Compare possible thresholds using precision and recall.
    precision, recall, thresholds = precision_recall_curve(y_val, scores)

    # The final precision/recall pair has no corresponding threshold.
    p = precision[:-1]
    r = recall[:-1]
    f1 = 2 * p * r / np.maximum(p + r, 1e-12)
    best = np.argmax(f1)
    threshold = thresholds[best]

    flagged = scores >= threshold
    found = np.sum(flagged & (y_val == 1))

    print(f"Selected threshold: {threshold:.6f}")
    print(f"Stars flagged: {flagged.sum()} of {len(y_val)}")
    print(f"Labelled hosts found: {found} of {y_val.sum()}")
    print(f"Validation precision: {p[best]:.3f}")
    print(f"Validation recall: {r[best]:.3f}")
    print(f"Validation F1: {f1[best]:.3f}")

        # Load the separate test set. Each row is one star.
    test = pd.read_csv(project_folder / "data" / "exoTest.csv")
    X_test = test.loc[:, "FLUX.1":"FLUX.3197"].to_numpy(dtype="float32")
    y_test = (test["LABEL"] == 2).to_numpy(dtype="int32")

    # Apply the same normalization and smoothing used during training.
    X_test_cnn = prepare_cnn_inputs(X_test)
    test_scores = model.predict(X_test_cnn, verbose=0).ravel()

    # Apply the threshold selected on the validation set.
    test_flagged = test_scores >= threshold

    hosts_found = np.sum(test_flagged & (y_test == 1))
    false_alarms = np.sum(test_flagged & (y_test == 0))
    hosts_missed = np.sum((~test_flagged) & (y_test == 1))
    total_flagged = int(test_flagged.sum())
    total_hosts = int(y_test.sum())

    print("\n--- Final test results ---")
    print(f"Stars flagged: {total_flagged} of {len(y_test)}")
    print(f"Labelled hosts found: {hosts_found} of {total_hosts}")
    print(f"False alarms: {false_alarms}")
    print(f"Labelled hosts missed: {hosts_missed}")

    if total_flagged > 0:
        print(f"Test precision: {hosts_found / total_flagged:.1%}")
    else:
        print("Test precision: undefined because no stars were flagged")

    print(f"Test recall: {hosts_found / total_hosts:.1%}")
