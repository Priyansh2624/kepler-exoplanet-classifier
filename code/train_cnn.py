import numpy as np
from sklearn.model_selection import train_test_split
import tensorflow as tf
from prepare_data import load_training_data, normalize_curves, smooth_curves


def prepare_cnn_inputs(X):
    normalized = normalize_curves(X)
    smoothed = smooth_curves(normalized)
    return np.stack([normalized, smoothed], axis=-1)

def build_cnn(input_shape):
    layers = tf.keras.layers

    model = tf.keras.Sequential([
        layers.Input(shape=input_shape),
        layers.Conv1D(filters=16, kernel_size=9, activation="relu"),
        layers.MaxPooling1D(pool_size=4),
        layers.Conv1D(filters=32, kernel_size=7, activation="relu"),
        layers.GlobalAveragePooling1D(),
        layers.Dense(16, activation="relu"),
        layers.Dense(1, activation="sigmoid"),
    ])

    return model


if __name__ == "__main__":
    X, y = load_training_data()

    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=42,
    )

    print("Training stars:", X_train.shape)
    print("Validation stars:", X_val.shape)
    print("Labelled hosts in training:", y_train.sum())
    print("Labelled hosts in validation:", y_val.sum())

    X_train_cnn = prepare_cnn_inputs(X_train)
    X_val_cnn = prepare_cnn_inputs(X_val)

    print("Training input shape:", X_train_cnn.shape)
    print("Validation input shape:", X_val_cnn.shape)



    model = build_cnn(X_train_cnn.shape[1:])
    model.summary()
    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=[tf.keras.metrics.AUC(curve="PR", name="pr_auc")],
    )

    # Give the rare planet-host examples more weight during training.
    num_hosts = int(y_train.sum())
    num_negative = len(y_train) - num_hosts
    class_weights = {0: 1.0, 1: num_negative / num_hosts}

    # Keep the weights from the epoch with the best validation PR-AUC.
    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_pr_auc",
        mode="max",
        patience=5,
        restore_best_weights=True,
    )

    model.fit(
        X_train_cnn,
        y_train,
        validation_data=(X_val_cnn, y_val),
        epochs=30,
        batch_size=64,
        class_weight=class_weights,
        callbacks=[early_stop],
    )

    model.save("exoplanet_cnn.keras")
