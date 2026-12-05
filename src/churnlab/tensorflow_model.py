"""TensorFlow/Keras binary classifier. TensorFlow is imported lazily by training."""

from __future__ import annotations


def build_keras_model(input_dim: int):
    """Create a compact multilayer perceptron for tabular binary classification."""
    try:
        import tensorflow as tf
    except ImportError as exc:  # pragma: no cover - depends on optional local installation
        raise RuntimeError(
            "TensorFlow is not installed. Install project dependencies with `pip install -r requirements.txt`."
        ) from exc

    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(input_dim,)),
            tf.keras.layers.Dense(64, activation="relu"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Dropout(0.25),
            tf.keras.layers.Dense(32, activation="relu"),
            tf.keras.layers.Dropout(0.15),
            tf.keras.layers.Dense(1, activation="sigmoid"),
        ],
        name="telco_churn_mlp",
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=[
            tf.keras.metrics.BinaryAccuracy(name="accuracy"),
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
            tf.keras.metrics.AUC(name="roc_auc"),
        ],
    )
    return model
