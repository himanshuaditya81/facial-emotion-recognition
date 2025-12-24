import os
import tensorflow as tf
from tensorflow.keras import optimizers, callbacks
from keras_tuner import HyperParameters, Hyperband

from data_loader import get_datasets
from model_training import build_model


def build_hypermodel(hp: HyperParameters):
    # Choose learning rate
    lr = hp.Choice("learning_rate", [1e-4, 3e-4, 1e-3])

    # Build base model (same architecture for now)
    model = build_model(input_shape=(48, 48, 1), num_classes=7)

    model.compile(
        optimizer=optimizers.Adam(learning_rate=lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def main():
    train_ds, val_ds, class_names = get_datasets()

    tuner = Hyperband(
        build_hypermodel,
        objective="val_accuracy",
        max_epochs=10,
        factor=3,
        directory="tuner_results",
        project_name="emotion_cnn",
        overwrite=True,
    )

    stop_early = callbacks.EarlyStopping(
        monitor="val_accuracy", patience=3, mode="max"
    )

    tuner.search(
        train_ds,
        validation_data=val_ds,
        epochs=10,
        callbacks=[stop_early],
    )

    best_model = tuner.get_best_models(1)[0]
    os.makedirs("models", exist_ok=True)
    best_path = os.path.join("models", "emotion_cnn_tuned.h5")
    best_model.save(best_path)
    print("Best tuned model saved to:", best_path)


if __name__ == "__main__":
    main()
