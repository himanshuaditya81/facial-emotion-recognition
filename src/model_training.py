import os
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks, optimizers
from data_loader import get_datasets   # <- dot removed


def build_model(input_shape=(48, 48, 1), num_classes=7):
    model = models.Sequential([
        layers.Input(shape=input_shape),

        # Block 1
        layers.Conv2D(32, (3, 3), padding="same"),
        layers.BatchNormalization(),
        layers.ReLU(),
        layers.MaxPooling2D((2, 2)),

        # Block 2
        layers.Conv2D(64, (3, 3), padding="same"),
        layers.BatchNormalization(),
        layers.ReLU(),
        layers.MaxPooling2D((2, 2)),

        # Block 3
        layers.Conv2D(128, (3, 3), padding="same"),
        layers.BatchNormalization(),
        layers.ReLU(),
        layers.MaxPooling2D((2, 2)),

        layers.Flatten(),
        layers.Dense(256),
        layers.ReLU(),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation="softmax"),
    ])

    return model


def main():
    train_ds, val_ds, class_names = get_datasets()
    num_classes = len(class_names)
    print("Class names:", class_names)
    print("Num classes:", num_classes)

    model = build_model(input_shape=(48, 48, 1), num_classes=num_classes)
    model.summary()

    model.compile(
        optimizer=optimizers.Adam(learning_rate=1e-4),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    os.makedirs("models", exist_ok=True)
    checkpoint_path = os.path.join("models", "emotion_cnn_best.h5")

    checkpoint_cb = callbacks.ModelCheckpoint(
        checkpoint_path,
        monitor="val_accuracy",
        save_best_only=True,
        mode="max",
        verbose=1,
    )

    earlystop_cb = callbacks.EarlyStopping(
        monitor="val_accuracy",
        patience=5,
        restore_best_weights=True,
        mode="max",
        verbose=1,
    )

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=30,
        callbacks=[checkpoint_cb, earlystop_cb],
    )
    import matplotlib.pyplot as plt

    # ... after history = model.fit(...)

    # Plot accuracy
    plt.figure(figsize=(8, 4))
    plt.plot(history.history["accuracy"], label="train_acc")
    plt.plot(history.history["val_accuracy"], label="val_acc")
    plt.title("Model accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig("outputs/accuracy_curve.png", dpi=150)

    # Plot loss
    plt.figure(figsize=(8, 4))
    plt.plot(history.history["loss"], label="train_loss")
    plt.plot(history.history["val_loss"], label="val_loss")
    plt.title("Model loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig("outputs/loss_curve.png", dpi=150)

    final_path = os.path.join("models", "emotion_cnn_final.h5")
    model.save(final_path)
    print("Best model saved to:", checkpoint_path)
    print("Final model saved to:", final_path)


if __name__ == "__main__":
    main()
