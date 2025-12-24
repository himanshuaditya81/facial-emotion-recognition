import tensorflow as tf
import os

def get_datasets(
    base_dir=None,
    image_size=(48, 48),
    batch_size=64,
    seed=42,
):
    if base_dir is None:
        this_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(this_dir)
        base_dir = os.path.join(project_root, "data", "raw", "archive")

    train_dir = os.path.join(base_dir, "train")
    test_dir = os.path.join(base_dir, "test")

    print("Using base_dir:", base_dir)
    print("Train dir exists:", os.path.exists(train_dir))
    print("Test dir exists:", os.path.exists(test_dir))

    raw_train_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        labels="inferred",
        label_mode="int",
        color_mode="grayscale",
        batch_size=batch_size,
        image_size=image_size,
        shuffle=True,
        seed=seed,
    )

    raw_val_ds = tf.keras.utils.image_dataset_from_directory(
        test_dir,
        labels="inferred",
        label_mode="int",
        color_mode="grayscale",
        batch_size=batch_size,
        image_size=image_size,
        shuffle=False,
    )

    class_names = raw_train_ds.class_names
    print("Classes:", class_names)

    normalization_layer = tf.keras.layers.Rescaling(1.0 / 255)
    train_ds = raw_train_ds.map(lambda x, y: (normalization_layer(x), y))
    val_ds = raw_val_ds.map(lambda x, y: (normalization_layer(x), y))

    train_ds = train_ds.cache().prefetch(buffer_size=tf.data.AUTOTUNE)
    val_ds = val_ds.cache().prefetch(buffer_size=tf.data.AUTOTUNE)

    return train_ds, val_ds, class_names


if __name__ == "__main__":
    train_ds, val_ds, class_names = get_datasets()
    for images, labels in train_ds.take(1):
        print("Batch shape:", images.shape)
        print("Labels shape:", labels.shape)
        break
