import tensorflow as tf
from tensorflow.keras.metrics import SparseCategoricalAccuracy
from data_loader import get_datasets
import os

import numpy as np
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

model_path = r"D:\facial-emotion-project\models\emotion_cnn_best.h5"

if os.path.exists(model_path):
    model = tf.keras.models.load_model(model_path)
    print("Model loaded successfully from:", model_path)
else:
    print("Model not found. Check path:", model_path)
    raise SystemExit

# ---------- Load datasets ----------
train_ds, val_ds, class_names = get_datasets()
print("Class names:", class_names)
print("Num classes:", len(class_names))

# ---------- Evaluate on val_ds ----------
loss, acc = model.evaluate(val_ds, verbose=0)
print("\n=== BASELINE PERFORMANCE (on validation set) ===")
print(f"Accuracy: {acc:.4f}")
print(f"Loss:     {loss:.4f}")

# ---------- Confusion matrix & report ----------
y_true = []
y_pred = []

for images, labels in val_ds:
    preds = model.predict(images)
    y_true.extend(labels.numpy())
    y_pred.extend(np.argmax(preds, axis=1))

y_true = np.array(y_true)
y_pred = np.array(y_pred)

target_names = ['angry','disgust','fear','happy','neutral','sad','surprise']

print("\nClassification report:")
print(classification_report(y_true, y_pred, target_names=target_names))

cm = confusion_matrix(y_true, y_pred)

os.makedirs("outputs", exist_ok=True)

plt.figure(figsize=(8, 6))
sns.heatmap(cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=target_names,
            yticklabels=target_names)
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Confusion matrix (validation)")
plt.tight_layout()
plt.savefig("outputs/confusion_matrix.png", dpi=150)
plt.show()
