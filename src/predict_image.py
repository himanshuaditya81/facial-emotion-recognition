import cv2
import numpy as np
import tensorflow as tf

model = tf.keras.models.load_model(r"D:\facial-emotion-project\models\emotion_cnn_best.h5")
class_names = ['angry','disgust','fear','happy','neutral','sad','surprise']

def predict_emotion(image_path):
    # 1) read image in grayscale
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print("Could not read image:", image_path)
        return

    # 2) resize to 48x48
    img = cv2.resize(img, (48, 48))

    # 3) normalize and add channels/batch
    img = img / 255.0
    img = np.expand_dims(img, axis=-1)   # (48,48,1)
    img = np.expand_dims(img, axis=0)    # (1,48,48,1)

    # 4) predict
    preds = model.predict(img)
    emotion = class_names[np.argmax(preds)]
    print("Predicted emotion:", emotion)

if __name__ == "__main__":
    predict_emotion(r"D:\facial-emotion-project\data\raw\archive\train\happy\Training_10019449.jpg")