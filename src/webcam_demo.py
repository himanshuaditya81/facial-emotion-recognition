import cv2
import numpy as np
import tensorflow as tf
import os

# 1) Load model
model = tf.keras.models.load_model(r"D:\facial-emotion-project\models\emotion_cnn_best.h5")
class_names = ['angry','disgust','fear','happy','neutral','sad','surprise']

# 2) Load Haar cascade for face detection
# Download from: https://github.com/opencv/opencv/tree/master/data/haarcascades
# and put file in: D:\facial-emotion-project\app\haarcascade_frontalface_default.xml
cascade_path = r"D:\facial-emotion-project\app\haarcascade_frontalface_default.xml"
if not os.path.exists(cascade_path):
    raise FileNotFoundError("Cascade not found at " + cascade_path)

face_cascade = cv2.CascadeClassifier(cascade_path)

# 3) Open webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # detect faces
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.3,
        minNeighbors=5,
        minSize=(60, 60)
    )

    for (x, y, w, h) in faces:
        # crop face
        face_gray = gray[y:y+h, x:x+w]
        # resize to 48x48
        face_resized = cv2.resize(face_gray, (48, 48))
        face_norm = face_resized / 255.0
        face_norm = np.expand_dims(face_norm, axis=-1)   # (48,48,1)
        face_norm = np.expand_dims(face_norm, axis=0)    # (1,48,48,1)

        # predict
        preds = model.predict(face_norm, verbose=0)
        emotion = class_names[np.argmax(preds)]

        # draw rectangle + text
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(frame, emotion, (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    cv2.imshow("Emotion Webcam", frame)

    # press q to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
frame = cv2.flip(frame, 1)
