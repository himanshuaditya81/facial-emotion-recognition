from flask import Flask, render_template, request, url_for
import os
import numpy as np
import cv2
import tensorflow as tf

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = os.path.join('static', 'uploads')

model = tf.keras.models.load_model(
    r"D:\facial-emotion-project\models\emotion_cnn_best.h5"
)
class_names = ['angry','disgust','fear','happy','neutral','sad','surprise']

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

def preprocess_image(image_path):
    img = cv2.imread(image_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    face = cv2.resize(gray, (48, 48))
    face = face / 255.0
    face = np.expand_dims(face, axis=-1)
    face = np.expand_dims(face, axis=0)
    return face

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        if 'image' not in request.files:
            return render_template('index.html', error="No file part")

        file = request.files['image']
        if file.filename == '':
            return render_template('index.html', error="No selected file")

        filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
        file.save(filepath)

        inp = preprocess_image(filepath)
        preds = model.predict(inp, verbose=0)[0]
        pred_idx = int(np.argmax(preds))
        emotion = class_names[pred_idx]
        confidence = float(preds[pred_idx])

        # build list of (label, percent) for all classes
        probs = [
            {"label": cls, "value": float(p) * 100.0}
            for cls, p in zip(class_names, preds)
        ]
        probs_sorted = sorted(probs, key=lambda x: x["value"], reverse=True)

        return render_template(
            'index.html',
            uploaded_image=url_for('static', filename=f'uploads/{file.filename}'),
            emotion=emotion,
            confidence=f"{confidence*100:.1f}",
            probs=probs_sorted
        )

    return render_template('index.html')

if __name__ == '__main__':
    app.run(debug=True)
