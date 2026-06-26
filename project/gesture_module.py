import numpy as np
from collections import deque
from tensorflow.keras.models import load_model
import os


class HandGesture:
    def __init__(self, base_dir):

        self.model = load_model(
            os.path.join(base_dir, "model/gesture_model.keras"),
            compile=False
        )

        # 🔥 DATA GESTURE KAMU
        self.actions = np.array([
            "sekolah",
            "guru",
            "buku",
            "pensil",
            "tugas"
        ])

        self.sequence = deque(maxlen=20)

    def predict(self, landmarks_126):

        self.sequence.append(landmarks_126)

        if len(self.sequence) < 20:
            return "", 0.0

        input_data = np.expand_dims(np.array(self.sequence), axis=0)
        prediction = self.model.predict(input_data, verbose=0)[0]

        confidence = float(np.max(prediction))
        class_id = int(np.argmax(prediction))

        return self.actions[class_id], confidence

    def reset(self):
        self.sequence.clear()