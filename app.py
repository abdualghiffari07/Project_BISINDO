from flask import Flask, render_template, Response, request, jsonify
import cv2
import mediapipe as mp
import numpy as np
import os
import threading
from tensorflow.keras.models import load_model

# Matikan optimasi jika komputer terasa berat saat real-time tracking
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

app = Flask(__name__)

# ==========================================
# 1. PATH CONFIGURATION & LOAD MODELS (.keras)
# ==========================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Sesuai struktur: project -> model -> *.keras
MODEL_PATH = os.path.join(BASE_DIR, "project", "model")

print("Memuat model-model Keras... Mohon tunggu.")
alphabet_model = load_model(os.path.join(MODEL_PATH, "alphabet_model.keras"), compile=False)
angka_model    = load_model(os.path.join(MODEL_PATH, "angka_model.keras"), compile=False)
gesture_model  = load_model(os.path.join(MODEL_PATH, "gesture_model.keras"), compile=False)
print("Semua model berhasil dimuat!")

# ==========================================
# 2. DEFINISIKAN LABEL MANUAL
# ==========================================
ALPHABET_LABELS = [chr(i) for i in range(ord('A'), ord('Z')+1)]  # A-Z
ANGKA_LABELS    = [str(i) for i in range(0, 10)]                  # 0-9
GESTURE_LABELS  = ["sekolah", "guru", "buku", "pensil", "tugas"]  # Sesuai nama folder dataset

# ==========================================
# 3. MEDIAPIPE INITIALIZATION
# ==========================================
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# ==========================================
# 4. GLOBAL STATE & CAMERA LOCK
# ==========================================
SEQUENCE_LENGTH = 20  # Jumlah frame untuk deteksi gesture (kata)

latest_predictions = {
    "huruf": {"prediction": "–", "confidence": 0.0},
    "angka": {"prediction": "–", "confidence": 0.0},
    "gesture": {"prediction": "–", "confidence": 0.0}
}

camera = None
camera_lock = threading.Lock()

def get_camera():
    global camera
    with camera_lock:
        if camera is None or not camera.isOpened():
            camera = cv2.VideoCapture(0)
            camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        return camera

# ==========================================
# 5. FEATURE EXTRACTION (FEATURES = 126)
# ==========================================
def extract_keypoints(results, expected_dim=126):
    """Mengekstrak 126 fitur (2 tangan x 21 landmark x 3 koordinat)"""
    keypoints = np.zeros(expected_dim)
    if results.multi_hand_landmarks:
        for hand_idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
            if (hand_idx * 63) >= expected_dim:
                break
            start = hand_idx * 63
            for i, lm in enumerate(hand_landmarks.landmark):
                keypoints[start + i * 3]     = lm.x
                keypoints[start + i * 3 + 1] = lm.y
                keypoints[start + i * 3 + 2] = lm.z
    return keypoints

# ==========================================
# 6. VIDEO STREAM GENERATOR (OPTIMIZED & RESPONSIVE GESTURE)
# ==========================================
def generate_frames(mode):
    global latest_predictions
    cap = get_camera()
    sequence = []
    
    # Counter khusus untuk membatasi pemanggilan .predict() agar tidak lag
    pred_counter = 0 
    
    # Variabel penampung hasil agar tampilan text tidak berkedip
    pred_output = "–"
    conf_output = 0.0

    while True:
        success, frame = cap.read()
        if not success:
            break

        # 1. Flip di awal agar titik landmark presisi menempel di tangan
        frame = cv2.flip(frame, 1)

        # 2. Proses MediaPipe jalankan setiap frame agar tracking mulus
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        pred_counter += 1

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # Ekstrak fitur koordinat (126 dimensi)
            landmarks_126 = extract_keypoints(results, expected_dim=126)
            landmarks_63  = landmarks_126[:63] # Potong 63 fitur untuk Huruf & Angka

            # ─────────────────────────────────────────────────────────
            # PROSES JALUR DATA (Data dimasukkan SETIAP FRAME agar responsif)
            # ─────────────────────────────────────────────────────────
            if mode == "gesture":
                sequence.append(landmarks_126)
                sequence = sequence[-SEQUENCE_LENGTH:] # Jaga ukuran array tetap 20

            # ─────────────────────────────────────────────────────────
            # PROSES PREDIKSI AI (Dibatasi setiap 5 frame sekali agar TIDAK LAG)
            # ─────────────────────────────────────────────────────────
            if pred_counter % 5 == 0:

                # --- MODE HURUF (ALPHABET) ---
                if mode == "huruf":
                    input_data = np.expand_dims(landmarks_63, axis=0)
                    res = alphabet_model.predict(input_data, verbose=0)[0]
                    idx = np.argmax(res)
                    pred_output = ALPHABET_LABELS[idx] if idx < len(ALPHABET_LABELS) else "Unknown"
                    conf_output = float(res[idx]) * 100

                # --- MODE ANGKA ---
                elif mode == "angka":
                    input_data = np.expand_dims(landmarks_63, axis=0)
                    res = angka_model.predict(input_data, verbose=0)[0]
                    idx = np.argmax(res)
                    pred_output = ANGKA_LABELS[idx] if idx < len(ANGKA_LABELS) else "Unknown"
                    conf_output = float(res[idx]) * 100

                # --- MODE GESTURE (KATA-KATA) ---
                elif mode == "gesture":
                    # Prediksi dijalankan jika data sequence sudah terpenuhi 20 frame
                    if len(sequence) == SEQUENCE_LENGTH:
                        input_data = np.expand_dims(np.array(sequence), axis=0)
                        res = gesture_model.predict(input_data, verbose=0)[0]
                        idx = np.argmax(res)
                        pred_output = GESTURE_LABELS[idx] if idx < len(GESTURE_LABELS) else "Unknown"
                        conf_output = float(res[idx]) * 100
        else:
            sequence.clear()
            if pred_counter % 5 == 0:
                pred_output = "–"
                conf_output = 0.0

        # Update data hasil prediksi untuk dikirim ke UI HTML
        latest_predictions[mode] = {
            "prediction": pred_output,
            "confidence": round(conf_output, 2)
        }

        # Cegah nilai counter meluap berlebihan
        if pred_counter > 100:
            pred_counter = 0

        # Encode frame visual ke format JPEG
        ret, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

# ==========================================
# 7. ROUTING WEB INTERFACE
# ==========================================
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/video_feed")
def video_feed():
    mode = request.args.get("mode", "huruf")
    return Response(
        generate_frames(mode),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )

@app.route("/prediction")
def get_prediction():
    mode = request.args.get("mode", "huruf")
    data = latest_predictions.get(mode, {"prediction": "–", "confidence": 0.0})
    return jsonify(data)

if __name__ == "__main__":
    # Menjalankan server pada jaringan lokal (0.0.0.0) di port 5000
    app.run(host="0.0.0.0", port=5000, debug=True, threaded=True)