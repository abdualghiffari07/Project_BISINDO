import cv2
import mediapipe as mp
import numpy as np
import pyttsx3
import os
import threading
from collections import deque
from tensorflow.keras.models import load_model

# ==========================
# FIX KERAS COMPATIBILITY ERROR
# ==========================
os.environ["TF_USE_LEGACY_KERAS"] = "1"

# ==========================
# PATH (FIXED FOR DOUBLE FOLDER BUG)
# ==========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Cek apakah direktori saat ini sudah berada di dalam folder 'project'
if os.path.basename(BASE_DIR) == "project":
    MODEL_DIR = os.path.join(BASE_DIR, "model")
else:
    MODEL_DIR = os.path.join(BASE_DIR, "project", "model")

print(f"[INFO] Mencari model di direktori: {MODEL_DIR}")

# ==========================
# LOAD MODEL (FIX: compile=False)
# ==========================
print("Memuat model-model Keras... Mohon tunggu.")
gesture_model = load_model(
    os.path.join(MODEL_DIR, "gesture_model.keras"),
    compile=False
)

alphabet_model = load_model(
    os.path.join(MODEL_DIR, "alphabet_model.keras"),
    compile=False
)

# Load model angka baru yang sudah di-retrain menggunakan MediaPipe (63 fitur)
angka_model = load_model(
    os.path.join(MODEL_DIR, "angka_model.keras"),
    compile=False
)
print("Semua model berhasil dimuat!")

# ==========================
# LABELS
# ==========================
gesture_actions = np.array(["sekolah", "guru", "buku", "pensil", "tugas"])

# Membaca folder alfabet otomatis
dataset_npy_path = os.path.join(BASE_DIR, "dataset_npy")
if os.path.exists(dataset_npy_path):
    alphabet_actions = np.array(
        sorted([
            folder for folder in os.listdir(dataset_npy_path)
            if os.path.isdir(os.path.join(dataset_npy_path, folder))
        ])
    )
else:
    alphabet_actions = np.array(["A", "B", "C", "D", "E"]) 

# Label untuk prediksi angka
angka_actions = np.array(["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"])

print("Gesture Actions Loaded:", gesture_actions)
print("Alphabet Actions Loaded:", alphabet_actions)
print("Angka Actions Loaded   :", angka_actions)

# ==========================
# TEXT TO SPEECH (FIXED THREAD-SAFE)
# ==========================
last_spoken = ""

def speak_worker(text):
    try:
        engine = pyttsx3.init()
        engine.setProperty("rate", 140)
        engine.setProperty("volume", 1.0)
        engine.say(text)
        engine.runAndWait()
    except Exception as e:
        print(f"TTS Error: {e}")

def speak(text):
    threading.Thread(target=speak_worker, args=(text,), daemon=True).start()

# ==========================
# MEDIAPIPE
# ==========================
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)
mp_draw = mp.solutions.drawing_utils

# ==========================
# WEBCAM
# ==========================
cap = cv2.VideoCapture(0)
sequence = deque(maxlen=20)

predicted_text = "Tidak ada tangan"
confidence_text = "0.00"
stable_prediction = ""
stable_count = 0

# ==========================
# MODE DETEKSI (Default dimulai dari Auto)
# ==========================
mode = "auto"

print("\n===== MENU KONTROL KEYBOARD =====")
print("1 = Mode Gesture (Kata)")
print("2 = Mode Alphabet")
print("3 = Mode Angka (Fitur Baru)")
print("4 = Mode Auto (Cerdas Gabungan)")
print("q / ESC = Keluar Program")
print("=================================")

# ==========================
# MAIN LOOP
# ==========================
while True:
    ret, frame = cap.read()
    if not ret:
        print("Gagal mengambil gambar dari webcam.")
        break

    # FIX 1: JALANKAN FLIP DI AWAL SEBELUM SENSOR MEDIAPIPE MEMPROSES
    # Langkah ini menjamin titik-titik landmark langsung presisi menempel di tangan pada monitor
    frame = cv2.flip(frame, 1)

    # Konversi frame yang SUDAH DI-FLIP ke RGB
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    current_prediction = ""
    confidence = 0.0
    hand_count = 0  
    temp_landmarks = []

    # ==========================================
    # DETEKSI TANGAN & PREDIKSI AI (UNIFORM LANDMARK)
    # ==========================================
    if result.multi_hand_landmarks:
        hand_count = len(result.multi_hand_landmarks)

        for hand_landmarks in result.multi_hand_landmarks:
            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )
            for lm in hand_landmarks.landmark:
                temp_landmarks.extend([lm.x, lm.y, lm.z])

        # 1. Siapkan data untuk 2`` tangan (126 fitur) -> Untuk Gesture Kata
        landmarks_126 = [0] * 126
        for i in range(min(len(temp_landmarks), 126)):
            landmarks_126[i] = temp_landmarks[i]

        # 2. Siapkan data untuk 1 tangan (63 fitur) -> Untuk Huruf & Angka
        landmarks_63 = landmarks_126[:63]

        # ─────────────────────────────────────
        # 1. MODE ALPHABET
        # ─────────────────────────────────────
        if mode == "alphabet":
            if hand_count == 1:
                input_data = np.expand_dims(np.array(landmarks_63), axis=0)
                prediction = alphabet_model.predict(input_data, verbose=0)[0]
                confidence = np.max(prediction)
                predicted_class = np.argmax(prediction)

                if predicted_class < len(alphabet_actions):
                    current_prediction = f"Huruf: {alphabet_actions[predicted_class]}"
                confidence_text = f"{confidence:.2f}"

        # ─────────────────────────────────────
        # 2. MODE GESTURE (KATA)
        # ─────────────────────────────────────
        elif mode == "gesture":
            if hand_count == 2:
                sequence.append(landmarks_126)

                if len(sequence) == 20:
                    input_data = np.expand_dims(np.array(sequence), axis=0)
                    prediction = gesture_model.predict(input_data, verbose=0)[0]
                    confidence = np.max(prediction)
                    predicted_class = np.argmax(prediction)
                    
                    if predicted_class < len(gesture_actions):
                        current_prediction = gesture_actions[predicted_class]
                    confidence_text = f"{confidence:.2f}"

        # ─────────────────────────────────────
        # 3. MODE ANGKA (FIXED: UNIFORM LANDMARK 63 FITUR)
        # ─────────────────────────────────────
        elif mode == "angka":
            if hand_count == 1:
                input_data = np.expand_dims(np.array(landmarks_63), axis=0) # Menggunakan 63 fitur landmark
                prediction = angka_model.predict(input_data, verbose=0)[0]
                confidence = np.max(prediction)
                predicted_class = np.argmax(prediction)

                if predicted_class < len(angka_actions):
                    current_prediction = f"Angka: {angka_actions[predicted_class]}"
                confidence_text = f"{confidence:.2f}"

        # ─────────────────────────────────────
        # 4. MODE AUTO (GABUNGAN CERDAS SERAGAM)
        # ─────────────────────────────────────
        elif mode == "auto":
            # Jika 1 tangan aktif -> Jalankan perbandingan model Huruf & Angka secara paralel (Sama-sama 63 fitur)
            if hand_count == 1:
                input_data = np.expand_dims(np.array(landmarks_63), axis=0)
                
                pred_alph = alphabet_model.predict(input_data, verbose=0)[0]
                pred_num  = angka_model.predict(input_data, verbose=0)[0]
                
                conf_alph = np.max(pred_alph)
                conf_num  = np.max(pred_num)

                if conf_alph >= conf_num:
                    idx = np.argmax(pred_alph)
                    current_prediction = f"Huruf: {alphabet_actions[idx]}"
                    confidence = conf_alph
                else:
                    idx = np.argmax(pred_num)
                    current_prediction = f"Angka: {angka_actions[idx]}"
                    confidence = conf_num
                
                confidence_text = f"{confidence:.2f}"

            # Jika 2 tangan aktif -> Otomatis alihkan ke Gesture Kata (126 fitur berkelanjutan)
            elif hand_count == 2:
                sequence.append(landmarks_126)

                if len(sequence) == 20:
                    input_data = np.expand_dims(np.array(sequence), axis=0)
                    prediction = gesture_model.predict(input_data, verbose=0)[0]
                    confidence = np.max(prediction)
                    predicted_class = np.argmax(prediction)
                    
                    if predicted_class < len(gesture_actions):
                        current_prediction = gesture_actions[predicted_class]
                    confidence_text = f"{confidence:.2f}"

        # ==========================
        # STABILIZER & AUDIO TTS
        # ==========================
        if current_prediction != "" and confidence > 0.85:
            if current_prediction == stable_prediction:
                stable_count += 1
            else:
                stable_prediction = current_prediction
                stable_count = 0

            if stable_count >= 2:
                predicted_text = stable_prediction

                if predicted_text != last_spoken:
                    speak(predicted_text)  
                    last_spoken = predicted_text
    else:
        predicted_text = "Tidak ada tangan"
        confidence_text = "0.00"
        sequence.clear()

    # ==========================
    # UI GRAPHICS
    # ==========================
    cv2.rectangle(frame, (0, 0), (640, 110), (0, 0, 0), -1)

    cv2.putText(frame, f"Mode: {mode.upper()} | Hasil: {predicted_text}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (0, 255, 0), 2)

    cv2.putText(frame, f"Confidence: {confidence_text}",
                (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (255, 255, 0), 2)

    cv2.imshow("Sign Language Detection", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("1"):
        mode = "gesture"
        predicted_text = "Mode Gesture"
        sequence.clear()
        print("[SISTEM] Mode Gesture Aktif")

    elif key == ord("2"):
        mode = "alphabet"
        predicted_text = "Mode Alphabet"
        print("[SISTEM] Mode Alphabet Aktif")

    elif key == ord("3"):
        mode = "angka"
        predicted_text = "Mode Angka"
        print("[SISTEM] Mode Angka Aktif")

    elif key == ord("4"):
        mode = "auto"
        predicted_text = "Mode Auto"
        sequence.clear()
        print("[SISTEM] Mode Auto Aktif")

    elif key == ord("q") or key == 27:  
        break

cap.release()
cv2.destroyAllWindows()