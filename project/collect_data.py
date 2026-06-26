import cv2
import mediapipe as mp
import numpy as np
import os
import time

# ==========================
# PATH
# ==========================
BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

DATASET_PATH = os.path.join(
    BASE_DIR,
    "dataset",
    "gesture"
)

RAW_PATH = os.path.join(
    BASE_DIR,
    "dataset",
    "raw_images"
)

# ==========================
# GESTURE
# ==========================
actions = np.array([
    "sekolah",
    "guru",
    "buku",
    "pensil",
    "tugas"
])

num_sequences = 70
sequence_length = 30

# ==========================
# BUAT FOLDER
# ==========================
for action in actions:

    os.makedirs(
        os.path.join(DATASET_PATH, action),
        exist_ok=True
    )

    os.makedirs(
        os.path.join(RAW_PATH, action),
        exist_ok=True
    )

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
# CAMERA
# ==========================
cap = cv2.VideoCapture(0)

# ==========================
# COLLECT DATA
# ==========================
for action in actions:

    print(f"\nMulai gesture: {action}")

    for sequence in range(num_sequences):

        print(
            f"Sequence {sequence+1}/{num_sequences}"
        )

        sequence_data = []

        # folder gambar mentah
        raw_sequence_folder = os.path.join(
            RAW_PATH,
            action,
            f"sequence_{sequence}"
        )

        os.makedirs(
            raw_sequence_folder,
            exist_ok=True
        )

        print("Persiapkan gesture...")
        time.sleep(2)

        for frame_num in range(
            sequence_length
        ):

            ret, frame = cap.read()

            if not ret:
                break

            # simpan gambar asli
            raw_frame = frame.copy()

            frame = cv2.flip(
                frame,
                1
            )

            rgb = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            result = hands.process(
                rgb
            )

            landmarks = [0] * 126

            if result.multi_hand_landmarks:

                temp_landmarks = []

                for hand_landmarks in result.multi_hand_landmarks:

                    mp_draw.draw_landmarks(
                        frame,
                        hand_landmarks,
                        mp_hands.HAND_CONNECTIONS
                    )

                    for lm in hand_landmarks.landmark:

                        temp_landmarks.extend([
                            lm.x,
                            lm.y,
                            lm.z
                        ])

                temp_landmarks = temp_landmarks[:126]

                for i in range(
                    len(temp_landmarks)
                ):
                    landmarks[i] = (
                        temp_landmarks[i]
                    )

            sequence_data.append(
                landmarks
            )

            # ==========================
            # SIMPAN GAMBAR ASLI
            # ==========================
            cv2.imwrite(
                os.path.join(
                    raw_sequence_folder,
                    f"frame_{frame_num}.jpg"
                ),
                raw_frame
            )

            # ==========================
            # UI
            # ==========================
            cv2.putText(
                frame,
                f"Gesture: {action}",
                (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"Sequence: {sequence+1}/{num_sequences}",
                (10, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"Frame: {frame_num+1}/{sequence_length}",
                (10, 120),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2
            )

            cv2.imshow(
                "Collect Dataset",
                frame
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                cap.release()
                cv2.destroyAllWindows()
                exit()

        # ==========================
        # SIMPAN LANDMARK (.NPY)
        # ==========================
        save_folder = os.path.join(
            DATASET_PATH,
            action
        )

        existing_files = [
            f for f in os.listdir(
                save_folder
            )
            if f.endswith(".npy")
        ]

        next_number = len(
            existing_files
        )

        np.save(
            os.path.join(
                save_folder,
                f"{next_number}.npy"
            ),
            np.array(
                sequence_data,
                dtype=np.float32
            )
        )

        print(
            f"✅ Saved: {action}/{next_number}.npy"
        )

print("\n Semua dataset selesai!")

cap.release()
cv2.destroyAllWindows()