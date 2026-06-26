import os
import cv2
import numpy as np
import mediapipe as mp

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

INPUT_PATH = os.path.join(
    BASE_DIR,
    "dataset",
    "alphabet"
)

OUTPUT_PATH = os.path.join(
    BASE_DIR,
    "dataset_npy"
)

os.makedirs(OUTPUT_PATH, exist_ok=True)

mp_hands = mp.solutions.hands

hands = mp_hands.Hands(
    static_image_mode=True,
    max_num_hands=1,
    min_detection_confidence=0.5
)

for label in sorted(os.listdir(INPUT_PATH)):

    label_path = os.path.join(
        INPUT_PATH,
        label
    )

    if not os.path.isdir(label_path):
        continue

    save_folder = os.path.join(
        OUTPUT_PATH,
        label
    )

    os.makedirs(save_folder, exist_ok=True)

    count = 0

    print(f"\nMemproses huruf {label}")

    for file_name in os.listdir(label_path):

        if not file_name.lower().endswith(
            (".jpg", ".jpeg", ".png")
        ):
            continue

        image_path = os.path.join(
            label_path,
            file_name
        )

        image = cv2.imread(image_path)

        if image is None:
            continue

        rgb = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        result = hands.process(rgb)

        if result.multi_hand_landmarks:

            landmarks = []

            hand = result.multi_hand_landmarks[0]

            for lm in hand.landmark:
                landmarks.extend([
                    lm.x,
                    lm.y,
                    lm.z
                ])

            landmarks = np.array(
                landmarks,
                dtype=np.float32
            )

            np.save(
                os.path.join(
                    save_folder,
                    f"{count}.npy"
                ),
                landmarks
            )

            count += 1

    print(
        f"Berhasil {count} file"
    )

hands.close()

print("\nKonversi Alphabet selesai.")