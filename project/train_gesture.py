import os
import numpy as np

from sklearn.model_selection import train_test_split

from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    LSTM,
    Dense,
    Dropout
)

# ==========================
# PATH
# ==========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATASET_PATH = os.path.join(
    BASE_DIR,
    "dataset",
    "gesture"
)

MODEL_PATH = os.path.join(
    BASE_DIR,
    "model"
)

# ==========================
# LABEL
# ==========================
actions = np.array([
    "sekolah",
    "guru",
    "buku",
    "pensil",
    "tugas"
])

SEQUENCE_LENGTH = 20
FEATURES = 126

label_map = {
    label: num
    for num, label in enumerate(actions)
}

sequences = []
labels = []

# ==========================
# LOAD DATASET
# ==========================
for action in actions:

    folder_path = os.path.join(
        DATASET_PATH,
        action
    )

    if not os.path.exists(folder_path):
        continue

    for file_name in os.listdir(folder_path):

        if not file_name.endswith(".npy"):
            continue

        file_path = os.path.join(
            folder_path,
            file_name
        )

        try:

            sequence = np.load(file_path)

            if sequence.shape[0] < SEQUENCE_LENGTH:

                pad_size = (
                    SEQUENCE_LENGTH -
                    sequence.shape[0]
                )

                padding = np.zeros(
                    (pad_size, FEATURES)
                )

                sequence = np.vstack([
                    sequence,
                    padding
                ])

            elif sequence.shape[0] > SEQUENCE_LENGTH:

                sequence = sequence[
                    :SEQUENCE_LENGTH
                ]

            if sequence.shape == (
                SEQUENCE_LENGTH,
                FEATURES
            ):

                sequences.append(sequence)

                labels.append(
                    label_map[action]
                )

        except Exception as e:

            print(
                f"Error {file_name}: {e}"
            )

# ==========================
# CONVERT
# ==========================
X = np.array(
    sequences,
    dtype=np.float32
)

y = to_categorical(
    labels,
    num_classes=len(actions)
)

print("X :", X.shape)
print("y :", y.shape)

# ==========================
# SPLIT
# ==========================
X_train, X_test, y_train, y_test = \
train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ==========================
# MODEL
# ==========================
model = Sequential()

model.add(
    LSTM(
        64,
        return_sequences=True,
        input_shape=(
            SEQUENCE_LENGTH,
            FEATURES
        )
    )
)

model.add(
    Dropout(0.2)
)

model.add(
    LSTM(
        128,
        return_sequences=True
    )
)

model.add(
    Dropout(0.2)
)

model.add(
    LSTM(64)
)

model.add(
    Dense(
        64,
        activation="relu"
    )
)

model.add(
    Dense(
        32,
        activation="relu"
    )
)

model.add(
    Dense(
        len(actions),
        activation="softmax"
    )
)

# ==========================
# COMPILE
# ==========================
model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=[
        "categorical_accuracy"
    ]
)

model.summary()

# ==========================
# TRAINING
# ==========================
model.fit(
    X_train,
    y_train,
    validation_data=(
        X_test,
        y_test
    ),
    epochs=50,
    batch_size=16
)

# ==========================
# SAVE
# ==========================
os.makedirs(
    MODEL_PATH,
    exist_ok=True
)

model.save(
    os.path.join(
        MODEL_PATH,
        "gesture_model.keras"
    )
)

print(
    "\nGesture model berhasil disimpan!"
)