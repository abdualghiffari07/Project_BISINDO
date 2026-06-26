import os
import numpy as np

from sklearn.model_selection import train_test_split

from tensorflow.keras.utils import to_categorical

from tensorflow.keras.models import Sequential

from tensorflow.keras.layers import (
    Dense,
    Dropout
)

# ==========================
# PATH
# ==========================
BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

DATASET_PATH = os.path.join(
    BASE_DIR,
    "dataset_npy"
)

MODEL_PATH = os.path.join(
    BASE_DIR,
    "model"
)

# ==========================
# LABEL
# ==========================
actions = np.array(
    sorted([
        folder
        for folder in os.listdir(DATASET_PATH)
        if os.path.isdir(
            os.path.join(
                DATASET_PATH,
                folder
            )
        )
    ])
)

print("\nLabel Alphabet:")
print(actions)

FEATURES = 63

label_map = {
    label: num
    for num, label in enumerate(actions)
}

X = []
y = []

# ==========================
# LOAD DATA
# ==========================
for action in actions:

    folder_path = os.path.join(
        DATASET_PATH,
        action
    )

    for file_name in os.listdir(folder_path):

        if not file_name.endswith(".npy"):
            continue

        file_path = os.path.join(
            folder_path,
            file_name
        )

        try:

            sample = np.load(
                file_path
            )

            sample = sample.flatten()

            if sample.shape[0] != FEATURES:
                continue

            X.append(sample)

            y.append(
                label_map[action]
            )

        except Exception as e:

            print(
                f"Error {file_name}:",
                e
            )

# ==========================
# CONVERT
# ==========================
X = np.array(
    X,
    dtype=np.float32
)

y = to_categorical(
    y,
    num_classes=len(actions)
)

print("\nDataset:")
print("X =", X.shape)
print("y =", y.shape)

# ==========================
# CEK DATASET
# ==========================
if len(X) == 0:
    print("\nERROR: Dataset kosong!")
    exit()

# ==========================
# SPLIT
# ==========================
X_train, X_test, y_train, y_test = \
train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    shuffle=True
)

# ==========================
# MODEL
# ==========================
model = Sequential([

    Dense(
        256,
        activation="relu",
        input_shape=(63,)
    ),

    Dropout(0.3),

    Dense(
        128,
        activation="relu"
    ),

    Dropout(0.3),

    Dense(
        64,
        activation="relu"
    ),

    Dense(
        len(actions),
        activation="softmax"
    )
])

# ==========================
# COMPILE
# ==========================
model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# ==========================
# TRAIN
# ==========================
history = model.fit(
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
# EVALUASI
# ==========================
loss, acc = model.evaluate(
    X_test,
    y_test,
    verbose=0
)

print(
    f"\nAkurasi Testing: {acc:.4f}"
)

# ==========================
# SAVE MODEL
# ==========================
os.makedirs(
    MODEL_PATH,
    exist_ok=True
)

model.save(
    os.path.join(
        MODEL_PATH,
        "alphabet_model.keras"
    )
)

print(
    "\nAlphabet model berhasil disimpan!"
)