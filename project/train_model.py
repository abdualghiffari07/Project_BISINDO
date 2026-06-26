import os
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout

# ==========================
# AUTO DETECT LABEL
# ==========================
BASE_DIR = os.path.dirname(__file__)
DATASET_PATH = os.path.join(BASE_DIR, "dataset_npy")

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

print("\nLabel ditemukan:")
print(actions)

FEATURES = 63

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

    files = os.listdir(folder_path)

    print(
        f"\n{action} -> "
        f"{len(files)} files"
    )

    valid_count = 0

    for file_name in files:

        if not file_name.endswith(".npy"):
            continue

        file_path = os.path.join(
            folder_path,
            file_name
        )

        try:
            data = np.load(file_path)

            print(
                f"{action} | "
                f"{file_name} | "
                f"{data.shape}"
            )

            # Pastikan shape (63,)
            if data.shape == (FEATURES,):

                sequences.append(data)

                labels.append(
                    label_map[action]
                )

                valid_count += 1

        except Exception as e:

            print(
                f"Error "
                f"{file_name}: {e}"
            )

    print(
        f"Valid sample "
        f"{action}: "
        f"{valid_count}"
    )

# ==========================
# CONVERT DATA
# ==========================
X = np.array(
    sequences,
    dtype=np.float32
)

y = to_categorical(
    labels,
    num_classes=len(actions)
)

print("\n===== DATASET INFO =====")
print(
    "Jumlah sample:",
    len(labels)
)

print(
    "Unique labels:",
    np.unique(labels)
)

print(
    "Shape X:",
    X.shape
)

print(
    "Shape y:",
    y.shape
)

if len(X) == 0:

    print(
        "\nDataset kosong!"
    )

    exit()

# ==========================
# SPLIT DATA
# ==========================
X_train, X_test, y_train, y_test = \
train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ==========================
# MODEL DENSE
# ==========================
model = Sequential()

model.add(
    Dense(
        256,
        activation='relu',
        input_shape=(FEATURES,)
    )
)

model.add(
    Dropout(0.3)
)

model.add(
    Dense(
        128,
        activation='relu'
    )
)

model.add(
    Dropout(0.3)
)

model.add(
    Dense(
        64,
        activation='relu'
    )
)

model.add(
    Dense(
        len(actions),
        activation='softmax'
    )
)

# ==========================
# COMPILE
# ==========================
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# ==========================
# TRAINING
# ==========================
history = model.fit(
    X_train,
    y_train,
    validation_data=(
        X_test,
        y_test
    ),
    epochs=50,
    batch_size=32
)

# ==========================
# TEST
# ==========================
loss, acc = model.evaluate(
    X_test,
    y_test
)

print(
    f"\nAkurasi Test: "
    f"{acc:.2f}"
)

# ==========================
# SAVE MODEL
# ==========================
os.makedirs(
    "model",
    exist_ok=True
)

model.save(
    "model/sign_language_model.keras"
)

print(
    "\nModel berhasil disimpan!"
)