import argparse
import json
import os
import random
import shutil
import time
import zipfile

import matplotlib
matplotlib.use("Agg")                     
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras import layers, models

# Step 1: Setup

parser = argparse.ArgumentParser(description="Driver drowsiness detection pipeline")
parser.add_argument("--retrain", action="store_true",
                    help="split the raw dataset and train/fine-tune all models")
RETRAIN = parser.parse_args().retrain

MODELS = "models"                          
OUTPUTS = "outputs"                       
BASE = "dataset_split"                     
SPLIT_ZIP = "dataset_split.zip"           
RAW_ZIP = "archive (2).zip"                
RAW_DIR = "dataset"                      

IMG_SIZE, BATCH, AUTOTUNE = (224, 224), 32, tf.data.AUTOTUNE
eye_classes, mouth_classes = ["Closed", "Open"], ["no_yawn", "yawn"]

os.makedirs(MODELS, exist_ok=True)
os.makedirs(OUTPUTS, exist_ok=True)

print(f"Mode: {'RETRAIN' if RETRAIN else 'EVALUATE ONLY'}")


def save_plot(filename):
    path = os.path.join(OUTPUTS, filename)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  saved plot -> {path}")


# Step 2: Dataset Collection (retrain only)

if RETRAIN and not os.path.exists(os.path.join(RAW_DIR, "train")):
    with zipfile.ZipFile(RAW_ZIP) as z:
        z.extractall(RAW_DIR)

# Step 3: Dataset Organization

if RETRAIN:  
    random.seed(42)
    src = os.path.join(RAW_DIR, "train")
    splits = {"train": 0.70, "val": 0.15, "test": 0.15}

    shutil.rmtree(BASE, ignore_errors=True)
    for cls in os.listdir(src):
        files = os.listdir(os.path.join(src, cls))
        random.shuffle(files)
        n = len(files)
        n_train = int(n * splits["train"])
        n_val = int(n * splits["val"])
        parts = {
            "train": files[:n_train],
            "val": files[n_train:n_train + n_val],
            "test": files[n_train + n_val:],
        }
        for split, items in parts.items():
            os.makedirs(os.path.join(BASE, split, cls), exist_ok=True)
            for f in items:
                shutil.copy(os.path.join(src, cls, f), os.path.join(BASE, split, cls, f))

    shutil.make_archive("dataset_split", "zip", ".", BASE)
elif not os.path.exists(BASE):
    if os.path.exists(SPLIT_ZIP):
        with zipfile.ZipFile(SPLIT_ZIP) as z:
            z.extractall(".")
    else:
        raise SystemExit(f"Could not find '{BASE}/' or '{SPLIT_ZIP}'. "
                         "Place one of them next to main.py, or run with --retrain.")

for split in ["train", "val", "test"]:
    for cls in sorted(os.listdir(f"{BASE}/{split}")):
        print(split, cls, len(os.listdir(f"{BASE}/{split}/{cls}")))

# Step 4: Data Preprocessing

normalize = layers.Rescaling(1. / 255)

augment = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.03),
    layers.RandomZoom(0.1),
    layers.RandomBrightness(0.2),
])


def load_split(split, classes, shuffle):
    return tf.keras.utils.image_dataset_from_directory(
        f"{BASE}/{split}", class_names=classes, image_size=IMG_SIZE,
        batch_size=BATCH, shuffle=shuffle, seed=42)


def prepare(ds, training=False):
    if training:   # augment first (expects 0-255 pixels), then normalize
        ds = ds.map(lambda x, y: (normalize(augment(x, training=True)), y),
                    num_parallel_calls=AUTOTUNE)
    else:          # validation / test: normalize only
        ds = ds.map(lambda x, y: (normalize(x), y), num_parallel_calls=AUTOTUNE)
    return ds.prefetch(AUTOTUNE)


eye_test = prepare(load_split("test", eye_classes, False))
mouth_test = prepare(load_split("test", mouth_classes, False))

# Step 5: Model Development

def build_custom_cnn(name):
    return models.Sequential([
        layers.Input((224, 224, 3)),
        layers.Conv2D(32, 3, activation="relu"), layers.MaxPooling2D(),
        layers.Conv2D(64, 3, activation="relu"), layers.MaxPooling2D(),
        layers.Conv2D(128, 3, activation="relu"), layers.MaxPooling2D(),
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(1, activation="sigmoid"),
    ], name=name)


def build_transfer(base_fn, name):
    base = base_fn(input_shape=(224, 224, 3), include_top=False, weights="imagenet")
    base.trainable = False                        
    inputs = layers.Input((224, 224, 3))
    x = base(inputs, training=False)              
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)
    return models.Model(inputs, outputs, name=name)


# Step 6: Model Training

results, histories = [], {}


def train_model(model, train_ds, val_ds, task, label, lr=1e-3, epochs=15):
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
                  loss="binary_crossentropy", metrics=["accuracy"])
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2),
    ]
    start = time.time()
    hist = model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=callbacks)
    seconds = time.time() - start

    best = int(np.argmin(hist.history["val_loss"]))
    train_acc = hist.history["accuracy"][best]
    val_acc = hist.history["val_accuracy"][best]
    results.append({"Task": task, "Model": label,
                    "Train acc": round(train_acc, 4), "Val acc": round(val_acc, 4),
                    "Train-Val gap": round(train_acc - val_acc, 4),
                    "Epochs run": len(hist.history["loss"]), "Time (s)": round(seconds)})
    histories[(task, label)] = hist.history
    return hist


def fine_tune(model, train_ds, val_ds, task, label, n_layers=30, lr=1e-5, epochs=12):
    base = model.layers[1]
    base.trainable = True
    for layer in base.layers[:-n_layers]:
        layer.trainable = False
    for layer in base.layers[-n_layers:]:
        layer.trainable = not isinstance(layer, tf.keras.layers.BatchNormalization)
    return train_model(model, train_ds, val_ds, task, label, lr=lr, epochs=epochs)


if RETRAIN:
    eye_train = prepare(load_split("train", eye_classes, True), training=True)
    eye_val = prepare(load_split("val", eye_classes, False))
    mouth_train = prepare(load_split("train", mouth_classes, True), training=True)
    mouth_val = prepare(load_split("val", mouth_classes, False))

    # build the 6 models and print their parameter counts
    A = tf.keras.applications
    eye_models = {
        "Custom CNN":  build_custom_cnn("eye_cnn"),
        "MobileNetV2": build_transfer(A.MobileNetV2, "eye_mobilenetv2"),
        "ResNet50V2":  build_transfer(A.ResNet50V2,  "eye_resnet50v2"),
    }
    mouth_models = {
        "Custom CNN":  build_custom_cnn("mouth_cnn"),
        "MobileNetV2": build_transfer(A.MobileNetV2, "mouth_mobilenetv2"),
        "ResNet50V2":  build_transfer(A.ResNet50V2,  "mouth_resnet50v2"),
    }
    for task, group in [("Eye", eye_models), ("Mouth", mouth_models)]:
        for name, m in group.items():
            trainable = sum(tf.size(w).numpy() for w in m.trainable_weights)
            print(f"{task:5} {name:12} total={m.count_params():>10,}  trainable={trainable:>10,}")

    # Stage 1: train the 6 models, then save the frozen versions
    for task, group, tr, va in [("Eye", eye_models, eye_train, eye_val),
                                ("Mouth", mouth_models, mouth_train, mouth_val)]:
        train_model(group["Custom CNN"],  tr, va, task, "Custom CNN", lr=1e-3)
        train_model(group["MobileNetV2"], tr, va, task, "MobileNetV2 (frozen)", lr=1e-4)
        train_model(group["ResNet50V2"],  tr, va, task, "ResNet50V2 (frozen)",  lr=1e-4)

    for task, group in [("eye", eye_models), ("mouth", mouth_models)]:
        for name, m in group.items():
            m.save(f"{MODELS}/{task}_{name.lower().replace(' ', '_')}_frozen.keras")

    # Stage 2: fine-tune, then save the models, results table and histories
    fine_tune(mouth_models["MobileNetV2"], mouth_train, mouth_val, "Mouth", "MobileNetV2 (fine-tuned)", n_layers=50)
    fine_tune(mouth_models["ResNet50V2"],  mouth_train, mouth_val, "Mouth", "ResNet50V2 (fine-tuned)",  n_layers=50)
    fine_tune(eye_models["MobileNetV2"],   eye_train,   eye_val,   "Eye",   "MobileNetV2 (fine-tuned)")
    fine_tune(eye_models["ResNet50V2"],    eye_train,   eye_val,   "Eye",   "ResNet50V2 (fine-tuned)")

    for task, group in [("eye", eye_models), ("mouth", mouth_models)]:
        for name in ["MobileNetV2", "ResNet50V2"]:
            group[name].save(f"{MODELS}/{task}_{name.lower()}_finetuned.keras")

    pd.DataFrame(results).to_csv(f"{MODELS}/results.csv", index=False)
    hist_out = {f"{t}|{l}": {k: [float(v) for v in vals] for k, vals in h.items()}
                for (t, l), h in histories.items()}
    with open(f"{MODELS}/histories.json", "w") as f:
        json.dump(hist_out, f)

# Training results
results_path = f"{MODELS}/results.csv"
if os.path.exists(results_path):
    print("\nTraining results:")
    print(pd.read_csv(results_path).to_string(index=False))
else:
    print("\nNo results.csv found - run with --retrain to generate training results.")

# Step 7: Model Evaluation
data = {"Eye": (eye_test, eye_classes), "Mouth": (mouth_test, mouth_classes)}
danger = {"Eye": "Closed", "Mouth": "yawn"}
test_results = []


def evaluate(path, task, label):
    model = tf.keras.models.load_model(path, compile=False)
    test_ds, class_names = data[task]
    y_true = np.concatenate([y.numpy() for _, y in test_ds])
    y_pred = (model.predict(test_ds, verbose=0).ravel() > 0.5).astype(int)

    rep = classification_report(y_true, y_pred, target_names=class_names, output_dict=True)
    print(f"\n{task} | {label} | test accuracy = {rep['accuracy']:.4f}")
    print(classification_report(y_true, y_pred, target_names=class_names, digits=3))

    sns.heatmap(confusion_matrix(y_true, y_pred), annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names)
    plt.title(f"{task}: {label}"); plt.xlabel("Predicted"); plt.ylabel("Actual")
    save_plot(f"cm_{task.lower()}_{label.lower().replace(' ', '_').replace('(', '').replace(')', '').replace('-', '')}.png")

    test_results.append({"Task": task, "Model": label,
                         "Test acc": round(rep["accuracy"], 4),
                         "Precision (drowsy class)": round(rep[danger[task]]["precision"], 4),
                         "Recall (drowsy class)": round(rep[danger[task]]["recall"], 4)})


files = [("custom_cnn_frozen",     "Custom CNN"),
         ("mobilenetv2_frozen",    "MobileNetV2 (frozen)"),
         ("mobilenetv2_finetuned", "MobileNetV2 (fine-tuned)"),
         ("resnet50v2_frozen",     "ResNet50V2 (frozen)"),
         ("resnet50v2_finetuned",  "ResNet50V2 (fine-tuned)")]

for task in ["Eye", "Mouth"]:
    for fname, label in files:
        path = f"{MODELS}/{task.lower()}_{fname}.keras"
        if os.path.exists(path):
            evaluate(path, task, label)
        else:
            print(f"Skipping {task} | {label}: {path} not found")

if test_results:
    test_df = pd.DataFrame(test_results)
    test_df.to_csv(f"{MODELS}/test_results.csv", index=False)
    print("\nTest results summary:")
    print(test_df.to_string(index=False))

# Step 8: Decision Fusion Logic

eye_final = tf.keras.models.load_model(f"{MODELS}/eye_mobilenetv2_finetuned.keras", compile=False)
mouth_final = tf.keras.models.load_model(f"{MODELS}/mouth_resnet50v2_finetuned.keras", compile=False)

four = ["Closed", "Open", "no_yawn", "yawn"]
test4 = tf.keras.utils.image_dataset_from_directory(
    f"{BASE}/test", class_names=four, image_size=IMG_SIZE, batch_size=BATCH, shuffle=False)
test4 = test4.map(lambda x, y: (normalize(x), y)).prefetch(AUTOTUNE)

LEVELS = ["Alert", "Mild Fatigue", "Severe Fatigue"]

y4 = np.concatenate([y.numpy() for _, y in test4])
p_open = eye_final.predict(test4, verbose=0).ravel()
p_yawn = mouth_final.predict(test4, verbose=0).ravel()

is_eye_img = np.isin(y4, [0, 1])
pred_level = np.where(is_eye_img,
                      np.where(p_open < 0.5, 2, 0),
                      np.where(p_yawn >= 0.5, 1, 0))

true_level = np.array([{0: 2, 1: 0, 2: 0, 3: 1}[int(k)] for k in y4])

fusion_df = pd.DataFrame({"true_class": [four[k] for k in y4],
                          "p_open": p_open.round(4), "p_yawn": p_yawn.round(4),
                          "true_level": true_level, "pred_level": pred_level})
fusion_df.to_csv(f"{MODELS}/fusion_predictions.csv", index=False)
print("\nFusion predictions (first rows):")
print(fusion_df.head().to_string(index=False))

print("\n" + classification_report(true_level, pred_level, target_names=LEVELS, digits=3))

sns.heatmap(confusion_matrix(true_level, pred_level), annot=True, fmt="d",
            cmap="Blues", xticklabels=LEVELS, yticklabels=LEVELS)
plt.title("3-level fatigue classification (test set)")
plt.xlabel("Predicted"); plt.ylabel("Actual")
save_plot("cm_fusion_3level.png")

fusion_df["correct"] = fusion_df.true_level == fusion_df.pred_level
print(fusion_df.groupby("true_class")["correct"].mean().round(4))

# Step 9: Fatigue Progression Curve

alert = fusion_df[fusion_df.pred_level == 0].sample(10, random_state=1)
mild = fusion_df[fusion_df.pred_level == 1].sample(10, random_state=1)
severe = fusion_df[fusion_df.pred_level == 2].sample(10, random_state=1)
session = pd.concat([alert, mild, severe]).reset_index(drop=True)
levels = session.pred_level.values

plt.plot(range(1, 31), levels, color="lightgreen", label="Raw stage")
plt.yticks([0, 1, 2], LEVELS)
plt.xlabel("Frame number"); plt.ylabel("Fatigue stage")
plt.title("Fatigue progression curve"); plt.legend()
save_plot("fatigue_progression_curve.png")

interval_avg = levels.reshape(6, 5).mean(axis=1)      # 5 frames per interval
print("\nInterval averages (5 frames each):", interval_avg)