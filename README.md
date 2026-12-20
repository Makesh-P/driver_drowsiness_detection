# Driver Drowsiness Detection

An end-to-end deep learning project that detects driver fatigue from eye and mouth images using CNN models, fuses the two predictions into a three-level fatigue stage (Alert, Mild Fatigue, Severe Fatigue), and presents the result in a Streamlit web app.

## Overview

Drowsy driving is a major cause of road accidents. This project looks for two visual warning signs: closed eyes and yawning. Two separate image classifiers are trained, one for the eyes and one for the mouth. Three approaches are compared for each task (a custom CNN, MobileNetV2 and ResNet50V2), the best model is chosen, and the two final models are combined with a simple decision rule. A simulated driving session then shows how fatigue progresses over time.

## App Preview

![Driver Drowsiness Detection App](img/app_preview.png)

## Features

- Prepare and split the dataset into train, validation and test sets (70/15/15)
- Preprocess images with resizing, normalisation and data augmentation
- Build and compare a custom CNN, MobileNetV2 and ResNet50V2 for both the eye and mouth tasks
- Use transfer learning with a frozen base, then fine-tune the top layers
- Evaluate every model with accuracy, precision, recall and confusion matrices
- Fuse the eye and mouth predictions into a 3-level fatigue stage
- Plot a fatigue progression curve over a simulated driving session
- Run the final models in an interactive Streamlit app

## Tech Stack

| Area | Tools |
|---|---|
| Programming | Python |
| Deep learning | TensorFlow, Keras (Custom CNN, MobileNetV2, ResNet50V2) |
| Data analysis | NumPy, Pandas, Matplotlib, Seaborn |
| Evaluation | Scikit-learn (classification report, confusion matrix) |
| Web app | Streamlit, Pillow |

## Project Structure

```text
Driver-Drowsiness-Detection/
├── app.py
├── driver_drowsiness_detection.py
├── driver_drowsiness_detection.ipynb
├── models/
│   ├── eye_mobilenetv2_finetuned.keras
│   ├── mouth_resnet50v2_finetuned.keras
│   ├── results.csv
│   └── histories.json
├── img/
│   ├── alert.png
│   ├── mild_fatigue.png
│   └── severe_fatigue.png
├── requirements.txt
└── README.md
```

The dataset is not included in the repository because of its size (see [Dataset](#dataset)).

## Getting Started

### Prerequisites

- Python 3.10+
- Git (and Git LFS if a model file is larger than 100 MB)

### Installation

```bash
git clone https://github.com/<your-username>/Driver-Drowsiness-Detection.git
cd Driver-Drowsiness-Detection
python -m pip install -r requirements.txt
```

### Run the web app

```bash
streamlit run app.py
```

Upload one eye image and one mouth image, then click **Analyze Fatigue**.

### Run the full pipeline

The script has two modes:

| Command | What it does |
|---|---|
| `python driver_drowsiness_detection.py` | Loads the saved models, then runs evaluation, decision fusion and the fatigue progression curve |
| `python driver_drowsiness_detection.py --retrain` | Also splits the raw dataset, trains and fine-tunes all six models and saves them |

Evaluate-only mode needs a `dataset_split/` folder (or `dataset_split.zip`) next to the script, because evaluation and fusion use the test split. Retraining also needs the original dataset zip. Plots are saved to an `outputs/` folder.

> Only the two final models are stored in this repository. In evaluate-only mode the script skips the other models and prints "Skipping ... not found", which is expected.

## Workflow

```mermaid
flowchart LR
   A[Raw Image Dataset] --> B[Split 70/15/15<br/>and Preprocessing]
   B --> C[Train 3 Models<br/>per Task]
   C --> D[Fine-tune and<br/>Evaluate]
   D --> E[Final Models<br/>Eye + Mouth]
   E --> F[Decision Fusion<br/>3 Fatigue Levels]
   F --> G[Fatigue Progression<br/>Curve]
   F --> H[Streamlit App]
```

## Dataset

| Dataset Details | Details |
| --- | --- |
| **Task 1: Eye state** | Closed, Open |
| **Task 2: Mouth state** | no_yawn, yawn |
| **Image size** | 224 x 224 x 3 |
| **Split** | 70% train, 15% validation, 15% test (random split, seed 42) |
| **Batch size** | 32 |

Add the dataset name, source link and image counts here.

## Preprocessing

- Images are resized to 224 x 224 and pixel values are scaled to the 0 to 1 range.
- The training set uses augmentation: horizontal flip, small rotation (0.03), zoom (0.1) and brightness change (0.2).
- Validation and test images are only normalised.

## Modelling

Each task (eye and mouth) uses three models, all with a single sigmoid output for binary classification:

| Model | Method |
|---|---|
| Custom CNN | Three Conv + MaxPooling blocks, a dense layer and dropout, trained from scratch |
| MobileNetV2 | Frozen ImageNet base with a custom head, then fine-tuned |
| ResNet50V2 | Frozen ImageNet base with a custom head, then fine-tuned |

Training uses the Adam optimiser with binary cross-entropy, early stopping on validation loss and learning rate reduction on plateau. For fine-tuning, the last 30 base layers (50 for the mouth models) are unfrozen with a learning rate of 1e-5, and BatchNorm layers stay frozen.

### Final models

| Task | Final model | Test accuracy | Drowsy-class recall |
|---|---|---|---|
| Eye | MobileNetV2 (fine-tuned) | 100% | 1.000 |
| Mouth | ResNet50V2 (fine-tuned) | 99.1% | 1.000 |

The full comparison of all models is in `models/results.csv` and in the notebook.

## Decision Fusion

The two final models are combined into a three-level fatigue stage. Closed eyes take priority over yawning.

| Level | Stage | Derived from |
|---|---|---|
| 0 | Alert | Eye = Open and Mouth = No Yawn |
| 1 | Mild Fatigue | Mouth = Yawn |
| 2 | Severe Fatigue | Eye = Closed |

## Fatigue Progression Curve

To see how fatigue changes over a drive, a 30-frame session is built from the fused test predictions (10 Alert, 10 Mild Fatigue, 10 Severe Fatigue frames, in that order) and plotted as stage against frame number. The frames are grouped into six intervals of five frames each.

| Frames | Interval | Stage |
|---|---|---|
| 1 to 10 | 1 to 2 | Alert |
| 11 to 20 | 3 to 4 | Mild Fatigue (transition at frame 11) |
| 21 to 30 | 5 to 6 | Severe Fatigue (transition at frame 21) |

The dataset images are independent photos, not a real video, so the order of the frames is chosen for the simulation. The curve shows that the pipeline detects the change in stages correctly, not real driver behaviour.

## Key Findings

- The fine-tuned MobileNetV2 reaches 100% test accuracy on the eye task, and the fine-tuned ResNet50V2 reaches 99.1% on the mouth task.
- Both final models have a recall of 1.000 on the drowsy class, so no closed-eye or yawn image in the test set was missed.
- Transfer learning is used for both final models, and the fine-tuned versions are chosen over the frozen and custom CNN versions.
- The fused three-level classification is evaluated on the test set with a classification report and confusion matrix.

## Limitations

- The model works on single images, not live video, and needs separate eye and mouth images.
- The near-perfect test scores come from a random split of one dataset, so performance on real webcam footage, different lighting or glasses may be lower.
- The fatigue progression curve is simulated, as explained above.

## Future Improvements

- Process live webcam video with face and eye detection
- Use a time window (for example, eye-closure duration or PERCLOS) instead of single frames
- Add an audio or visual alert when Severe Fatigue is detected
- Test on more varied datasets, including night-time and glasses

## Author

**Makesh P**

[LinkedIn](https://www.linkedin.com/in/<your-profile>) | [GitHub](https://github.com/<your-username>)
