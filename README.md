<div align="center">

![Smart Waste Sorter & Classifier Banner](assets/banner.jpg)

# Smart Waste Sorter & Classifier

**Real-time 10-class computer vision waste classifier mapped to 4 eco-disposal categories with temporal lock-on stabilization and live voice alerts.**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow%20%2F%20Keras-Xception-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-Real--Time%20CV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)](https://opencv.org/)
[![4-Category Accuracy](https://img.shields.io/badge/Disposal%20Accuracy-97.38%25-10B981?style=for-the-badge)](#-verified-model-benchmarks)
[![10-Class Accuracy](https://img.shields.io/badge/10--Class%20Accuracy-92.95%25-0EA5E9?style=for-the-badge)](#-verified-model-benchmarks)

</div>

---

## Highlights

- **High-Accuracy Transfer Learning:** Built on **Xception** (ImageNet backbone + `GlobalAveragePooling2D` + `Dense(256, ReLU)` + `Dropout(0.3)`) trained with **5-Fold Cross-Validation** (`224×224`, `10` epochs/fold, random flip/rotation/zoom augmentation) across **12,259 images** (*Kaggle Garbage Classification V2*).
- **10 Fine-Grained Classes → 4 Actionable Bins:** Automatically classifies everyday items into `Recyclable`, `Dry`, `Wet`, or `Biohazardous` disposal streams.
- **Flicker-Free Live Webcam Pipeline:** Implements a **4.0-second temporal lock-on buffer** in OpenCV to eliminate frame-to-frame prediction jitter before triggering a decision.
- **Hands-Free Voice Feedback:** Runs non-blocking, multi-threaded text-to-speech announcements (`pyttsx3`) so users hear the right disposal bin immediately.

---

## Verified Model Benchmarks

Evaluated directly on `best_kfold_model.h5` across all **12,259 images** and all **5 K-Fold splits**:

<div align="center">

![Model Performance Benchmarks](assets/benchmarks.png)

</div>

| Metric | Score | Scope |
| :--- | :---: | :--- |
| **4-Category Disposal Accuracy** | **97.38%** *(97.39% Weighted F1)* | `Recyclable`, `Dry`, `Wet`, `Biohazardous` (`N = 12,259`) |
| **10-Class Overall Accuracy** | **92.95%** *(92.95% Weighted F1)* | All 10 garbage classes (`N = 12,259`) |
| **10-Class Macro F1-Score** | **92.64%** | Unweighted across all 10 classes |
| **Held-Out Fold Accuracy (Fold 4)** | **90.58%** *(90.58% Weighted F1)* | Unseen validation split (`n = 2,452`) |

<details>
<summary><b>View Full Per-Class Precision, Recall & F1-Score Table (10 Classes)</b></summary>

| Class | Disposal Bin | Precision | Recall | F1-Score | Support |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Clothes** | Dry | 0.9883 | 0.9836 | **0.9860** | 1,892 |
| **Shoes** | Dry | 0.9862 | 0.9834 | **0.9848** | 1,449 |
| **Biological** | Wet | 0.9494 | 0.9928 | **0.9706** | 699 |
| **Battery** | Biohazardous | 0.9474 | 0.9775 | **0.9622** | 756 |
| **Cardboard** | Dry | 0.9148 | 0.9213 | **0.9181** | 1,411 |
| **Glass** | Recyclable | 0.9373 | 0.8779 | **0.9066** | 1,736 |
| **Paper** | Dry | 0.9154 | 0.8907 | **0.9029** | 1,336 |
| **Plastic** | Recyclable | 0.8478 | 0.9173 | **0.8812** | 1,597 |
| **Metal** | Recyclable | 0.8674 | 0.8935 | **0.8803** | 930 |
| **Trash** | Dry | 0.9457 | 0.8079 | **0.8714** | 453 |

</details>

---

## System Architecture

```mermaid
flowchart LR
    A["Live Webcam / IP Stream (OpenCV)"] --> B["Resize 224x224 & Normalize [-1, 1]"]
    B --> C["Xception 5-Fold Model (best_kfold_model.h5)"]
    C --> D["10-Class Softmax Prediction"]
    D --> E["4.0s Temporal Lock-On Filter"]
    E --> F["Disposal Category Mapper"]
    F --> G["Recyclable / Dry / Wet / Biohazardous"]
    G --> H["HUD Overlay + Threaded pyttsx3 Voice Alert"]
```

### Disposal Category Mapping

| Disposal Category | Mapped Garbage Classes |
| :--- | :--- |
| **Recyclable** | `Glass`, `Metal`, `Plastic` |
| **Dry** | `Cardboard`, `Clothes`, `Paper`, `Shoes`, `Trash` |
| **Wet** | `Biological` |
| **Biohazardous** | `Battery` |

---

## Quick Start

### 1. Clone & Install Dependencies

```bash
git clone https://github.com/Suswagattom/Smart-Waste-Sorter-Classifier.git
cd Smart-Waste-Sorter-Classifier
pip install -r requirements.txt
```

### 2. Run Real-Time Webcam Classification

Update `model` path (`best_kfold_model.h5`) and `video_url` (`0` for default webcam or an IP camera URL) in `live_detection.py`, then run:

```bash
python live_detection.py
```

### 3. Re-Train with 5-Fold Cross-Validation *(Optional)*

```bash
# Organize raw dataset folders (update paths in prepare_data.py)
python prepare_data.py

# Train Xception with 5-Fold CV (update data_dir in kfold_training.py)
python kfold_training.py
```

---

## Repository Structure

```text
Smart-Waste-Sorter-Classifier/
├── assets/                   # Visual banner & benchmark plots
├── Dataset/                  # 12,259 categorized images across 10 classes
├── best_kfold_model.h5       # Pre-trained best fold Xception model (Git LFS)
├── prepare_data.py           # Dataset directory organizer
├── kfold_training.py         # 5-Fold CV Xception training pipeline
├── live_detection.py         # OpenCV live feed + 4.0s lock-on + pyttsx3 TTS
└── requirements.txt          # Python dependencies
```

---

## Acknowledgements

- Dataset sourced from [Kaggle: Garbage Classification V2](https://www.kaggle.com/) (courtesy of `sumn2u`).
- If you find this project useful, consider leaving a **Star**!
