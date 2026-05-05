# Violence Recognition Under Video Discontinuities

A deep learning system that detects violence in video footage using a **MobileNetV2 CNN + LSTM** architecture, designed to remain robust even when video streams contain discontinuities such as frame drops, scene cuts, and timestamp gaps.

---

## 📌 Project Overview

Real-world surveillance videos are rarely clean — they contain abrupt scene changes, missing frames, and recording gaps. This project addresses the challenge of accurate violence recognition under such **video discontinuities** using a hybrid deep learning pipeline that combines:

- **MobileNetV2** (pre-trained CNN) for per-frame spatial feature extraction
- **LSTM layers** for temporal pattern learning across video sequences
- **Discontinuity-aware buffering** to handle scene cuts and timestamp gaps
- **Majority voting** for robust, flicker-free predictions

---

## 🗂️ Dataset

This project uses the **Real Life Violence Situations Dataset** available on Kaggle:

🔗 [https://www.kaggle.com/datasets/mohamedmustafa/real-life-violence-situations-dataset](https://www.kaggle.com/datasets/mohamedmustafa/real-life-violence-situations-dataset)

The dataset contains two classes of video clips:

| Class | Description |
|---|---|
| `Violence` | Real-life fights and physical altercations |
| `NonViolence` | Normal everyday activities |

### Dataset Folder Structure

After downloading, organize the dataset as follows:

```
dataset/
├── Violence/
│   ├── V_1.mp4
│   ├── V_2.mp4
│   └── ...
└── NonViolence/
    ├── NV_1.mp4
    ├── NV_2.mp4
    └── ...
```

> Update the `VideoDataDir` variable in the notebook to point to your local dataset path.

---

## 🧠 Model Architecture

```
Input Video Sequence (16 frames × 128×128×3)
            ↓
TimeDistributed(MobileNetV2)    ← Spatial feature extraction per frame
            ↓
LSTM(256) → Dropout(0.3)        ← Temporal learning
            ↓
LSTM(128) → Dropout(0.3)
            ↓
Dense(64, ReLU)
            ↓
Dense(1, Sigmoid)               ← Violence probability (0 to 1)
```

| Hyperparameter | Value |
|---|---|
| Input image size | 128 × 128 |
| Sequence length | 16 frames |
| Batch size | 4 |
| Optimizer | Adam |
| Loss function | Binary Crossentropy |
| Max epochs | 30 |
| Early stopping patience | 5 |

---

## 🎯 Handling Video Discontinuities

A key contribution of this project is its ability to detect and handle video discontinuities that would otherwise corrupt the LSTM's temporal context:

| Discontinuity Type | Detection Method | Response |
|---|---|---|
| Scene cuts | Histogram correlation drop between frames | Reset frame buffer |
| Timestamp gaps | `CAP_PROP_POS_MSEC` gap > 1 second | Reset frame buffer |
| Flickering predictions | Majority voting over last 5 predictions | Smooth final label |

---

## 🛠️ Installation

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/violence-recognition-video-discontinuities.git
cd violence-recognition-video-discontinuities
```

### 2. Install dependencies

```bash
pip install tensorflow opencv-python numpy matplotlib scikit-learn seaborn tqdm
```

### 3. Download the dataset

Download from the Kaggle link above and place it in a `dataset/` folder as shown in the structure above.

### 4. Update the dataset path in the notebook

```python
VideoDataDir = r"path/to/your/dataset"
```

---

## 🚀 How to Run

Open the notebook and run the cells in order:

```bash
jupyter notebook VIOLENCE_DTETECTION_FINAL_PROJECT__1_.ipynb
```

| Step | Cell | Description |
|---|---|---|
| 1 | Import libraries | Load TensorFlow, OpenCV, NumPy, etc. |
| 2 | Configure settings | Set image size, sequence length, dataset path |
| 3 | Build model | Construct CNN+LSTM architecture |
| 4 | Load videos | Extract and preprocess frame sequences |
| 5 | Train/test split | 80/20 stratified split |
| 6 | Train model | Fit with early stopping and LR reduction |
| 7 | Evaluate | Confusion matrix and classification report |
| 8 | Webcam / video test | Real-time inference with discontinuity handling |

---

## 📷 Real-Time Detection

The system supports both webcam and pre-recorded video inference with the following controls:

| Key | Action |
|---|---|
| `Q` | Quit |
| `S` | Save screenshot |
| `P` | Pause / Resume |

The overlay turns **🔴 Red** for violence and **🟢 Green** for safe, with a confidence percentage displayed on screen.

---

## 📊 Output Files

| File | Description |
|---|---|
| `best_cnn_lstm.h5` | Best model weights saved during training |
| `violence_cnn_lstm_model.keras` | Full saved model |
| `training_results.png` | Accuracy and loss curves |
| `confusion_matrix.png` | Confusion matrix heatmap |
| `run_video.py` | Standalone video inference script |

---

## 📁 Project Structure

```
violence-recognition-video-discontinuities/
├── VIOLENCE_DTETECTION_FINAL_PROJECT__1_.ipynb   # Main notebook
├── best_cnn_lstm.h5                               # Best model weights
├── violence_cnn_lstm_model.keras                  # Full saved model
├── run_video.py                                   # Standalone video tester
├── training_results.png                           # Training plots
├── confusion_matrix.png                           # Evaluation heatmap
├── dataset/                                       # Download separately from Kaggle
│   ├── Violence/
│   └── NonViolence/
└── README.md
```

---

## 🔧 Tech Stack

- Python 3.x
- TensorFlow / Keras
- OpenCV
- MobileNetV2 (Transfer Learning — ImageNet weights)
- scikit-learn
- Matplotlib & Seaborn
- NumPy

---

## 👤 Author

Made with ❤️ as a Final Year Project  
If you found this helpful, please ⭐ star the repository!
