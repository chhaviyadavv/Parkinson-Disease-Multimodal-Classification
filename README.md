# Parkinson's Disease Multimodal Analysis

**Team Members:**
* Chhavi Yadav (23CSU079)
* Ansh Kaushik (23CSU034)
* Ayan Sharma (23CSU064)

**Supervisor:** Dr. Poonam Chaudhary  
**Institution:** The NorthCap University

---

## Project Overview

This repository contains the complete research pipeline, signal preprocessing scripts, handcrafted feature extractors, deep learning architectures, and evaluation reports for classifying **Parkinson's Disease (PD)** and healthy **Control** participants using smartphone-collected voice recordings and finger-tapping accelerometer data from the **mPower** mobile research dataset (accessed via Synapse).

Because Parkinson's Disease affects both vocal stability and fine motor control, this project benchmarks single-modality models against multimodal architectures that fuse acoustic and three-axis motion signals.

> **Research Disclaimer:** This repository is an academic research prototype built for binary classification experiments on the mPower dataset. It is not a clinically validated diagnostic tool and must not be used for medical diagnosis or treatment decisions.

---

## End-to-End Pipeline Flow

```
+-----------------------------------------------------------------------+
| 1. DATA ACQUISITION & COHORT SELECTION (Synapse / mPower)             |
|    - Query demographics -> 400 PD (label 1) + 400 Control (label 0)   |
|    - Filter eligibility: >= 3 voice & >= 3 tapping sessions/person    |
|    - Retain up to 4 earliest sessions per modality (2,919 voice,      |
|      3,001 tapping files)                                             |
+-----------------------------------+-----------------------------------+
                                    |
                                    v
+-----------------------------------------------------------------------+
| 2. PATH REPAIR & PARTICIPANT-LEVEL STRATIFIED SPLIT (seed = 42)       |
|    - Content-based file discovery (handles .tmp audio containers)     |
|    - Strict healthCode split (zero participant overlap):              |
|      Train: 560 (70%)  |  Validation: 120 (15%)  |  Test: 120 (15%)   |
+-----------------+-----------------------------------+-----------------+
                  |                                   |
        +---------+                                   +---------+
        v                                                       v
+-----------------------------------+   +-------------------------------+
| 3A. VOICE PREPROCESSING           |   | 3B. TAPPING PREPROCESSING     |
|   - FFmpeg decode -> mono 22.05kHz|   |   - Parse JSON X/Y/Z + time   |
|   - Exploratory: 7 acoustic feats |   |   - Exploratory: 12 motor     |
|     (F0, jitter, shimmer, HPSS,   |   |     feats (ITI, CV, fatigue,  |
|      ZCR, spectral centroid)      |   |     4-7 Hz PSD, RMS, drift)   |
|   - DL Tensor: 10 s -> 64-bin     |   |   - DL Tensor: Sort/dedup,    |
|     log-Mel spectrogram           |   |     100 Hz interp, 20 s       |
|     Shape: [1, 64, 431]           |   |     Shape: [3, 2000]          |
+-----------------+-----------------+   +---------------+---------------+
                  |                                     |
                  +------------------+------------------+
                                     |
                                     v
+-----------------------------------------------------------------------+
| 4. BATCH TENSOR CACHING & VALIDITY MASKS (tensor_cache_v2)            |
|    - Participant-level mean aggregation across usable sessions        |
|    - Saved in verified 25-participant chunks (.pt)                    |
|    - Modality masks: 559 audio/multimodal & 560 tapping train samples |
+-----------------------------------+-----------------------------------+
                                    |
                                    v
+-----------------------------------------------------------------------+
| 5. MODEL TRAINING, VALIDATION SELECTION & HELD-OUT TEST EVALUATION    |
|    - Train 6 Deep Learning models (3 CNNs + 3 Transformers)           |
|    - Select best checkpoint via Validation ROC-AUC (n = 120)          |
|    - Final evaluation once on Held-Out Test Set (n = 120, thresh 0.5) |
+-----------------------------------------------------------------------+
```

---

## Dataset & Cohort Structure

* **Source:** mPower Study (Synapse Public Researcher Portal)
* **Total Cohort:** 800 unique participants (`400 PD` labeled `1`, `400 Control` labeled `0`)
* **Raw Recordings:** 2,919 voice recordings (`.m4a` audio stored with `.tmp` suffixes) and 3,001 finger-tapping accelerometer logs (`.json`)
* **Eligibility Criteria:** Participants must have at least 3 voice sessions and 3 tapping sessions. Up to 4 earliest chronological sessions per modality are retained per participant.
* **Data Quality Audit & Recovery (`v1` to `v2`):** Auditing the initial tensor cache revealed zero-valued audio tensors caused by filename-extension filtering missing `.tmp` M4A files. Switching to binary-signature content discovery and FFmpeg decoding recovered valid audio tensors for 799 of 800 participants. One Control participant in the training split had three truncated voice clips (~0.186 s) that could not be decoded while retaining valid tapping data; per-modality validity masks handle this cleanly without dropping valid tapping samples.

### Dataset Partitioning (`tensor_cache_v2`)

| Split | Total Participants | Control (0) | PD (1) | Audio Eligible | Tapping Eligible | Multimodal Eligible | Share |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Training** | 560 | 280 | 280 | 559 | 560 | 559 | 70% |
| **Validation** | 120 | 60 | 60 | 120 | 120 | 120 | 15% |
| **Testing (Held-Out)** | 120 | 60 | 60 | 120 | 120 | 120 | 15% |

---

## Model Architectures

### 1. Exploratory Traditional ML Baselines (Handcrafted Tabular Features)

Before end-to-end deep learning, an exploratory pipeline extracted domain-specific features per recording and aggregated them per participant on an initial 80/20 split (640 train / 160 test):
* **Voice Features (7):** Mean and standard deviation of fundamental frequency ($F_0$ via YIN), local jitter, local shimmer, HPSS-based harmonic-to-percussive ratio, zero-crossing rate, and spectral centroid.
* **Tapping Features (12):** Session duration, tap frequency (Hz), inter-tap interval (ITI) mean, std, median, and coefficient of variation, fatigue slope, Welch PSD power in the 4–7 Hz band, RMS acceleration, and X/Y/Z axis standard deviations.
* **Classifiers:** Random Forest and XGBoost trained separately on voice features and tapping features.

### 2. Deep Learning Architectures (`CNN` and `Transformer` Families)

```
======================= LATE-FUSION MULTIMODAL CNN =======================

  Audio Log-Mel [1, 64, 431]               Tapping 3-Axis [3, 2000]
              |                                        |
              v                                        v
   Conv2D (1 -> 16 -> 32 -> 64)             Conv1D (3 -> 16 -> 32 -> 64)
   BatchNorm + ReLU + MaxPool               BatchNorm + ReLU + MaxPool
   Global Average Pooling                   Global Average Pooling + Linear
              |                                        |
              v                                        v
     Audio Embedding (64-D)                  Tapping Embedding (32-D)
              |                                        |
              +-------------------+--------------------+
                                  |
                                  v
                       Concatenate -> [96-D]
                       Linear (96 -> 48) + ReLU
                       Dropout (0.3) -> Linear (48 -> 1)
                                  |
                                  v
                    Logit -> Sigmoid -> PD Score


================== TOKEN-FUSION MULTIMODAL TRANSFORMER ===================

  Audio Log-Mel [1, 64, 431]               Tapping 3-Axis [3, 2000]
              |                                        |
              v                                        v
   Conv2D Patch Embed (8x16)                100 Segments (20 steps x 3)
   208 Tokens x 64-D + PosEmb               Linear (60 -> 64) + PosEmb
              |                                        |
              v                                        v
   2-Layer Transformer Encoder              2-Layer Transformer Encoder
   (4 Heads, FFN 128, Drop 0.1)             (4 Heads, FFN 128, Drop 0.1)
              |                                        |
     + Modality Embedding                     + Modality Embedding
              |                                        |
              +-------------------+--------------------+
                                  |
                                  v
                    Concatenate -> [308 Tokens x 64-D]
                    2-Layer Cross-Modal Fusion Encoder
                    Mean Pool -> LayerNorm -> (64 -> 32 -> 1)
                                  |
                                  v
                    Logit -> Sigmoid -> PD Score
```

* **Unimodal Variants:** `Audio CNN`, `Tapping CNN`, `Audio Transformer`, and `Tapping Transformer` use the exact single-modality encoder branches above connected directly to a binary classification head.
* **Training Protocol:** `AdamW` optimizer, `BCEWithLogitsLoss`, maximum 20 epochs, early stopping with patience 5 monitoring validation ROC-AUC. Learning rate `0.001` (batch size `32`) for CNNs; learning rate `0.0005` (batch size `16` unimodal, `8` multimodal) for Transformers.

---

## Experimental Results

### 1. Validation-Based Checkpoint Selection ($n = 120$)

| Model | Best Epoch | Val. Accuracy | Val. Precision | Val. Recall | Val. Specificity | Val. F1 | Val. ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Multimodal CNN** | **11** | **76.67%** | **0.7162** | **0.8833** | **0.6500** | **0.7910** | **0.8278** |
| Tapping CNN | 15 | 63.33% | 0.7667 | 0.3833 | 0.8833 | 0.5111 | 0.8058 |
| Audio CNN | 5 | 66.67% | 0.6136 | 0.9000 | 0.4333 | 0.7297 | 0.7917 |
| Audio Transformer | 17 | 55.83% | 0.6129 | 0.3167 | 0.8000 | 0.4176 | 0.6972 |
| Multimodal Transformer | 3 | 49.17% | 0.4957 | 0.9667 | 0.0167 | 0.6554 | 0.6222 |
| Tapping Transformer | 7 | 60.83% | 0.5714 | 0.8667 | 0.3500 | 0.6887 | 0.6208 |

### 2. Final Held-Out Test Set Performance ($n = 120$: 60 Control, 60 PD, Threshold = 0.5)

| Model | Modality | Accuracy | Precision | Sensitivity (Recall) | Specificity | F1-Score | ROC-AUC | TN / FP / FN / TP |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Multimodal CNN** | **Voice + Tapping** | **67.50%** | **0.6296** | **0.8500** | **0.5000** | **0.7234** | **0.7961** | **30 / 30 / 9 / 51** |
| Audio CNN | Voice | 60.83% | 0.5619 | 0.9833 | 0.2333 | 0.7152 | 0.7611 | 14 / 46 / 1 / 59 |
| Tapping CNN | Tapping | 60.83% | 0.8095 | 0.2833 | 0.9333 | 0.4198 | 0.7517 | 56 / 4 / 43 / 17 |
| Multimodal Transformer | Voice + Tapping | 50.83% | 0.5043 | 0.9833 | 0.0333 | 0.6667 | 0.7164 | 2 / 58 / 1 / 59 |
| Audio Transformer | Voice | 59.17% | 0.6667 | 0.3667 | 0.8167 | 0.4731 | 0.6897 | 49 / 11 / 38 / 22 |
| Tapping Transformer | Tapping | 60.83% | 0.5730 | 0.8500 | 0.3667 | 0.6846 | 0.6747 | 22 / 38 / 9 / 51 |

### 3. Exploratory Traditional ML Baselines (Initial 160-Participant Holdout Split)

| Baseline Model | Feature Set | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Audio Random Forest | 7 Voice Features | 68.75% | 0.7143 | 0.6250 | 0.6667 | 0.7045 |
| Audio XGBoost | 7 Voice Features | 67.50% | 0.7258 | 0.5625 | 0.6338 | 0.7184 |
| Tapping Random Forest | 12 Tapping Features | 68.13% | 0.7042 | 0.6250 | 0.6623 | 0.7547 |
| Tapping XGBoost | 12 Tapping Features | 66.87% | 0.6901 | 0.6125 | 0.6490 | 0.7328 |

### Key Takeaways & Limitations

* **Multimodal Fusion Benefit:** Combining voice spectrograms and tapping accelerometer sequences in the **Multimodal CNN** achieved the highest held-out test accuracy (**67.50%**), F1-score (**0.7234**), and ROC-AUC (**0.7961**), resolving the extreme sensitivity/specificity skews seen in single-modality CNNs (Audio CNN: 98.33% sensitivity / 23.33% specificity; Tapping CNN: 28.33% sensitivity / 93.33% specificity).
* **Convolutions Outperform Transformers:** Every CNN variant outperformed its Transformer counterpart on this 560-participant training set, showing that local time-frequency and temporal convolutions generalize better than patch-based self-attention trained from scratch on moderate sample sizes.
* **Known Limitations:** Results reflect a single stratified participant split without external hospital/device validation, multi-seed confidence intervals, or validation-set probability threshold calibration.

---

## Repository Structure

```
Parkinsons-Multimodal-Analysis/
│
├── notebooks/
│   └── Parkinsons_Multimodal_Pipeline.ipynb    # Full Colab notebook (data prep, training, evaluation)
│
├── config/
│   ├── preprocessing_config.json               # Audio/tapping sampling rates and tensor shapes
│   └── model_architecture_config.json          # CNN & Transformer architectural hyperparameters
│
├── metadata/
│   ├── train_persons_v2.csv                    # 560 training participant healthCodes & labels
│   ├── validation_persons_v2.csv               # 120 validation participant healthCodes & labels
│   ├── test_persons_v2.csv                     # 120 held-out test participant healthCodes & labels
│   └── participant_split_summary.csv           # Split verification counts
│
├── reports/
│   ├── final_test_model_comparison.csv         # Held-out test metrics across all 6 DL models
│   ├── validation_model_comparison.csv         # Validation metrics and best epochs
│   ├── cnn_training_summary.csv                # CNN training summary
│   ├── transformer_training_summary.csv        # Transformer training summary
│   ├── ml_baselines_performance_summary.csv    # Exploratory RF & XGBoost metrics
│   ├── classification_report_*.txt             # Per-model precision/recall/F1 reports (6 files)
│   └── test_predictions_*.csv                  # Per-participant test probabilities & predictions (6 files)
│
├── visualizations/
│   ├── participant_split_distribution.png      # Train / Val / Test class balance chart
│   ├── cell20_sample_preprocessing.png         # Sample log-Mel spectrogram & 3-axis tapping plot
│   ├── confusion_matrix_*.png                  # Held-out test confusion matrices (6 files)
│   └── roc_curve_*.png                         # Held-out test ROC curves (6 files)
│
├── docs/
│   ├── Parkinsons_Multimodal_Results-v2.docx   # Formatted experimental results document
│   ├── Parkinsons_Multimodal_Report.docx       # Major project report
│   └── Parkinsons_Multimodal_Slides.pptx       # Project presentation slides
│
├── requirements.txt                            # Python dependencies
├── .gitignore                                  # Excludes raw Synapse data, .pt caches & model weights
└── README.md                                   # Project documentation
```

---

## Setup & Reproduction

1. **Clone the Repository & Install Dependencies:**
   ```bash
   git clone https://github.com/<your-username>/Parkinsons-Multimodal-Analysis.git
   cd Parkinsons-Multimodal-Analysis
   pip install -r requirements.txt
   ```
   *(Ensure `ffmpeg` is installed in your environment for `.m4a` audio decoding.)*

2. **Request mPower Dataset Access:**
   Register on [Synapse](https://www.synapse.org/) and complete the qualification steps for the **mPower** public researcher portal. Raw recordings are excluded from this repository in compliance with Synapse data-use agreements.

3. **Run the Pipeline:**
   Open `notebooks/Parkinsons_Multimodal_Pipeline.ipynb` in Google Colab, mount Google Drive, configure your workspace paths, and execute the cells sequentially.
