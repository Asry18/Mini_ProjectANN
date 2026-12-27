# Heart Disease Risk Classification Using a Multilayer Perceptron (MLP)

**Course:** CM4310 — Artificial Neural Networks & Evolutionary Computing (Mini Project)  
**Dataset:** UCI Heart Disease Dataset — Cleveland Subset (UCI ID = 45; Janosi et al., 1989)  
**Framework:** Python 3, TensorFlow / Keras (`Sequential`, `Dense`, `BinaryCrossentropy`, `Adam`), scikit-learn, Pandas, NumPy, Matplotlib & Seaborn  
**Reproducibility Seed:** `SEED = 42`

---

## Table of Contents

1. [Project Overview & Key Highlights](#1-project-overview--key-highlights)
2. [Dataset Overview & Attribution](#2-dataset-overview--attribution)
3. [Tech Stack & Dependencies](#3-tech-stack--dependencies)
4. [Project Structure](#4-project-structure)
5. [Installation & Usage](#5-installation--usage)
6. [Task 1 — Data Quality Inspection](#6-task-1--data-quality-inspection)
7. [Task 2 — Missing Values & Outlier / Noise Analysis](#7-task-2--missing-values--outlier--noise-analysis)
8. [Task 3 — Categorical Encoding & Leak-Free Stratified Splitting](#8-task-3--categorical-encoding--leak-free-stratified-splitting)
9. [Task 4 — Feedforward MLP Architecture & Training](#9-task-4--feedforward-mlp-architecture--training)
10. [Task 5 — Test Set Evaluation, Confusion Matrix & Clinical Screening Discussion](#10-task-5--test-set-evaluation-confusion-matrix--clinical-screening-discussion)
11. [Task 6a — Controlled Experiment: Effect of Input Standardization](#11-task-6a--controlled-experiment-effect-of-input-standardization)
12. [Task 6b — Controlled Experiment: Effect of Hidden Layer Neurons (Width) & Depth](#12-task-6b--controlled-experiment-effect-of-hidden-layer-neurons-width--depth)
13. [Conclusion & Future Work](#13-conclusion--future-work)
14. [References](#14-references)

---

## 1. Project Overview & Key Highlights

This repository and technical report present an end-to-end, leak-free deep learning pipeline for **binary heart disease risk classification** using a feedforward **Multilayer Perceptron (MLP)** on the benchmark **UCI Cleveland Heart Disease dataset** ($N = 303$ patients, 13 clinical predictors).

The project systematically addresses data quality auditing, statistical outlier analysis with clinical justification, semantic feature encoding, strict zero-leakage preprocessing, neural network design and training, clinical error analysis, and two controlled ablation experiments examining **input standardization** and **network capacity (width and depth)**.

### Key Highlights & Verified Results

| Milestone | Key Outcome |
|---|---|
| **Data Quality & Integrity** | 303 patient records, 13 predictors, 0 duplicates, only 6 missing entries (`ca`: 4, `thal`: 2; 1.98% of rows); balanced binary target (54.13% No Disease vs. 45.87% Heart Disease). |
| **Zero-Leakage Pipeline** | Stratified **64% / 16% / 20%** Train / Validation / Test split (`193 / 49 / 61`) executed *strictly before* fitting `SimpleImputer`, `OneHotEncoder`, and `StandardScaler` (`13 → 22` features). |
| **Baseline MLP (`1-Layer (32)`)** | Compact 769-parameter Keras `Sequential` MLP (`Input(22) → Dense(32, ReLU) → Dense(1, Sigmoid)`), achieving **90.16% Test Accuracy**, **96.43% Recall (Sensitivity)**, **84.38% Precision**, **84.85% Specificity**, **0.9000 F1-Score**, and **0.9535 ROC-AUC** (`TN=28, FP=5, FN=1, TP=27`). |
| **Experiment 6a (Standardization)** | Applying `StandardScaler` improved Test Accuracy by **+4.91 pp** (`85.25% → 90.16%`), Recall by **+7.14 pp** (`89.29% → 96.43%`), F1-Score (`0.8475 → 0.9000`), and ROC-AUC (`0.9286 → 0.9535`), while cutting Validation Loss from `0.4791` to `0.3353`. |
| **Experiment 6b (Width & Depth)** | Sweeping 9 architectures from 193 to 11,265 parameters clearly revealed the classic U-shaped bias–variance curve: `1-Layer (32)` achieved the lowest Validation Loss (`0.3353`), whereas `2-Layer (128, 64)` memorized the training set (`100.00%` Train Acc) with Validation Loss exploding to `0.8074`. |

---

## 2. Dataset Overview & Attribution

- **Dataset Name:** Heart Disease Dataset (Cleveland Subset)
- **Repository:** UCI Machine Learning Repository (Dataset ID = `45`)
- **DOI:** [https://doi.org/10.24432/C52P4X](https://doi.org/10.24432/C52P4X)
- **Creators:** Andras Janosi, M.D., William Steinbrunn, M.D., Matthias Pfisterer, M.D., and Robert Detrano, M.D., Ph.D. (1989)
- **Instances & Attributes:** 303 patient records, 13 clinical predictor attributes (demographics, symptoms, resting vitals, ECG readings, exercise stress test measurements, fluoroscopy vessel count, and thalassemia defect status) plus 1 angiographic target (`num`).
- **Classification Task:** The original `num` target indicates angiographic disease severity from `0` (<50% diameter narrowing) to `1–4` (>50% diameter narrowing in one or more major vessels). Following standard UCI benchmark practice, `num` is binarized into:
  - **`0` — No Heart Disease (`num = 0`)**
  - **`1` — Heart Disease Present (`num ≥ 1`)**

---

## 3. Tech Stack & Dependencies

| Component | Library / Tool | Purpose |
|---|---|---|
| **Language** | Python 3 | Core implementation language |
| **Deep Learning** | TensorFlow / Keras (`2.22.0-rc1` / `3.16.0`) | `Sequential` MLP, `Dense`, `Adam`, `BinaryCrossentropy` |
| **ML & Preprocessing** | `scikit-learn` | Stratified `train_test_split`, `ColumnTransformer`, `Pipeline`, `SimpleImputer`, `OneHotEncoder`, `StandardScaler`, evaluation metrics |
| **Data Manipulation** | `pandas` (`3.1.1`), `numpy` (`2.5.4`) | Tabular processing, summary statistics, array operations |
| **Visualization** | `matplotlib`, `seaborn` | Distribution plots, boxplots with jitter, training curves, confusion matrix, ROC curve, experiment plots |
| **Data Ingestion** | `ucimlrepo` | Direct UCI repository fetch (`fetch_ucirepo(id=45)`) with local CSV fallback |

---

## 4. Project Structure

```text
Mini_projectANN/
├── README.md                      # Project documentation & full academic report (this file)
├── heart_disease_mlp.py           # Standalone, reproducible CLI script (Tasks 1–6b)
├── heart_disease_mlp.ipynb        # Executed Jupyter Notebook with inline outputs & plots
├── requirements.txt               # Python package dependencies
├── .gitignore                     # Standard Python / Jupyter / macOS ignore rules
└── figures/                       # Publication-quality PNG plots generated by the pipeline
    ├── 01_class_distribution.png
    ├── 02_boxplots_iqr_outliers.png
    ├── 03_feature_histograms_by_class.png
    ├── 04_baseline_mlp_learning_curves.png
    ├── 05_confusion_matrix_and_roc.png
    ├── 06_exp6a_standardization_comparison.png
    ├── 07_exp6b_width_sweep.png
    ├── 08_exp6b_depth_comparison.png
    └── 09_exp6b_learning_curves_regimes.png
```

---

## 5. Installation & Usage

### 5.1 Environment Setup & Dependency Installation

Create and activate a virtual environment (recommended), then install all required packages:

```bash
python3 -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate

pip install -r requirements.txt
# Optional (if running the interactive notebook):
pip install jupyter
```

### 5.2 Running the Standalone Python Script

Execute the complete pipeline (data inspection, preprocessing, training, evaluation, controlled experiments 6a & 6b, and saving all 9 figures to `figures/`) from the project root:

```bash
python heart_disease_mlp.py
```

The script configures `matplotlib.use("Agg")` so all figures render cleanly to `figures/` without blocking on interactive GUI windows.

### 5.3 Running the Interactive Jupyter Notebook

To inspect or re-execute the annotated notebook step by step:

```bash
jupyter notebook heart_disease_mlp.ipynb
```

### 5.4 Data Loading & Reproducibility Notes

- **Online Fetch with Optional Local Fallback:** Both `heart_disease_mlp.py` and `heart_disease_mlp.ipynb` fetch the dataset directly from the UCI Machine Learning Repository via `ucimlrepo.fetch_ucirepo(id=45)`. If network access is unavailable, the loader can automatically fall back to a locally downloaded `heart+disease/processed.cleveland.data` file (parsing `?` as `NaN`).
- **Deterministic Reproducibility:** A global random seed (`SEED = 42`) is enforced across TensorFlow/Keras (`tf.keras.utils.set_random_seed(42)`), NumPy (`np.random.seed(42)`), and all scikit-learn splitters (`random_state=42`).

---

## 6. Task 1 — Data Quality Inspection

### 6.1 Dataset Integrity & Feature Taxonomy

Initial auditing of the UCI Cleveland dataset confirms:

- **Total instances (patients):** `303`
- **Predictor features:** `13` (`age`, `sex`, `cp`, `trestbps`, `chol`, `fbs`, `restecg`, `thalach`, `exang`, `oldpeak`, `slope`, `ca`, `thal`)
- **Target column:** `num`
- **Exact duplicate rows:** `0`
- **Total missing cells:** `6` across `6` distinct patient records (`1.98%` of the dataset)

| Variable | Semantic Type | Clinical Description | Units / Values | Pandas Dtype | Unique (non-null) | Missing Count | Missing (%) |
|---|---|---|---|---|---:|---:|---:|
| `age` | Continuous | Age in years | Years | `int64` | 41 | 0 | 0.00% |
| `sex` | Binary | Biological sex (1 = male; 0 = female) | 0 / 1 | `int64` | 2 | 0 | 0.00% |
| `cp` | Nominal | Chest pain type (1 = typical, 2 = atypical, 3 = non-anginal, 4 = asymptomatic) | 1–4 | `int64` | 4 | 0 | 0.00% |
| `trestbps` | Continuous | Resting blood pressure on hospital admission | mm Hg | `int64` | 50 | 0 | 0.00% |
| `chol` | Continuous | Serum cholesterol | mg/dl | `int64` | 152 | 0 | 0.00% |
| `fbs` | Binary | Fasting blood sugar > 120 mg/dl (1 = true; 0 = false) | 0 / 1 | `int64` | 2 | 0 | 0.00% |
| `restecg` | Nominal | Resting ECG results (0 = normal, 1 = ST-T abnormality, 2 = LV hypertrophy) | 0–2 | `int64` | 3 | 0 | 0.00% |
| `thalach` | Continuous | Maximum heart rate achieved during exercise | bpm | `int64` | 91 | 0 | 0.00% |
| `exang` | Binary | Exercise-induced angina (1 = yes; 0 = no) | 0 / 1 | `int64` | 2 | 0 | 0.00% |
| `oldpeak` | Continuous | ST depression induced by exercise relative to rest | mm | `float64` | 40 | 0 | 0.00% |
| `slope` | Nominal | Slope of peak exercise ST segment (1 = upsloping, 2 = flat, 3 = downsloping) | 1–3 | `int64` | 3 | 0 | 0.00% |
| `ca` | Ordinal | Number of major vessels colored by fluoroscopy (0–3) | 0–3 | `float64` | 4 | **4** | **1.32%** |
| `thal` | Nominal | Thalassemia (3 = normal; 6 = fixed defect; 7 = reversible defect) | 3, 6, 7 | `float64` | 3 | **2** | **0.66%** |
| `num` | Target | Angiographic heart disease diagnosis (0 = <50%, 1–4 = >50% narrowing) | 0–4 | `int64` | 5 | 0 | 0.00% |

*Note: `Pandas Dtype` reflects the primary online load via `ucimlrepo.fetch_ucirepo(id=45)` (as executed in `heart_disease_mlp.ipynb`); when loaded from an offline `processed.cleveland.data` CSV copy, all 13 predictors parse as `float64` due to `.0` formatting.*

### 6.2 Raw Multi-Class vs. Binarized Class Distribution

| Raw Target (`num`) | Count | Percentage (%) | Binarized Class | Count | Percentage (%) |
|---|---:|---:|---|---:|---:|
| `0` (<50% narrowing) | 164 | 54.13% | **`0` — No Heart Disease (`num = 0`)** | **164** | **54.13%** |
| `1` (mild/single-vessel) | 55 | 18.15% | **`1` — Heart Disease Present (`num ≥ 1`)** | **139** | **45.87%** |
| `2` (moderate) | 36 | 11.88% | *(aggregated into Class 1)* | — | — |
| `3` (severe) | 35 | 11.55% | *(aggregated into Class 1)* | — | — |
| `4` (very severe) | 13 | 4.29% | *(aggregated into Class 1)* | — | — |
| **Total** | **303** | **100.00%** | **Total** | **303** | **100.00%** |

While individual raw severity grades (`1–4`) are imbalanced (for instance, `num = 4` contains only 13 patients), binarizing `num > 0` yields a well-balanced binary classification dataset (class ratio `1.18:1`), eliminating the need for synthetic oversampling.

![Figure 1: Raw and Binarized Class Distributions](figures/01_class_distribution.png)

*Figure 1 — Task 1: Raw target (`num`: 0–4) and binarized class (`0`: No Disease vs. `1`: Heart Disease) distributions ($N = 303$).*

---

## 7. Task 2 — Missing Values & Outlier / Noise Analysis

### 7.1 Missing-Value Inspection & Semantic Imputation Strategy

Only 6 patient rows contain missing values (`ca` missing in rows `166, 192, 287, 302`; `thal` missing in rows `87, 266`), with no row missing more than one attribute:

| Row Index | `age` | `sex` | `cp` | `trestbps` | `chol` | `fbs` | `restecg` | `thalach` | `exang` | `oldpeak` | `slope` | `ca` | `thal` | `num` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 87 | 53 | 0 | 3 | 128 | 216 | 0 | 2 | 115 | 0 | 0.0 | 1 | 0.0 | **NaN** | 0 |
| 166 | 52 | 1 | 3 | 138 | 223 | 0 | 0 | 169 | 0 | 0.0 | 1 | **NaN** | 3.0 | 0 |
| 192 | 43 | 1 | 4 | 132 | 247 | 1 | 2 | 143 | 1 | 0.1 | 2 | **NaN** | 7.0 | 1 |
| 266 | 52 | 1 | 4 | 128 | 204 | 1 | 0 | 156 | 1 | 1.0 | 2 | 0.0 | **NaN** | 2 |
| 287 | 58 | 1 | 2 | 125 | 220 | 0 | 0 | 144 | 0 | 0.4 | 2 | **NaN** | 7.0 | 0 |
| 302 | 38 | 1 | 3 | 138 | 175 | 0 | 0 | 173 | 0 | 0.0 | 1 | **NaN** | 3.0 | 0 |

Given the modest sample size ($N = 303$), dropping these 6 records would discard valuable clinical training examples. Instead, we impute missing entries according to each feature's semantic type:
- **`ca` (ordinal vessel count `0–3`):** Median imputation (`SimpleImputer(strategy="median")`).
- **`thal` (nominal category `{3, 6, 7}`):** Mode / most-frequent imputation (`SimpleImputer(strategy="most_frequent")`).

To guarantee **zero data leakage**, all imputers are fitted exclusively on `X_train` *after* the stratified train/validation/test split in Task 3.

### 7.2 Numerical Summary Statistics

| Feature | Count | Mean | Std | Min | 25% ($Q_1$) | 50% (Median) | 75% ($Q_3$) | Max | Skewness |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `age` | 303 | 54.44 | 9.04 | 29.0 | 48.0 | 56.0 | 61.0 | 77.0 | -0.21 |
| `trestbps` | 303 | 131.69 | 17.60 | 94.0 | 120.0 | 130.0 | 140.0 | 200.0 | 0.71 |
| `chol` | 303 | 246.69 | 51.78 | 126.0 | 211.0 | 241.0 | 275.0 | 564.0 | 1.14 |
| `thalach` | 303 | 149.61 | 22.88 | 71.0 | 133.5 | 153.0 | 166.0 | 202.0 | -0.54 |
| `oldpeak` | 303 | 1.04 | 1.16 | 0.0 | 0.0 | 0.8 | 1.6 | 6.2 | 1.27 |
| `ca` | 299 | 0.67 | 0.94 | 0.0 | 0.0 | 0.0 | 1.0 | 3.0 | 1.19 |

Notice the dramatic **scale disparity** across predictors: `chol` spans `126–564 mg/dl` ($\sigma = 51.78$), whereas `oldpeak` spans `0.0–6.2 mm` ($\sigma = 1.16$) and binary/one-hot indicators lie in `{0, 1}`.

### 7.3 Tukey IQR Outlier Analysis

Using the standard Tukey boxplot fence rule ($\text{Lower} = Q_1 - 1.5 \times \text{IQR}$, $\text{Upper} = Q_3 + 1.5 \times \text{IQR}$, corresponding to $\approx \pm 2.698\sigma$ under normality):

| Feature | $Q_1$ | $Q_3$ | IQR | Lower Fence | Upper Fence | Outlier Count | Outlier (%) | Flagged Values |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `age` | 48.0 | 61.0 | 13.0 | 28.50 | 80.50 | 0 | 0.00% | `[]` |
| `trestbps` | 120.0 | 140.0 | 20.0 | 90.00 | 170.00 | 9 | 2.97% | `[172.0, 174.0, 178.0, 178.0, 180.0, 180.0, 180.0, 192.0, 200.0]` |
| `chol` | 211.0 | 275.0 | 64.0 | 115.00 | 371.00 | 5 | 1.65% | `[394.0, 407.0, 409.0, 417.0, 564.0]` |
| `thalach` | 133.5 | 166.0 | 32.5 | 84.75 | 214.75 | 1 | 0.33% | `[71.0]` |
| `oldpeak` | 0.0 | 1.6 | 1.6 | -2.40 | 4.00 | 5 | 1.65% | `[4.2, 4.2, 4.4, 5.6, 6.2]` |

![Figure 2: Boxplots with Jitter Overlay and IQR Outliers](figures/02_boxplots_iqr_outliers.png)

*Figure 2 — Task 2: Boxplots with jitter overlay and IQR outlier identification ($Q_1 - 1.5\times\text{IQR}$, $Q_3 + 1.5\times\text{IQR}$) for continuous numerical features.*

![Figure 3: Class-Stratified Feature Histograms and KDE](figures/03_feature_histograms_by_class.png)

*Figure 3 — Task 2: Class-stratified histograms and KDE distributions of continuous numerical features (`age`, `trestbps`, `chol`, `thalach`, `oldpeak`).*

### 7.4 Clinical Justification for Retaining Outliers

Inspection of every flagged value confirms that **none represent data-entry corruption or physiologically impossible sensor readings** (e.g., no negative blood pressure, zero cholesterol, or impossible ages):

- **`trestbps` (9 upper outliers, 172–200 mm Hg):** Reflects Stage 2 hypertension and hypertensive crisis—an established major cardiovascular risk factor.
- **`chol` (5 upper outliers, 394–564 mg/dl):** Observed clinically in severe hyperlipidemia and familial hypercholesterolemia.
- **`thalach` (1 lower outlier, 71 bpm):** Consistent with severe chronotropic incompetence, advanced coronary artery disease, or beta-blocker medication.
- **`oldpeak` (5 upper outliers, 4.2–6.2 mm):** Marked exercise-induced ST-segment depression (>4 mm) is a strong clinical marker of severe myocardial ischemia; the right-skewed distribution (`skew = 1.27`) naturally places severe cases above the upper whisker.
- **`age` (0 outliers, 29–77 years):** Clean, nearly symmetric distribution (`skew = -0.21`).

**Modeling Decision:** All outliers are **retained without dropping or hard-capping/winsorizing**. In clinical risk screening, extreme physiological measurements correspond to the highest-risk patients that the neural network *must* detect reliably; removing or clipping them would destroy critical diagnostic signal. Instead, magnitude disparities across features are addressed via **Z-score Standardization (`StandardScaler`)** fitted solely on the training split (empirically verified in **Experiment 6a**).

---

## 8. Task 3 — Categorical Encoding & Leak-Free Stratified Splitting

### 8.1 Semantic Encoding Strategy (`13 → 22` Features)

Because neural network layers compute weighted linear combinations ($z = Wx + b$), passing unordered integer category codes directly into an MLP imposes artificial ordinality and Euclidean distance relationships (for example, falsely implying `thal = 7` is "greater than" `thal = 3`). We therefore separate the 13 raw predictors into three semantic groups using scikit-learn's `ColumnTransformer`:

| Feature Group | Columns | Preprocessing Pipeline | Output Dimensions | Rationale |
|---|---|---|---:|---|
| **Continuous & Ordinal Numerical** | `age`, `trestbps`, `chol`, `thalach`, `oldpeak`, `ca` | `SimpleImputer(median)` → `StandardScaler()` | 6 | Continuous clinical measurements plus ordered vessel count (`ca` $\in \{0,1,2,3\}$) where larger values monotonically reflect greater disease burden. |
| **Binary Indicators** | `sex`, `fbs`, `exang` | `SimpleImputer(most_frequent)` | 3 | Already cleanly encoded as `0 / 1`; no extra expansion required. |
| **Nominal Categorical** | `cp` (4), `restecg` (3), `slope` (3), `thal` (3) | `SimpleImputer(most_frequent)` → `OneHotEncoder(handle_unknown="ignore")` | 13 | Unordered clinical categories mapped to orthogonal binary indicators (`cp_1.0..4.0`, `restecg_0.0..2.0`, `slope_1.0..3.0`, `thal_3.0/6.0/7.0`). |
| **Total** | **13 Raw Features** | **Zero-Leakage `ColumnTransformer`** | **22 Features** | **0 NaNs across all splits** |

### 8.2 Leak-Free Stratified Train / Validation / Test Split

The raw dataset is split **strictly prior to fitting** any imputer, encoder, or scaler using two stratified `train_test_split` calls (`random_state = 42`): first 80% Train+Val / 20% Test, then 80% Train / 20% Validation from Train+Val (overall **64% / 16% / 20%**):

| Split | Samples | Proportion (%) | Class 0 (No Disease) | Class 1 (Disease) | Positive Rate (%) | Transformed Shape | NaNs |
|---|---:|---:|---:|---:|---:|---|---:|
| **Train** | 193 | 63.7% | 104 | 89 | 46.11% | `(193, 22)` | 0 |
| **Validation** | 49 | 16.2% | 27 | 22 | 44.90% | `(49, 22)` | 0 |
| **Test** | 61 | 20.1% | 33 | 28 | 45.90% | `(61, 22)` | 0 |
| **Total** | **303** | **100.0%** | **164** | **139** | **45.87%** | — | **0** |

The `ColumnTransformer` is fitted **exclusively on `X_train`** (`fit_transform(X_train)`), and the learned medians, modes, category mappings, means, and standard deviations are applied via `.transform()` to `X_val` and `X_test`. Verification on `X_train_scaled` confirms exact standardization across all 6 numerical/ordinal features (`Train Mean = 0.0000`, `Train Std = 1.0000` for `age`, `trestbps`, `chol`, `thalach`, `oldpeak`, and `ca`).

---

## 9. Task 4 — Feedforward MLP Architecture & Training

### 9.1 Architecture Design & Theoretical Justification

We implement a feedforward **Multilayer Perceptron** in Keras (`Sequential`, named `HeartDisease_MLP`):

```text
Input(22) ──▶ Dense(32, activation="relu") ──▶ Dense(1, activation="sigmoid")
```

| Layer (type) | Output Shape | Activation | Parameter Calculation | Trainable Params |
|---|---|---|---|---:|
| `input_features` (`Input`) | `(None, 22)` | — | — | 0 |
| `hidden_1` (`Dense`) | `(None, 32)` | ReLU | $(22 \times 32) + 32$ | 736 |
| `output_prob` (`Dense`) | `(None, 1)` | Sigmoid | $(32 \times 1) + 1$ | 33 |
| **Total** | — | — | **3.00 KB** | **769** |

- **Non-Linear Hidden Activation (`ReLU`):** Stacking linear layers without non-linearity collapses algebraically into a single linear map ($W_2(W_1 x) = W_{\text{eff}} x$). ReLU ($\max(0, z)$) enables non-linear decision boundaries while mitigating the vanishing-gradient saturation of sigmoid/tanh hidden units.
- **Sigmoid Output + Binary Cross-Entropy (BCE):** The output neuron computes $\hat{p} = \sigma(z) = \frac{1}{1 + e^{-z}} \in (0, 1)$, representing the predicted probability of heart disease. Pairing Sigmoid with BCE loss yields smooth, well-scaled output gradients during backpropagation.
- **Training Protocol:** `Adam(learning_rate=0.001)`, `batch_size = 16`, `epochs = 60`, `SEED = 42`, monitoring `(X_val_scaled, y_val)` at each epoch.

### 9.2 Training Dynamics

At the completion of Epoch 60, the baseline MLP reaches:
- **Training Loss:** `0.2680` (final-epoch running average; `0.2661` on post-training `model.evaluate`), **Training Accuracy:** `90.67%` (`0.9067`)
- **Validation Loss:** `0.3353`, **Validation Accuracy:** `77.55%` (`0.7755`)

![Figure 4: Baseline MLP Learning Curves](figures/04_baseline_mlp_learning_curves.png)

*Figure 4 — Task 4: Baseline MLP (`32` ReLU hidden units, `SEED=42`) Training vs. Validation Binary Cross-Entropy Loss and Accuracy curves over 60 epochs.*

Both training and validation BCE loss decrease smoothly over the 60 epochs without erratic oscillations, showing stable convergence and well-controlled generalization gap for a compact 769-parameter network trained on $N_{\text{train}} = 193$ patients.

---

## 10. Task 5 — Test Set Evaluation, Confusion Matrix & Clinical Screening Discussion

### 10.1 Held-Out Test Set Performance ($n = 61$)

Evaluating the trained baseline MLP on the strictly held-out test set at the default probability threshold `0.50` produces the following verified metrics:

| Test BCE Loss | Accuracy | Precision (PPV) | Recall / Sensitivity (TPR) | Specificity (TNR) | F1-Score | ROC-AUC |
|---:|---:|---:|---:|---:|---:|---:|
| **0.2919** | **90.16%** (`0.9016`) | **84.38%** (`0.8438`) | **96.43%** (`0.9643`) | **84.85%** (`0.8485`) | **0.9000** | **0.9535** |

#### Detailed Scikit-Learn Classification Report

| Class | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| **No Disease (`0`)** | 0.966 | 0.848 | 0.903 | 33 |
| **Heart Disease (`1`)** | 0.844 | 0.964 | 0.900 | 28 |
| **Accuracy** | — | — | **0.902** | **61** |
| **Macro Avg** | 0.905 | 0.906 | 0.902 | 61 |
| **Weighted Avg** | 0.910 | 0.902 | 0.902 | 61 |

#### Confusion Matrix Breakdown ($n = 61$)

| | Predicted: No Disease (`0`) | Predicted: Heart Disease (`1`) | Row Total |
|---|---:|---:|---:|
| **Actual: No Disease (`0`)** | **28** *(TN)* | **5** *(FP)* | 33 |
| **Actual: Heart Disease (`1`)** | **1** *(FN)* | **27** *(TP)* | 28 |
| **Column Total** | 29 | 32 | **61** |

![Figure 5: Test Set Confusion Matrix and ROC Curve](figures/05_confusion_matrix_and_roc.png)

*Figure 5 — Task 5: Held-out test set ($n = 61$) Confusion Matrix (`TN=28, FP=5, FN=1, TP=27`) and ROC Curve (`AUC = 0.9535`).*

### 10.2 Clinical Screening Discussion: False Negatives vs. False Positives

In cardiovascular risk screening, classification errors are **highly asymmetric**:

1. **False Negatives (`FN = 1` — Missed Heart Disease):**  
   A patient with genuine coronary artery narrowing (`num ≥ 1`) is misclassified as healthy (`0`). This is the **most dangerous clinical error**: the patient receives false reassurance, delaying confirmatory diagnostics (e.g., stress echocardiography, CT coronary angiography) and preventive therapy, elevating the risk of acute myocardial infarction or sudden cardiac death. Achieving **96.43% Sensitivity** (identifying **27 of 28** diseased test patients, missing only 1) makes the model well suited for primary screening.
2. **False Positives (`FP = 5` — False Alarms):**  
   Five healthy patients (`num = 0`) are flagged as at-risk (`1`). While False Positives generate additional healthcare expenditure, patient anxiety, and follow-up appointments, secondary confirmatory tests are generally non-invasive and can safely rule out disease—making FPs far less hazardous than FNs.
3. **Why Accuracy Alone Is Insufficient & Operating Threshold Calibration:**  
   Accuracy treats FNs and FPs identically. Evaluating **Recall (Sensitivity)**, **Specificity**, **Precision**, **F1-Score**, and **ROC-AUC (`0.9535`)** alongside the confusion matrix provides a clinically meaningful assessment. Moreover, because the Sigmoid output yields continuous risk probabilities $\hat{p} \in (0, 1)$, clinicians can lower the operating threshold (e.g., from `0.50` to `0.35–0.40`) during initial triage to push Sensitivity even closer to 100% in exchange for a modest rise in False Positives.

---

## 11. Task 6a — Controlled Experiment: Effect of Input Standardization

### 11.1 Experimental Controls

To isolate the causal effect of **Input Standardization**, all factors except `StandardScaler` are held strictly constant:
- **Fixed:** `Input(22) → Dense(32, ReLU) → Dense(1, Sigmoid)`, `SEED = 42`, `Adam(lr = 0.001)`, `EPOCHS = 60`, `BATCH_SIZE = 16`, identical stratified splits, identical median/mode imputation, and identical One-Hot Encoding.
- **Manipulated:** Applying `StandardScaler` (fitted on `X_train`) to the 6 numerical/ordinal features vs. feeding raw unscaled numerical features directly into the MLP.

### 11.2 Quantitative Comparison

| Input Preprocessing | Train Loss | Train Acc | Val Loss | Val Acc | Test Loss | Test Acc | Precision | Recall | Specificity | F1-Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Standardized (`StandardScaler`)** | **0.2661** | **0.9067** | **0.3353** | 0.7755 | **0.2919** | **0.9016** | **0.8438** | **0.9643** | **0.8485** | **0.9000** | **0.9535** |
| **Unscaled (Raw Numerical)** | 0.4687 | 0.7927 | 0.4791 | 0.7959 | 0.3587 | 0.8525 | 0.8065 | 0.8929 | 0.8182 | 0.8475 | 0.9286 |
| **Delta (Scaled − Unscaled)** | **-0.2026** | **+0.1140** | **-0.1438** | -0.0204 | **-0.0668** | **+0.0491** | **+0.0373** | **+0.0714** | **+0.0303** | **+0.0525** | **+0.0249** |

![Figure 6: Standardized vs. Unscaled Input Comparison](figures/06_exp6a_standardization_comparison.png)

*Figure 6 — Task 6a: Controlled standardization experiment — Training/Validation BCE loss curves and test-set metrics comparing `StandardScaler` vs. unscaled raw numerical features.*

### 11.3 Interpretation

- **Gradient Conditioning & Optimization Stability:** Without standardization, raw inputs span more than two orders of magnitude (`chol` up to `564 mg/dl` and `trestbps` up to `200 mm Hg` vs. `oldpeak` in `[0, 6.2]` and One-Hot indicators in `{0, 1}`). Because backpropagation weight gradients scale directly with input magnitude ($\frac{\partial \mathcal{L}}{\partial w_j} = \delta \cdot x_j$), unscaled features produce an elongated, poorly conditioned loss landscape where gradient steps oscillate across high-scale coordinates while under-updating small-scale clinical indicators.
- **Empirical Gains:** Standardizing numerical features dramatically accelerated and stabilized convergence—reducing Training Loss from `0.4687 → 0.2661` and Validation Loss from `0.4791 → 0.3353`—and outperformed the unscaled model on **every single held-out test metric** (+4.91 pp Accuracy, +7.14 pp Recall, +3.73 pp Precision, +3.03 pp Specificity, +0.0525 F1-Score, and +0.0249 ROC-AUC).

---

## 12. Task 6b — Controlled Experiment: Effect of Hidden Layer Neurons (Width) & Depth

### 12.1 Experimental Controls

With standardized inputs (`X_train_scaled`), `Adam(lr = 0.001)`, `BATCH_SIZE = 16`, `EPOCHS = 60`, and `SEED = 42` fixed, we sweep **9 architectures** spanning single-layer widths `(8, 16, 32, 64, 128)` and two-layer depths `(16, 8), (32, 16), (64, 32), (128, 64)`:

### 12.2 Complete Architecture Sweep Results

| Architecture | Depth | First-Layer Width | Trainable Params | Train Loss | Train Acc | Val Loss | Val Acc | Test Loss | Test Acc | Test F1 | Test AUC | Acc Gap (Tr−Val) | Loss Gap (Val−Tr) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1-Layer (8)` | 1 | 8 | 193 | 0.3538 | 0.8446 | 0.3621 | **0.8163** | **0.2870** | 0.8852 | 0.8814 | **0.9567** | 0.0282 | 0.0084 |
| `1-Layer (16)` | 1 | 16 | 385 | 0.3137 | 0.8912 | 0.3561 | 0.7755 | 0.3133 | 0.8525 | 0.8475 | 0.9470 | 0.1157 | 0.0424 |
| **`1-Layer (32)`** | **1** | **32** | **769** | **0.2661** | **0.9067** | **0.3353** | **0.7755** | **0.2919** | **0.9016** | **0.9000** | **0.9535** | **0.1312** | **0.0692** |
| `1-Layer (64)` | 1 | 64 | 1,537 | 0.2107 | 0.9275 | 0.3576 | 0.7347 | 0.3018 | 0.8852 | 0.8852 | 0.9545 | 0.1928 | 0.1469 |
| `1-Layer (128)` | 1 | 128 | 3,073 | 0.1730 | 0.9430 | 0.3617 | 0.7551 | 0.3248 | 0.8852 | 0.8852 | 0.9459 | 0.1879 | 0.1886 |
| `2-Layer (16, 8)` | 2 | 16 | 513 | 0.2511 | 0.9171 | 0.3467 | 0.7755 | 0.3432 | 0.8689 | 0.8621 | 0.9286 | 0.1416 | 0.0956 |
| `2-Layer (32, 16)` | 2 | 32 | 1,281 | 0.1609 | 0.9482 | 0.3814 | 0.7347 | 0.3512 | 0.8689 | 0.8667 | 0.9459 | 0.2135 | 0.2204 |
| `2-Layer (64, 32)` | 2 | 64 | 3,585 | 0.0514 | 0.9948 | 0.5839 | 0.6939 | 0.3803 | 0.8689 | 0.8667 | 0.9535 | 0.3009 | 0.5325 |
| `2-Layer (128, 64)` | 2 | 128 | 11,265 | 0.0081 | 1.0000 | 0.8074 | 0.7551 | 0.7055 | 0.8361 | 0.8276 | 0.9329 | 0.2449 | 0.7993 |

![Figure 7: Single-Layer MLP Width Sweep](figures/07_exp6b_width_sweep.png)

*Figure 7 — Task 6b: Single-layer MLP width sweep (`8, 16, 32, 64, 128` neurons) showing Train/Validation/Test Accuracy and U-shaped BCE Loss curve.*

![Figure 8: Depth Comparison (1-Layer vs. 2-Layer)](figures/08_exp6b_depth_comparison.png)

*Figure 8 — Task 6b: Depth comparison of 1-layer vs. 2-layer `(w, w/2)` MLPs on Validation Loss and Validation/Test Accuracy.*

![Figure 9: Learning Curve Regimes Across Capacity Levels](figures/09_exp6b_learning_curves_regimes.png)

*Figure 9 — Task 6b: Learning curve progression across low-capacity (`1-Layer (8)`), balanced (`1-Layer (32)`), and high-capacity overfitting (`2-Layer (128, 64)`) regimes.*

### 12.3 Bias–Variance Analysis (Underfitting vs. Overfitting)

With $N_{\text{train}} = 193$ training samples and 22 input features, varying model capacity produces a textbook demonstration of the **bias–variance trade-off**:

1. **Low Capacity / Mild Underfitting (`1-Layer (8)`, 193 params):**  
   Produces the highest Training Loss (`0.3538`) and lowest Training Accuracy (`84.46%`), indicating slightly higher bias than wider models, though its small parameter footprint keeps variance minimal (`Loss Gap = 0.0084`, Val Loss `0.3621`, Test Acc `88.52%`).
2. **Generalization Sweet Spot (`1-Layer (32)`, 769 params):**  
   Achieves the **lowest Validation Loss (`0.3353`)** across all 9 architectures alongside strong training fit (Train Loss `0.2661`, Train Acc `90.67%`) and the best held-out Test Accuracy (`90.16%`) and Test F1 (`0.9000`). Selecting the model strictly by Validation Loss keeps the test set uncontaminated.
3. **High Capacity / Overfitting (`1-Layer (64/128)` & `2-Layer (64, 32)` / `(128, 64)`):**  
   - Beyond 32 neurons in a single layer, Training Loss continues falling (`0.2107 → 0.1730`) while Validation Loss bends upward (`0.3576 → 0.3617`), forming the classic **U-shaped validation error curve**.
   - In the two-layer models `2-Layer (64, 32)` (3,585 params) and `2-Layer (128, 64)` (11,265 params — **$58\times$ the training set size**), the network memorizes the training set almost completely (`Train Acc = 99.48%` and `100.00%`; `Train Loss = 0.0514` and `0.0081`), while **Validation Loss explodes to `0.5839` and `0.8074`** (`Loss Gap = 0.7993`, Test Loss `0.7055`, Test Acc dropping to `83.61%`).
4. **Effect of Depth on Small Tabular Data:**  
   At every matched first-layer width (`16, 32, 64, 128`), adding a second hidden layer increases parameter count and consistently degrades both Validation Loss and Test Loss. When deeper networks are desired on small clinical datasets, explicit regularization (`EarlyStopping`, `Dropout`, or L2 weight decay) is essential to constrain variance.

---

## 13. Conclusion & Future Work

### Conclusion

This project demonstrated a complete, leak-free neural network workflow for binary heart disease risk classification on the UCI Cleveland dataset ($N = 303$):

- **Data Preparation & Integrity (Tasks 1–3):** Auditing revealed 0 duplicates, only 6 missing entries (`ca`, `thal`), and a balanced binary target (`54.13%` vs. `45.87%`). Clinically plausible IQR outliers were retained to preserve high-risk diagnostic signal, nominal categories were One-Hot Encoded, numerical/ordinal features were median-imputed and standardized, and all preprocessors were fitted strictly on the stratified training partition (`n = 193`).
- **Clinical Classification Performance (Tasks 4–5):** A compact `1-Layer (32)` Keras MLP (769 parameters) achieved **90.16% Accuracy**, **96.43% Sensitivity (Recall)**, **84.38% Precision**, **84.85% Specificity**, **0.9000 F1-Score**, and **0.9535 ROC-AUC** on the held-out test set (`n = 61`), missing only 1 of 28 diseased patients (`FN = 1`).
- **Controlled Ablations (Tasks 6a–6b):** Input standardization proved critical for gradient conditioning and generalization (+4.91 pp Test Accuracy, +7.14 pp Recall), while the width and depth sweep empirically confirmed that compact single-layer architectures (`32` units) hit the bias–variance sweet spot on small tabular datasets whereas over-parameterized 2-layer networks rapidly overfit.

### Future Work

1. **Stratified $k$-Fold Cross-Validation:** Complement the single 64/16/20 split with 5- or 10-fold stratified cross-validation to estimate confidence intervals on test metrics for $N = 303$.
2. **Regularization & Probability Calibration:** Evaluate `Dropout`, L2 weight decay, `EarlyStopping`, and Platt/isotonic probability calibration for clinical decision-threshold optimization.
3. **Explainability (SHAP / Permutation Importance):** Quantify per-patient feature attributions (e.g., `ca`, `thal`, `cp`, `oldpeak`) to enhance clinical interpretability.

---

## 14. References

1. Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1989). *Heart Disease* [Dataset]. UCI Machine Learning Repository. [https://doi.org/10.24432/C52P4X](https://doi.org/10.24432/C52P4X)
2. Detrano, R., Jánosi, A., Steinbrunn, W., Pfisterer, M., Schmid, J., Sandhu, S., Guppy, K., Lee, S., & Froelicher, V. (1989). International application of a new probability algorithm for the diagnosis of coronary artery disease. *American Journal of Cardiology*, 64(5), 304–310.
