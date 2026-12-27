#!/usr/bin/env python3
"""
Dataset   : UCI Heart Disease Dataset — Cleveland Subset (UCI ID = 45)
Framework : TensorFlow / Keras (Sequential, Dense, BinaryCrossentropy, Adam),
            scikit-learn, Pandas, NumPy, Matplotlib & Seaborn

Usage:
    python heart_disease_mlp.py

Overview:
    - Apply One-Hot Encoding to nominal categories (cp, restecg, slope, thal),
      preserve binary indicators (sex, fbs, exang), and standardize numerical/
      ordinal features (age, trestbps, chol, thalach, oldpeak, ca).
    - Implement a Keras Sequential MLP with ReLU hidden layer(s), Sigmoid output,
      Binary Cross-Entropy loss, and Adam optimizer; inspect model.summary() and
      plot Training vs. Validation Loss and Accuracy curves.
    - Evaluate on the held-out test set with ConfusionMatrixDisplay,
      classification_report, Accuracy, Precision, Recall (Sensitivity),
      Specificity, F1-Score, and ROC-AUC, followed by a clinical discussion of
      False Negatives vs. False Positives.
    - Compare standardized vs. raw unscaled numerical features under fixed
      architecture, hyperparameters, and random seed.
    - Sweep single-layer widths (8, 16, 32, 64, 128) and test two-layer
      architectures (16,8), (32,16), (64,32), (128,64), analyzing underfitting
      vs. overfitting via the bias-variance trade-off.

All 9 figures are saved to `figures/` using a non-interactive Matplotlib backend (`Agg`).
"""

import os
import warnings
from pathlib import Path

# Suppress verbose TensorFlow C++ logs before importing TensorFlow
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for headless CLI execution

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report,
)

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# ==============================================================================
# GLOBAL CONFIGURATION
# ==============================================================================
SEED = 42
EPOCHS = 60
BATCH_SIZE = 16
LEARNING_RATE = 0.001

BASE_DIR = Path(__file__).resolve().parent
FIGURES_DIR = BASE_DIR / "figures"
LOCAL_DATA_PATH = BASE_DIR / "heart+disease" / "processed.cleveland.data"

FEATURE_COLS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal",
]
TARGET_COL = "num"

NUM_CONT_COLS = ["age", "trestbps", "chol", "thalach", "oldpeak"]
NUM_ORD_COLS = ["age", "trestbps", "chol", "thalach", "oldpeak", "ca"]
BINARY_COLS = ["sex", "fbs", "exang"]
NOMINAL_COLS = ["cp", "restecg", "slope", "thal"]

VARIABLE_METADATA = pd.DataFrame(
    [
        ("age",      "Continuous", "Age in years",                                                      "Years"),
        ("sex",      "Binary",     "Biological sex (1 = male; 0 = female)",                             "0 / 1"),
        ("cp",       "Nominal",    "Chest pain type (1=typical, 2=atypical, 3=non-anginal, 4=asymp.)",  "1–4"),
        ("trestbps", "Continuous", "Resting blood pressure on hospital admission",                      "mm Hg"),
        ("chol",     "Continuous", "Serum cholesterol",                                                 "mg/dl"),
        ("fbs",      "Binary",     "Fasting blood sugar > 120 mg/dl (1 = true; 0 = false)",             "0 / 1"),
        ("restecg",  "Nominal",    "Resting ECG results (0=normal, 1=ST-T abnorm., 2=LV hypertrophy)",  "0–2"),
        ("thalach",  "Continuous", "Maximum heart rate achieved during exercise",                       "bpm"),
        ("exang",    "Binary",     "Exercise-induced angina (1 = yes; 0 = no)",                         "0 / 1"),
        ("oldpeak",  "Continuous", "ST depression induced by exercise relative to rest",                "mm"),
        ("slope",    "Nominal",    "Slope of peak exercise ST segment (1=upsloping, 2=flat, 3=down)",   "1–3"),
        ("ca",       "Ordinal",    "Number of major vessels colored by fluoroscopy (0–3)",              "0–3"),
        ("thal",     "Nominal",    "Thalassemia (3 = normal; 6 = fixed defect; 7 = reversible defect)", "3, 6, 7"),
        ("num",      "Target",     "Angiographic heart disease diagnosis (0 = <50%, 1–4 = >50% narrowing)", "0–4"),
    ],
    columns=["Variable", "Semantic Type", "Clinical Description", "Units / Values"],
)


def configure_environment() -> None:
    """Configure global random seeds, pandas display options, and plotting style."""
    tf.keras.utils.set_random_seed(SEED)
    np.random.seed(SEED)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    pd.set_option("display.max_columns", 20)
    pd.set_option("display.width", 140)

    sns.set_theme(style="whitegrid", context="notebook", palette="deep")
    plt.rcParams.update({
        "figure.dpi": 120,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "legend.fontsize": 9,
    })

    print("=" * 80)
    print("Heart Disease Risk Classification with MLP")
    print("=" * 80)
    print(f"NumPy      : {np.__version__}")
    print(f"Pandas     : {pd.__version__}")
    print(f"TensorFlow : {tf.__version__}")
    print(f"Keras      : {keras.__version__}")
    print(f"Global SEED: {SEED}")
    print(f"Figures Dir: {FIGURES_DIR}")


def save_figure(fig: plt.Figure, filename: str) -> Path:
    """Save figure to figures/ directory and close it cleanly."""
    out_path = FIGURES_DIR / filename
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [Saved figure] {out_path.relative_to(BASE_DIR)}")
    return out_path


# ==============================================================================
# DATASET LOADING
# ==============================================================================
def load_heart_disease_dataset() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load UCI Heart Disease (id=45) via ucimlrepo with automatic local fallback."""
    print("\n" + "-" * 80)
    print("0. LOADING UCI HEART DISEASE DATASET (ID = 45)")
    print("-" * 80)
    try:
        from ucimlrepo import fetch_ucirepo

        heart_disease = fetch_ucirepo(id=45)
        X_df = heart_disease.data.features.copy()
        y_df = heart_disease.data.targets.copy()
        print("Loaded dataset directly via ucimlrepo.fetch_ucirepo(id=45).")
        print("\n--- UCI Metadata ---")
        print(heart_disease.metadata)
        print("\n--- UCI Variables ---")
        print(heart_disease.variables.to_string(index=False))
        return X_df, y_df
    except Exception as exc:
        if not LOCAL_DATA_PATH.exists():
            raise FileNotFoundError(
                f"ucimlrepo load failed ({exc}) and local fallback {LOCAL_DATA_PATH} was not found."
            ) from exc
        df_local = pd.read_csv(
            LOCAL_DATA_PATH,
            header=None,
            names=FEATURE_COLS + [TARGET_COL],
            na_values="?",
        )
        X_df = df_local[FEATURE_COLS].copy()
        y_df = df_local[[TARGET_COL]].copy()
        print(f"ucimlrepo unavailable ({type(exc).__name__}: {exc}).")
        print(f"Loaded local UCI Cleveland dataset from: {LOCAL_DATA_PATH}")
        print("\n--- Dataset Metadata (UCI ID = 45, Cleveland) ---")
        print({
            "uci_id": 45,
            "name": "Heart Disease (Cleveland)",
            "num_instances": len(df_local),
            "num_features": len(FEATURE_COLS),
            "target": "num (0 = no disease; 1–4 = presence of heart disease)",
            "doi": "10.24432/C52P4X",
            "creators": ["Andras Janosi", "William Steinbrunn", "Matthias Pfisterer", "Robert Detrano"],
            "year": 1989,
        })
        return X_df, y_df


# ==============================================================================
# TASK 1: INSPECT DATA QUALITY
# ==============================================================================
def run_task1_data_quality(df: pd.DataFrame, X_raw: pd.DataFrame) -> None:
    """Report instances, feature types, missing counts, and raw/binarized class distributions."""
    print("\n" + "=" * 80)
    print("TASK 1 — INSPECT DATA QUALITY")
    print("=" * 80)

    n_instances = len(df)
    n_features = X_raw.shape[1]
    n_duplicates = int(df.duplicated().sum())
    total_missing_cells = int(df.isna().sum().sum())
    rows_with_missing = int(df.isna().any(axis=1).sum())

    print(f"Total instances (patients) : {n_instances}")
    print(f"Predictor features         : {n_features}")
    print(f"Target column              : {TARGET_COL}")
    print(f"Exact duplicate rows       : {n_duplicates}")
    print(
        f"Total missing cells        : {total_missing_cells} "
        f"(across {rows_with_missing} rows, {rows_with_missing / n_instances * 100:.2f}% of dataset)"
    )

    quality_df = VARIABLE_METADATA.copy()
    quality_df["Pandas Dtype"] = [str(df[c].dtype) for c in quality_df["Variable"]]
    quality_df["Unique (non-null)"] = [df[c].nunique(dropna=True) for c in quality_df["Variable"]]
    quality_df["Missing Count"] = [int(df[c].isna().sum()) for c in quality_df["Variable"]]
    quality_df["Missing (%)"] = [round(df[c].isna().mean() * 100, 2) for c in quality_df["Variable"]]
    print("\n--- Feature Taxonomy & Missingness ---")
    print(quality_df.to_string(index=False))

    y_multiclass = df[TARGET_COL].astype(int)
    y_binary = (y_multiclass > 0).astype(int)

    raw_dist = y_multiclass.value_counts().sort_index()
    raw_pct = (raw_dist / len(y_multiclass) * 100).round(2)
    bin_dist = y_binary.value_counts().sort_index()
    bin_pct = (bin_dist / len(y_binary) * 100).round(2)

    print("\n--- Raw Target Distribution (num: 0–4) ---")
    print(pd.DataFrame({"Count": raw_dist, "Percentage (%)": raw_pct}).to_string())

    print("\n--- Binarized Target Distribution (0 = No Disease, 1 = Heart Disease) ---")
    bin_summary = pd.DataFrame({
        "Class": ["0 — No Heart Disease (num = 0)", "1 — Heart Disease Present (num >= 1)"],
        "Count": bin_dist.values,
        "Percentage (%)": bin_pct.values,
    })
    print(bin_summary.to_string(index=False))

    # Plot 01: Raw (0-4) and Binarized (0 vs 1) Class Distributions
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    colors_raw = ["#2b8cbe", "#fdae6b", "#fd8d3c", "#e6550d", "#a63603"]
    bars1 = axes[0].bar(
        raw_dist.index.astype(str), raw_dist.values, color=colors_raw, edgecolor="black", linewidth=0.7
    )
    axes[0].set_title("Raw Target Distribution (num: 0–4)")
    axes[0].set_xlabel("Angiographic Severity Class (num)")
    axes[0].set_ylabel("Number of Patients")
    axes[0].set_ylim(0, max(raw_dist.values) * 1.18)
    for bar, cnt, pct in zip(bars1, raw_dist.values, raw_pct.values):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            cnt + 3,
            f"{cnt}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    colors_bin = ["#2b8cbe", "#d95f0e"]
    labels_bin = ["0: No Disease\n(num = 0)", "1: Heart Disease\n(num ≥ 1)"]
    bars2 = axes[1].bar(
        labels_bin, bin_dist.values, color=colors_bin, edgecolor="black", linewidth=0.7, width=0.55
    )
    axes[1].set_title("Binarized Target Distribution (Binary Classification)")
    axes[1].set_xlabel("Diagnostic Class")
    axes[1].set_ylabel("Number of Patients")
    axes[1].set_ylim(0, max(bin_dist.values) * 1.18)
    for bar, cnt, pct in zip(bars2, bin_dist.values, bin_pct.values):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            cnt + 3,
            f"{cnt}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    plt.tight_layout()
    save_figure(fig, "01_class_distribution.png")


# ==============================================================================
# TASK 2: MISSING VALUES & NOISE / OUTLIER ANALYSIS
# ==============================================================================
def run_task2_outliers_and_missing(df: pd.DataFrame) -> None:
    """Inspect missing rows, summary stats, IQR outlier analysis, boxplots, and histograms."""
    print("\n" + "=" * 80)
    print("TASK 2 — MISSING VALUES & NOISE / OUTLIER ANALYSIS")
    print("=" * 80)

    print("Rows containing missing values (ca or thal):")
    print(df[df.isna().any(axis=1)].to_string())

    summary_stats = df[NUM_CONT_COLS + ["ca"]].describe().T
    summary_stats["skewness"] = df[NUM_CONT_COLS + ["ca"]].skew()
    summary_stats = summary_stats[
        ["count", "mean", "std", "min", "25%", "50%", "75%", "max", "skewness"]
    ].round(2)
    print("\n--- Numerical Feature Summary Statistics ---")
    print(summary_stats.to_string())

    iqr_rows = []
    for col in NUM_CONT_COLS:
        s = df[col].dropna()
        q1 = s.quantile(0.25)
        q3 = s.quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        outliers = s[(s < lower) | (s > upper)]
        iqr_rows.append({
            "Feature": col,
            "Q1": round(q1, 2),
            "Q3": round(q3, 2),
            "IQR": round(iqr, 2),
            "Lower Fence (Q1 - 1.5*IQR)": round(lower, 2),
            "Upper Fence (Q3 + 1.5*IQR)": round(upper, 2),
            "Outlier Count": int(len(outliers)),
            "Outlier (%)": round(len(outliers) / len(s) * 100, 2),
            "Flagged Values": sorted([round(float(v), 2) for v in outliers.values]),
        })

    iqr_df = pd.DataFrame(iqr_rows)
    print("\n--- IQR Outlier Analysis (Continuous Numerical Features) ---")
    print(iqr_df.to_string(index=False))

    # Plot 02: Boxplots with jittered stripplot overlay
    fig, axes = plt.subplots(1, 5, figsize=(16, 4.5))
    palette_box = ["#4c72b0", "#dd8452", "#55a868", "#c44e52", "#8172b3"]

    for ax, col, color in zip(axes, NUM_CONT_COLS, palette_box):
        sns.boxplot(y=df[col], ax=ax, color=color, width=0.45, boxprops=dict(alpha=0.65), fliersize=0)
        sns.stripplot(y=df[col], ax=ax, color="black", alpha=0.35, size=3.2, jitter=0.18)
        q1, q3 = df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        out_vals = df.loc[(df[col] < lower) | (df[col] > upper), col]
        if len(out_vals) > 0:
            ax.scatter(
                np.zeros(len(out_vals)),
                out_vals,
                color="crimson",
                s=38,
                zorder=5,
                edgecolors="white",
                linewidth=0.6,
                label=f"IQR outliers ({len(out_vals)})",
            )
            ax.legend(loc="best", fontsize=8, frameon=True)
        ax.set_title(col)
        ax.set_ylabel("")

    fig.suptitle(
        "Boxplots with Jitter Overlay & IQR Outlier Identification (Continuous Features)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    save_figure(fig, "02_boxplots_iqr_outliers.png")

    # Plot 03: Histograms + KDE stratified by binary heart disease status
    df_plot = df.copy()
    df_plot["Diagnosis"] = np.where(df_plot[TARGET_COL] > 0, "Heart Disease (1)", "No Disease (0)")

    fig, axes = plt.subplots(1, 5, figsize=(16, 3.8))
    for ax, col in zip(axes, NUM_CONT_COLS):
        sns.histplot(
            data=df_plot,
            x=col,
            hue="Diagnosis",
            kde=True,
            stat="density",
            common_norm=False,
            alpha=0.35,
            ax=ax,
            palette={"No Disease (0)": "#2b8cbe", "Heart Disease (1)": "#d95f0e"},
            legend=(col == NUM_CONT_COLS[-1]),
        )
        ax.set_title(f"{col} (skew={df[col].skew():.2f})")
        ax.set_ylabel("Density" if col == NUM_CONT_COLS[0] else "")

    fig.suptitle(
        "Distribution of Continuous Numerical Features by Diagnosis Class",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    save_figure(fig, "03_feature_histograms_by_class.png")

    print(
        "\nClinical Justification: All flagged IQR outliers (e.g., chol=564 mg/dl, trestbps=200 mm Hg, "
        "thalach=71 bpm, oldpeak=6.2 mm) are physiologically plausible high-risk clinical readings rather "
        "than corrupted entries. All outliers are retained and handled via StandardScaler fitted on Train."
    )


# ==============================================================================
# TASK 3: CATEGORICAL ENCODING & LEAK-FREE STRATIFIED SPLIT
# ==============================================================================
def run_task3_preprocess_and_split(df: pd.DataFrame) -> dict:
    """Stratified 64/16/20 split BEFORE fitting imputers, One-Hot encoders, and scalers."""
    print("\n" + "=" * 80)
    print("TASK 3 — CATEGORICAL ENCODING & LEAK-FREE STRATIFIED SPLIT")
    print("=" * 80)

    y = (df[TARGET_COL] > 0).astype(int).values
    X = df[FEATURE_COLS].copy()

    # Stratified split BEFORE any fitting (zero data leakage)
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=SEED
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=0.20, stratify=y_trainval, random_state=SEED
    )

    split_summary = pd.DataFrame([
        {
            "Split": "Train",
            "Samples": len(y_train),
            "Proportion (%)": round(len(y_train) / len(y) * 100, 1),
            "Class 0 (No Disease)": int((y_train == 0).sum()),
            "Class 1 (Disease)": int((y_train == 1).sum()),
            "Positive Rate (%)": round(y_train.mean() * 100, 2),
        },
        {
            "Split": "Validation",
            "Samples": len(y_val),
            "Proportion (%)": round(len(y_val) / len(y) * 100, 1),
            "Class 0 (No Disease)": int((y_val == 0).sum()),
            "Class 1 (Disease)": int((y_val == 1).sum()),
            "Positive Rate (%)": round(y_val.mean() * 100, 2),
        },
        {
            "Split": "Test",
            "Samples": len(y_test),
            "Proportion (%)": round(len(y_test) / len(y) * 100, 1),
            "Class 0 (No Disease)": int((y_test == 0).sum()),
            "Class 1 (Disease)": int((y_test == 1).sum()),
            "Positive Rate (%)": round(y_test.mean() * 100, 2),
        },
    ])
    print("--- Stratified Train / Validation / Test Split Summary ---")
    print(split_summary.to_string(index=False))

    numeric_scaled_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    numeric_unscaled_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
    ])
    binary_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
    ])
    nominal_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    preprocessor_scaled = ColumnTransformer(
        transformers=[
            ("num", numeric_scaled_pipe, NUM_ORD_COLS),
            ("bin", binary_pipe, BINARY_COLS),
            ("nom", nominal_pipe, NOMINAL_COLS),
        ],
        verbose_feature_names_out=False,
    )
    preprocessor_unscaled = ColumnTransformer(
        transformers=[
            ("num", numeric_unscaled_pipe, NUM_ORD_COLS),
            ("bin", binary_pipe, BINARY_COLS),
            ("nom", nominal_pipe, NOMINAL_COLS),
        ],
        verbose_feature_names_out=False,
    )

    # Fit ONLY on X_train
    X_train_scaled = preprocessor_scaled.fit_transform(X_train).astype(np.float32)
    X_val_scaled = preprocessor_scaled.transform(X_val).astype(np.float32)
    X_test_scaled = preprocessor_scaled.transform(X_test).astype(np.float32)

    X_train_unscaled = preprocessor_unscaled.fit_transform(X_train).astype(np.float32)
    X_val_unscaled = preprocessor_unscaled.transform(X_val).astype(np.float32)
    X_test_unscaled = preprocessor_unscaled.transform(X_test).astype(np.float32)

    feature_names_out = list(preprocessor_scaled.get_feature_names_out())
    print("\nTransformed feature matrix shapes (Scaled):")
    print(f"  X_train_scaled : {X_train_scaled.shape}  | NaNs: {np.isnan(X_train_scaled).sum()}")
    print(f"  X_val_scaled   : {X_val_scaled.shape}    | NaNs: {np.isnan(X_val_scaled).sum()}")
    print(f"  X_test_scaled  : {X_test_scaled.shape}   | NaNs: {np.isnan(X_test_scaled).sum()}")
    print(f"Encoded feature names ({len(feature_names_out)} total): {feature_names_out}")

    train_num_check = pd.DataFrame(X_train_scaled[:, : len(NUM_ORD_COLS)], columns=NUM_ORD_COLS)
    print("\nStandardization verification on X_train_scaled numerical features (Mean ≈ 0, Std ≈ 1):")
    print(
        pd.DataFrame({
            "Train Mean": train_num_check.mean().round(4),
            "Train Std": train_num_check.std(ddof=0).round(4),
        }).T.to_string()
    )

    return {
        "X_train_scaled": X_train_scaled,
        "X_val_scaled": X_val_scaled,
        "X_test_scaled": X_test_scaled,
        "X_train_unscaled": X_train_unscaled,
        "X_val_unscaled": X_val_unscaled,
        "X_test_unscaled": X_test_unscaled,
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test,
        "feature_names_out": feature_names_out,
    }


# ==============================================================================
# MODEL BUILDER & EVALUATION HELPERS
# ==============================================================================
def build_mlp(
    input_dim: int,
    hidden_units: tuple[int, ...] = (32,),
    learning_rate: float = LEARNING_RATE,
    seed: int = SEED,
) -> keras.Model:
    """Build and compile a reproducible Keras Sequential feedforward MLP for binary classification."""
    keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)

    model = keras.Sequential(name="HeartDisease_MLP")
    model.add(layers.Input(shape=(input_dim,), name="input_features"))
    for idx, units in enumerate(hidden_units, start=1):
        model.add(layers.Dense(units, activation="relu", name=f"hidden_{idx}"))
    model.add(layers.Dense(1, activation="sigmoid", name="output_prob"))

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def compute_binary_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict:
    """Compute binary classification and clinical screening metrics."""
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "Specificity": specificity,
        "F1-Score": f1_score(y_true, y_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_true, y_prob),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
        "cm": cm,
        "y_pred": y_pred,
    }


# ==============================================================================
# TASK 4: BUILD & TRAIN BASELINE FEEDFORWARD MLP
# ==============================================================================
def run_task4_train_baseline_mlp(data: dict) -> tuple[keras.Model, keras.callbacks.History]:
    """Build, summarize, train, and plot learning curves for the baseline 32-unit MLP."""
    print("\n" + "=" * 80)
    print("TASK 4 — BUILD & TRAIN FEEDFORWARD MLP (32 ReLU)")
    print("=" * 80)

    baseline_model = build_mlp(
        input_dim=data["X_train_scaled"].shape[1], hidden_units=(32,), seed=SEED
    )
    baseline_model.summary()

    baseline_history = baseline_model.fit(
        data["X_train_scaled"],
        data["y_train"],
        validation_data=(data["X_val_scaled"], data["y_val"]),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        verbose=0,
    )

    hist = baseline_history.history
    print(
        f"\nFinal Epoch ({EPOCHS}) — Train Loss: {hist['loss'][-1]:.4f}, "
        f"Train Acc: {hist['accuracy'][-1]:.4f} | "
        f"Val Loss: {hist['val_loss'][-1]:.4f}, Val Acc: {hist['val_accuracy'][-1]:.4f}"
    )

    # Plot 04: Training vs Validation Loss and Accuracy
    epochs_range = range(1, len(hist["loss"]) + 1)
    best_val_epoch = int(np.argmin(hist["val_loss"])) + 1
    best_val_loss = min(hist["val_loss"])

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5))

    axes[0].plot(epochs_range, hist["loss"], label="Training Loss", linewidth=2, color="#1f77b4")
    axes[0].plot(epochs_range, hist["val_loss"], label="Validation Loss", linewidth=2, color="#d95f0e")
    axes[0].axvline(
        best_val_epoch,
        color="gray",
        linestyle="--",
        alpha=0.75,
        label=f"Min Val Loss (Epoch {best_val_epoch}: {best_val_loss:.3f})",
    )
    axes[0].set_title("Baseline MLP (32 ReLU) — Binary Cross-Entropy Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss (BCE)")
    axes[0].legend()

    axes[1].plot(epochs_range, hist["accuracy"], label="Training Accuracy", linewidth=2, color="#1f77b4")
    axes[1].plot(epochs_range, hist["val_accuracy"], label="Validation Accuracy", linewidth=2, color="#d95f0e")
    axes[1].axvline(
        best_val_epoch,
        color="gray",
        linestyle="--",
        alpha=0.75,
        label=f"Min Val Loss Epoch ({best_val_epoch})",
    )
    axes[1].set_title("Baseline MLP (32 ReLU) — Classification Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_ylim(0.45, 1.02)
    axes[1].legend()

    plt.tight_layout()
    save_figure(fig, "04_baseline_mlp_learning_curves.png")

    return baseline_model, baseline_history


# ==============================================================================
# TASK 5: CONFUSION MATRIX, METRICS & CLINICAL SCREENING EVALUATION
# ==============================================================================
def run_task5_evaluate_test_set(baseline_model: keras.Model, data: dict) -> dict:
    """Evaluate baseline MLP on untouched held-out test set and plot confusion matrix + ROC."""
    print("\n" + "=" * 80)
    print("TASK 5 — TEST SET EVALUATION, CONFUSION MATRIX & CLINICAL METRICS")
    print("=" * 80)

    X_test_scaled, y_test = data["X_test_scaled"], data["y_test"]
    test_loss, test_acc = baseline_model.evaluate(X_test_scaled, y_test, verbose=0)
    y_test_prob = baseline_model.predict(X_test_scaled, verbose=0).ravel()
    test_metrics = compute_binary_metrics(y_test, y_test_prob, threshold=0.5)

    metrics_table = pd.DataFrame([{
        "Test Loss": round(test_loss, 4),
        "Accuracy": round(test_metrics["Accuracy"], 4),
        "Precision": round(test_metrics["Precision"], 4),
        "Recall (Sensitivity)": round(test_metrics["Recall"], 4),
        "Specificity": round(test_metrics["Specificity"], 4),
        "F1-Score": round(test_metrics["F1-Score"], 4),
        "ROC-AUC": round(test_metrics["ROC-AUC"], 4),
    }])
    print(metrics_table.to_string(index=False))

    print("\n--- Scikit-Learn Classification Report (Test Set) ---")
    print(
        classification_report(
            y_test,
            test_metrics["y_pred"],
            target_names=["No Disease (0)", "Heart Disease (1)"],
            digits=3,
        )
    )
    print(
        f"Confusion Matrix Breakdown: TN={test_metrics['TN']}, FP={test_metrics['FP']}, "
        f"FN={test_metrics['FN']}, TP={test_metrics['TP']}"
    )

    # Plot 05: Confusion Matrix & ROC Curve
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    disp = ConfusionMatrixDisplay(
        confusion_matrix=test_metrics["cm"],
        display_labels=["No Disease (0)", "Heart Disease (1)"],
    )
    disp.plot(cmap="Blues", ax=axes[0], colorbar=False, values_format="d")
    axes[0].set_title("Test Set Confusion Matrix (Threshold = 0.50)")
    axes[0].grid(False)

    cell_roles = [["(TN)", "(FP)"], ["(FN)", "(TP)"]]
    cm_vals = test_metrics["cm"]
    thresh_color = cm_vals.max() / 2.0
    for i in range(2):
        for j in range(2):
            txt_color = "white" if cm_vals[i, j] > thresh_color else "black"
            axes[0].text(
                j, i + 0.24, cell_roles[i][j], ha="center", va="center",
                fontsize=9, color=txt_color, fontweight="bold"
            )

    fpr, tpr, _ = roc_curve(y_test, y_test_prob)
    axes[1].plot(
        fpr, tpr, color="#d95f0e", linewidth=2.2,
        label=f"Baseline MLP (AUC = {test_metrics['ROC-AUC']:.3f})"
    )
    axes[1].plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random Classifier (AUC = 0.500)")
    axes[1].set_title("Test Set Receiver Operating Characteristic (ROC) Curve")
    axes[1].set_xlabel("False Positive Rate (1 − Specificity)")
    axes[1].set_ylabel("True Positive Rate (Sensitivity / Recall)")
    axes[1].legend(loc="lower right")

    plt.tight_layout()
    save_figure(fig, "05_confusion_matrix_and_roc.png")

    return test_metrics


# ==============================================================================
# TASK 6a: CONTROLLED EXPERIMENT — INPUT STANDARDIZATION
# ==============================================================================
def run_task6a_standardization_experiment(
    baseline_model: keras.Model,
    baseline_history: keras.callbacks.History,
    data: dict,
) -> pd.DataFrame:
    """Compare Standardized vs. Unscaled numerical inputs under fixed architecture and seed."""
    print("\n" + "=" * 80)
    print("TASK 6a — CONTROLLED EXPERIMENT: EFFECT OF INPUT STANDARDIZATION")
    print("=" * 80)

    unscaled_model = build_mlp(
        input_dim=data["X_train_unscaled"].shape[1], hidden_units=(32,), seed=SEED
    )
    unscaled_history = unscaled_model.fit(
        data["X_train_unscaled"],
        data["y_train"],
        validation_data=(data["X_val_unscaled"], data["y_val"]),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        verbose=0,
    )

    exp6a_rows = []
    for label, mdl, X_tr, X_va, X_te in [
        (
            "Standardized (StandardScaler)",
            baseline_model,
            data["X_train_scaled"],
            data["X_val_scaled"],
            data["X_test_scaled"],
        ),
        (
            "Unscaled (Raw Numerical)",
            unscaled_model,
            data["X_train_unscaled"],
            data["X_val_unscaled"],
            data["X_test_unscaled"],
        ),
    ]:
        tr_loss, tr_acc = mdl.evaluate(X_tr, data["y_train"], verbose=0)
        va_loss, va_acc = mdl.evaluate(X_va, data["y_val"], verbose=0)
        te_loss, _ = mdl.evaluate(X_te, data["y_test"], verbose=0)
        te_prob = mdl.predict(X_te, verbose=0).ravel()
        m = compute_binary_metrics(data["y_test"], te_prob)
        exp6a_rows.append({
            "Input Preprocessing": label,
            "Train Loss": round(tr_loss, 4),
            "Train Acc": round(tr_acc, 4),
            "Val Loss": round(va_loss, 4),
            "Val Acc": round(va_acc, 4),
            "Test Loss": round(te_loss, 4),
            "Test Acc": round(m["Accuracy"], 4),
            "Precision": round(m["Precision"], 4),
            "Recall": round(m["Recall"], 4),
            "Specificity": round(m["Specificity"], 4),
            "F1-Score": round(m["F1-Score"], 4),
            "ROC-AUC": round(m["ROC-AUC"], 4),
        })

    exp6a_df = pd.DataFrame(exp6a_rows)
    print(exp6a_df.to_string(index=False))

    # Plot 06: Loss curves + Test Metrics grouped bar chart
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    ep = range(1, EPOCHS + 1)

    axes[0].plot(ep, baseline_history.history["loss"], color="#1f77b4", linewidth=2, label="Scaled — Train Loss")
    axes[0].plot(
        ep, baseline_history.history["val_loss"], color="#1f77b4", linewidth=2, linestyle="--", label="Scaled — Val Loss"
    )
    axes[0].plot(ep, unscaled_history.history["loss"], color="#d95f0e", linewidth=2, label="Unscaled — Train Loss")
    axes[0].plot(
        ep, unscaled_history.history["val_loss"], color="#d95f0e", linewidth=2, linestyle="--", label="Unscaled — Val Loss"
    )
    axes[0].set_title("Training & Validation Loss: Scaled vs. Unscaled Inputs")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Binary Cross-Entropy Loss")
    axes[0].legend()

    metric_cols = ["Test Acc", "Precision", "Recall", "Specificity", "F1-Score", "ROC-AUC"]
    x_idx = np.arange(len(metric_cols))
    width = 0.35

    vals_scaled = exp6a_df.loc[0, metric_cols].values.astype(float)
    vals_unscaled = exp6a_df.loc[1, metric_cols].values.astype(float)

    b1 = axes[1].bar(
        x_idx - width / 2, vals_scaled, width, label="Standardized (StandardScaler)",
        color="#1f77b4", edgecolor="black", linewidth=0.6
    )
    b2 = axes[1].bar(
        x_idx + width / 2, vals_unscaled, width, label="Unscaled (Raw Numerical)",
        color="#d95f0e", edgecolor="black", linewidth=0.6
    )

    axes[1].set_title("Test Set Performance: Standardized vs. Unscaled Inputs")
    axes[1].set_xticks(x_idx)
    axes[1].set_xticklabels(metric_cols, rotation=15)
    axes[1].set_ylabel("Score")
    axes[1].set_ylim(0.0, 1.12)
    axes[1].legend(loc="lower right")

    for bar in list(b1) + list(b2):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.015,
            f"{bar.get_height():.2f}",
            ha="center",
            va="bottom",
            fontsize=8,
            fontweight="bold",
        )

    plt.tight_layout()
    save_figure(fig, "06_exp6a_standardization_comparison.png")

    return exp6a_df


# ==============================================================================
# TASK 6b: CONTROLLED EXPERIMENT — HIDDEN LAYER NEURONS (WIDTH) & DEPTH
# ==============================================================================
def run_task6b_architecture_experiment(data: dict) -> pd.DataFrame:
    """Sweep hidden layer widths (8..128) and test 2-layer depths to analyze bias-variance."""
    print("\n" + "=" * 80)
    print("TASK 6b — CONTROLLED EXPERIMENT: HIDDEN LAYER WIDTH & DEPTH SWEEP")
    print("=" * 80)

    architectures = [
        ("1-Layer (8)",       (8,),       1),
        ("1-Layer (16)",      (16,),      1),
        ("1-Layer (32)",      (32,),      1),
        ("1-Layer (64)",      (64,),      1),
        ("1-Layer (128)",     (128,),     1),
        ("2-Layer (16, 8)",   (16, 8),    2),
        ("2-Layer (32, 16)",  (32, 16),   2),
        ("2-Layer (64, 32)",  (64, 32),   2),
        ("2-Layer (128, 64)", (128, 64),  2),
    ]

    X_tr, y_tr = data["X_train_scaled"], data["y_train"]
    X_va, y_va = data["X_val_scaled"], data["y_val"]
    X_te, y_te = data["X_test_scaled"], data["y_test"]

    exp6b_rows = []
    exp6b_histories = {}

    for name, units, depth in architectures:
        mdl = build_mlp(input_dim=X_tr.shape[1], hidden_units=units, seed=SEED)
        hist = mdl.fit(
            X_tr, y_tr,
            validation_data=(X_va, y_va),
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            verbose=0,
        )
        exp6b_histories[name] = hist.history

        tr_loss, tr_acc = mdl.evaluate(X_tr, y_tr, verbose=0)
        va_loss, va_acc = mdl.evaluate(X_va, y_va, verbose=0)
        te_loss, _ = mdl.evaluate(X_te, y_te, verbose=0)
        te_prob = mdl.predict(X_te, verbose=0).ravel()
        m = compute_binary_metrics(y_te, te_prob)

        exp6b_rows.append({
            "Architecture": name,
            "Depth": depth,
            "First-Layer Width": units[0],
            "Trainable Params": int(mdl.count_params()),
            "Train Loss": round(tr_loss, 4),
            "Train Acc": round(tr_acc, 4),
            "Val Loss": round(va_loss, 4),
            "Val Acc": round(va_acc, 4),
            "Test Loss": round(te_loss, 4),
            "Test Acc": round(m["Accuracy"], 4),
            "Test F1": round(m["F1-Score"], 4),
            "Test AUC": round(m["ROC-AUC"], 4),
            "Acc Gap (Tr−Val)": round(tr_acc - va_acc, 4),
            "Loss Gap (Val−Tr)": round(va_loss - tr_loss, 4),
        })

    exp6b_df = pd.DataFrame(exp6b_rows)
    print(exp6b_df.to_string(index=False))

    # Plot 07: Single-Layer Width Sweep (8, 16, 32, 64, 128)
    df_1L = exp6b_df[exp6b_df["Depth"] == 1].copy()
    widths = df_1L["First-Layer Width"].values
    x_pos = np.arange(len(widths))

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))

    axes[0].plot(x_pos, df_1L["Train Acc"], marker="o", linewidth=2, label="Train Accuracy", color="#1f77b4")
    axes[0].plot(x_pos, df_1L["Val Acc"], marker="s", linewidth=2, label="Validation Accuracy", color="#d95f0e")
    axes[0].plot(x_pos, df_1L["Test Acc"], marker="^", linewidth=2, linestyle="--", label="Test Accuracy", color="#2ca02c")
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels([str(w) for w in widths])
    axes[0].set_title("1-Layer MLP: Accuracy vs. Hidden Layer Neurons")
    axes[0].set_xlabel("Hidden Layer Neurons")
    axes[0].set_ylabel("Accuracy")
    axes[0].set_ylim(0.70, 1.03)
    axes[0].legend()

    axes[1].plot(x_pos, df_1L["Train Loss"], marker="o", linewidth=2, label="Train Loss", color="#1f77b4")
    axes[1].plot(x_pos, df_1L["Val Loss"], marker="s", linewidth=2, label="Validation Loss", color="#d95f0e")
    axes[1].plot(x_pos, df_1L["Test Loss"], marker="^", linewidth=2, linestyle="--", label="Test Loss", color="#2ca02c")
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels([str(w) for w in widths])
    axes[1].set_title("1-Layer MLP: BCE Loss vs. Hidden Layer Neurons")
    axes[1].set_xlabel("Hidden Layer Neurons")
    axes[1].set_ylabel("Binary Cross-Entropy Loss")
    axes[1].legend()

    plt.tight_layout()
    save_figure(fig, "07_exp6b_width_sweep.png")

    # Plot 08: 1-Layer vs 2-Layer Depth Comparison
    matched_widths = [16, 32, 64, 128]
    df_1L_m = exp6b_df[(exp6b_df["Depth"] == 1) & (exp6b_df["First-Layer Width"].isin(matched_widths))]
    df_2L_m = exp6b_df[(exp6b_df["Depth"] == 2) & (exp6b_df["First-Layer Width"].isin(matched_widths))]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    xm = np.arange(len(matched_widths))
    w_bar = 0.35

    b1 = axes[0].bar(
        xm - w_bar / 2, df_1L_m["Val Loss"].values, w_bar,
        label="1 Hidden Layer", color="#1f77b4", edgecolor="black", linewidth=0.6
    )
    b2 = axes[0].bar(
        xm + w_bar / 2, df_2L_m["Val Loss"].values, w_bar,
        label="2 Hidden Layers (w, w/2)", color="#d95f0e", edgecolor="black", linewidth=0.6
    )
    axes[0].set_xticks(xm)
    axes[0].set_xticklabels([f"{w} vs ({w},{w // 2})" for w in matched_widths])
    axes[0].set_title("Depth Comparison: Validation Loss (1-Layer vs. 2-Layer)")
    axes[0].set_xlabel("Architecture Width")
    axes[0].set_ylabel("Validation BCE Loss")
    axes[0].legend()
    for bar in list(b1) + list(b2):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.012,
            f"{bar.get_height():.2f}",
            ha="center",
            va="bottom",
            fontsize=8,
            fontweight="bold",
        )

    axes[1].bar(
        xm - w_bar / 2, df_1L_m["Val Acc"].values, w_bar,
        label="1-Layer Val Acc", color="#1f77b4", edgecolor="black", linewidth=0.6
    )
    axes[1].bar(
        xm + w_bar / 2, df_2L_m["Val Acc"].values, w_bar,
        label="2-Layer Val Acc", color="#d95f0e", edgecolor="black", linewidth=0.6
    )
    axes[1].plot(xm - w_bar / 2, df_1L_m["Test Acc"].values, "ko", markersize=5, label="Test Acc (markers)")
    axes[1].plot(xm + w_bar / 2, df_2L_m["Test Acc"].values, "ko", markersize=5)
    axes[1].set_xticks(xm)
    axes[1].set_xticklabels([f"{w} vs ({w},{w // 2})" for w in matched_widths])
    axes[1].set_title("Depth Comparison: Validation & Test Accuracy (1-Layer vs. 2-Layer)")
    axes[1].set_xlabel("Architecture Width")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_ylim(0.65, 1.02)
    axes[1].legend(loc="lower right")

    plt.tight_layout()
    save_figure(fig, "08_exp6b_depth_comparison.png")

    # Plot 09: Representative Learning Curves (Small vs Balanced vs High-Capacity Overfitting)
    rep_names = ["1-Layer (8)", "1-Layer (32)", "2-Layer (128, 64)"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
    ep = range(1, EPOCHS + 1)

    for ax, rname in zip(axes, rep_names):
        h = exp6b_histories[rname]
        params = exp6b_df.loc[exp6b_df["Architecture"] == rname, "Trainable Params"].values[0]
        ax.plot(ep, h["loss"], label="Train Loss", linewidth=2, color="#1f77b4")
        ax.plot(ep, h["val_loss"], label="Val Loss", linewidth=2, color="#d95f0e")
        ax.set_title(f"{rname}\n({params:,} trainable params)")
        ax.set_xlabel("Epoch")
        if ax is axes[0]:
            ax.set_ylabel("Binary Cross-Entropy Loss")
        ax.legend()

    fig.suptitle(
        "Learning Curve Progression: Low Capacity vs. Balanced vs. High-Capacity Overfitting",
        fontsize=13,
        fontweight="bold",
        y=1.03,
    )
    plt.tight_layout()
    save_figure(fig, "09_exp6b_learning_curves_regimes.png")

    return exp6b_df


# ==============================================================================
# MAIN ENTRY POINT
# ==============================================================================
def main() -> None:
    configure_environment()
    X_raw, y_raw_df = load_heart_disease_dataset()
    df = pd.concat([X_raw, y_raw_df], axis=1)

    run_task1_data_quality(df, X_raw)
    run_task2_outliers_and_missing(df)
    data = run_task3_preprocess_and_split(df)
    baseline_model, baseline_history = run_task4_train_baseline_mlp(data)
    run_task5_evaluate_test_set(baseline_model, data)
    run_task6a_standardization_experiment(baseline_model, baseline_history, data)
    run_task6b_architecture_experiment(data)

    print("\n" + "=" * 80)
    print("Pipeline completed successfully. All 9 figures saved to:", FIGURES_DIR)
    print("=" * 80)


if __name__ == "__main__":
    main()
