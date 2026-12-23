"""ROC analysis, 95% recall operating point selection, and result visualization."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from skimage.feature import hog, local_binary_pattern
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


FEATURE_LABELS = {
    "hog": "HOG",
    "lbp": "LBP",
    "hist_stats": "Histogram Stats",
    "combined": "Combined (HOG+LBP+Hist)",
}

FEATURE_COLORS = {
    "hog": "#1f77b4",
    "lbp": "#ff7f0e",
    "hist_stats": "#2ca02c",
    "combined": "#d62728",
}

# Official MedMNIST v2 PneumoniaMNIST 28x28 ResNet-18 / ResNet-50 AUC benchmarks
# Source: Yang et al., "MedMNIST v2 - A large-scale lightweight benchmark for 2D and 3D biomedical image classification", Scientific Data (2023)
MEDMNIST_DL_BASELINES = {
    "ResNet-18 (28x28)": 0.944,
    "ResNet-50 (28x28)": 0.962,
}


def find_operating_point_for_recall(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    target_recall: float = 0.95,
) -> Dict:
    """Find the threshold achieving >= target_recall with maximum specificity (1 - FPR)."""
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    valid_idx = np.where(tpr >= target_recall)[0]
    if len(valid_idx) == 0:
        best_idx = int(np.argmax(tpr))
    else:
        # Among thresholds with TPR >= target_recall, pick lowest FPR (highest specificity)
        best_idx = int(valid_idx[np.argmin(fpr[valid_idx])])

    threshold = float(thresholds[best_idx])
    y_pred = (y_prob >= threshold).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    return {
        "threshold": threshold,
        "recall": float(recall_score(y_true, y_pred)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0,
        "fpr": float(fp / (tn + fp)) if (tn + fp) > 0 else 0.0,
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "roc_fpr_point": float(fpr[best_idx]),
        "roc_tpr_point": float(tpr[best_idx]),
    }


def evaluate_and_save_results(
    results_records: List[Dict],
    X_test_imgs: np.ndarray,
    y_test: np.ndarray,
    output_dir: str | Path = "results",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Save numerical tables and generate all publication figures in results/."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    summary_rows = []
    op_rows = []

    for rec in results_records:
        auc_val = float(roc_auc_score(y_test, rec["test_probs"]))
        op = find_operating_point_for_recall(y_test, rec["test_probs"], target_recall=0.95)
        rec["test_auc"] = auc_val
        rec["op_95"] = op

        summary_rows.append(
            {
                "Classifier": rec["classifier"],
                "Feature Set": FEATURE_LABELS[rec["feature_set"]],
                "Feature Dim": rec["feature_dim"],
                "Val AUC": round(rec["val_auc"], 4),
                "Test AUC": round(auc_val, 4),
                "Accuracy@0.5": round(float(accuracy_score(y_test, (rec["test_probs"] >= 0.5).astype(int))), 4),
            }
        )

        op_rows.append(
            {
                "Classifier": rec["classifier"],
                "Feature Set": FEATURE_LABELS[rec["feature_set"]],
                "Threshold": round(op["threshold"], 4),
                "Recall": round(op["recall"], 4),
                "Specificity": round(op["specificity"], 4),
                "FPR": round(op["fpr"], 4),
                "Precision": round(op["precision"], 4),
                "F1": round(op["f1"], 4),
                "Accuracy": round(op["accuracy"], 4),
                "TP": op["tp"],
                "FP": op["fp"],
                "TN": op["tn"],
                "FN": op["fn"],
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    op_df = pd.DataFrame(op_rows)

    summary_df.to_csv(out / "results_summary.csv", index=False)
    op_df.to_csv(out / "operating_points_95_recall.csv", index=False)

    _plot_roc_curves(results_records, y_test, out / "roc_curves.png")
    _plot_auc_comparison(summary_df, out / "auc_comparison.png")
    _plot_confusion_matrices(results_records, out / "confusion_matrices_95_recall.png")
    _plot_sample_features(X_test_imgs, y_test, out / "sample_images_and_features.png")

    return summary_df, op_df


def _plot_roc_curves(records: List[Dict], y_test: np.ndarray, save_path: Path) -> None:
    """Plot 2-panel ROC curves (SVM & Random Forest) with 95% recall operating points."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), dpi=300, sharey=True)
    classifiers = ["SVM (RBF)", "Random Forest"]

    for ax, clf_name in zip(axes, classifiers):
        subset = [r for r in records if r["classifier"] == clf_name]
        for rec in subset:
            fset = rec["feature_set"]
            fpr, tpr, _ = roc_curve(y_test, rec["test_probs"])
            auc_val = rec["test_auc"]
            op = rec["op_95"]

            ax.plot(
                fpr,
                tpr,
                color=FEATURE_COLORS[fset],
                linewidth=2.0,
                label=f"{FEATURE_LABELS[fset]} (AUC = {auc_val:.4f})",
            )
            ax.scatter(
                [op["roc_fpr_point"]],
                [op["roc_tpr_point"]],
                color=FEATURE_COLORS[fset],
                edgecolor="black",
                s=55,
                zorder=5,
            )

        ax.axhline(0.95, color="gray", linestyle=":", linewidth=1.2, label="95% Recall Target")
        ax.plot([0, 1], [0, 1], "k--", linewidth=1.0, alpha=0.6)
        ax.set_title(f"{clf_name} — ROC Curves", fontsize=12, fontweight="bold")
        ax.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=10)
        ax.grid(alpha=0.25)
        ax.legend(loc="lower right", fontsize=8.5, frameon=True)

    axes[0].set_ylabel("True Positive Rate (Recall / Sensitivity)", fontsize=10)
    fig.suptitle(
        "PneumoniaMNIST Test ROC Curves & 95% Recall Operating Points (Circles)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_auc_comparison(summary_df: pd.DataFrame, save_path: Path) -> None:
    """Plot grouped bar chart of Test AUC by feature set and classifier vs. DL baselines."""
    feature_order = [FEATURE_LABELS[k] for k in ("hog", "lbp", "hist_stats", "combined")]
    svm_aucs = [
        float(
            summary_df[
                (summary_df["Classifier"] == "SVM (RBF)") & (summary_df["Feature Set"] == f)
            ]["Test AUC"].iloc[0]
        )
        for f in feature_order
    ]
    rf_aucs = [
        float(
            summary_df[
                (summary_df["Classifier"] == "Random Forest") & (summary_df["Feature Set"] == f)
            ]["Test AUC"].iloc[0]
        )
        for f in feature_order
    ]

    x = np.arange(len(feature_order))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=300)
    bars1 = ax.bar(x - width / 2, svm_aucs, width, label="SVM (RBF)", color="#1f77b4")
    bars2 = ax.bar(x + width / 2, rf_aucs, width, label="Random Forest", color="#ff7f0e")

    for bar in list(bars1) + list(bars2):
        h = bar.get_height()
        ax.annotate(
            f"{h:.3f}",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )

    ax.axhline(
        MEDMNIST_DL_BASELINES["ResNet-18 (28x28)"],
        color="#2ca02c",
        linestyle="--",
        linewidth=1.5,
        label=f"MedMNIST v2 ResNet-18 ({MEDMNIST_DL_BASELINES['ResNet-18 (28x28)']:.3f})",
    )
    ax.axhline(
        MEDMNIST_DL_BASELINES["ResNet-50 (28x28)"],
        color="#d62728",
        linestyle="-.",
        linewidth=1.5,
        label=f"MedMNIST v2 ResNet-50 ({MEDMNIST_DL_BASELINES['ResNet-50 (28x28)']:.3f})",
    )

    ax.set_ylabel("Test ROC-AUC", fontsize=10)
    ax.set_title("Test AUC by Hand-Crafted Feature Set vs. MedMNIST v2 Deep Learning Baselines", fontsize=11.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(feature_order, fontsize=9.5)
    ax.set_ylim(0.5, 1.03)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="lower right", fontsize=8.5, frameon=True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_confusion_matrices(records: List[Dict], save_path: Path) -> None:
    """Plot confusion matrices at the 95% recall operating point for best SVM & best RF."""
    best_svm = max(
        [r for r in records if r["classifier"] == "SVM (RBF)"],
        key=lambda r: r["test_auc"],
    )
    best_rf = max(
        [r for r in records if r["classifier"] == "Random Forest"],
        key=lambda r: r["test_auc"],
    )

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), dpi=300)
    for ax, rec in zip(axes, [best_svm, best_rf]):
        op = rec["op_95"]
        cm = np.array([[op["tn"], op["fp"]], [op["fn"], op["tp"]]])
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred Normal", "Pred Pneumonia"], fontsize=9)
        ax.set_yticklabels(["True Normal", "True Pneumonia"], fontsize=9)
        ax.set_title(
            f"{rec['classifier']} + {FEATURE_LABELS[rec['feature_set']]}\n"
            f"(Recall={op['recall']:.3f}, Spec={op['specificity']:.3f}, Thresh={op['threshold']:.3f})",
            fontsize=10,
            fontweight="bold",
        )
        thresh_color = cm.max() / 2.0
        for i in range(2):
            for j in range(2):
                ax.text(
                    j,
                    i,
                    str(cm[i, j]),
                    ha="center",
                    va="center",
                    color="white" if cm[i, j] > thresh_color else "black",
                    fontsize=12,
                    fontweight="bold",
                )
    fig.suptitle("Confusion Matrices at Best 95% Recall Operating Point", fontsize=12, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_sample_features(X_test: np.ndarray, y_test: np.ndarray, save_path: Path) -> None:
    """Visualize sample Normal vs. Pneumonia images with HOG, LBP, and Intensity Histograms."""
    normal_idx = int(np.where(y_test == 0)[0][0])
    pneum_idx = int(np.where(y_test == 1)[0][0])
    samples = [("Normal (Label 0)", X_test[normal_idx]), ("Pneumonia (Label 1)", X_test[pneum_idx])]

    fig, axes = plt.subplots(2, 4, figsize=(12, 5.6), dpi=300)
    for row, (title, img) in enumerate(samples):
        _, hog_vis = hog(
            img,
            orientations=9,
            pixels_per_cell=(7, 7),
            cells_per_block=(2, 2),
            block_norm="L2-Hys",
            visualize=True,
        )
        lbp_map = local_binary_pattern(img, P=8, R=1, method="uniform")

        axes[row, 0].imshow(img, cmap="gray")
        axes[row, 0].set_title(f"{title}\n28x28 Chest X-Ray", fontsize=9.5, fontweight="bold")
        axes[row, 0].axis("off")

        axes[row, 1].imshow(hog_vis, cmap="inferno")
        axes[row, 1].set_title("HOG Visualization", fontsize=9.5)
        axes[row, 1].axis("off")

        axes[row, 2].imshow(lbp_map, cmap="viridis")
        axes[row, 2].set_title("Uniform LBP (P=8, R=1)", fontsize=9.5)
        axes[row, 2].axis("off")

        axes[row, 3].hist(img.ravel(), bins=16, range=(0, 256), color="#1f77b4", edgecolor="black", alpha=0.8)
        axes[row, 3].set_title("Intensity Histogram (16 bins)", fontsize=9.5)
        axes[row, 3].set_xlabel("Pixel Intensity", fontsize=8)
        axes[row, 3].set_ylabel("Count", fontsize=8)

    fig.suptitle("PneumoniaMNIST Sample Images & Hand-Crafted Texture Representations", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
