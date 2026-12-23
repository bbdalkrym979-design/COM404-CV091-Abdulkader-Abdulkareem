"""Main entry point for CV-091: Pneumonia detection with hand-crafted texture features."""

from __future__ import annotations

from pathlib import Path

from src.data import load_pneumoniamnist
from src.evaluation import MEDMNIST_DL_BASELINES, evaluate_and_save_results
from src.features import FEATURE_SET_NAMES, extract_all_feature_sets
from src.models import train_random_forest, train_svm


def main() -> None:
    print("=" * 72)
    print("CV-091: Pneumonia Detection with Hand-Crafted Texture Features")
    print("Dataset: PneumoniaMNIST (MedMNIST v2, Official Split)")
    print("=" * 72)

    (X_train, y_train), (X_val, y_val), (X_test, y_test), _ = load_pneumoniamnist(
        data_dir="data", size=28
    )
    print(
        f"Loaded official split -> Train: {X_train.shape} (pos={y_train.mean():.3f}), "
        f"Val: {X_val.shape} (pos={y_val.mean():.3f}), "
        f"Test: {X_test.shape} (pos={y_test.mean():.3f})"
    )

    print("\nExtracting HOG, LBP, Histogram Statistics, and Combined features...")
    train_feats = extract_all_feature_sets(X_train)
    val_feats = extract_all_feature_sets(X_val)
    test_feats = extract_all_feature_sets(X_test)

    for name in FEATURE_SET_NAMES:
        print(f"  - {name:12s}: {train_feats[name].shape[1]} dimensions")

    results_records = []
    print("\nTraining SVM (RBF) and Random Forest classifiers...")
    for fset in FEATURE_SET_NAMES:
        svm_model, svm_params = train_svm(
            train_feats[fset], y_train, val_feats[fset], y_val
        )
        svm_probs = svm_model.predict_proba(test_feats[fset])[:, 1]
        results_records.append(
            {
                "classifier": "SVM (RBF)",
                "feature_set": fset,
                "feature_dim": train_feats[fset].shape[1],
                "val_auc": svm_params["val_auc"],
                "best_params": svm_params,
                "test_probs": svm_probs,
            }
        )

        rf_model, rf_params = train_random_forest(
            train_feats[fset], y_train, val_feats[fset], y_val
        )
        rf_probs = rf_model.predict_proba(test_feats[fset])[:, 1]
        results_records.append(
            {
                "classifier": "Random Forest",
                "feature_set": fset,
                "feature_dim": train_feats[fset].shape[1],
                "val_auc": rf_params["val_auc"],
                "best_params": rf_params,
                "test_probs": rf_probs,
            }
        )

    out_dir = Path("results")
    summary_df, op_df = evaluate_and_save_results(
        results_records, X_test, y_test, output_dir=out_dir
    )

    print("\n--- AUC Summary (Test Set) ---")
    print(summary_df.to_string(index=False))

    print("\n--- MedMNIST v2 Deep Learning Baselines (Official 28x28) ---")
    for k, v in MEDMNIST_DL_BASELINES.items():
        print(f"  {k}: AUC = {v:.4f}")

    print("\n--- Best Operating Point for >= 95% Recall (Test Set) ---")
    print(op_df.to_string(index=False))

    print(f"\nAll figures and CSV tables saved to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
