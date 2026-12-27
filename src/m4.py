from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.semi_supervised import LabelSpreading
from sklearn.linear_model import LogisticRegression

import sys

# Khi chạy bằng `python3 src/m4.py`, thêm thư mục gốc repo để import `src.data_prep`.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_prep import (
    block_split_indices,
    load_winnipeg_data,
    mask_labels_per_class,
)


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "reports" / "m4_final_test"
MODEL_DIR = ROOT / "models"
SEED = 42


def make_rf() -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=120,
        max_depth=20,
        class_weight="balanced",
        n_jobs=-1,
        random_state=SEED,
    )


def make_al_model():
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000, C=1.0, class_weight="balanced", random_state=SEED),
    )


def load_split():
    """Tái tạo đúng block split 60/20/20 của M3."""
    X, y, feature_names = load_winnipeg_data(return_feature_names=True)
    train_idx, val_idx, test_idx = block_split_indices(
        y, val_ratio_of_trainval=0.25, test_ratio=0.2
    )

    X_train = X[train_idx].astype(np.float32, copy=False)
    y_train = y[train_idx].astype(np.int64, copy=False)
    X_test = X[test_idx].astype(np.float32, copy=False)
    y_test = y[test_idx].astype(np.int64, copy=False)

    # Giữ test_idx để ghi lại đúng vị trí dòng gốc trong file dữ liệu.
    result = (X_train, y_train, X_test, y_test, test_idx, feature_names)
    del X, y, train_idx, val_idx
    return result


def evaluate_one(name, y_true, y_pred, labels, n_labeled, fit_seconds):
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        output_dict=True,
        zero_division=0,
    )
    row = {
        "model": name,
        "n_labeled_train": int(n_labeled),
        "test_n": int(len(y_true)),
        "test_accuracy": float(accuracy_score(y_true, y_pred)),
        "test_macro_f1": float(
            f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
        ),
        "test_weighted_f1": float(
            f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)
        ),
        "test_balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "fit_seconds": float(fit_seconds),
        "test_errors": int(np.count_nonzero(y_true != y_pred)),
    }
    details = {
        "labels": [int(x) for x in labels],
        "confusion_matrix_rows_true_cols_pred": cm.tolist(),
        "classification_report": report,
    }
    return row, details


def evaluate():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading data and recreating the M3 block split...")
    X_train, y_train, X_test, y_test, test_idx, feature_names = load_split()
    labels = np.sort(np.unique(y_train))

    print(f"Train: {X_train.shape}; Test: {X_test.shape}")
    print("Test is now being used for the pre-committed final evaluation.")

    rows = []
    reports = {}
    error_frames = []

    def record(name, pred, n_labeled, fit_seconds):
        row, details = evaluate_one(
            name, y_test, pred, labels, n_labeled, fit_seconds
        )
        rows.append(row)
        reports[name] = details
        bad = np.flatnonzero(pred != y_test)
        error_frames.append(pd.DataFrame({
            "model": name,
            "dataset_row_index": test_idx[bad],
            "true_label": y_test[bad],
            "predicted_label": pred[bad],
        }))
        print(f"Finished {name}: Macro-F1={row['test_macro_f1']:.4f}")

    # 1) RF trained on all Train 60%.
    start = time.perf_counter()
    rf_full = make_rf()
    rf_full.fit(X_train, y_train)
    full_fit_seconds = time.perf_counter() - start

    # Keep this model for the runnable demo.
    joblib.dump(
        {"model": rf_full, "feature_names": list(feature_names)},
        MODEL_DIR / "m4_rf_full_train.joblib",
    )
    pred = rf_full.predict(X_test)
    record(
        "RF_120_d20_full_train",
        pred,
        len(y_train),
        full_fit_seconds,
    )
    del pred

    # 2) RF with 500 opened labels per class, seed 42.
    y_masked = mask_labels_per_class(y_train, k_per_class=500, seed=SEED)
    labeled_idx = np.flatnonzero(y_masked != -1)

    start = time.perf_counter()
    rf_few = make_rf()
    rf_few.fit(X_train[labeled_idx], y_masked[labeled_idx])
    fit_seconds = time.perf_counter() - start
    pred = rf_few.predict(X_test)
    record(
        "RF_120_d20_k500_seed42",
        pred,
        len(labeled_idx),
        fit_seconds,
    )
    del pred, rf_few

    # 3) Label Spreading, matching M3's 15,000-row pool construction.
    rng = np.random.default_rng(SEED)
    unlabeled_idx = np.flatnonzero(y_masked == -1)
    need = max(0, 15_000 - len(labeled_idx))
    chosen_unlabeled = rng.choice(
        unlabeled_idx,
        size=min(need, len(unlabeled_idx)),
        replace=False,
    )
    pool_idx = np.concatenate([labeled_idx, chosen_unlabeled])
    X_pool = X_train[pool_idx]
    y_pool = y_masked[pool_idx]

    start = time.perf_counter()
    scaler = StandardScaler()
    X_pool_scaled = scaler.fit_transform(X_pool).astype(np.float32)
    X_test_scaled = scaler.transform(X_test).astype(np.float32)

    pca = PCA(n_components=32, random_state=SEED)
    X_pool_pca = pca.fit_transform(X_pool_scaled).astype(np.float32)
    X_test_pca = pca.transform(X_test_scaled).astype(np.float32)

    label_spreading = LabelSpreading(
        kernel="knn",
        n_neighbors=10,
        max_iter=30,
        n_jobs=-1,
    )
    label_spreading.fit(X_pool_pca, y_pool)
    fit_seconds = time.perf_counter() - start
    pred = label_spreading.predict(X_test_pca)
    record(
        "LabelSpreading_kNN_PCA32_k500_seed42",
        pred,
        len(labeled_idx),
        fit_seconds,
    )
    del pred, label_spreading, X_pool, y_pool
    del X_pool_scaled, X_test_scaled, X_pool_pca, X_test_pca, scaler, pca

    # 4) M3 uncertainty sampling, seed 42, exactly 490 opened labels.
    al_rng = np.random.default_rng(SEED)
    al_masked = mask_labels_per_class(y_train, k_per_class=10, seed=SEED)
    al_labeled = np.flatnonzero(al_masked != -1).tolist()
    unlabeled_all = np.flatnonzero(al_masked == -1)
    al_pool = al_rng.choice(
        unlabeled_all,
        size=min(20_000, len(unlabeled_all)),
        replace=False,
    ).tolist()

    if len(al_labeled) != 70:
        raise RuntimeError(f"Expected 70 initial AL labels, got {len(al_labeled)}")

    # Six rounds of 70 queried rows: 70 -> 140 -> ... -> 490.
    # Match M3: fit LogisticRegression, rank pool by 1 - max probability,
    # append selected rows, then retrain at the next round.
    for _ in range(6):
        query_model = make_al_model()
        query_model.fit(X_train[al_labeled], y_train[al_labeled])

        probabilities = query_model.predict_proba(X_train[al_pool])
        uncertainty = 1.0 - probabilities.max(axis=1)
        batch_size = min(70, len(al_pool))
        pick_positions = np.argsort(uncertainty)[-batch_size:]

        picked = [al_pool[i] for i in pick_positions]
        picked_positions = set(pick_positions.tolist())
        al_labeled.extend(picked)
        al_pool = [
            idx for i, idx in enumerate(al_pool)
            if i not in picked_positions
        ]

    if len(al_labeled) != 490:
        raise RuntimeError(f"Expected 490 AL labels, got {len(al_labeled)}")

    start = time.perf_counter()
    al_model = make_al_model()
    al_model.fit(X_train[al_labeled], y_train[al_labeled])
    fit_seconds = time.perf_counter() - start
    pred = al_model.predict(X_test)
    record(
        "LogReg_ActiveLearning_uncertainty_n490_seed42",
        pred,
        len(al_labeled),
        fit_seconds,
    )

    results = pd.DataFrame(rows)
    results.to_csv(OUT_DIR / "test_results.csv", index=False)

    with (OUT_DIR / "test_reports.json").open("w", encoding="utf-8") as f:
        json.dump(reports, f, ensure_ascii=False, indent=2)

    pd.concat(error_frames, ignore_index=True).to_csv(
        OUT_DIR / "test_errors.csv", index=False
    )

    protocol = {
        "split": "block_split_per_class_60_20_20",
        "seed": SEED,
        "test_n": int(len(y_test)),
        "test_used_for_model_selection": False,
        "configurations": [
            "RF_120_d20_full_train",
            "RF_120_d20_k500_seed42",
            "LabelSpreading_kNN_PCA32_k500_seed42",
            "LogReg_ActiveLearning_uncertainty_n490_seed42",
        ],
        "note": (
            "Few-label test scores are from one reproducible seed (42); "
            "they are not the five-seed validation averages from M3."
        ),
    }
    with (OUT_DIR / "protocol.json").open("w", encoding="utf-8") as f:
        json.dump(protocol, f, ensure_ascii=False, indent=2)

    print("\n=== M4 FINAL TEST RESULTS ===")
    print(results.to_string(index=False))
    print(f"\nFiles saved in: {OUT_DIR}")
    print(f"Demo model saved: {MODEL_DIR / 'm4_rf_full_train.joblib'}")


def demo(row_index: int):
    model_path = MODEL_DIR / "m4_rf_full_train.joblib"
    if not model_path.exists():
        raise FileNotFoundError(
            f"{model_path} not found. Run 'python3 src/m4.py evaluate' first."
        )

    bundle = joblib.load(model_path)
    model = bundle["model"]
    feature_names = bundle["feature_names"]

    X, y = load_winnipeg_data()
    if row_index < 0 or row_index >= len(X):
        raise ValueError(f"row-index must be in [0, {len(X) - 1}]")

    x_one = X[row_index:row_index + 1]
    prediction = int(model.predict(x_one)[0])

    print("ML07 Crop Mapping demo (RF trained on full Train 60%)")
    print(f"Dataset row index: {row_index}")
    print(f"Number of input features: {len(feature_names)}")
    print(f"Predicted class label: {prediction}")
    print(f"True label (demo reference only): {int(y[row_index])}")


def main():
    parser = argparse.ArgumentParser(description="ML07 M4 final evaluation and demo")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("evaluate", help="Run the preselected final Test evaluation")

    demo_parser = subparsers.add_parser(
        "demo", help="Run a prediction on one dataset row"
    )
    demo_parser.add_argument(
        "--row-index",
        type=int,
        default=0,
        help="Zero-based row index from the Winnipeg dataset (default: 0)",
    )

    args = parser.parse_args()
    if args.command == "evaluate":
        evaluate()
    elif args.command == "demo":
        demo(args.row_index)


if __name__ == "__main__":
    main()
