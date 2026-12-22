import argparse
import gc
import json
import time
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.data_prep import (
    CLASS_NAMES,
    PROJECT_ROOT,
    block_split_indices,
    load_winnipeg_data,
    random_split_indices,
)


def _class_counts(arr: np.ndarray) -> dict[str, int]:
    vals, cnts = np.unique(arr, return_counts=True)
    return {str(int(v)): int(c) for v, c in zip(vals, cnts)}


def main():
    parser = argparse.ArgumentParser(description="Mốc 3: Benchmark full-label trên 60/20/20.")
    parser.add_argument(
        "--split-mode",
        choices=["block", "random"],
        default="block",
        help="Mặc định 'block' (xuất file chính); 'random' xuất file *_random_60_20_20.* để đối chiếu.",
    )
    args = parser.parse_args()

    out_dir = PROJECT_ROOT / "reports" / "m3_validation"
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = "" if args.split_mode == "block" else "_random_60_20_20"

    X, y, feature_names = load_winnipeg_data(return_feature_names=True)
    labels = sorted(int(c) for c in np.unique(y))
    print(f"Loaded X={X.shape}, y={y.shape}, classes={labels}", flush=True)

    # Chốt tỉ lệ 60% Train / 20% Val / 20% Test (Test khớp 20% dòng cuối mỗi lớp theo ML07)
    val_ratio_of_trainval = 0.25
    test_ratio = 0.2
    if args.split_mode == "block":
        tr_idx, va_idx, te_idx = block_split_indices(
            y,
            val_ratio_of_trainval=val_ratio_of_trainval,
            test_ratio=test_ratio,
        )
        strategy = "block_split_per_class_60_20_20"
    else:
        tr_idx, va_idx, te_idx = random_split_indices(
            y,
            val_ratio_of_trainval=val_ratio_of_trainval,
            test_ratio=test_ratio,
            seed=42,
        )
        strategy = "random_stratified_60_20_20"

    n_total = len(y)
    split_summary = {
        "strategy": strategy,
        "role": "full_label_upper_bound_benchmark",
        "ratios_target": {"train": 0.60, "val": 0.20, "test": 0.20},
        "ratios_actual": {
            "train": round(len(tr_idx) / n_total, 4),
            "val": round(len(va_idx) / n_total, 4),
            "test": round(len(te_idx) / n_total, 4),
        },
        "total_samples": int(n_total),
        "n_features": int(X.shape[1]),
        "labels": labels,
        "class_names": {str(k): v for k, v in CLASS_NAMES.items()},
        "train_samples": int(len(tr_idx)),
        "val_samples": int(len(va_idx)),
        "test_samples": int(len(te_idx)),
        "train_class_counts": _class_counts(y[tr_idx]),
        "val_class_counts": _class_counts(y[va_idx]),
        "test_class_counts": _class_counts(y[te_idx]),
        "note": "Test 20% được khóa kín cho Mốc 4. Thí nghiệm ít nhãn (k=10..500) chạy ở 03_models.ipynb.",
    }

    X_train, y_train = X[tr_idx], y[tr_idx]
    X_val, y_val = X[va_idx], y[va_idx]
    del X, y
    gc.collect()
    print(
        f"[{strategy}] Train={X_train.shape}, Val={X_val.shape}, Test(held-out)={len(te_idx)}",
        flush=True,
    )

    model_specs = [
        (
            "baseline_dummy_stratified",
            lambda: DummyClassifier(strategy="stratified", random_state=42),
        ),
        (
            "logreg_scaled",
            lambda: make_pipeline(
                StandardScaler(),
                LogisticRegression(max_iter=1000, random_state=42),
            ),
        ),
        (
            "logreg_scaled_balanced",
            lambda: make_pipeline(
                StandardScaler(),
                LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
            ),
        ),
        (
            "rf_120_d20",
            lambda: RandomForestClassifier(
                n_estimators=120,
                max_depth=20,
                n_jobs=2,
                random_state=42,
            ),
        ),
        (
            "hgb_200",
            lambda: HistGradientBoostingClassifier(
                max_iter=200,
                learning_rate=0.08,
                random_state=42,
            ),
        ),
        (
            "hgb_200_balanced",
            lambda: HistGradientBoostingClassifier(
                max_iter=200,
                learning_rate=0.08,
                class_weight="balanced",
                random_state=42,
            ),
        ),
    ]

    summary_rows = []
    reports = {}
    conf_matrices = {}

    for name, builder in model_specs:
        clf = builder()
        t0 = time.perf_counter()
        clf.fit(X_train, y_train)
        train_sec = time.perf_counter() - t0

        t1 = time.perf_counter()
        y_val_pred = clf.predict(X_val)
        infer_sec = time.perf_counter() - t1

        macro_f1 = float(f1_score(y_val, y_val_pred, average="macro"))
        weighted_f1 = float(f1_score(y_val, y_val_pred, average="weighted"))
        bal_acc = float(balanced_accuracy_score(y_val, y_val_pred))
        acc = float(accuracy_score(y_val, y_val_pred))

        rep_dict = classification_report(
            y_val, y_val_pred, labels=labels, output_dict=True, zero_division=0
        )
        c7_f1 = float(rep_dict.get("7", {}).get("f1-score", 0.0))

        summary_rows.append(
            {
                "model": name,
                "split_mode": args.split_mode,
                "val_macro_f1": round(macro_f1, 4),
                "val_weighted_f1": round(weighted_f1, 4),
                "val_balanced_acc": round(bal_acc, 4),
                "val_accuracy": round(acc, 4),
                "val_class7_f1": round(c7_f1, 4),
                "train_sec": round(train_sec, 2),
                "val_infer_sec": round(infer_sec, 2),
            }
        )
        reports[name] = rep_dict
        conf_matrices[name] = confusion_matrix(y_val, y_val_pred, labels=labels).tolist()
        print(
            f"[{name}] Macro-F1={macro_f1:.4f} | Class7-F1={c7_f1:.4f} | "
            f"Bal-Acc={bal_acc:.4f} | Acc={acc:.4f} | train={train_sec:.1f}s",
            flush=True,
        )
        del clf, y_val_pred
        gc.collect()

    df_res = pd.DataFrame(summary_rows).sort_values("val_macro_f1", ascending=False)
    df_res.to_csv(out_dir / f"validation_metrics{suffix}.csv", index=False)
    (out_dir / f"classification_reports{suffix}.json").write_text(
        json.dumps(reports, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / f"confusion_matrices{suffix}.json").write_text(
        json.dumps({"labels": labels, "matrices": conf_matrices}, indent=2), encoding="utf-8"
    )
    (out_dir / f"split_summary{suffix}.json").write_text(
        json.dumps(split_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(f"\nSaved to {out_dir} (suffix='{suffix}')")
    print(df_res.to_string(index=False))


if __name__ == "__main__":
    main()