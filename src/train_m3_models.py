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
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.data_prep import PROJECT_ROOT, load_winnipeg_data


def main():
    out_dir = PROJECT_ROOT / "reports" / "m3_validation"
    out_dir.mkdir(parents=True, exist_ok=True)

    X, y = load_winnipeg_data()
    print(f"Loaded X={X.shape}, y={y.shape}, classes={np.unique(y).tolist()}", flush=True)

    # Giữ Test (15%) cho Mốc 4; Train/Val (70/15 tổng) có stratify
    X_temp, _, y_temp, _ = train_test_split(
        X, y, test_size=0.15, stratify=y, random_state=42
    )
    del X, y
    gc.collect()

    val_ratio = 0.15 / 0.85
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_ratio, stratify=y_temp, random_state=42
    )
    del X_temp, y_temp
    gc.collect()
    print(f"Split -> Train: {X_train.shape}, Val: {X_val.shape}", flush=True)

    model_specs = [
        (
            "baseline_dummy_stratified",
            lambda: DummyClassifier(strategy="stratified", random_state=42),
        ),
        (
            "logreg_scaled",
            lambda: make_pipeline(
                StandardScaler(),
                LogisticRegression(max_iter=300, n_jobs=2),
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
    ]

    summary_rows = []
    reports = {}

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

        row = {
            "model": name,
            "val_macro_f1": round(macro_f1, 4),
            "val_weighted_f1": round(weighted_f1, 4),
            "val_balanced_acc": round(bal_acc, 4),
            "val_accuracy": round(acc, 4),
            "train_sec": round(train_sec, 2),
            "val_infer_sec": round(infer_sec, 2),
        }
        summary_rows.append(row)
        reports[name] = classification_report(y_val, y_val_pred, digits=4, zero_division=0)
        print(
            f"[{name}] Macro-F1={macro_f1:.4f} | Weighted-F1={weighted_f1:.4f} "
            f"| Bal-Acc={bal_acc:.4f} | Acc={acc:.4f} | train={train_sec:.1f}s",
            flush=True,
        )
        del clf, y_val_pred
        gc.collect()

    df_res = pd.DataFrame(summary_rows).sort_values("val_macro_f1", ascending=False)
    df_res.to_csv(out_dir / "validation_metrics.csv", index=False)
    (out_dir / "classification_reports.json").write_text(
        json.dumps(reports, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\nSaved:", out_dir / "validation_metrics.csv")
    print(df_res.to_string(index=False))


if __name__ == "__main__":
    main()
