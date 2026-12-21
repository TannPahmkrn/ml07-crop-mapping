from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from data_prep import (
    PROJECT_ROOT,
    block_split_per_class,
    load_dataset,
    stratified_split_indices,
    summarize_split,
)


def build_models(seed: int = 42) -> Dict[str, object]:
    return {
        "baseline_dummy_stratified": DummyClassifier(strategy="stratified", random_state=seed),
        "logreg_scaled": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000, random_state=seed),
        ),
        "logreg_balanced": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed),
        ),
        "rf_120_d20": RandomForestClassifier(
            n_estimators=120, max_depth=20, n_jobs=-1, random_state=seed
        ),
        "rf_120_d20_balanced": RandomForestClassifier(
            n_estimators=120,
            max_depth=20,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=seed,
        ),
        "hgb_200": HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.08, random_state=seed
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split-mode", choices=["block", "stratified"], default="block")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "reports" / "m3_validation")
    args = parser.parse_args()

    X, y = load_dataset(prefer_parquet=True, dtype=np.float32)

    if args.split_mode == "block":
        train_idx, val_idx, test_idx = block_split_per_class(y, random_state=args.seed)
    else:
        train_idx, val_idx, test_idx = stratified_split_indices(y, random_state=args.seed)

    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    split_summary = summarize_split(y, train_idx, val_idx, test_idx, args.split_mode)
    (args.out_dir / f"split_summary_{args.split_mode}.json").write_text(
        json.dumps(split_summary, indent=2), encoding="utf-8"
    )

    rows, reports_dict, cms_dict = [], {}, {}
    for name, clf in build_models(seed=args.seed).items():
        clf.fit(X_train, y_train)
        y_val_pred = clf.predict(X_val)

        macro_f1 = float(f1_score(y_val, y_val_pred, average="macro", zero_division=0))
        weighted_f1 = float(f1_score(y_val, y_val_pred, average="weighted", zero_division=0))
        rep = classification_report(y_val, y_val_pred, output_dict=True, zero_division=0)
        cm = confusion_matrix(y_val, y_val_pred).tolist()

        reports_dict[name] = rep
        cms_dict[name] = cm
        rows.append(
            {
                "split_mode": args.split_mode,
                "model": name,
                "val_macro_f1": macro_f1,
                "val_weighted_f1": weighted_f1,
                "val_accuracy": float(rep["accuracy"]),
            }
        )
        print(f"[{args.split_mode}] {name}: val_macro_f1={macro_f1:.4f}, acc={rep['accuracy']:.4f}")

    pd.DataFrame(rows).sort_values("val_macro_f1", ascending=False).to_csv(
        args.out_dir / f"validation_metrics_{args.split_mode}.csv", index=False
    )
    (args.out_dir / f"classification_reports_{args.split_mode}.json").write_text(
        json.dumps(reports_dict, indent=2), encoding="utf-8"
    )
    (args.out_dir / f"confusion_matrices_{args.split_mode}.json").write_text(
        json.dumps(cms_dict, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
