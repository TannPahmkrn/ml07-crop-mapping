from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[1]
N_FEATURES = 174
RADAR_SLICE = slice(0, 98)     # f1..f98
OPTICAL_SLICE = slice(98, 174)  # f99..f174


def feature_names(n_features: int = N_FEATURES) -> List[str]:
    return [f"f{i}" for i in range(1, n_features + 1)]


def load_winnipeg_txt(path: Path, dtype: np.dtype = np.float32) -> Tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(path, header=None, sep=r"[,\s]+", engine="python")
    X = df.iloc[:, :-1].to_numpy(dtype=dtype)
    y = df.iloc[:, -1].to_numpy(dtype=np.int64)
    return X, y


def load_dataset(
    data_dir: Optional[Path] = None,
    prefer_parquet: bool = True,
    dtype: np.dtype = np.float32,
    with_feature_names: bool = False,
):
    data_dir = Path(data_dir) if data_dir else PROJECT_ROOT / "data"
    parquet_path = data_dir / "winnipeg.parquet"
    txt_path = data_dir / "WinnipegDataset.txt"

    if prefer_parquet and parquet_path.exists():
        df = pd.read_parquet(parquet_path)
        label_col = "label" if "label" in df.columns else df.columns[-1]
        feat_cols = [c for c in df.columns if c != label_col]
        X = df[feat_cols].to_numpy(dtype=dtype)
        y = df[label_col].to_numpy(dtype=np.int64)
    elif txt_path.exists():
        X, y = load_winnipeg_txt(txt_path, dtype=dtype)
    else:
        raise FileNotFoundError(f"Không tìm thấy dữ liệu tại {parquet_path} hoặc {txt_path}")

    if with_feature_names:
        return pd.DataFrame(X, columns=feature_names(X.shape[1])), y
    return X, y


def split_features_by_source(X: np.ndarray) -> Dict[str, np.ndarray]:
    return {
        "radar": X[:, RADAR_SLICE],
        "optical": X[:, OPTICAL_SLICE],
        "both": X,
    }


def block_split_per_class(
    y: np.ndarray,
    test_frac: float = 0.20,
    val_frac_of_rest: float = 0.25,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    y = np.asarray(y)
    train_idx_parts, val_idx_parts, test_idx_parts = [], [], []

    for cls in np.unique(y):
        cls_idx = np.flatnonzero(y == cls)
        n_cls = len(cls_idx)
        n_test = max(1, int(round(n_cls * test_frac))) if n_cls > 1 else 0
        test_part = cls_idx[-n_test:] if n_test > 0 else np.empty(0, dtype=np.int64)
        rest_part = cls_idx[:-n_test] if n_test > 0 else cls_idx

        if len(rest_part) >= 2 and val_frac_of_rest > 0:
            tr_part, va_part = train_test_split(
                rest_part,
                test_size=val_frac_of_rest,
                random_state=random_state,
                stratify=y[rest_part],
            )
        else:
            tr_part, va_part = rest_part, np.empty(0, dtype=np.int64)

        train_idx_parts.append(tr_part)
        val_idx_parts.append(va_part)
        test_idx_parts.append(test_part)

    return (
        np.sort(np.concatenate(train_idx_parts)),
        np.sort(np.concatenate(val_idx_parts)),
        np.sort(np.concatenate(test_idx_parts)),
    )


def stratified_split_indices(
    y: np.ndarray,
    val_size: float = 0.15,
    test_size: float = 0.15,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    idx = np.arange(len(y))
    temp_size = val_size + test_size
    train_idx, temp_idx = train_test_split(
        idx, test_size=temp_size, stratify=y, random_state=random_state
    )
    rel_val = val_size / temp_size
    val_idx, test_idx = train_test_split(
        temp_idx, test_size=(1.0 - rel_val), stratify=y[temp_idx], random_state=random_state
    )
    return np.sort(train_idx), np.sort(val_idx), np.sort(test_idx)


def mask_labels_per_class(
    y_train: np.ndarray,
    k_per_class: int,
    seed: int = 42,
    unlabeled_value: int = -1,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    y_masked = np.full_like(y_train, fill_value=unlabeled_value)
    for cls in np.unique(y_train):
        cls_idx = np.flatnonzero(y_train == cls)
        take = min(k_per_class, len(cls_idx))
        chosen = rng.choice(cls_idx, size=take, replace=False)
        y_masked[chosen] = y_train[chosen]
    return y_masked


def summarize_split(
    y: np.ndarray,
    train_idx: Iterable[int],
    val_idx: Iterable[int],
    test_idx: Iterable[int],
    split_mode: str,
) -> Dict:
    train_idx = np.asarray(list(train_idx))
    val_idx = np.asarray(list(val_idx))
    test_idx = np.asarray(list(test_idx))
    classes, counts = np.unique(y, return_counts=True)
    return {
        "split_mode": split_mode,
        "n_total": int(len(y)),
        "n_train": int(len(train_idx)),
        "n_val": int(len(val_idx)),
        "n_test": int(len(test_idx)),
        "class_counts": {int(c): int(n) for c, n in zip(classes, counts)},
    }
