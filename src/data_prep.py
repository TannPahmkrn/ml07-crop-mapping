from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _resolve_path(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def load_winnipeg_data(
    txt_path: str | Path = "data/WinnipegDataset.txt",
    parquet_path: str | Path = "data/winnipeg.parquet",
):
    """Đọc WinnipegDataset.txt (kiểu float32) và cache ra .parquet để đọc nhanh."""
    p_parquet = _resolve_path(parquet_path)
    if p_parquet.exists():
        df = pd.read_parquet(p_parquet)
    else:
        p_txt = _resolve_path(txt_path)
        if not p_txt.exists():
            raise FileNotFoundError(
                f"Không tìm thấy {txt_path}. Hãy đặt WinnipegDataset.txt vào thư mục data/."
            )
        df = pd.read_csv(p_txt, sep=None, engine="python", dtype=np.float32)
        if df.shape[1] != 175:
            df = pd.read_csv(
                p_txt, sep=r"[,\s]+", engine="python", header=None, dtype=np.float32
            )
            df.columns = ["label"] + [f"f{i}" for i in range(1, df.shape[1])]
        df["label"] = df["label"].astype(np.int64)
        p_parquet.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(p_parquet, index=False)

    y = df["label"].to_numpy()
    X = df.drop(columns=["label"]).to_numpy(dtype=np.float32)
    return X, y


def block_split_per_class(X: np.ndarray, y: np.ndarray, test_ratio: float = 0.2):
    """Chia theo khối: lấy test_ratio dòng cuối của mỗi lớp làm Test, phần còn lại làm Train."""
    train_idx, test_idx = [], []
    for cls in np.unique(y):
        idx = np.flatnonzero(y == cls)
        n_test = max(1, int(np.floor(len(idx) * test_ratio)))
        test_idx.append(idx[-n_test:])
        train_idx.append(idx[:-n_test])
    return (
        X[np.concatenate(train_idx)],
        X[np.concatenate(test_idx)],
        y[np.concatenate(train_idx)],
        y[np.concatenate(test_idx)],
    )


def random_split_data(X: np.ndarray, y: np.ndarray, test_size: float = 0.2, seed: int = 42):
    """Chia ngẫu nhiên phân tầng để đối chiếu."""
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=seed)


def mask_labels_per_class(y_train: np.ndarray, k_per_class: int, seed: int = 42):
    """Giữ lại tối đa k_per_class nhãn mỗi lớp, phần còn lại gán -1 (che nhãn)."""
    rng = np.random.default_rng(seed)
    y_masked = np.full_like(y_train, fill_value=-1)
    for cls in np.unique(y_train):
        cls_indices = np.flatnonzero(y_train == cls)
        n_keep = min(k_per_class, len(cls_indices))
        chosen = rng.choice(cls_indices, size=n_keep, replace=False)
        y_masked[chosen] = cls
    return y_masked


if __name__ == "__main__":
    X, y = load_winnipeg_data()
    print(f"X={X.shape}, y={y.shape}, classes={np.unique(y, return_counts=True)}")
    X_tr, X_te, y_tr, y_te = block_split_per_class(X, y, test_ratio=0.2)
    print(f"Block split -> Train={X_tr.shape}, Test={X_te.shape}")
    for k in [10, 50, 200, 500]:
        y_m = mask_labels_per_class(y_tr, k_per_class=k, seed=42)
        print(
            f"k={k}/lớp -> nhãn mở={int(np.sum(y_m != -1))}, bị che={int(np.sum(y_m == -1))}"
        )
