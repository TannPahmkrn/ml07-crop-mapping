from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RADAR_SLICE = slice(0, 98)     # f1-f98 (98 đặc trưng radar)
OPTICAL_SLICE = slice(98, 174) # f99-f174 (76 đặc trưng quang học)

CLASS_NAMES = {
    1: "Ngô (Corn)",
    2: "Đậu Hà Lan (Peas)",
    3: "Cải dầu (Canola)",
    4: "Đậu tương (Soybeans)",
    5: "Yến mạch (Oats)",
    6: "Lúa mì (Wheat)",
    7: "Cây lá rộng (Broadleaf)",
}


def _resolve_path(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def _validate_split_ratios(val_ratio_of_trainval: float, test_ratio: float) -> None:
    if not (0.0 < test_ratio < 1.0):
        raise ValueError(f"test_ratio phải nằm trong (0, 1), nhận được {test_ratio}.")
    if not (0.0 < val_ratio_of_trainval < 1.0):
        raise ValueError(
            f"val_ratio_of_trainval phải nằm trong (0, 1), nhận được {val_ratio_of_trainval}."
        )


def get_feature_names(n_features: int = 174) -> list[str]:
    """Trả về danh sách tên cột chuẩn f1..fN."""
    return [f"f{i}" for i in range(1, n_features + 1)]


def load_winnipeg_data(
    txt_path: str | Path = "data/WinnipegDataset.txt",
    parquet_path: str | Path = "data/winnipeg.parquet",
    return_feature_names: bool = False,
):
    """Đọc WinnipegDataset.txt (float32) và cache ra .parquet để đọc nhanh."""
    p_parquet = _resolve_path(parquet_path)
    if p_parquet.exists():
        df = pd.read_parquet(p_parquet)
    else:
        p_txt = _resolve_path(txt_path)
        if not p_txt.exists():
            raise FileNotFoundError(
                f"Không tìm thấy {p_txt}. Hãy đặt WinnipegDataset.txt vào thư mục data/."
            )
        # Bỏ qua dòng trống đầu file để kiểm tra file có header hay toàn số
        first_line = ""
        with p_txt.open("r", encoding="utf-8-sig") as f:
            for line in f:
                if line.strip():
                    first_line = line.strip()
                    break

        sep = "," if "," in first_line else r"\s+"
        first_token = first_line.replace(",", " ").split()[0] if first_line else ""
        try:
            float(first_token)
            has_header = False
        except ValueError:
            has_header = True

        df = pd.read_csv(
            p_txt,
            sep=sep,
            header=0 if has_header else None,
            dtype=np.float32,
        )
        if not has_header:
            df.columns = ["label"] + get_feature_names(df.shape[1] - 1)
        elif "label" not in df.columns:
            df = df.rename(columns={df.columns[0]: "label"})

        df["label"] = df["label"].astype(np.int64)
        p_parquet.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(p_parquet, index=False)

    feature_cols = [c for c in df.columns if c != "label"]
    y = df["label"].to_numpy(dtype=np.int64)
    X = df[feature_cols].to_numpy(dtype=np.float32)
    if return_feature_names:
        return X, y, feature_cols
    return X, y


def split_features_by_source(X: np.ndarray) -> dict[str, np.ndarray]:
    """Tách 174 đặc trưng thành radar (f1-f98), optical (f99-f174) và both."""
    if X.ndim != 2 or X.shape[1] != 174:
        raise ValueError(f"Kỳ vọng X có dạng (n_samples, 174), nhận được {X.shape}.")
    return {
        "radar": X[:, RADAR_SLICE],
        "optical": X[:, OPTICAL_SLICE],
        "both": X,
    }


def block_split_per_class(X: np.ndarray, y: np.ndarray, test_ratio: float = 0.2):
    """Chia 2 tập theo khối: lấy test_ratio dòng cuối mỗi lớp làm Test, phần còn lại làm Train."""
    if not (0.0 < test_ratio < 1.0):
        raise ValueError(f"test_ratio phải nằm trong (0, 1), nhận được {test_ratio}.")
    train_idx, test_idx = [], []
    for cls in np.unique(y):
        idx = np.flatnonzero(y == cls)
        if len(idx) < 2:
            raise ValueError(f"Lớp {cls} có ít hơn 2 mẫu ({len(idx)}), không chia 2 tập được.")
        n_test = min(max(1, int(np.floor(len(idx) * test_ratio))), len(idx) - 1)
        test_idx.append(idx[-n_test:])
        train_idx.append(idx[:-n_test])
    tr = np.sort(np.concatenate(train_idx))
    te = np.sort(np.concatenate(test_idx))
    return X[tr], X[te], y[tr], y[te]


def block_split_indices(
    y: np.ndarray,
    val_ratio_of_trainval: float = 0.25,
    test_ratio: float = 0.2,
):
    """
    Trả về (train_idx, val_idx, test_idx) theo khối liên tiếp trong từng lớp.
    Mặc định: test=20% cuối (khớp block_split_per_class(test_ratio=0.2)),
    val=25% cuối của phần 80% còn lại -> tổng 60% Train / 20% Val / 20% Test.
    """
    _validate_split_ratios(val_ratio_of_trainval, test_ratio)
    train_idx, val_idx, test_idx = [], [], []
    for cls in np.unique(y):
        idx = np.flatnonzero(y == cls)
        if len(idx) < 3:
            raise ValueError(f"Lớp {cls} có ít hơn 3 mẫu ({len(idx)}), không chia 3 tập được.")
        n_test = min(max(1, int(np.floor(len(idx) * test_ratio))), len(idx) - 2)
        temp = idx[:-n_test]
        n_val = min(max(1, int(np.floor(len(temp) * val_ratio_of_trainval))), len(temp) - 1)
        test_idx.append(idx[-n_test:])
        val_idx.append(temp[-n_val:])
        train_idx.append(temp[:-n_val])

    tr = np.sort(np.concatenate(train_idx))
    va = np.sort(np.concatenate(val_idx))
    te = np.sort(np.concatenate(test_idx))

    all_idx = np.concatenate([tr, va, te])
    assert len(all_idx) == len(y) and len(np.unique(all_idx)) == len(y), (
        "Phát hiện chồng lấn hoặc thiếu chỉ số sau khi chia khối!"
    )
    return tr, va, te


def block_split_train_val_test(
    X: np.ndarray,
    y: np.ndarray,
    val_ratio_of_trainval: float = 0.25,
    test_ratio: float = 0.2,
):
    """Chia 3 tập Train / Val / Test theo khối (mặc định 60 / 20 / 20)."""
    tr, va, te = block_split_indices(
        y,
        val_ratio_of_trainval=val_ratio_of_trainval,
        test_ratio=test_ratio,
    )
    return X[tr], X[va], X[te], y[tr], y[va], y[te]


def random_split_indices(
    y: np.ndarray,
    val_ratio_of_trainval: float = 0.25,
    test_ratio: float = 0.2,
    seed: int = 42,
):
    """Trả về (train_idx, val_idx, test_idx) chia ngẫu nhiên phân tầng để đối chiếu leakage."""
    _validate_split_ratios(val_ratio_of_trainval, test_ratio)
    all_idx = np.arange(len(y))
    temp_idx, te = train_test_split(
        all_idx, test_size=test_ratio, stratify=y, random_state=seed
    )
    tr, va = train_test_split(
        temp_idx, test_size=val_ratio_of_trainval, stratify=y[temp_idx], random_state=seed
    )
    tr, va, te = np.sort(tr), np.sort(va), np.sort(te)
    merged = np.concatenate([tr, va, te])
    assert len(merged) == len(y) and len(np.unique(merged)) == len(y)
    return tr, va, te


def random_split_data(X: np.ndarray, y: np.ndarray, test_size: float = 0.2, seed: int = 42):
    """Chia 2 tập ngẫu nhiên phân tầng để đối chiếu leakage."""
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
    X, y, feat_names = load_winnipeg_data(return_feature_names=True)
    classes, counts = np.unique(y, return_counts=True)
    print(f"X={X.shape}, y={y.shape}, first_cols={feat_names[:5]}, last_cols={feat_names[-3:]}")
    print(f"class_counts={dict(zip(classes.tolist(), counts.tolist()))}")

    tr, va, te = block_split_indices(y, val_ratio_of_trainval=0.25, test_ratio=0.2)
    print(
        f"Block split 60/20/20 -> Train={len(tr)} ({len(tr)/len(y):.2%}), "
        f"Val={len(va)} ({len(va)/len(y):.2%}), Test={len(te)} ({len(te)/len(y):.2%})"
    )
    for k in [10, 50, 200, 500]:
        y_m = mask_labels_per_class(y[tr], k_per_class=k, seed=42)
        print(f"  k={k}/lớp -> nhãn mở={int(np.sum(y_m != -1))}, bị che={int(np.sum(y_m == -1))}")