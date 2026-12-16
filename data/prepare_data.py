import os
import zipfile
import urllib.request
import pandas as pd
import numpy as np

DATA_DIR = os.path.dirname(os.path.abspath(__file__))
ZIP_URL = "https://archive.ics.uci.edu/static/public/525/crop+mapping+using+fused+optical+radar+data+set.zip"
ZIP_PATH = os.path.join(DATA_DIR, "winnipeg_uci_525.zip")
TXT_PATH = os.path.join(DATA_DIR, "WinnipegDataset.txt")
PARQUET_PATH = os.path.join(DATA_DIR, "winnipeg.parquet")

def main():
    if os.path.exists(PARQUET_PATH):
        print(f"[OK] File {PARQUET_PATH} da ton tai!")
        return

    # 1. Tải file zip từ UCI nếu chưa có
    if not os.path.exists(TXT_PATH):
        print("1. Dang tai du lieu tu UCI (khoang 158 MB)...")
        urllib.request.urlretrieve(ZIP_URL, ZIP_PATH)
        print("2. Dang giai nen...")
        with zipfile.ZipFile(ZIP_PATH, 'r') as zf:
            zf.extractall(DATA_DIR)
        os.remove(ZIP_PATH)

    # 2. Đọc file txt với kiểu float32 theo yêu cầu đề cương
    print("3. Dang doc WinnipegDataset.txt va ep kieu float32...")
    col_names = ["label"] + [f"f{i}" for i in range(1, 175)]
    dtypes = {"label": np.int8}
    dtypes.update({f"f{i}": np.float32 for i in range(1, 175)})

    df = pd.read_csv(TXT_PATH, header=0, names=col_names, dtype=dtypes)
    
    print(f"   Kich thuoc du lieu: {df.shape[0]:,} dong x {df.shape[1]} cot")
    print("   Phan phoi nhan:\n", df["label"].value_counts().sort_index())

    # 3. Lưu sang định dạng Parquet
    print(f"4. Dang luu sang {PARQUET_PATH}...")
    df.to_parquet(PARQUET_PATH, index=False, engine="pyarrow")
    
    # Xóa file .txt gốc 431MB để nhẹ ổ cứng
    os.remove(TXT_PATH)
    print("[HOAN TAT] Da san sang file winnipeg.parquet!")

if __name__ == "__main__":
    main()
