cd ~/ml07-crop-mapping

(
set -e
mkdir -p app

cat > app/app.py <<'PY'
from pathlib import Path
from io import BytesIO

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
M3 = ROOT / "reports" / "m3_few_label"
M4 = ROOT / "reports" / "m4_final_test"
MODEL = ROOT / "models" / "m4_rf_full_train.joblib"
CROPS = {
    1: "Ngô", 2: "Đậu Hà Lan", 3: "Cải dầu", 4: "Đậu tương",
    5: "Yến mạch", 6: "Lúa mì", 7: "Cây lá rộng",
}


@st.cache_resource
def load_model():
    return joblib.load(MODEL)


def predict_tab():
    st.subheader("1. Phân loại điểm ảnh từ CSV")
    st.caption(
        "Mô hình dự đoán: RF huấn luyện trên toàn bộ Train 60%. "
        "Điểm tin cậy là xác suất lớn nhất do RF trả về, chưa được hiệu chuẩn."
    )
    example = ROOT / "app" / "sample_pixels.csv"
    sample = example.read_bytes() if example.is_file() else None
    if sample is not None:
        st.download_button(
            "Tải CSV mẫu", sample, "sample_pixels.csv", "text/csv"
        )
    upload = st.file_uploader("Chọn CSV chứa 174 đặc trưng", type="csv")
    use_sample = st.checkbox("Dùng ngay CSV mẫu") if sample is not None else False
    if upload is None and not use_sample:
        return

    try:
        bundle = load_model()
        names = list(bundle["feature_names"])
        raw = upload.getvalue() if upload is not None else sample
        table = pd.read_csv(BytesIO(raw), nrows=50_001)
        if not 1 <= len(table) <= 50_000:
            raise ValueError("CSV phải có từ 1 đến 50.000 dòng dữ liệu.")
        missing = [name for name in names if name not in table.columns]
        if missing:
            raise ValueError(f"Thiếu {len(missing)} cột, ví dụ: {', '.join(missing[:8])}")
        X = table[names].apply(pd.to_numeric, errors="raise").to_numpy(dtype=np.float32)
        if not np.isfinite(X).all():
            raise ValueError("Đặc trưng chứa ô trống, NaN hoặc giá trị vô hạn.")
        model = bundle["model"]
        p = model.predict_proba(X)
        best = p.argmax(axis=1)
        labels = model.classes_[best].astype(int)
        confidence = p[np.arange(len(X)), best]
    except (OSError, ValueError, TypeError, KeyError) as exc:
        st.error(f"Không thể dự đoán: {exc}")
        return

    result = pd.DataFrame({
        "dong_du_lieu_csv": np.arange(1, len(X) + 1),
        "nhan_du_doan": labels,
        "cay_trong_du_doan": [CROPS.get(i, str(i)) for i in labels],
        "do_tin_cay": confidence,
    })
    st.dataframe(result.head(100), use_container_width=True)
    st.download_button(
        "Tải toàn bộ kết quả",
        result.to_csv(index=False).encode("utf-8-sig"),
        "ml07_predictions.csv", "text/csv",
    )

    st.subheader("2. Cơ cấu cây trồng dự đoán")
    counts = result["cay_trong_du_doan"].value_counts().reindex(
        list(CROPS.values()), fill_value=0
    )
    composition = counts.to_frame("Số điểm ảnh")
    composition["Tỷ lệ (%)"] = 100 * counts / len(result)
    st.bar_chart(composition["Số điểm ảnh"])
    st.dataframe(composition.round(2), use_container_width=True)
    st.caption("Tỷ lệ theo số điểm ảnh trong CSV, không phải tỷ lệ diện tích.")

    st.subheader("3. Điểm nên khảo sát tiếp")
    k = st.number_input(
        "Số điểm ưu tiên", min_value=1, max_value=min(200, len(X)),
        value=min(10, len(X)), step=1,
    )
    priority = np.argsort(confidence, kind="stable")[:int(k)]
    st.dataframe(result.iloc[priority], use_container_width=True)
    st.caption(
        "Ưu tiên theo độ bất định 1 − max(p) của RF. "
        "Đây là gợi ý từ mô hình demo, không phải kết quả chạy lại Active Learning M3."
    )

    if len(X) < 2:
        st.info("Cần ít nhất 2 điểm ảnh để vẽ PCA 2D.")
        return
    background = np.random.default_rng(42).choice(
        len(X), size=min(3_000, len(X)), replace=False
    )
    shown = np.union1d(background, priority)
    Z = StandardScaler().fit_transform(X[shown].astype(np.float64))
    fig, ax = plt.subplots(figsize=(7, 4))
    if np.any(np.var(Z, axis=0) > 0):
        xy = PCA(n_components=2, random_state=42).fit_transform(Z)
        marked = np.searchsorted(shown, priority)
        ax.scatter(xy[:, 0], xy[:, 1], s=9, alpha=.3, label="Điểm trong CSV")
        ax.scatter(xy[marked, 0], xy[marked, 1], s=35, c="tab:red", label="Ưu tiên khảo sát")
        ax.set(xlabel="PC1", ylabel="PC2")
        ax.legend()
        st.pyplot(fig)
    else:
        st.info("Các điểm hiển thị có đặc trưng giống nhau, không thể tách bằng PCA.")
    plt.close(fig)
    st.caption("PCA chỉ phục vụ trực quan hóa. Đây không phải bản đồ hay tọa độ thực địa.")


def budget_tab():
    st.subheader("Mô phỏng ngân sách nhãn")
    few = pd.read_csv(M3 / "few_label_summary.csv")
    al = pd.read_csv(M3 / "active_learning_curve.csv")
    few["chiến lược"] = few["group"].map({
        "Supervised": "Có giám sát", "SSL": "Bán giám sát"
    }).fillna(few["group"])
    al["chiến lược"] = "Học chủ động / đối chứng"
    al["model"] = al["strategy"].replace({
        "Uncertainty_1_minus_maxp": "Uncertainty sampling",
        "Random_sampling": "Random sampling",
    })
    cols = ["chiến lược", "model", "n_labeled", "macro_f1_mean", "macro_f1_std"]
    curves = pd.concat([few[cols], al[cols]], ignore_index=True)
    st.caption(
        "Số liệu từ block Validation M3, trung bình ± độ lệch chuẩn qua 5 seed; "
        "không dùng Test, không nội suy và không huấn luyện theo thanh chọn."
    )

    budget = st.select_slider(
        "Ngân sách tối đa (tổng số nhãn)",
        options=sorted(curves["n_labeled"].astype(int).unique().tolist()),
        value=350,
    )
    eligible = curves[curves["n_labeled"] <= budget]
    latest = (
        eligible.sort_values("n_labeled")
        .groupby(["chiến lược", "model"], sort=False).tail(1)
        .sort_values(["chiến lược", "model"])
    )
    st.write(
        "Bảng lấy mốc đã đo gần nhất không vượt ngân sách cho mỗi mô hình. "
        "Xem cột **Số nhãn thực nghiệm** trước khi so sánh."
    )
    st.dataframe(latest.rename(columns={
        "chiến lược": "Chiến lược", "model": "Mô hình",
        "n_labeled": "Số nhãn thực nghiệm",
        "macro_f1_mean": "Macro-F1 trung bình", "macro_f1_std": "Độ lệch chuẩn",
    }).round(4), hide_index=True, use_container_width=True)

    fig, ax = plt.subplots(figsize=(9, 5))
    for (_, name), group in curves.groupby(["chiến lược", "model"]):
        group = group.sort_values("n_labeled")
        x = group["n_labeled"].to_numpy()
        mean = group["macro_f1_mean"].to_numpy()
        std = group["macro_f1_std"].to_numpy()
        line, = ax.plot(x, mean, marker="o", ms=3, label=name)
        ax.fill_between(x, mean - std, mean + std, alpha=.10, color=line.get_color())
    ax.axvline(budget, color="gray", linestyle=":", linewidth=1)
    ax.set(xscale="log", xlabel="Tổng số nhãn (thang log)", ylabel="Validation Macro-F1")
    ax.grid(alpha=.2)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Khuyến nghị khảo sát")
    st.write(
        "Kế hoạch thử nghiệm ban đầu: **50 điểm cho mỗi loại cây** "
        "(350 điểm cho 7 lớp). Đây là mức cân bằng nhỏ nhất đã thử mà RF "
        "vượt Macro-F1 0,95 trên validation M3 (0,9549 ± 0,0107). "
        "Chưa đủ bằng chứng để gọi đây là số tối thiểu riêng cho từng loại cây. "
        "Học chủ động dùng ngân sách tổng; 350 lượt gán nhãn không đồng nghĩa 50 lượt mỗi lớp."
    )


st.set_page_config(page_title="ML07 — Crop Mapping", layout="wide")
st.title("ML07 — Phân loại cây trồng và mô phỏng khảo sát")
prediction, budget, results = st.tabs(["Phân loại CSV", "Ngân sách khảo sát", "Kết quả Mốc 4"])
with prediction:
    predict_tab()
with budget:
    budget_tab()
with results:
    st.caption("Test block 20%. Bảng này chỉ để báo cáo, không dùng để chọn ngân sách.")
    st.dataframe(pd.read_csv(M4 / "test_results.csv").round(4), use_container_width=True)
    st.markdown((M4 / "error_analysis.md").read_text(encoding="utf-8"))
PY

cat > app/prepare_m4_demo.py <<'PY'
"""Tạo CSV demo và phân tích lỗi. Không huấn luyện hoặc dự đoán trên Test."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_prep import block_split_indices, load_winnipeg_data

ROOT = Path(__file__).resolve().parents[1]
M3 = ROOT / "reports" / "m3_few_label"
M4 = ROOT / "reports" / "m4_final_test"
NAMES = {
    1: "Ngô", 2: "Đậu Hà Lan", 3: "Cải dầu", 4: "Đậu tương",
    5: "Yến mạch", 6: "Lúa mì", 7: "Cây lá rộng",
}

# CSV mẫu chỉ lấy đặc trưng của Train, tuyệt đối không lấy điểm từ Test.
X, y, names = load_winnipeg_data(return_feature_names=True)
train, _, _ = block_split_indices(y, val_ratio_of_trainval=.25, test_ratio=.2)
rng = np.random.default_rng(42)
sample = rng.choice(train, size=210, replace=False)
pd.DataFrame(X[sample], columns=names).to_csv(ROOT / "app/sample_pixels.csv", index=False)
del X, y

reports = json.loads((M4 / "test_reports.json").read_text(encoding="utf-8"))
lines = [
    "# Phân tích lỗi Mốc 4",
    "",
    "Kết quả trên cùng block Test 65.163 điểm ảnh. Macro-F1 là chỉ số chính "
    "vì cho các lớp trọng số ngang nhau. F1 theo lớp và cặp nhầm được trích "
    "từ báo cáo đã lưu, không chạy đánh giá lại.",
    "",
    "| Mô hình | Ngô | Đậu Hà Lan | Cải dầu | Đậu tương | Yến mạch | Lúa mì | Cây lá rộng |",
    "|---|---:|---:|---:|---:|---:|---:|---:|",
]
for model, report in reports.items():
    scores = report["classification_report"]
    values = [f"{scores[str(i)]['f1-score']:.4f}" for i in NAMES]
    lines.append("| " + " | ".join([model, *values]) + " |")

lines += ["", "## Ba cặp nhầm nhiều nhất theo mô hình", "",
          "Đọc theo hướng **nhãn thật → nhãn dự đoán**; phần trăm tính trên số mẫu của lớp thật.", ""]
for model, report in reports.items():
    cm = np.asarray(report["confusion_matrix_rows_true_cols_pred"])
    labels = report["labels"]
    pairs = sorted(
        ((int(cm[i, j]), i, j) for i in range(len(labels))
         for j in range(len(labels)) if i != j and cm[i, j] > 0),
        reverse=True,
    )[:3]
    text = "; ".join(
        f"{NAMES[labels[i]]} → {NAMES[labels[j]]}: {n} ({n/cm[i].sum():.1%})"
        for n, i, j in pairs
    )
    lines.append(f"- **{model}**: {text}.")

al = pd.read_csv(M3 / "active_learning_curve.csv")
rnd = al[al["strategy"] == "Random_sampling"].sort_values("n_labeled")
unc = al[al["strategy"] == "Uncertainty_1_minus_maxp"].sort_values("n_labeled")
ref = rnd.loc[rnd["macro_f1_mean"].idxmax()]
hits = unc[unc["macro_f1_mean"] >= ref["macro_f1_mean"]]
budget_note = "Uncertainty chưa đạt điểm validation cao nhất của Random ở các mức đã đo."
if not hits.empty:
    n_rnd = int(ref["n_labeled"])
    n_unc = int(hits.iloc[0]["n_labeled"])
    budget_note = (
        f"Random đạt Macro-F1 trung bình cao nhất {ref['macro_f1_mean']:.4f} "
        f"tại {n_rnd} nhãn. Uncertainty đạt hoặc vượt mức này từ {n_unc} nhãn: "
        f"ít hơn {n_rnd - n_unc} nhãn trên validation M3. "
        "Đây là so sánh các trung bình qua 5 seed, không phải bảo đảm ngoài thực địa."
    )

lines += [
    "", "## Kết luận và giới hạn", "",
    "- Active Learning 490 nhãn có Macro-F1 Test cao nhất (0,9265); "
    "RF full-train có Accuracy cao nhất (0,9644). Hai chỉ số không có cùng trọng số theo lớp.",
    "- Trên validation tại 350 nhãn, Self-Training đạt Macro-F1 0,9018, "
    "thấp hơn Logistic Regression thuần (0,9095). Một cơ chế phù hợp với hậu kiểm M3 "
    "là nhãn giả sai, nhất là ở lớp hiếm, bị khuếch đại qua các vòng lặp.",
    f"- {budget_note}",
    "- Khuyến nghị thí điểm 50 điểm/lớp theo lưới ngân sách đã thử; "
    "chưa đo được mức tối thiểu riêng của từng lớp. Các cấu hình ít nhãn "
    "trên Test dùng seed 42; độ lệch chuẩn trên đường cong là của Validation M3.",
    "- Không có tọa độ để dựng bản đồ thật hoặc xác nhận tính độc lập không gian. "
    "Khi thử ở Việt Nam, nên ghi GPS và mã thửa khi khảo sát, rồi giữ riêng các cụm thửa "
    "hoặc khu vực khi đánh giá chuyển vùng.",
    "- Lần Test ban đầu của Active Learning thiếu StandardScaler. Chỉ cấu hình này "
    "được chấm lại sau khi sửa cho khớp M3, không tinh chỉnh theo Test. "
    "Vì vậy không mô tả quy trình thực tế là chỉ mở Test đúng một lần.",
]
(M4 / "error_analysis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("Đã tạo app/sample_pixels.csv và reports/m4_final_test/error_analysis.md")
PY

# Sửa pipeline AL trong mã nguồn M4 để không lặp lại lỗi khi tái lập sau này.
python3 - <<'PY'
from pathlib import Path
import re

path = Path("src/m4.py")
s = path.read_text(encoding="utf-8")
if "def make_al_model(" not in s:
    marker = "def load_split():"
    if marker not in s:
        raise SystemExit("Không tìm thấy hàm load_split trong src/m4.py; chưa sửa file.")
    s, n = re.subn(
        r"(query_model|al_model) = LogisticRegression\(\n"
        r"\s*max_iter=1000,\n\s*C=1\.0,\n\s*class_weight=\"balanced\",\n"
        r"\s*random_state=SEED,\n\s*\)",
        r"\1 = make_al_model()", s,
    )
    if n != 2:
        raise SystemExit("Không nhận diện đủ hai chỗ khởi tạo Active Learning; chưa sửa file.")
    s = s.replace("from sklearn.preprocessing import StandardScaler",
                  "from sklearn.pipeline import make_pipeline\n"
                  "from sklearn.preprocessing import StandardScaler", 1)
    s = s.replace(marker, '''def make_al_model():
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000, C=1.0, class_weight="balanced", random_state=SEED),
    )


''' + marker, 1)
    compile(s, str(path), "exec")
    path.write_text(s, encoding="utf-8")
print("Mã nguồn M4 đã dùng pipeline có StandardScaler cho cả hai bước AL.")
PY

python3 -m pip install 'streamlit==1.50.0'
python3 -m app.prepare_m4_demo
python3 -m py_compile app/app.py app/prepare_m4_demo.py src/m4.py

# Ghi phiên bản môi trường dùng với model đã lưu để chạy được trên máy khác.
python3 - <<'PY' > app/requirements-m4.txt
from importlib.metadata import version

for package in ("streamlit", "numpy", "pandas", "scipy", "scikit-learn",
                "joblib", "matplotlib", "pyarrow"):
    print(f"{package}=={version(package)}")
PY

cat > app/README.md <<'MD'
# Demo Mốc 4 — ML07

Chạy từ thư mục gốc của repo:

    python3 -m pip install -r app/requirements-m4.txt
    python3 -m streamlit run app/app.py

Giữ file models/m4_rf_full_train.joblib và các kết quả trong
reports/m3_few_label/ và reports/m4_final_test/ khi chuyển sang máy khác.
Chọn **Dùng ngay CSV mẫu** hoặc tải CSV có cùng 174 cột đặc trưng.
Đường cong ngân sách lấy từ Validation M3; PCA 2D không phải bản đồ.
Không chạy lại evaluate chỉ để mở demo.
MD

if ! grep -Fq '(app/README.md)' README.md; then
    printf '\n## Demo Mốc 4\n\n[Hướng dẫn chạy demo](app/README.md)\n' >> README.md
fi

python3 -m streamlit run app/app.py
)
