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
