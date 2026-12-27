# Phân tích lỗi Mốc 4

Kết quả trên cùng block Test 65.163 điểm ảnh. Macro-F1 là chỉ số chính vì cho các lớp trọng số ngang nhau. F1 theo lớp và cặp nhầm được trích từ báo cáo đã lưu, không chạy đánh giá lại.

| Mô hình | Ngô | Đậu Hà Lan | Cải dầu | Đậu tương | Yến mạch | Lúa mì | Cây lá rộng |
|---|---:|---:|---:|---:|---:|---:|---:|
| RF_120_d20_full_train | 0.9692 | 0.8979 | 0.9947 | 0.9749 | 0.9165 | 0.9600 | 0.6864 |
| RF_120_d20_k500_seed42 | 0.9568 | 0.8199 | 0.9831 | 0.9703 | 0.9112 | 0.9583 | 0.4484 |
| LabelSpreading_kNN_PCA32_k500_seed42 | 0.9743 | 0.8846 | 0.9878 | 0.9783 | 0.7662 | 0.8977 | 0.6096 |
| LogReg_ActiveLearning_uncertainty_n490_seed42 | 0.9494 | 0.9744 | 0.9929 | 0.9535 | 0.9072 | 0.9618 | 0.7459 |

## Ba cặp nhầm nhiều nhất theo mô hình

Đọc theo hướng **nhãn thật → nhãn dự đoán**; phần trăm tính trên số mẫu của lớp thật.

- **RF_120_d20_full_train**: Yến mạch → Lúa mì: 696 (7.4%); Lúa mì → Yến mạch: 438 (2.6%); Yến mạch → Đậu tương: 230 (2.4%).
- **RF_120_d20_k500_seed42**: Lúa mì → Yến mạch: 828 (4.9%); Yến mạch → Lúa mì: 325 (3.4%); Ngô → Cây lá rộng: 306 (3.9%).
- **LabelSpreading_kNN_PCA32_k500_seed42**: Yến mạch → Lúa mì: 2764 (29.3%); Lúa mì → Yến mạch: 697 (4.1%); Yến mạch → Đậu tương: 183 (1.9%).
- **LogReg_ActiveLearning_uncertainty_n490_seed42**: Lúa mì → Yến mạch: 749 (4.4%); Yến mạch → Đậu tương: 616 (6.5%); Ngô → Đậu tương: 344 (4.4%).

## Kết luận và giới hạn

- Active Learning 490 nhãn có Macro-F1 Test cao nhất (0,9265); RF full-train có Accuracy cao nhất (0,9644). Hai chỉ số không có cùng trọng số theo lớp.
- Trên validation tại 350 nhãn, Self-Training đạt Macro-F1 0,9018, thấp hơn Logistic Regression thuần (0,9095). Một cơ chế phù hợp với hậu kiểm M3 là nhãn giả sai, nhất là ở lớp hiếm, bị khuếch đại qua các vòng lặp.
- Random đạt Macro-F1 trung bình cao nhất 0.9453 tại 770 nhãn. Uncertainty đạt hoặc vượt mức này từ 210 nhãn: ít hơn 560 nhãn trên validation M3. Đây là so sánh các trung bình qua 5 seed, không phải bảo đảm ngoài thực địa.
- Khuyến nghị thí điểm 50 điểm/lớp theo lưới ngân sách đã thử; chưa đo được mức tối thiểu riêng của từng lớp. Các cấu hình ít nhãn trên Test dùng seed 42; độ lệch chuẩn trên đường cong là của Validation M3.
- Không có tọa độ để dựng bản đồ thật hoặc xác nhận tính độc lập không gian. Khi thử ở Việt Nam, nên ghi GPS và mã thửa khi khảo sát, rồi giữ riêng các cụm thửa hoặc khu vực khi đánh giá chuyển vùng.
- Lần Test ban đầu của Active Learning thiếu StandardScaler. Chỉ cấu hình này được chấm lại sau khi sửa cho khớp M3, không tinh chỉnh theo Test. Vì vậy không mô tả quy trình thực tế là chỉ mở Test đúng một lần.
