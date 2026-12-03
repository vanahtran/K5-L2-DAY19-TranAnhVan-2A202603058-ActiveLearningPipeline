# Báo cáo Day 19 · Active learning

Trạng thái: đã chốt test, hoàn thành nhãn vòng 0 và chạy baseline/vòng 0 trên Colab GPU T4. Chưa nhập ZIP kết quả vào repo; vòng 1 và vòng 2 chưa thực hiện. Báo cáo được hỗ trợ soạn từ nhãn trong repo và đầu ra Colab đã quan sát; các mục thiếu bằng chứng được ghi N/A.

## 1. Dữ liệu

- **Weight khởi tạo:** `yolo26n.pt`. Cấu hình vòng 0 theo công cụ có sẵn: 50 epoch, ảnh 640, batch 8, `freeze=23`, optimizer AdamW. Các vòng tiếp theo cần giữ cùng weight khởi tạo và cấu hình để so sánh.
- **Bộ test:** 30 ảnh, 94 box: `car` 79, `truck` 7, `pedestrian` 8. Có 3 ảnh không có box. Ba đoạn R04, R05, R06 đóng góp mỗi đoạn 10 ảnh. Nhãn và SHA-256 đã được commit chốt tại `b67d110`, trước khi chạy model.
- **Vòng 0:** 20 ảnh, 47 box: `car` 35, `truck` 5, `pedestrian` 7; 4 ảnh không có box. Danh sách tạo bằng `python3 tools/al.py init --seed 42`, luân phiên lấy ảnh từ các đoạn ghi và lọc khoảng cách thời gian tối thiểu 3 giây. R01, R02, R03, R07, R08, R09 mỗi đoạn 3 ảnh; R10 có 2 ảnh. Cách chọn này giúp tập đầu có nhiều bối cảnh thay vì tập trung vào các khung liên tiếp.
- **Quy ước gán nhãn:** áp dụng `docs/GUIDELINE.md`: box ôm phần nhìn thấy, chiều cao tối thiểu 16 px trên ảnh 480 × 300; pickup thường thuộc `car`; bus và thùng rác không gán. N/A cho quy ước bổ sung ngoài guideline: chưa có quyết định bổ sung được ghi nhận theo ID ảnh.

## 2. Kết quả từng phase

Bảng dưới chép các chỉ số đã hiển thị trong ô kết quả vòng 0 trên Colab, dùng commit nguồn `83c933fb5e32ccabfea654bb21dd11adc65188df`. Đây chưa phải bảng do `al.py summary` tạo: ZIP chưa nhập nên chưa có các tệp kết quả để đối chiếu trong repo. N/A nghĩa là chưa có số liệu được đọc, không phải điểm bằng 0.

| Phase | Số ảnh train | AP50 car | AP50 truck | AP50 pedestrian | mAP50 | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | N/A | N/A | N/A | N/A | N/A | N/A | N/A |
| round0 | 20 | 0.888568 | 0.569231 | 0.750176 | 0.735992 | 0.784314 | 0.851064 | 0.816327 |
| round1 | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |
| round2 | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |

AP50 được tính ở IoU 0,50. Cả ba lớp đều có nhãn test, nên mAP50 là trung bình AP50 của ba lớp.

| Lớp ở round0 | GT | TP | FP | FN |
|---|---:|---:|---:|---:|
| car | 79 | 71 | 13 | 8 |
| truck | 7 | 4 | 8 | 3 |
| pedestrian | 8 | 5 | 1 | 3 |

Baseline được notebook chạy trong lượt round0, nhưng chỉ số baseline chưa được trích xuất. Round1 và round2 chưa có lượt train.

## 3. Từng vòng active learning

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---|---|---|
| round1 | 0 / N/A; chưa nhập danh sách đầy đủ từ ZIP | N/A; chưa soát và import nhãn | Colab đã hiển thị `d19_207.jpg` (0.9700), `d19_012.jpg` (0.9669), `d19_264.jpg` (0.9536). Điểm cao thể hiện các dự đoán gần ngưỡng tin cậy 0,5 theo công thức của công cụ. Nguyên nhân thị giác cụ thể: N/A, chưa đối chiếu ảnh và pre-label. |
| round2 | N/A; chưa được vòng 1 sinh danh sách | N/A; chưa có nhãn | N/A; chưa chạy vòng 1 |

Các ID trên chỉ là một phần danh sách Colab hiển thị, không được dùng để thay thế `selections/round1.txt`. Chưa có `round1.edits.json` hoặc `round2.edits.json` nên chưa thể báo cáo thống kê chỉnh sửa.

## 4. Phân tích

- **So sánh với baseline COCO:** N/A cho mức tăng/giảm vì chưa đọc được chỉ số baseline từ ZIP. Không thể kết luận train tốt hơn baseline chỉ từ điểm vòng 0.
- **So sánh giữa các lớp ở vòng 0:** `car` có AP50 cao nhất (88,86%), `truck` thấp nhất (56,92%), `pedestrian` đạt 75,02%. Car có nhiều nhãn train và test hơn hai lớp còn lại. Số mẫu ít và khác biệt ngoại hình giữa các xe tải là giả thuyết có thể giải thích điểm truck thấp, chưa phải quan hệ nhân quả đã kiểm chứng.
- **Bỏ sót và nhận nhầm:** vòng 0 có tổng FN = 14 và FP = 22, nên cả hai loại lỗi đều xuất hiện. Truck có 8 FP và 3 FN trên 7 vật thật; cần kiểm tra nhầm lớp và box không khớp khi nhận ZIP. **Ví dụ theo ID:** N/A vì chưa có `test_predictions.csv` và `preview.jpg` trong repo để đối chiếu. Không suy đoán ID ảnh lỗi từ chỉ số tổng hợp.
- **Ảnh model chọn khác vòng 0:** vòng 0 được chọn bằng seed và phân bố qua các đoạn ghi; vòng 1 được xếp hạng theo bất định dự đoán rồi lọc theo thời gian và độ tương đồng. Điểm bất định cao không tự chứng minh ảnh có lỗi nhãn hoặc có nhiều vật khó. Cần quan sát ảnh và sửa pre-label để đánh giá.
- **Hiệu quả active learning:** N/A cho kết luận thực nghiệm về mức cải thiện, vì mới có một vòng train. Cần đo round1 và round2 trên cùng bộ test đã chốt; giữ số liệu kể cả khi mAP giảm.

## 5. Giới hạn

- Bộ test chỉ có 30 ảnh từ ba đoạn ghi; ảnh trong cùng đoạn có thể tương quan về bối cảnh, ánh sáng và góc chụp. Không thể suy rộng trực tiếp sang mọi tuyến đường hoặc điều kiện thời tiết.
- Test lệch lớp: 79 car nhưng chỉ 7 truck và 8 pedestrian. Một vài dự đoán sai có thể làm chỉ số hai lớp ít mẫu thay đổi đáng kể. Không có ước lượng khoảng tin cậy hoặc nhiều lần chạy với seed khác để đánh giá độ ổn định.
- Nhãn thủ công có thể có sai khác về lớp, độ sát box hoặc vật nhỏ gần ngưỡng 16 px. Giữ nguyên test đã chốt khi so sánh và không dùng test để chọn cấu hình.
- **Điểm dừng hiện tại:** round0 đã train thành công trên Colab, nhưng ZIP chưa được nhập do công cụ tải tự động bị chặn. Chưa có model cuối trong repo và chưa thể chạy tiếp pipeline khi thiếu danh sách/pre-label vòng sau. Đây là bài chưa hoàn thành đủ vòng.
- **Nếu có thêm hai giờ:** ưu tiên nhận và kiểm tra ZIP, tạo trang round1, tự soát/sửa/duyệt đủ danh sách model chọn rồi train; tiếp tục round2 nếu còn thời gian. Sau đó tạo `results/summary.md`, lấy model của vòng cuối thành `models/final.pt`, bổ sung so sánh baseline và ví dụ lỗi theo ID, chạy checker và push. Nếu không đủ thời gian, ghi đúng phần đã hoàn thành theo `SUBMISSION.md`.
