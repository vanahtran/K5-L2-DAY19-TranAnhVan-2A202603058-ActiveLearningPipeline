# Báo cáo Day 19 · Active learning

Đã hoàn thành baseline và vòng 0 trên Colab T4, nhập ZIP kết quả và tạo trang soát 15 ảnh vòng 1. Vòng 1 và vòng 2 chưa được duyệt nhãn hoặc train. Báo cáo được hỗ trợ soạn từ dữ liệu thực tế; nguyên nhân lỗi là giả thuyết.

## 1. Dữ liệu

- **Weight khởi tạo:** `yolo26n.pt`. Cấu hình: 50 epoch, ảnh 640, batch 8, `freeze=23`, AdamW, seed train 19. Giữ cùng weight khởi tạo và cấu hình cho các vòng so sánh.
- **Test:** 30 ảnh, 94 box gồm car 79, truck 7, pedestrian 8; 3 ảnh không có box. R04, R05, R06 mỗi đoạn 10 ảnh. Nhãn và SHA-256 chốt tại commit `b67d110`, trước khi chạy model; giữ nguyên khi so sánh.
- **Vòng 0:** 20 ảnh, 47 box gồm car 35, truck 5, pedestrian 7; 4 ảnh không có box. Chọn bằng `al.py init --seed 42`, luân phiên qua các đoạn ghi và lọc khoảng cách tối thiểu 3 giây. R01, R02, R03, R07, R08, R09 mỗi đoạn 3 ảnh; R10 có 2 ảnh. Mục đích là có nhiều bối cảnh hơn lấy các khung liên tiếp.
- **Quy ước gán nhãn:** theo `docs/GUIDELINE.md`: box ôm phần nhìn thấy, cao ít nhất 16 px trên ảnh 480 × 300. Pickup thường thuộc car; bus và thùng rác không gán. N/A cho quy ước ngoài guideline: chưa có quyết định bổ sung theo ID ảnh được ghi nhận.

## 2. Kết quả từng phase

Bảng từ `results/summary.md`, do `al.py summary` tạo sau khi nhập ZIP vòng 0. Số liệu gốc nằm trong `results/baseline/metrics.json` và `results/round0/metrics.json`. Commit nguồn Colab: `83c933fb5e32ccabfea654bb21dd11adc65188df`.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.660 | 0.765 | 0.798 | 0.781 | 0.831 | 0.325 | 0.822 |
| round0 | 20 | 0.736 | 0.784 | 0.851 | 0.816 | 0.889 | 0.569 | 0.750 |

AP50 dùng IoU 0,50; mAP50 là trung bình ba lớp có nhãn test. Precision, recall và F1 được báo cáo ở confidence 0,25. Round1 và round2: N/A vì chưa train.

| Lớp ở round0 | GT | TP | FP | FN |
|---|---:|---:|---:|---:|
| car | 79 | 71 | 13 | 8 |
| truck | 7 | 4 | 8 | 3 |
| pedestrian | 8 | 5 | 1 | 3 |

## 3. Từng vòng active learning

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---|---|---|
| round1 | 0 / 15; đã tạo trang, chưa duyệt | N/A; chưa import nhãn đã soát | `d19_207.jpg`: 0,9700; `d19_012.jpg`: 0,9669; `d19_264.jpg`: 0,9536. Ảnh 207 có ánh sáng chiều, bóng cây và xe nhỏ ở xa; đây là giả thuyết về yếu tố gây phân vân, cần kiểm tra từng box. |
| round2 | N/A; chưa được vòng 1 sinh danh sách | N/A; chưa có nhãn | N/A; chưa chạy vòng 1 |

Danh sách và pre-label gốc vòng 1 tại `selections/round1.txt` và `prelabels/round1.xml`. Không coi pre-label là nhãn đã duyệt. Thống kê chỉnh sửa chỉ có sau khi soát và import XML.

## 4. Phân tích

- **So với baseline:** mAP50 tăng 65,95% → 73,60%, tức +7,65 điểm phần trăm. AP50 car tăng 83,12% → 88,86% (+5,74 điểm); truck tăng 32,51% → 56,92% (+24,41 điểm); pedestrian giảm 82,22% → 75,02% (−7,20 điểm). Precision tổng tăng 76,53% → 78,43%; recall tăng 79,79% → 85,11%.
- **Theo lớp:** truck tăng AP50 nhiều nhất nhưng vẫn thấp nhất sau train. Car đạt AP50 cao nhất và có nhiều mẫu train/test nhất. Recall truck ở confidence 0,25 lại giảm 71,43% → 57,14% dù AP50 tăng, do AP50 xét cả dải confidence còn recall báo cáo dùng ngưỡng cố định. Pedestrian có ít mẫu train; thiếu đa dạng và biến động do test nhỏ là giả thuyết cho mức giảm, chưa chứng minh quan hệ nhân quả.
- **Ví dụ bỏ sót:** `d19_253.jpg`, box pedestrian nhãn test (259,146)–(268,175) không có dự đoán cùng lớp khớp IoU ≥ 0,50 ở confidence ≥ 0,25. Người nhỏ trong cảnh giao lộ nhiều chi tiết nền; kích thước nhỏ là giả thuyết gây lỗi.
- **Ví dụ FP theo nhãn test:** `d19_266.jpg`, dự đoán pedestrian confidence 0,8337 tại x1=345,0; y1=136,0; x2=364,8; y2=183,4 không có nhãn cùng lớp khớp. Quan sát ảnh thấy vùng này có người trên vỉa hè. FP có thể phản ánh nhãn test bỏ sót; chưa đủ bằng chứng gọi là nhầm vật nền. Giữ nguyên test đã chốt và nêu hạn chế đo lường. Tổng FP=22 và FN=14 nên cả hai loại lỗi theo nhãn đều xuất hiện.
- **Đối chiếu lỗi:** ghép CSV với nhãn test cùng lớp theo IoU ≥ 0,50, ưu tiên confidence cao. CSV chỉ chứa dự đoán confidence từ 0,25; AP50 gốc vẫn tính dự đoán dưới ngưỡng này.
- **Ảnh được chọn:** vòng 0 dùng seed và phân bố qua các đoạn; vòng 1 ưu tiên bất định rồi lọc thời gian và độ tương đồng. Điểm cao không tự chứng minh ảnh sai nhãn hay có vật khó. N/A cho kết luận thực nghiệm về lợi ích active learning qua nhiều vòng vì chưa có round1/round2.

## 5. Giới hạn

- Test chỉ 30 ảnh từ ba đoạn ghi, có thể tương quan bối cảnh, ánh sáng và góc chụp. Chưa đại diện mọi tuyến đường hoặc thời tiết.
- Test lệch lớp: 79 car, 7 truck, 8 pedestrian. Một vài lỗi làm chỉ số lớp ít mẫu thay đổi mạnh. Chưa có nhiều seed hoặc khoảng tin cậy để đánh giá ổn định.
- Nhãn thủ công có thể thiếu vật hoặc lệch box, như FP tiềm tàng do thiếu nhãn ở ảnh 266. Không sửa test sau khi xem kết quả và không dùng test chọn cấu hình.
- **Điểm dừng:** round0 đã train và nhập kết quả hợp lệ. `models/final.pt` là bản sao model round0, vòng cuối đã train. Đã tạo `out/label/round1.html` với 15 ảnh có pre-label, chờ người làm bài soát và duyệt. Bài chưa đủ vòng 1 và vòng 2.
- **Nếu có thêm hai giờ:** ưu tiên soát/sửa/duyệt đủ 15 ảnh round1 rồi train, tiếp tục round2 nếu còn thời gian. Sau mỗi ZIP mới, cập nhật summary, model cuối và phân tích; chạy checker, push và nộp URL repo theo LMS. Nếu không kịp, ghi đúng phần đã hoàn thành theo `SUBMISSION.md`.
