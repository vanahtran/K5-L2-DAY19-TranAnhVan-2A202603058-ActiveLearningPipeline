# Báo cáo Day 19 · Active learning

Đã hoàn thành baseline, round0, round1 và round2. Baseline, round0, round2 chạy trên Colab T4; round1 train trên Mac rồi đo bằng CPU. Tôi đã trực tiếp duyệt nhãn vòng 1 và vòng 2, có AI hỗ trợ kiểm tra hình ảnh, chỉnh nhãn và xử lý kỹ thuật. ZIP round2 đã được nhập và kiểm tra hợp lệ; model cuối và summary đã cập nhật. Báo cáo được hỗ trợ soạn từ dữ liệu thực tế; nguyên nhân lỗi là giả thuyết.

## 1. Dữ liệu

- **Weight khởi tạo:** `yolo26n.pt`. Cấu hình: 50 epoch, ảnh 640, batch 8, `freeze=23`, AdamW, seed train 19. Giữ cùng weight khởi tạo và cấu hình cho các vòng so sánh.
- **Test:** 30 ảnh, 94 box gồm car 79, truck 7, pedestrian 8; 3 ảnh không có box. R04, R05, R06 mỗi đoạn 10 ảnh. Nhãn và SHA-256 chốt tại commit `b67d110`, trước khi chạy model; giữ nguyên khi so sánh.
- **Vòng 0:** 20 ảnh, 47 box gồm car 35, truck 5, pedestrian 7; 4 ảnh không có box. Chọn bằng `al.py init --seed 42`, luân phiên qua các đoạn ghi và lọc khoảng cách tối thiểu 3 giây. R01, R02, R03, R07, R08, R09 mỗi đoạn 3 ảnh; R10 có 2 ảnh. Mục đích là có nhiều bối cảnh hơn lấy các khung liên tiếp.
- **Quy ước gán nhãn:** theo `docs/GUIDELINE.md`: box ôm phần nhìn thấy, cao ít nhất 16 px trên ảnh 480 × 300. Pickup thường thuộc car; bus và thùng rác không gán. N/A cho quy ước ngoài guideline: chưa có quyết định bổ sung theo ID ảnh được ghi nhận.

## 2. Kết quả từng phase

Bảng từ `results/summary.md`, do `al.py summary` tạo sau khi nhập kết quả đến round2. Số liệu gốc nằm trong `results/<phase>/metrics.json`. Commit nguồn Colab round0: `83c933fb5e32ccabfea654bb21dd11adc65188df`; round2: `9315c4a3b3e842f6f7f0fd73731b77e581645b13`.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.660 | 0.765 | 0.798 | 0.781 | 0.831 | 0.325 | 0.822 |
| round0 | 20 | 0.736 | 0.784 | 0.851 | 0.816 | 0.889 | 0.569 | 0.750 |
| round1 | 35 | 0.788 | 0.830 | 0.883 | 0.856 | 0.899 | 0.693 | 0.771 |
| round2 | 50 | 0.801 | 0.810 | 0.904 | 0.854 | 0.914 | 0.707 | 0.783 |

AP50 dùng IoU 0,50; mAP50 là trung bình ba lớp có nhãn test. Precision, recall và F1 được báo cáo ở confidence 0,25. Các kết quả đã được nhập vào repo và kiểm tra khớp mã băm nhãn. Round2 có mAP50 = 0.801337, precision = 0.809524, recall = 0.904255, F1 = 0.854271.

| Lớp ở round0 | GT | TP | FP | FN |
|---|---:|---:|---:|---:|
| car | 79 | 71 | 13 | 8 |
| truck | 7 | 4 | 8 | 3 |
| pedestrian | 8 | 5 | 1 | 3 |

## 3. Từng vòng active learning

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---|---|---|
| round1 | 15 / 15; tôi tự duyệt, có AI hỗ trợ | 51 / 0 / 1 / 11 / 11 | `d19_207.jpg`: 0,9700; `d19_012.jpg`: 0,9669; `d19_264.jpg`: 0,9536. Ảnh 207 có ánh sáng chiều, bóng cây và xe nhỏ ở xa; đây là giả thuyết về yếu tố gây phân vân khi soát các box. |
| round2 | 15 / 15; tôi tự duyệt, có AI hỗ trợ | 50 / 0 / 1 / 3 / 4 | `d19_133.jpg`: model bỏ sót xe tải phía trước trong bóng râm; đã bổ sung box. `d19_219.jpg`: xóa box car trên rơ-moóc. Điểm bất định chính xác xem scores.csv của round1. |

Danh sách và pre-label gốc được giữ cho cả hai vòng trong `selections/` và `prelabels/`. Các XML đã soát và thống kê do importer sinh nằm trong `labels/`. Danh sách/pre-label round3 do round2 sinh cũng được giữ, dù không train vòng tự chọn này.

## 4. Phân tích

- **Round0 so với baseline:** mAP50 tăng 65,95% → 73,60%, tức +7,65 điểm phần trăm. AP50 car tăng 83,12% → 88,86% (+5,74 điểm); truck tăng 32,51% → 56,92% (+24,41 điểm); pedestrian giảm 82,22% → 75,02% (−7,20 điểm). Precision tổng tăng 76,53% → 78,43%; recall tăng 79,79% → 85,11%.
- **Theo lớp:** truck tăng AP50 nhiều nhất nhưng vẫn thấp nhất sau train. Car đạt AP50 cao nhất và có nhiều mẫu train/test nhất. Recall truck ở confidence 0,25 lại giảm 71,43% → 57,14% dù AP50 tăng, do AP50 xét cả dải confidence còn recall báo cáo dùng ngưỡng cố định. Pedestrian có ít mẫu train; thiếu đa dạng và biến động do test nhỏ là giả thuyết cho mức giảm, chưa chứng minh quan hệ nhân quả.
- **Ví dụ bỏ sót ở round0:** `d19_253.jpg`, box pedestrian nhãn test (259,146)–(268,175) không có dự đoán cùng lớp khớp IoU ≥ 0,50 ở confidence ≥ 0,25. Người nhỏ trong cảnh giao lộ nhiều chi tiết nền; kích thước nhỏ là giả thuyết gây lỗi.
- **Ví dụ FP ở round0 theo nhãn test:** `d19_266.jpg`, dự đoán pedestrian confidence 0,8337 tại x1=345,0; y1=136,0; x2=364,8; y2=183,4 không có nhãn cùng lớp khớp. Quan sát ảnh thấy vùng này có người trên vỉa hè. FP có thể phản ánh nhãn test bỏ sót; chưa đủ bằng chứng gọi là nhầm vật nền. Giữ nguyên test đã chốt và nêu hạn chế đo lường. Tổng FP=22 và FN=14 nên cả hai loại lỗi theo nhãn đều xuất hiện.
- **Đối chiếu lỗi:** ghép CSV với nhãn test cùng lớp theo IoU ≥ 0,50, ưu tiên confidence cao. CSV chỉ chứa dự đoán confidence từ 0,25; AP50 gốc vẫn tính dự đoán dưới ngưỡng này.
- **Ảnh được chọn:** vòng 0 dùng seed và phân bố qua các đoạn; vòng 1 ưu tiên bất định rồi lọc thời gian và độ tương đồng. Điểm cao không tự chứng minh ảnh sai nhãn hay có vật khó. mAP50 tăng từ round0 73,60% lên round1 78,77% và round2 80,13%. Mức tăng cuối so baseline là 14,18 điểm phần trăm. AP50 cuối so baseline: car +8,23 điểm; truck +38,23 điểm; pedestrian −3,92 điểm. Truck cải thiện nhiều nhất, pedestrian vẫn thấp hơn baseline. Chưa thể quy toàn bộ thay đổi cho active learning vì phần mềm nền và thiết bị ở round1 khác các vòng Colab.

## 5. Giới hạn

- Test chỉ 30 ảnh từ ba đoạn ghi, có thể tương quan bối cảnh, ánh sáng và góc chụp. Chưa đại diện mọi tuyến đường hoặc thời tiết.
- Test lệch lớp: 79 car, 7 truck, 8 pedestrian. Một vài lỗi làm chỉ số lớp ít mẫu thay đổi mạnh. Chưa có nhiều seed hoặc khoảng tin cậy để đánh giá ổn định.
- Nhãn thủ công có thể thiếu vật hoặc lệch box, như FP tiềm tàng do thiếu nhãn ở ảnh 266. Không sửa test sau khi xem kết quả và không dùng test chọn cấu hình.
- **Điểm dừng:** round2, đã hoàn thành hai vòng active learning bắt buộc; không chạy vòng 3 tự chọn. ZIP round2 đã nhập hợp lệ. `models/final.pt` là bản sao chính xác của model round2, với SHA-256 khớp `results/round2/metrics.json`. Mac đã dừng train theo yêu cầu người dùng.
- **Nếu có thêm hai giờ:** ưu tiên kiểm tra sâu các vật nhỏ và xe bị che, phân tích thêm lỗi theo lớp và thử vòng 3 nếu còn thời gian. Giữ nguyên test đã chốt. Môi trường: Colab dùng Ultralytics 8.4.215/PyTorch 2.14.1+cu130; round1 dùng Ultralytics 8.4.215/PyTorch 2.8.0. Seed không loại bỏ hoàn toàn khác biệt giữa backend; cần một lượt so sánh đồng nhất môi trường để kết luận mạnh hơn.
