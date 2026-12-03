# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo:** `yolo26n.pt` (COCO). Dùng cùng weight cho mọi vòng. Cấu hình mặc định của đề: 50 epoch, ảnh 640, `freeze=23`. Train trên Kaggle (GPU T4) thay vì Colab. Notebook chỉ đổi thư mục làm việc `/content` → `/kaggle/working` và ô tải ZIP cuối, còn `tools/train.py` giữ nguyên.
- **Số ảnh test và số box theo từng lớp:** 30 ảnh từ 3 đoạn ghi (R04, R05, R06, mỗi đoạn 10 ảnh). Tổng 111 box: `car` 87, `truck` 8, `pedestrian` 16. Test chốt ở commit `44ad8f7`, trước mọi kết quả model.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do:** dùng `python tools/al.py init --seed 42` và giữ nguyên danh sách. Danh sách trải trên 7 đoạn ghi của pool (R01, R02, R03, R07, R08, R09: 3 ảnh mỗi đoạn; R10: 2 ảnh), nên tập train đầu có nhiều bối cảnh: đường phố, ngã tư, ngược sáng, xe đỗ. Chọn ngẫu nhiên cũng giúp vòng 0 không bị thiên theo ý tôi, để làm mốc so với ảnh model chọn ở các vòng sau.
- **Quy ước tôi tự thêm khi gán nhãn:**
  - Xe nhà di động (RV/motorhome) gán `truck`, ví dụ ảnh test `d19_272`. Lý do: đóng trên khung xe tải, thân chuyên dụng cao hơn cabin, gần nhất với dòng "pickup lắp thùng chuyên dụng cao hơn cabin → `truck`". Bị che gần hết thì bỏ.
  - Pickup có thùng dịch vụ (hộp đồ nghề hai bên, giá thang) gán `truck`. Pickup thùng thấp, kể cả có giá nóc và đang kéo rơ-moóc, gán `car` (ví dụ `d19_037`).
  - Xe shuttle cỡ lớn bỏ như xe buýt.

## 2. Kết quả từng phase

Dán bảng từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`.

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.630 | 0.847 | 0.748 | 0.794 | 0.870 | 0.337 | 0.683 |
| round0 | 20 | 0.729 | 0.907 | 0.793 | 0.846 | 0.902 | 0.609 | 0.676 |
| round1 | 35 | 0.799 | 0.930 | 0.838 | 0.882 | 0.928 | 0.743 | 0.725 |
| round2 | 50 | 0.794 | 0.868 | 0.829 | 0.848 | 0.931 | 0.723 | 0.726 |

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 37 / 29 / 0 / 15 / 10 | `d19_243` (uncertainty 0,950): ngã tư lúc hoàng hôn, ngược sáng mạnh, nhiều xe nhỏ ở xa và xe đỗ bên phải bị tối, nên độ tin cậy nhiều box quanh 0,5. |
| round2 | 15 / 15 | 28 / 13 / 2 / 14 / 1 | `d19_141` (uncertainty 0,885): đường dài ngược sáng, hàng xe đỗ chồng nhau ở mép phải và xe rất nhỏ ở xa, khó tách từng xe và khó biết xe đạt ngưỡng 16 px hay không. |

Nhãn gợi ý tốt lên qua các vòng. Tỉ lệ box giữ nguyên tăng từ 49% (37/76) lên 64% (28/44), box phải xóa giảm từ 10 xuống 1. Tuy vậy số vật model bỏ sót mà tôi phải thêm vẫn gần như không đổi (15 và 14), nên vẫn phải rà cả ảnh chứ không chỉ duyệt box có sẵn.

## 4. Phân tích

- **So sánh model sau train với baseline COCO:**
  - mAP50 tăng từ 0,630 lên 0,799 ở round1 (+0,169), round2 đạt 0,794.
  - `truck` tăng mạnh nhất: AP50 từ 0,337 lên 0,743 (round1). FP giảm từ 10 xuống 3, vì COCO coi pickup là `truck` còn guideline của bài coi pickup thùng thấp là `car`, và model học được quy ước này.
  - `car`: AP50 từ 0,870 lên 0,931, FN giảm từ 17 xuống 9.
  - `pedestrian`: AP50 chỉ từ 0,683 lên 0,726, và TP/FN đứng yên ở 8/8 qua cả 4 lần đo.
- **Lớp cải thiện nhiều nhất và kém nhất:**
  - Cải thiện nhiều nhất là `truck`: sai lệch giữa nhãn COCO và guideline được sửa nhanh chỉ bằng vài ví dụ.
  - Kém nhất là `pedestrian`. Cả 3 vòng train chỉ có 22 box người (8 + 6 + 8). Người trong test phần lớn nhỏ, cao 16–33 px, nằm xa ở lề đường. Cách chọn ảnh theo độ bất định lại chủ yếu kéo về ảnh nhiều xe, nên lớp này không được bổ sung.
  - Round2 giảm nhẹ so với round1 (−0,005 mAP50), chủ yếu do FP tăng (`truck` 3 → 7, `car` 4 → 7). Với chỉ 8 box `truck` trong test, mức chênh này nằm trong dao động ngẫu nhiên của lần train.
- **Lỗi theo ID ảnh (model round2):**
  - *Bỏ sót:* `d19_100`, hai người đi bộ bên trái chỉ cao 18–19 px. Giả thuyết: vật sát ngưỡng 16 px, nhỏ và tối trên nền cây, trong khi tập train có rất ít ví dụ người cỡ nhỏ.
  - *Nhận nhầm, sai lớp:* `d19_037`, pickup thùng thấp có giá nóc đang kéo rơ-moóc (nhãn `car`) bị dự đoán `truck` (0,43; IoU 0,81 với box nhãn). Giả thuyết: giá nóc và rơ-moóc làm xe giống xe công trình, cộng với thiên hướng COCO coi pickup là `truck`.
  - *Nhận nhầm, không có vật:* `d19_267`, dãy thùng rác lớn bên lề phải bị dự đoán `truck` (0,59). Giả thuyết: khối hộp tối màu, thành phẳng giống đuôi xe tải nhìn từ sau.
  - *Ngược lại:* `d19_272`, RV gán `truck` theo quy ước tự thêm bị dự đoán `car` (0,50; IoU 0,91). Lý do là quy ước này hiếm gặp trong tập train.
- **Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0:**
  - Vòng 0 trải đều 7 đoạn ghi (2–3 ảnh mỗi đoạn), có cả cảnh vắng.
  - Ảnh model chọn tập trung vào ít đoạn hơn (round1: R07 5 ảnh, R03 4 ảnh; round2: R08 6 ảnh) và đều là cảnh đông xe: ngược sáng, ngã tư, hàng xe đỗ chồng nhau, xe nhỏ ở xa. R02 không còn được chọn.
  - Các ảnh này có nhiều box hơn, và box của model lệch nhiều hơn: ở round1 có 29 box phải chỉnh so với 37 box giữ nguyên.
  - Model gần như không chọn ảnh có người đi bộ, nên lỗi lớn nhất là `pedestrian` không được sửa.

Tìm dự đoán theo ID trong `results/roundN/test_predictions.csv`. Trong `preview.jpg`, box xanh là nhãn test và box đỏ là dự đoán. CSV và preview chỉ hiện dự đoán có độ tin cậy từ 0,25. AP50 còn tính dự đoán dưới ngưỡng này.

Nếu `fn = 0` (bỏ sót) hoặc `fp = 0` (nhận nhầm) trong `metrics.json`, ghi `N/A` cho loại lỗi tương ứng, ví dụ `N/A (FP = 0)`.

## 5. Giới hạn

- **Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách diễn giải kết quả:**
  - Test lấy từ R04, R05, R06, không trùng đoạn ghi nào của pool, nên kết quả đo khả năng tổng quát sang đoạn ghi mới. Nhưng 3 đoạn là quá ít để đại diện cho mọi bối cảnh.
  - Lớp `truck` chỉ có 8 box và `pedestrian` chỉ có 16 box, nên một box đúng hay sai đã làm AP50 thay đổi vài điểm phần trăm. Chênh lệch nhỏ như round1 và round2 (0,005) không đủ để kết luận model nào tốt hơn.
  - Mỗi vòng chỉ train một lần, chưa lặp nhiều seed để đo độ dao động.
  - Nhãn do một người gán nên có thể còn lệch, nhất là box sát ngưỡng 16 px.
- **Tôi dừng ở vòng nào, vì sao, và sẽ làm gì nếu có thêm hai giờ:**
  - Dừng ở round2. mAP50 đã chững lại (0,799 → 0,794), và hai vòng bắt buộc đã đủ để so sánh.
  - Nếu có thêm hai giờ: chạy round3 với 15 ảnh model đã chọn. Bổ sung ảnh có người đi bộ, ví dụ trộn chọn theo độ bất định với chọn theo lớp hiếm, để sửa recall `pedestrian`. Train lại mỗi vòng với 2–3 seed để biết chênh lệch giữa các vòng có thật hay chỉ là dao động.
